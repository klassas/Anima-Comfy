FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

# Model Cache mounts the endpoint's Model repo under
# /runpod-volume/huggingface-cache/hub/ but does NOT set HF_HOME for us —
# confirmed on a live worker (both HF_HOME and HF_HUB_CACHE unset). The
# other workers set it here themselves; same here.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HF_HOME=/runpod-volume/huggingface-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ComfyUI itself, via comfy-cli (its torch is replaced with a cu130 build in
# the next step).
#
# Anima is natively supported in ComfyUI (it is a Cosmos-Predict2-2B
# derivative; support predates this pin by many releases). Pinned to the
# same release as the Qwen-Image worker (0.46.2) so the fleet shares one
# verified ComfyUI/torch stack, rather than because Anima needs it.
# src/workflow.py's graph uses only long-standing core nodes
# (UNETLoader / CLIPLoader / CLIPTextEncode / EmptyLatentImage /
# KSampler / VAELoader / VAEDecode, plus optional
# ModelSamplingAuraFlow / LoraLoaderModelOnly).
ARG COMFYUI_VERSION=0.46.2
ARG COMFY_DIR=/opt/ComfyUI
ENV COMFY_DIR=${COMFY_DIR}
RUN pip install --no-cache-dir comfy-cli && \
    comfy --workspace ${COMFY_DIR} --skip-prompt install \
        --version ${COMFYUI_VERSION} --cuda-version 12.8 --nvidia && \
    test -f ${COMFY_DIR}/main.py

# Swap torch for a cu130 build — the same swap the Qwen-Image worker
# performs: on cu128 torch, ComfyUI's comfy_kitchen disables its CUDA
# and Triton kernel backends ("You need pytorch with cu130 or higher to
# use optimized CUDA operations") and falls back to eager kernels.
# torchaudio's newest cu130 build is 2.11.0, so the trio is pinned to
# the matching 2.11 set. cu130 wheels bundle their own CUDA runtime but
# need a host driver that supports CUDA 13.0 (>= 580) — restrict the
# endpoint's allowed CUDA versions accordingly.
ARG TORCH_VERSION=2.11.0
ARG TORCHAUDIO_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
# Explicit +cu130 local versions (PyPI also publishes torch==2.11.0, as a
# different CUDA build); no --force-reinstall, so ComfyUI's other pinned deps
# are only touched if torch actually requires it.
RUN python -m pip install --no-cache-dir --timeout 300 --retries 5 \
        --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple \
        torch==${TORCH_VERSION}+cu130 torchaudio==${TORCHAUDIO_VERSION}+cu130 \
        torchvision==${TORCHVISION_VERSION}+cu130 && \
    python -c "import torch, torchaudio, torchvision; \
print(f'torch={torch.__version__} cuda={torch.version.cuda} torchaudio={torchaudio.__version__} torchvision={torchvision.__version__}'); \
assert torch.version.cuda and torch.version.cuda.startswith('13'), torch.version.cuda"

# This worker's own deps (runpod, requests, websocket-client for
# src/comfy_client.py, boto3 for src/storage.py) — separate from whatever
# comfy-cli installed into the same environment for ComfyUI itself.
# Anima Ref Adapter custom node (reference-image I2I, aki 2026-12-08),
# pinned to the commit verified against src/workflow.py's graph.
ARG ANIMA_REF_ADAPTER_COMMIT=f02d54dd34593b4d4ce27b38de2a996049aeac58
RUN git clone https://github.com/ArcAnima/ComfyUI-Anima-Ref-Adapter.git \
        ${COMFY_DIR}/custom_nodes/ComfyUI-Anima-Ref-Adapter && \
    git -C ${COMFY_DIR}/custom_nodes/ComfyUI-Anima-Ref-Adapter \
        checkout ${ANIMA_REF_ADAPTER_COMMIT} && \
    test -f ${COMFY_DIR}/custom_nodes/ComfyUI-Anima-Ref-Adapter/__init__.py

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --timeout 180 --retries 5 \
    -r requirements.txt

# Application code
COPY src/ src/

# Verify imports and the graph shape at build time. handler.py is
# excluded — importing it starts the ComfyUI subprocess and blocks on
# model linking. Everything else is pure Python with no GPU/process
# dependency, so any dependency mismatch or typo fails the build here
# instead of at the next worker cold start. The graph assertions mirror
# CircleStone's official example workflow (example.png in
# circlestone-labs/Anima): UNETLoader straight into KSampler (no
# ModelSamplingAuraFlow by default), CLIPLoader type
# 'stable_diffusion', EmptyLatentImage into KSampler.
RUN python -c "\
from src.config import MODEL_TAG, HF_REPO, COMFY_DIR, model_tag, ANIMA_CKPT, ANIMA_VARIANT; \
from src.validator import validate_input; \
from src.workflow import build_workflow, OUTPUT_NODE_ID, CLIP_NAME, VAE_NAME, unet_name; \
from src.comfy_client import ComfyClient, ComfyError; \
from src.model_link import link_model_cache, ModelLinkError; \
from src.storage import upload_image; \
from src.errors import format_error, ValidationError; \
import runpod, boto3, websocket; \
assert ANIMA_VARIANT == 'turbo' and unet_name() == 'anima-turbo-v1.2b.safetensors', (ANIMA_VARIANT, unet_name()); \
wf = build_workflow(prompt='1girl, solo', width=1024, height=1024, seed=1); \
assert OUTPUT_NODE_ID in wf, wf.keys(); \
assert 'model_sampling' not in wf, wf.keys(); \
assert wf['sampler']['inputs']['model'] == ['unet_loader', 0], wf['sampler']; \
assert wf['sampler']['inputs']['latent_image'] == ['empty_latent', 0], wf['sampler']; \
assert wf['sampler']['inputs']['denoise'] == 1.0, wf['sampler']; \
assert wf['encode_pos']['class_type'] == 'CLIPTextEncode', wf['encode_pos']; \
assert wf['encode_neg']['class_type'] == 'CLIPTextEncode', wf['encode_neg']; \
assert wf['clip_loader']['inputs']['type'] == 'stable_diffusion', wf['clip_loader']; \
assert wf['clip_loader']['inputs']['clip_name'] == CLIP_NAME, wf['clip_loader']; \
assert wf['vae_loader']['inputs']['vae_name'] == VAE_NAME, wf['vae_loader']; \
assert wf['unet_loader']['inputs']['weight_dtype'] == 'default', wf['unet_loader']; \
wf = build_workflow(prompt='x', seed=1, shift=3); \
assert wf['model_sampling']['class_type'] == 'ModelSamplingAuraFlow', wf['model_sampling']; \
assert wf['model_sampling']['inputs'] == {'model': ['unet_loader', 0], 'shift': 3.0}, wf['model_sampling']; \
assert wf['sampler']['inputs']['model'] == ['model_sampling', 0], wf['sampler']; \
wf = build_workflow(prompt='lora', extra_loras=[('a.safetensors', 0.8), None, ('b.safetensors', 1.0)]); \
assert wf['lora_extra']['inputs']['model'] == ['unet_loader', 0], wf['lora_extra']; \
assert wf['sampler']['inputs']['model'] == ['lora_extra_3', 0], wf['sampler']; \
assert 'lora_extra_2' not in wf, wf.keys(); \
p = validate_input({'prompt': 'x', 'workflow': {'1': {}}}); \
assert p['steps'] == 10 and p['cfg_scale'] == 1.0, p; \
assert p['ignored_params'] == ['workflow'], p; \
p = validate_input({'prompt': 'x', 'cfg': 2.5}); \
assert p['cfg_scale'] == 2.5, p; \
p = validate_input({'prompt': 'x', 'cfg_scale': 3.5, 'cfg': 2.0}); \
assert p['cfg_scale'] == 2.0, p; \
p = validate_input({'prompt': 'x', 'ref_images': [{'base64': 'AAAA'}]}); \
assert p['mode'] == 'ref' and p['steps'] == 30 and p['cfg_scale'] == 4.5, p; \
wf = build_workflow(prompt='ref', ref_image='ref.jpg'); \
assert wf['unet_loader']['inputs']['unet_name'] == 'anima-base-v1.0.safetensors', wf['unet_loader']; \
assert wf['ref_adapter']['class_type'] == 'AnimaRefAdapter', wf['ref_adapter']; \
assert wf['ref_adapter']['inputs']['ref_guidance'] == 4.5, wf['ref_adapter']; \
assert wf['sampler']['inputs']['model'] == ['ref_adapter', 0], wf['sampler']; \
p = validate_input({'prompt': 'x', 'width': 896, 'height': 1152}); \
assert (p['width'], p['height']) == (896, 1152), p; \
print(f'All imports OK (tag={MODEL_TAG} model={model_tag()} repo={HF_REPO} comfy_dir={COMFY_DIR} ckpt={ANIMA_CKPT})')"

# Only relevant when SERVE_MODE=api (the on-demand Pod deploy path, see
# src/watchdog.py). Serverless (the default) never
# binds this — EXPOSE is documentation for `docker run -p`/Pod port
# mapping, not a switch.
EXPOSE 8000

CMD ["python", "-u", "src/handler.py"]
