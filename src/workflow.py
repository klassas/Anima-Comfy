"""ComfyUI node graph for Anima, built in code per job.

The graph is a faithful transcription of CircleStone Labs' official
example workflow — the workflow embedded in `example.png` in the
Hugging Face repo circlestone-labs/Anima (the file the README's
"Installing and running" section points at), cross-checked against
that repo's anima_comparison.json:

    UNETLoader ───────────────────────────> KSampler.model
    CLIPLoader ──> CLIPTextEncode (pos) ──> KSampler.positive
               └─> CLIPTextEncode (neg) ──> KSampler.negative
    EmptyLatentImage ─────────────────────> KSampler.latent_image
    VAELoader ──> VAEDecode.vae
    KSampler ──> VAEDecode ──> SaveImage     (PreviewImage in the
                                              example; SaveImage here,
                                              same as the Qwen worker,
                                              so the client can fetch
                                              the file deterministically)

Verified details from the example's embedded API-format prompt:
  - CLIPLoader loads qwen_3_06b_base.safetensors with
    type="stable_diffusion" (NOT a qwen-specific type) and
    device="default".
  - UNETLoader weight_dtype="default"; KSampler denoise=1.0,
    scheduler="simple", sampler "er_sde" in both official workflows.
  - The example ran anima-preview at 30 steps / CFG 4 — the
    Base-family recipe; the README's Turbo recipe (CFG 1, 8-12 steps)
    is applied via config defaults for the Turbo checkpoint instead.

One disagreement between the two official workflows: anima_comparison
.json inserts ModelSamplingAuraFlow (shift 3) between UNETLoader and
KSampler on the Anima branch; example.png has no such node. The
default follows example.png; set env ANIMA_SHIFT to a positive value
(e.g. 3) to insert the node with that shift, no rebuild needed.

Which checkpoint file UNETLoader loads is config.ANIMA_CKPT (env
ANIMA_CKPT on the endpoint: turbo / base / aesthetic, default turbo).
"""

from src import config

# Model files, as laid out in klassas/anima-slim (the Model Cache
# snapshot is symlinked into these exact category dirs by
# model_link.py).
CLIP_NAME = "qwen_3_06b_base.safetensors"
VAE_NAME = "qwen_image_vae.safetensors"

OUTPUT_NODE_ID = "save_image"


def unet_name() -> str:
    """The checkpoint file this endpoint is configured to load."""
    return config.ANIMA_CKPT


def build_workflow(
    *,
    prompt: str,
    negative_prompt: str = "",
    width: int = 1024,
    height: int = 1024,
    seed: int = 0,
    steps: int = 10,
    cfg: float = 1.0,
    sampler_name: str = "er_sde",
    scheduler: str = "simple",
    filename_prefix: str = "anima/job",
    extra_loras: list | None = None,
    shift: float | None = None,
    ref_image: str | None = None,
    ref_adapter_name: str | None = None,
) -> dict:
    """Returns the API-format graph: {node_id: {"class_type", "inputs"}}.

    With ref_image (a filename already in ComfyUI's input dir) the
    graph follows the Anima Ref Adapter v2 one-node workflow: base
    v1.0 checkpoint, AnimaRefAdapter between the model branch and the
    sampler. shift defaults to config.ANIMA_SHIFT (0 = no
    ModelSamplingAuraFlow node, the example.png graph).
    """
    if shift is None:
        shift = config.ANIMA_SHIFT

    nodes: dict[str, dict] = {
        "unet_loader": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": config.REF_CKPT if ref_image else unet_name(),
                "weight_dtype": "default",
            },
        },
    }

    # Optional LoRA chain on the model branch: UNETLoader -> [LoRA x N]
    # -> KSampler.model. Slots that are None (not configured, or set to
    # strength 0 for this job) are skipped.
    model_ref = ["unet_loader", 0]
    for i, item in enumerate(extra_loras or []):
        if not item:
            continue
        lora_name, lora_strength = item
        if not lora_name:
            continue
        node_id = "lora_extra" if i == 0 else f"lora_extra_{i + 1}"
        nodes[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora_name,
                "strength_model": float(lora_strength),
            },
        }
        model_ref = [node_id, 0]

    # Optional ModelSamplingAuraFlow (the anima_comparison.json graph);
    # absent by default, matching example.png.
    if shift and shift > 0:
        nodes["model_sampling"] = {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": model_ref, "shift": float(shift)},
        }
        model_ref = ["model_sampling", 0]

    if ref_image:
        nodes["ref_load"] = {
            "class_type": "LoadImage",
            "inputs": {"image": ref_image},
        }
        nodes["ref_adapter"] = {
            "class_type": "AnimaRefAdapter",
            "inputs": {
                "model": model_ref,
                "vae": ["vae_loader", 0],
                "image": ["ref_load", 0],
                "lora_name": ref_adapter_name or config.REF_ADAPTER_NAME,
                "ref_guidance": config.REF_GUIDANCE,
                "correction": "apg",
                "strength": 1.0,
                "ref_end": 1.0,
                "ref_megapixels": 1.0,
            },
        }
        model_ref = ["ref_adapter", 0]

    nodes.update({
        "clip_loader": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": CLIP_NAME,
                "type": "stable_diffusion",
                "device": "default",
            },
        },
        "vae_loader": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VAE_NAME},
        },
        "encode_pos": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["clip_loader", 0], "text": prompt},
        },
        "encode_neg": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["clip_loader", 0], "text": negative_prompt},
        },
        "empty_latent": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
    })

    nodes["sampler"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": ["encode_pos", 0],
            "negative": ["encode_neg", 0],
            "latent_image": ["empty_latent", 0],
            "denoise": 1.0,
        },
    }
    nodes["decode"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["sampler", 0], "vae": ["vae_loader", 0]},
    }
    nodes[OUTPUT_NODE_ID] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["decode", 0], "filename_prefix": filename_prefix},
    }
    return nodes
