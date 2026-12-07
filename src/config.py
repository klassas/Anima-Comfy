"""Configuration and defaults for the Anima ComfyUI worker.

Mirrors the Qwen-Image worker's config conventions (env names, S3 block,
Pod on-demand mode) wherever the two workers share a concept, so the
endpoint setup steps carry over unchanged. Anima-specific fields (the
checkpoint choice, per-variant sampler defaults) live here and in
src/workflow.py, same split as the Qwen worker.
"""

import os


def _env_bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# -- Model / ComfyUI process ──────────────────────────────────────────────────
# Lowercase deliberately — see src/model_link.py's REPO_ID comment. Must match
# the literal string configured in the RunPod endpoint's Model field, not the
# Hub's mixed-case canonical id. The slim repo holds only the five needed
# files (three checkpoints, the Qwen3-0.6B encoder, the Qwen-Image VAE).
HF_REPO = os.getenv("HF_REPO", "klassas/anima-slim")
# Where the Dockerfile installs ComfyUI itself (core only, no models baked
# in — weights come from Model Cache via src/model_link.py at runtime).
COMFY_DIR = os.getenv("COMFY_DIR", "/opt/ComfyUI")
COMFY_HOST = os.getenv("COMFY_HOST", "127.0.0.1")
COMFY_PORT = int(os.getenv("COMFY_PORT", "8188"))
# Cold start: ComfyUI's own process boot (before any model weights load —
# those load lazily per-prompt) plus this worker's model_link.py symlinking.
COMFY_BOOT_TIMEOUT_S = int(os.getenv("COMFY_BOOT_TIMEOUT_S", "120"))
# Per-job ceiling: the first prompt after boot pays weight-load time
# (~5.6 GB for the active checkpoint + encoder + VAE) on top of inference.
COMFY_INFERENCE_TIMEOUT_S = int(os.getenv("COMFY_INFERENCE_TIMEOUT_S", "900"))
# A known ComfyUI regression around pinned-memory allocation has been
# reported fixed by --disable-pinned-memory. Off by default; flip via env
# var without a rebuild if cold starts show it.
COMFY_DISABLE_PINNED_MEMORY = _env_bool("COMFY_DISABLE_PINNED_MEMORY", "0")

MODEL_TAG = os.getenv("MODEL_TAG", "anima-comfy")


def model_tag() -> str:
    return MODEL_TAG


# -- Checkpoint choice ────────────────────────────────────────────────────────
# The slim repo carries all three Anima variants; ANIMA_CKPT picks the one
# this endpoint loads. Accepts the short names or the full filenames.
CKPT_FILES = {
    "turbo": "anima-turbo-v1.2b.safetensors",
    "base": "anima-base-v1.0.safetensors",
    "aesthetic": "anima-aesthetic-v1.1.safetensors",
}
_CKPT_BY_FILE = {v: k for k, v in CKPT_FILES.items()}

_raw_ckpt = os.getenv("ANIMA_CKPT", "turbo").strip()
if _raw_ckpt in CKPT_FILES:
    ANIMA_VARIANT = _raw_ckpt
elif _raw_ckpt in _CKPT_BY_FILE:
    ANIMA_VARIANT = _CKPT_BY_FILE[_raw_ckpt]
else:
    raise ValueError(
        f"ANIMA_CKPT={_raw_ckpt!r} is not one of {sorted(CKPT_FILES)} "
        f"or their filenames {sorted(_CKPT_BY_FILE)}."
    )
ANIMA_CKPT = CKPT_FILES[ANIMA_VARIANT]

# ModelSamplingAuraFlow: CircleStone's two official workflows disagree —
# the README's example.png graph feeds KSampler straight from UNETLoader
# (no such node), while anima_comparison.json inserts
# ModelSamplingAuraFlow with shift 3 on the Anima branch. The default
# follows example.png (0 = node omitted); set ANIMA_SHIFT=3 to reproduce
# the comparison workflow's graph without a rebuild.
ANIMA_SHIFT = float(os.getenv("ANIMA_SHIFT", "0"))

# -- Inference defaults ───────────────────────────────────────────────────────
# The app sends no size for a plain text-to-image request, so these are the
# output dimensions then. 1024x1024 is the size in CircleStone's official
# example workflow (example.png in circlestone-labs/Anima).
DEFAULT_WIDTH = int(os.getenv("DEFAULT_WIDTH", "1024"))
DEFAULT_HEIGHT = int(os.getenv("DEFAULT_HEIGHT", "1024"))
# Per-variant recipes from the model README: Turbo is distilled — CFG 1,
# 8-12 steps. Base / Aesthetic: 30-50 steps, CFG 4-5 (the official example
# and comparison workflows both use 30 steps / CFG 4). DEFAULT_STEPS /
# DEFAULT_CFG_SCALE env vars override the variant recipe when set.
if ANIMA_VARIANT == "turbo":
    _VARIANT_STEPS, _VARIANT_CFG = 10, 1.0
else:
    _VARIANT_STEPS, _VARIANT_CFG = 30, 4.0
DEFAULT_STEPS = int(os.getenv("DEFAULT_STEPS", str(_VARIANT_STEPS)))
DEFAULT_CFG_SCALE = float(os.getenv("DEFAULT_CFG_SCALE", str(_VARIANT_CFG)))
DEFAULT_SEED = -1
# Sampler / scheduler: er_sde is the model author's own default ("I use
# this as a reasonable default" — README); scheduler `simple` in both
# official workflows. The app may override per request.
DEFAULT_SAMPLER = os.getenv("DEFAULT_SAMPLER", "er_sde")
DEFAULT_SCHEDULER = os.getenv("DEFAULT_SCHEDULER", "simple")
ALLOWED_SAMPLERS = (
    "euler", "euler_a", "er_sde", "dpmpp_2m", "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu", "heun", "lcm",
)
ALLOWED_SCHEDULERS = (
    "simple", "beta", "normal", "karras", "sgm_uniform", "exponential",
)

MOD_VALUE = 16

# -- Limits ───────────────────────────────────────────────────────────────────
# Same prompt ceiling as the Qwen worker (the app composes long
# tile-based prompts).
MAX_PROMPT_LENGTH = 8000
MAX_STEPS = 100
# Anima's documented working range is 512^2 to 1536^2 pixels (README);
# the ceiling only guards against absurd requests.
MAX_RESOLUTION_AREA = int(os.getenv("MAX_RESOLUTION_AREA", str(1536 * 1536)))
MIN_DIMENSION = 128
UPLOAD_TIMEOUT = 60

# -- Extra LoRAs (optional, up to 3 slots) ────────────────────────────────────
# Same mechanism as the Qwen / MiniMax H3 workers: slots are configured
# by env vars, files are fetched at boot, and the app steers each slot
# per request with lora_strength{,_2,_3} (0 = slot skipped for that job).
# EXTRA_LORA_KEY{,_2,_3} are object keys in the default S3 bucket;
# EXTRA_LORA_URL{,_2,_3} is the alternative source for a slot (a set URL
# wins over that slot's key). Note the model README's guidance that
# LoRAs are trained against Anima-Base — expect them to behave best on
# an endpoint whose ANIMA_CKPT=base.
EXTRA_LORA_KEY = os.getenv("EXTRA_LORA_KEY", "")
EXTRA_LORA_STRENGTH = float(os.getenv("EXTRA_LORA_STRENGTH", "0.5"))
EXTRA_LORA_KEY_2 = os.getenv("EXTRA_LORA_KEY_2", "")
EXTRA_LORA_STRENGTH_2 = float(os.getenv("EXTRA_LORA_STRENGTH_2", "0.5"))
EXTRA_LORA_KEY_3 = os.getenv("EXTRA_LORA_KEY_3", "")
EXTRA_LORA_STRENGTH_3 = float(os.getenv("EXTRA_LORA_STRENGTH_3", "0.5"))
EXTRA_LORAS = [
    (EXTRA_LORA_KEY, EXTRA_LORA_STRENGTH),
    (EXTRA_LORA_KEY_2, EXTRA_LORA_STRENGTH_2),
    (EXTRA_LORA_KEY_3, EXTRA_LORA_STRENGTH_3),
]
EXTRA_LORA_URL = os.getenv("EXTRA_LORA_URL", "")
EXTRA_LORA_URL_2 = os.getenv("EXTRA_LORA_URL_2", "")
EXTRA_LORA_URL_3 = os.getenv("EXTRA_LORA_URL_3", "")
EXTRA_LORA_URLS = [EXTRA_LORA_URL, EXTRA_LORA_URL_2, EXTRA_LORA_URL_3]

# Fields the app may send that this worker accepts and drops: `workflow`
# is the placeholder asset the app ships for third-party endpoints —
# this worker builds its graph in code (src/workflow.py).
IGNORED_PARAMS = ("workflow", "image_url")

# -- Reference adapter (I2I, aki 2026-12-08) ──────────────────────────────
# Anima itself is text-to-image only; reference-image character transfer
# comes from the community Anima Ref Adapter v2 (ElectronGirl /
# ArcAnima), whose custom node the Dockerfile installs. The adapter was
# trained on Anima base v1.0, so reference jobs switch the checkpoint
# to base (already in the slim repo) with the author's recipe
# (30 steps, CFG 4.5, er_sde/simple, ref_guidance 4.5 + APG); plain
# text jobs keep the endpoint's configured checkpoint (Turbo).
# Weights are fetched at boot, best-effort. REF_ADAPTER_URL="" disables.
REF_ADAPTER_NAME = os.getenv(
    "REF_ADAPTER_NAME", "anima_ref_adapter_v2_r64.safetensors"
)
REF_ADAPTER_URL = os.getenv(
    "REF_ADAPTER_URL",
    "https://huggingface.co/ElectronGirl/anima-ref-adapter/resolve/main/"
    "anima_ref_adapter_v2_r64.safetensors",
)
REF_CKPT = CKPT_FILES["base"]
REF_STEPS = int(os.getenv("REF_STEPS", "30"))
REF_CFG_SCALE = float(os.getenv("REF_CFG_SCALE", "4.5"))
REF_GUIDANCE = float(os.getenv("REF_GUIDANCE", "4.5"))

# -- S3 / object storage ──────────────────────────────────────────────────────
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "")
S3_REGION = os.getenv("S3_REGION", "auto")
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "")
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "")
S3_BUCKET_DEFAULT = os.getenv("S3_BUCKET_DEFAULT", "")
S3_PUBLIC_BASE_URL = os.getenv("S3_PUBLIC_BASE_URL", "")

# -- On-demand Pod mode (SERVE_MODE=api, see src/watchdog.py) ─────────────────
SERVE_MODE = os.getenv("SERVE_MODE", "serverless")
POD_API_PORT = os.getenv("POD_API_PORT", "8000")
POD_IDLE_TIMEOUT_S = int(os.getenv("POD_IDLE_TIMEOUT_S", "180"))
POD_MAX_LIFETIME_S = int(os.getenv("POD_MAX_LIFETIME_S", "10800"))
RUNPOD_POD_ID = os.getenv("RUNPOD_POD_ID", "")
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY", "")
