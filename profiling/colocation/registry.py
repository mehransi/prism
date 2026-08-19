"""
Model registry for colocation experiments.

LLM workloads are split into -prefill and -decode phases (see models/llm.py).
"""

from __future__ import annotations

from pathlib import Path

COLOCATION_DIR = Path(__file__).resolve().parent
MODELS_DIR = COLOCATION_DIR / "models"
LLM_SCRIPT = MODELS_DIR / "llm.py"

# (seq_len, output_len) grid — max seq 1024, max output 128.
LLM_CONFIGS: tuple[tuple[int, int], ...] = (
    (1, 1),
    (64, 16),
    (128, 16),
    (256, 32),
    (512, 64),
    (1024, 128),
)

LLM_DEFAULT_SEQ = 64
LLM_DEFAULT_OUTPUT = 16

LLM_BASES = (
    "qwen2.5-1.5B-Instruct",
    "OLMoE-1B-7B-0924",
    "SmolLM2-135M",
    "SmolLM2-360M",
)


def _llm_base(model: str) -> str | None:
    for base in LLM_BASES:
        if model.startswith(base):
            return base
    return None


def _llm_phase(model: str) -> str | None:
    if model.endswith("-prefill"):
        return "prefill"
    if model.endswith("-decode"):
        return "decode"
    return None


def llm_extras(model: str, seq_len: int | None = None, output_len: int | None = None) -> dict:
    """Default seq/output for LLM phase workloads."""
    if _llm_base(model) is None:
        return {}
    phase = _llm_phase(model)
    seq = LLM_DEFAULT_SEQ if seq_len is None else seq_len
    out = LLM_DEFAULT_OUTPUT if output_len is None else output_len
    if phase == "prefill":
        return {"seq_len": seq, "output_len": 0}
    if phase == "decode":
        return {"seq_len": seq, "output_len": out}
    return {}


def sd_extras(steps: int = 4) -> dict:
    return {"steps": steps}


def _llm_argv(w: dict) -> list[str]:
    model = w["model"]
    base = _llm_base(model)
    phase = _llm_phase(model)
    if base is None or phase is None:
        raise KeyError(f"not an LLM phase model: {model!r}")
    seq = int(w.get("seq_len", LLM_DEFAULT_SEQ))
    out = int(w.get("output_len", 0 if phase == "prefill" else LLM_DEFAULT_OUTPUT))
    return [base, phase, str(w["batch_size"]), str(seq), str(out)]


def _llm_registry() -> dict[str, tuple[Path, callable]]:
    out: dict[str, tuple[Path, callable]] = {}
    for base in LLM_BASES:
        out[f"{base}-prefill"] = (LLM_SCRIPT, _llm_argv)
        out[f"{base}-decode"] = (LLM_SCRIPT, _llm_argv)
    return out


REGISTRY: dict[str, tuple[Path, callable]] = {
    "resnet18": (MODELS_DIR / "resnet.py", lambda w: ["18", str(w["batch_size"])]),
    "resnet34": (MODELS_DIR / "resnet.py", lambda w: ["34", str(w["batch_size"])]),
    "resnet50": (MODELS_DIR / "resnet.py", lambda w: ["50", str(w["batch_size"])]),
    "resnet152": (MODELS_DIR / "resnet.py", lambda w: ["152", str(w["batch_size"])]),
    "vgg16": (MODELS_DIR / "vgg.py", lambda w: ["16", str(w["batch_size"])]),
    "vgg19": (MODELS_DIR / "vgg.py", lambda w: ["19", str(w["batch_size"])]),
    "mobilenet_v3_small": (MODELS_DIR / "mobilenet.py", lambda w: [str(w["batch_size"])]),
    "stable-diffusion-v1-5": (
        MODELS_DIR / "stable_diffusion.py",
        lambda w: [str(w["batch_size"]), str(w.get("steps", 4))],
    ),
    "yolov8s": (MODELS_DIR / "yolov8s.py", lambda w: [str(w["batch_size"])]),
    "yolov8m": (MODELS_DIR / "yolov8m.py", lambda w: [str(w["batch_size"])]),
    **_llm_registry(),
}
