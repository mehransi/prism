from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_STORE = Path(os.getenv("ADAIP_MODEL_STORE", ROOT / "pipelines" / "model_store"))

LLM_DIR_NAMES: dict[str, str] = {
    "qwen2.5-1.5B-Instruct": "qwen2.5-1.5B-Instruct",
    "OLMoE-1B-7B-0924": "OLMoE-1B-7B-0924",
    "SmolLM2-135M": "SmolLM2-135M-Instruct",
    "SmolLM2-360M": "SmolLM2-360M-Instruct",
}

YOLO_WEIGHT_FILES: dict[str, str] = {
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
}

RESNET_CHECKPOINT_FILES: dict[str, str] = {
    "34": "resnet34-b627a593.pth",
    "50": "resnet50-11ad3fa6.pth",
}

STABLE_DIFFUSION_DIR = "stable-diffusion-v1-5"


def llm_dir(base: str) -> Path:
    dirname = LLM_DIR_NAMES.get(base)
    if dirname is None:
        raise KeyError(f"unknown LLM base {base!r}")
    return MODEL_STORE / dirname


def yolo_weights(model_id: str) -> Path:
    filename = YOLO_WEIGHT_FILES.get(model_id)
    if filename is None:
        raise KeyError(f"unknown YOLO model {model_id!r}")
    return MODEL_STORE / filename


def resnet_checkpoint(version: str) -> Path | None:
    filename = RESNET_CHECKPOINT_FILES.get(version)
    if filename is None:
        return None
    path = MODEL_STORE / filename
    return path if path.is_file() else None


def stable_diffusion_dir() -> Path:
    return MODEL_STORE / STABLE_DIFFUSION_DIR


def require_dir(path: Path, label: str) -> Path:
    if not path.is_dir():
        _missing(label, path)
    markers = ("config.json", "model_index.json")
    if not any((path / name).exists() for name in markers):
        _missing(label, path)
    return path


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        _missing(label, path)
    return path


def _missing(label: str, path: Path) -> None:
    raise FileNotFoundError(
        f"missing {label} at {path}\n"
        f"run: python download_models.py  (from {ROOT})"
    )


@contextmanager
def offline_hf():
    prev = {
        k: os.environ.get(k)
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    }
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
