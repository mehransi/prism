from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CANONICAL = Path(__file__).resolve().parents[2] / "model_paths.py"
_REPO_ROOT = _CANONICAL.parents[1]

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_spec = importlib.util.spec_from_file_location("_adaip_profiling_model_paths", _CANONICAL)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load model paths from {_CANONICAL}")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

MODEL_STORE = _mod.MODEL_STORE
llm_dir = _mod.llm_dir
offline_hf = _mod.offline_hf
require_dir = _mod.require_dir
require_file = _mod.require_file
resnet_checkpoint = _mod.resnet_checkpoint
stable_diffusion_dir = _mod.stable_diffusion_dir
yolo_weights = _mod.yolo_weights

__all__ = [
    "MODEL_STORE",
    "llm_dir",
    "offline_hf",
    "require_dir",
    "require_file",
    "resnet_checkpoint",
    "stable_diffusion_dir",
    "yolo_weights",
]
