from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

FEATURES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FEATURES_DIR))
sys.path.insert(0, str(FEATURES_DIR.parents[1]))

from profiling.demand import coeff_key

OUT = FEATURES_DIR.parent / "colocation" / "coefficients.json"

INTRA_OP_THREADS = 4
INTER_OP_THREADS = 1

MODEL_MODULES = (
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet152",
    "vgg16",
    "vgg19",
    "mobilenet_v3_small",
    "yolov8s",
    "yolov8m",
    "stable_diffusion",
    "llm_phases",
)

MODULE_KEYS: dict[str, list[str]] = {
    "resnet18": [coeff_key("resnet18")],
    "resnet34": [coeff_key("resnet34")],
    "resnet50": [coeff_key("resnet50")],
    "resnet152": [coeff_key("resnet152")],
    "vgg16": [coeff_key("vgg16")],
    "vgg19": [coeff_key("vgg19")],
    "mobilenet_v3_small": [coeff_key("mobilenet_v3_small")],
    "yolov8s": [coeff_key("yolov8s")],
    "yolov8m": [coeff_key("yolov8m")],
    "stable_diffusion": [
        coeff_key("stable-diffusion-v1-5", output_len=steps) for steps in (4, 8)
    ],
    "llm_phases": [
        coeff_key(f"{base}-prefill", s, 0)
        for base in (
            "qwen2.5-1.5B-Instruct",
            "OLMoE-1B-7B-0924",
            "SmolLM2-135M",
            "SmolLM2-360M",
        )
        for s, _o in ((1, 1), (64, 16), (128, 16), (256, 32), (512, 64), (1024, 128))
    ] + [
        coeff_key(f"{base}-decode", s, o)
        for base in (
            "qwen2.5-1.5B-Instruct",
            "OLMoE-1B-7B-0924",
            "SmolLM2-135M",
            "SmolLM2-360M",
        )
        for s, o in (
            (1, 1),
            (64, 8), (64, 16),
            (128, 8), (128, 16),
            (256, 8), (256, 16), (256, 32),
            (512, 64),
            (1024, 128),
        )
    ],
}


def _entry_key(entry: dict) -> str:
    return coeff_key(entry["model"], entry.get("seq_len", 0), entry.get("output_len", 0))


def _configure_torch_threads() -> None:
    """Limit BLAS/PyTorch threading before any model module imports torch."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(INTRA_OP_THREADS)
    import torch

    torch.set_num_threads(INTRA_OP_THREADS)
    torch.set_num_interop_threads(INTER_OP_THREADS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Q/F coefficients for all models.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip coefficient sets already present in coefficients.json",
    )
    args = parser.parse_args()
    _configure_torch_threads()

    existing: dict[str, dict] = {}
    if args.skip_existing and OUT.exists():
        existing = json.loads(OUT.read_text())

    table = dict(existing) if args.skip_existing else {}
    ran = skipped = 0

    if existing:
        print(f"skip-existing: {len(existing)} keys in {OUT.name}")

    for name in MODEL_MODULES:
        keys = MODULE_KEYS[name]
        if args.skip_existing and all(k in existing for k in keys):
            skipped += len(keys)
            print(f"skip {name} ({len(keys)} keys)")
            continue

        mod = importlib.import_module(name)
        for entry_row in mod.extract():
            key = _entry_key(entry_row)
            if args.skip_existing and key in existing:
                skipped += 1
                print(f"  skip {key}")
                continue
            table[key] = {k: entry_row[k] for k in ("q_alpha", "q_beta", "f1")}
            print(f"  {key}")
            ran += 1

    OUT.write_text(json.dumps(table, indent=2, sort_keys=True))
    if args.skip_existing:
        print(f"ran {ran}, skipped {skipped}, total {len(table)} -> {OUT}")
    else:
        print(f"wrote {len(table)} coefficient sets -> {OUT}")


if __name__ == "__main__":
    main()
