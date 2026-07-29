import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_STORE = ROOT / "pipelines" / "model_store"


def _copy_cached(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    print(f"  wrote {dest}")


def download_resnet(name: str, constructor, weights) -> Path:
    filename = weights.url.rsplit("/", 1)[-1]
    dest = MODEL_STORE / filename
    if dest.exists():
        print(f"skip {filename} (already in model_store)")
        return dest

    import torch

    print(f"downloading {name} ({filename}) ...", flush=True)
    constructor(weights=weights)
    cached = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if not cached.exists():
        sys.exit(f"expected checkpoint at {cached} after download")
    _copy_cached(cached, dest)
    return dest


def download_torchvision() -> None:
    from torchvision.models import (
        ResNet34_Weights,
        ResNet50_Weights,
        resnet34,
        resnet50,
    )

    download_resnet("resnet34", resnet34, ResNet34_Weights.IMAGENET1K_V1)
    download_resnet("resnet50", resnet50, ResNet50_Weights.IMAGENET1K_V2)


def download_yolov8(variant: str) -> None:
    filename = f"{variant}.pt"
    dest = MODEL_STORE / filename
    if dest.exists():
        print(f"skip {filename} (already in model_store)")
        return

    print(f"downloading {filename} ...", flush=True)
    try:
        from ultralytics.utils.downloads import attempt_download_asset

        cached = Path(attempt_download_asset(filename))
    except ImportError:
        import torch

        url = f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{filename}"
        cached = Path(torch.hub.get_dir()) / "checkpoints" / filename
        cached.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(cached), progress=True)

    if not cached.exists():
        sys.exit(f"expected {filename} weights at {cached}")
    _copy_cached(cached, dest)


def download_yolov8s() -> None:
    download_yolov8("yolov8s")


def download_yolov8m() -> None:
    download_yolov8("yolov8m")


def _save_hf_llm(model_id: str, dest: Path, *, normalize_smol: bool = False) -> None:
    if (dest / "config.json").exists():
        if normalize_smol:
            _normalize_smollm2_tokenizer_config(dest)
        print(f"skip {dest.name} (already in model_store)")
        return

    print(f"downloading {model_id} ...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(dest)
    model.save_pretrained(dest)
    if normalize_smol:
        _normalize_smollm2_tokenizer_config(dest)
    print(f"  wrote {dest}")


def download_qwen25() -> None:
    _save_hf_llm("qwen/Qwen2.5-1.5B-Instruct", MODEL_STORE / "qwen2.5-1.5B-Instruct")


def download_olmoe() -> None:
    """OLMoE-1B-7B-0924: open MoE (~7B total, ~1.3B active, ~14GB fp16)."""
    dest = MODEL_STORE / "OLMoE-1B-7B-0924"
    if (dest / "config.json").exists():
        print(f"skip {dest.name} (already in model_store)")
        return

    print("downloading allenai/OLMoE-1B-7B-0924 ...", flush=True)
    from transformers import AutoTokenizer, OlmoeForCausalLM

    tokenizer = AutoTokenizer.from_pretrained("allenai/OLMoE-1B-7B-0924", use_fast=True)
    model = OlmoeForCausalLM.from_pretrained("allenai/OLMoE-1B-7B-0924")
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(dest)
    model.save_pretrained(dest)
    print(f"  wrote {dest}")


def download_smollm2() -> None:
    _save_hf_llm(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        MODEL_STORE / "SmolLM2-135M-Instruct",
        normalize_smol=True,
    )


def download_smollm360() -> None:
    _save_hf_llm(
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        MODEL_STORE / "SmolLM2-360M-Instruct",
        normalize_smol=True,
    )


def download_stable_diffusion() -> None:
    dest = MODEL_STORE / "stable-diffusion-v1-5"
    if (dest / "model_index.json").exists():
        print("skip stable-diffusion-v1-5 (already in model_store)")
        return

    print("downloading runwayml/stable-diffusion-v1-5 ...", flush=True)
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
    dest.mkdir(parents=True, exist_ok=True)
    pipe.save_pretrained(dest)
    print(f"  wrote {dest}")


def _normalize_smollm2_tokenizer_config(dest: Path) -> None:
    """Make tokenizer_config.json compatible with transformers 4.x offline loads."""
    cfg_path = dest / "tokenizer_config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text())
    extra = cfg.get("extra_special_tokens")
    if isinstance(extra, list):
        cfg["extra_special_tokens"] = {t: t for t in extra}
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"  normalized extra_special_tokens in {cfg_path}")


def main() -> None:
    MODEL_STORE.mkdir(parents=True, exist_ok=True)
    download_torchvision()
    download_yolov8s()
    download_yolov8m()
    download_smollm2()
    download_smollm360()
    download_qwen25()
    download_olmoe()
    download_stable_diffusion()
    print(f"done — weights in {MODEL_STORE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"download_models failed: {exc}", file=sys.stderr)
        sys.exit(1)
