import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from diffusers import UNet2DConditionModel

from base import batch_coefficients, entry, print_coefficients, trace_qf
from profiling.model_paths import offline_hf, require_dir, stable_diffusion_dir

MODEL = "stable-diffusion-v1-5"
DTYPE_BYTES = 2
STEPS = (4, 8)


def _unet_config():
    sd_root = require_dir(stable_diffusion_dir(), MODEL)
    unet_cfg = sd_root / "unet" / "config.json"
    if unet_cfg.is_file():
        return UNet2DConditionModel.load_config(sd_root / "unet")
    with offline_hf():
        return UNet2DConditionModel.load_config(
            sd_root, subfolder="unet", local_files_only=True
        )


def _trace_steps(steps: int):
    unet = UNet2DConditionModel.from_config(_unet_config()).eval()
    t = torch.tensor([500], dtype=torch.long)
    enc = torch.randn(1, 77, 768)

    def trace_batch(batch: int):
        latent = torch.randn(batch, 4, 64, 64)
        enc_b = enc.expand(batch, -1, -1).contiguous()
        q, f = trace_qf(
            unet, lambda: unet(latent, t, encoder_hidden_states=enc_b), dtype_bytes=DTYPE_BYTES
        )
        return q * steps, f * steps

    return batch_coefficients(trace_batch)


def extract():
    return [entry(MODEL, _trace_steps(steps), output_len=steps) for steps in STEPS]


def main():
    for row in extract():
        print_coefficients(MODEL, row)


if __name__ == "__main__":
    main()
