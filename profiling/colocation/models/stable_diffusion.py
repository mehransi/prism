import sys

import numpy as np
import torch
from diffusers import StableDiffusionPipeline

from _mps import gpu_timed, run_warmup_phase, should_stop
from model_paths import offline_hf, require_dir, stable_diffusion_dir


def sd_infer(batch_size: int, steps: int, device: str = "cuda") -> list[float]:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model_dir = require_dir(stable_diffusion_dir(), "stable-diffusion-v1-5")
    with offline_hf():
        pipe = StableDiffusionPipeline.from_pretrained(
            model_dir,
            torch_dtype=torch.float16,
            safety_checker=None,
            local_files_only=True,
        )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    prompt = ["a studio photo of a cat"] * batch_size

    with torch.inference_mode():
        prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
            prompt,
            device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
        )

    def _gpu_infer():
        pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            num_inference_steps=steps,
            height=512,
            width=512,
        )

    with torch.inference_mode():
        def _step():
            _gpu_infer()
            torch.cuda.synchronize()

        run_warmup_phase(_step)

    latencies = []
    with torch.inference_mode():
        while not should_stop():
            latencies.append(gpu_timed(_gpu_infer))
    return latencies


if __name__ == "__main__":
    batch_size = int(sys.argv[1])
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(np.percentile(sd_infer(batch_size, steps), 95))
