import sys

import numpy as np
import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from _mps import gpu_timed, run_warmup_phase, should_stop


def mobilenet_infer(batch_size: int, device: str = "cuda") -> list[float]:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    w = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=w).eval().to(device)

    img = Image.fromarray(np.ones((256, 256, 3), dtype=np.uint8))

    def _prepare_batch():
        batch = [w.transforms()(img) for _ in range(batch_size)]
        return torch.stack(batch).to(device)

    with torch.inference_mode():
        def _step():
            xb = _prepare_batch()
            model(xb)
            torch.cuda.synchronize()

        run_warmup_phase(_step)

    latencies = []
    with torch.inference_mode():
        while not should_stop():
            xb = _prepare_batch()
            latencies.append(gpu_timed(lambda x=xb: model(x)))
    return latencies


if __name__ == "__main__":
    batch_size = int(sys.argv[1])
    print(np.percentile(mobilenet_infer(batch_size), 95))
