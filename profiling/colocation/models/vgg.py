import sys

import numpy as np
import torch
from PIL import Image
from torchvision.models import VGG16_Weights, VGG19_Weights, vgg16, vgg19

from _mps import gpu_timed, run_warmup_phase, should_stop

VERSIONS = {
    "16": (vgg16, VGG16_Weights.IMAGENET1K_V1),
    "19": (vgg19, VGG19_Weights.IMAGENET1K_V1),
}


def vgg_infer(version: str, batch_size: int, device: str = "cuda") -> list[float]:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ctor, weights = VERSIONS[version]
    w = weights
    model = ctor(weights=w).eval().to(device)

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
    version = sys.argv[1]
    batch_size = int(sys.argv[2])
    print(np.percentile(vgg_infer(version, batch_size), 95))
