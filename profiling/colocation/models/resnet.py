import sys

import numpy as np
import torch
from PIL import Image
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    ResNet152_Weights,
    resnet18,
    resnet34,
    resnet50,
    resnet152,
)

from _mps import gpu_timed, run_warmup_phase, should_stop
from model_paths import resnet_checkpoint

VERSIONS = {
    "18": (resnet18, ResNet18_Weights.IMAGENET1K_V1),
    "34": (resnet34, ResNet34_Weights.IMAGENET1K_V1),
    "50": (resnet50, ResNet50_Weights.IMAGENET1K_V2),
    "152": (resnet152, ResNet152_Weights.IMAGENET1K_V2),
}


def _load_resnet(version: str, device: str):
    ctor, weights = VERSIONS[version]
    checkpoint = resnet_checkpoint(version)
    if checkpoint is not None:
        model = ctor(weights=None).eval().to(device)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model, weights
    model = ctor(weights=weights).eval().to(device)
    return model, weights


def resnet_infer(version: str, batch_size: int, device: str = "cuda") -> list[float]:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, w = _load_resnet(version, device)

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
    print(np.percentile(resnet_infer(version, batch_size), 95))
