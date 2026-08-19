import sys

import numpy as np
import torch
from ultralytics import YOLO

from _mps import gpu_timed, run_warmup_phase, should_stop
from model_paths import require_file, yolo_weights

IMGSZ = 640


def yolo_infer(model_id: str, batch_size: int, device: str = "cuda") -> list[float]:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weights = str(require_file(yolo_weights(model_id), model_id))
    net = YOLO(weights).model.float().eval().to(device)

    xb = torch.zeros(batch_size, 3, IMGSZ, IMGSZ, device=device)

    with torch.inference_mode():
        def _step():
            net(xb)
            torch.cuda.synchronize()

        run_warmup_phase(_step)

    latencies = []
    with torch.inference_mode():
        while not should_stop():
            latencies.append(gpu_timed(lambda: net(xb)))
    return latencies


if __name__ == "__main__":
    model_id = sys.argv[1]
    batch_size = int(sys.argv[2])
    print(np.percentile(yolo_infer(model_id, batch_size), 95))
