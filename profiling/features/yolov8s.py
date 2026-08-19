import torch
from ultralytics import YOLO

from base import batch_coefficients, entry, print_coefficients, trace_qf

MODEL = "yolov8s"
IMGSZ = 640


def extract():
    model = YOLO("yolov8s.yaml").model.eval()

    def trace_batch(batch: int):
        x = torch.zeros(batch, 3, IMGSZ, IMGSZ)
        return trace_qf(model, lambda: model(x))

    return [entry(MODEL, batch_coefficients(trace_batch))]


def main():
    print_coefficients(MODEL, extract()[0])


if __name__ == "__main__":
    main()
