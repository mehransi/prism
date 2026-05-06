"""First-stage Detector model for the `video` pipeline.

Reuses the AdaIP MPS/IPC-aware `model_server.Server` base class (the same
infrastructure used by the single-model classifier). Loads YOLOv8s, returns
the highest-confidence detection cropped image (base64 JPEG) to be classified
by the next stage.
"""
import base64
import io
import os
import numpy as np
import cv2
import torch
from aiohttp import web
from PIL import Image
from ultralytics import YOLO

from model_server import Server, DEVICE_GPU, DEVICE_CPU, add_base_routes


class Detector(Server):

    @classmethod
    def load_model(cls):
        # YOLOv8s weights are baked into the image at /root/.cache/torch/hub/checkpoints
        model = YOLO("./yolov8s.pt")
        # Some YOLO releases keep their state in `.model` while others expose nn.Module directly.
        if hasattr(model, "model") and isinstance(model.model, torch.nn.Module):
            model.model.eval()
        cls.sample_image = cv2.imread("zidane.jpg")
        cls.sample_image = cv2.resize(
            cls.sample_image, dsize=(256, 256), interpolation=cv2.INTER_CUBIC
        )
        return model

    @classmethod
    def warmup(cls, model):
        dev = "cuda:0" if next(model.model.parameters()).device.type != "cpu" else "cpu"
        model.predict(cls.sample_image, device=torch.device(dev), verbose=False)

    @classmethod
    def preprocess(cls, data):
        decoded = base64.b64decode(data)
        image = Image.open(io.BytesIO(decoded))
        return np.array(image)

    @classmethod
    def batch_preprocess(cls, batch: list):
        return batch

    @classmethod
    def inference(cls, model, batch):
        # Single-image-at-a-time inference (Ultralytics handles internal batching).
        results = []
        for img in batch:
            results.append(model.predict(img, verbose=False)[0])
        return results

    @classmethod
    def convert_batch_result(cls, preds):
        return preds

    @classmethod
    def get_next_target_data(cls, pred):
        # Pick the highest-confidence detection and crop it.
        best_detect = None
        best_score = -1.0
        for box in pred.boxes:
            conf = float(box.conf)
            if conf > best_score:
                best_detect = box
                best_score = conf
        if best_detect is None:
            buffered = io.BytesIO()
            Image.fromarray(pred.orig_img).save(buffered, format="JPEG")
            return base64.b64encode(buffered.getvalue()).decode("utf-8")
        img = Image.fromarray(pred.orig_img).crop(best_detect.xyxy.tolist()[0])
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")


if __name__ == "__main__":
    server = Detector()

    app = web.Application()
    add_base_routes(app, server)
    web.run_app(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)), access_log=None)
