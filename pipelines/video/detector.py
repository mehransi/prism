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
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
        model = YOLO("./model_store/yolov8s.pt", task="detect")
        model.eval()
        cls.sample_image = Image.open("./zidane.jpg").resize((640, 640))
        cls.sample_image = torch.from_numpy(np.array(cls.sample_image).transpose(2, 0, 1).astype(np.float32) / 255).unsqueeze(0)
        return model
    
    @classmethod
    def after_gpu_active(cls):
        os.environ.pop("PYTORCH_NVML_BASED_CUDA_CHECK", None)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        return super().after_gpu_active()

    @classmethod
    def warmup(cls, model):
        sample = cls.sample_image
        dev = next(model.parameters()).device
        if dev.type != DEVICE_CPU:
            sample = sample.to(DEVICE_GPU)
        return model.predict(sample, verbose=True, device=dev)

    @classmethod
    def preprocess(cls, data):
        decoded = base64.b64decode(data)
        image = Image.open(io.BytesIO(decoded))
        image = image.resize((640, 640))
        return np.array(image)

    @classmethod
    def batch_preprocess(cls, batch: list):
        return torch.from_numpy(np.array(batch).transpose((0, 3, 1, 2)).astype(np.float32) / 255)

    @classmethod
    def inference(cls, model, batch):
        dev = next(model.parameters()).device
        return model.predict(batch, verbose=False, device=dev)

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
