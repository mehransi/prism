import base64
import io
import os
import numpy as np
import cv2
import torch

from torchvision.models import resnet34, ResNet34_Weights, resnet50, ResNet50_Weights
from aiohttp import web
from PIL import Image

from model_server import Server, DEVICE_GPU, DEVICE_CPU, add_base_routes


class Classifier(Server):

    @classmethod
    def load_model(cls):
        variant = os.getenv("MODEL_VARIANT", "resnet50")
        if variant == "resnet34":
            w = ResNet34_Weights.IMAGENET1K_V1
            model = resnet34(weights=w)
            print("Loading resnet34")
        else:
            w = ResNet50_Weights.IMAGENET1K_V2
            model = resnet50(weights=w)
            print("Loading resnet50")
        model.eval()
        cls.transformer = w.transforms()
        cls.categories = w.meta["categories"]
        cls.sample_image = cv2.imread("zidane.jpg")
        cls.sample_image = cv2.resize(
            cls.sample_image, dsize=(256, 256), interpolation=cv2.INTER_CUBIC
        )
        cls.sample_image = Image.fromarray(cls.sample_image)
        cls.sample_image = cls.transformer(cls.sample_image).unsqueeze(0)
        return model

    @classmethod
    def warmup(cls, model):
        sample = cls.sample_image
        dev = next(model.parameters()).device
        if dev.type != DEVICE_CPU:
            sample = sample.to(DEVICE_GPU)
        return model(sample)

    @classmethod
    def preprocess(cls, data):
        decoded = base64.b64decode(data)
        inp = Image.open(io.BytesIO(decoded))
        return cls.transformer(inp)

    @classmethod
    def batch_preprocess(cls, batch: list):
        return torch.from_numpy(np.array(batch))

    @classmethod
    def inference(cls, model, batch):
        return model(batch)

    @classmethod
    def get_next_target_data(cls, pred):
        return cls.categories[torch.argmax(pred).item()]


if __name__ == "__main__":
    server = Classifier()

    app = web.Application()
    add_base_routes(app, server)
    web.run_app(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)), access_log=None)
