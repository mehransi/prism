FROM python:3.12.3-slim

WORKDIR /app
RUN pip install --upgrade pip
RUN pip install numpy==2.2.6
RUN pip install pillow==12.2.0
RUN pip install torch==2.11.0 torchvision==0.26.0
RUN pip install aiohttp==3.13.5
RUN pip install opencv-python-headless==4.13.0.92

COPY resnet50-11ad3fa6.pth /root/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth
COPY resnet34-b627a593.pth /root/.cache/torch/hub/checkpoints/resnet34-b627a593.pth
COPY model_server.py model_server.py
COPY classifier.py classifier.py
COPY zidane.jpg zidane.jpg

ENTRYPOINT ["python", "classifier.py"]
