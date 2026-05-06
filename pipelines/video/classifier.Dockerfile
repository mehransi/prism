FROM python:3.12.3-slim

WORKDIR /app
RUN pip install --upgrade pip
RUN pip install numpy==2.2.6
RUN pip install pillow==11.3.0
RUN pip install torch==2.8.0 torchvision==0.23.0
RUN pip install aiohttp==3.13.0
RUN pip install opencv-python-headless

COPY resnet50-11ad3fa6.pth /root/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth
COPY model_server.py model_server.py
COPY classifier.py classifier.py
COPY zidane.jpg zidane.jpg

ENTRYPOINT ["taskset", "-c", "0-7", "python", "classifier.py"]
