FROM python:3.12.3-slim

WORKDIR /app
RUN pip install --upgrade pip
RUN pip install numpy==2.2.6
RUN pip install pillow==11.3.0
RUN pip install torch==2.8.0 torchvision==0.23.0
RUN pip install aiohttp==3.13.0
RUN pip install opencv-python-headless
RUN pip install ultralytics==8.3.6

COPY yolov8s.pt yolov8s.pt
COPY model_server.py model_server.py
COPY detector.py detector.py
COPY zidane.jpg zidane.jpg

ENTRYPOINT ["taskset", "-c", "0-7", "python", "detector.py"]
