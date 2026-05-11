FROM python:3.12.3-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libxcb1
RUN pip install --upgrade pip
RUN pip install numpy==2.2.6
RUN pip install pillow==12.2.0
RUN pip install torch==2.11.0 torchvision==0.26.0
RUN pip install aiohttp==3.13.5
RUN pip install opencv-python-headless==4.13.0.92
RUN pip install ultralytics==8.4.47

COPY yolov8s.pt model_store/yolov8s.pt
COPY model_server.py model_server.py
COPY detector.py detector.py
COPY zidane.jpg zidane.jpg

ENTRYPOINT ["python", "detector.py"]
