#!/bin/bash

set -euo pipefail

path=$(realpath "$0")
path=$(dirname "$path")

# Stage shared model_server.py + sample image into the build context for each stage.
cp "$path/../model_server.py" "$path/"

# Detector image (YOLOv8s)
cp "$path/../model_store/yolov8s.pt" "$path/"
detector_image="mehransi/main:adaip-video-detector"
docker build -t "$detector_image" -f "$path/detector.Dockerfile" "$path"
docker push "$detector_image"

# Classifier image (ResNet50)
cp "$path/../model_store/resnet50-11ad3fa6.pth" "$path/"
cp "$path/../model_store/resnet34-b627a593.pth" "$path/"
classifier_image="mehransi/main:adaip-video-classifier"
docker build -t "$classifier_image" -f "$path/classifier.Dockerfile" "$path"
docker push "$classifier_image"


# Cleanup
rm -f "$path/yolov8s.pt"
rm -f "$path/resnet50-11ad3fa6.pth"
rm -f "$path/resnet34-b627a593.pth"
rm -f "$path/model_server.py"

