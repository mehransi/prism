#!/bin/bash

set -euo pipefail

path=$(realpath "$0")
path=$(dirname "$path")

# Stage shared model_server.py + sample image into the build context for each stage.
cp "$path/../../model_server.py" "$path/"
cp "$path/../../../zidane.jpg" "$path/" 2>/dev/null || cp "$path/../../../models/classifier/zidane.jpg" "$path/"

# Detector image (YOLOv8s)
cp "$path/../../model_store/yolov8s.pt" "$path/"
detector_image="mehransi/main:adaip-video-detector"
docker build -t "$detector_image" -f "$path/detector.Dockerfile" "$path"
docker push "$detector_image"
rm -f "$path/yolov8s.pt"

# Classifier image (ResNet50)
cp "$path/../../model_store/resnet50-11ad3fa6.pth" "$path/"
classifier_image="mehransi/main:adaip-video-classifier"
docker build -t "$classifier_image" -f "$path/classifier.Dockerfile" "$path"
docker push "$classifier_image"
rm -f "$path/resnet50-11ad3fa6.pth"

# Cleanup
rm -f "$path/model_server.py"
rm -f "$path/zidane.jpg"
