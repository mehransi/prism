import sys

import numpy as np

from yolov8 import yolo_infer

if __name__ == "__main__":
    batch_size = int(sys.argv[1])
    print(np.percentile(yolo_infer("yolov8m", batch_size), 95))
