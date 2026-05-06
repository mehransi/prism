
import torch
# from torchvision.models import resnet18 as resnet, ResNet18_Weights as RW
from torchvision.models import resnet50 as resnet, ResNet50_Weights as RW
import cv2

from PIL import Image
import numpy as np
import time
import os
import sys
import multiprocessing

percent = 100
os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(percent)
v_before = os.popen(f"nvidia-smi --query-gpu=memory.used --format=csv,noheader").read().strip().split()[0]

q = multiprocessing.Queue()

def measure_ram(q, v_before):
    while True:
        v = os.popen(f"nvidia-smi --query-gpu=memory.used --format=csv,noheader").read().strip().split()[0]
        q.put(int(v) - int(v_before))
        time.sleep(0.1)
        

p = multiprocessing.Process(target=measure_ram, args=(q, v_before))
p.start()

batch_size = int(4)
sample_image = cv2.imread("zidane.jpg")
sample_image = cv2.resize(sample_image, dsize=(256, 256), interpolation=cv2.INTER_CUBIC)
sample_image = Image.fromarray(sample_image)
sample_image = RW.IMAGENET1K_V1.transforms()(sample_image)
batch = torch.from_numpy(np.array([sample_image for _ in range(batch_size)]))


# Your model and data
model = resnet(weights=RW.IMAGENET1K_V1)
model.eval()
model.to('cuda')

print(v_before, batch_size, percent, RW.__name__)


batch_gpu = batch.to("cuda")

# Run model
with torch.no_grad():
    model(batch_gpu)
    model(batch_gpu)
torch.cuda.synchronize()

times = []
for _ in range(100):
    time.sleep(0.01)
    t = time.perf_counter()
    with torch.no_grad():
        output = model(batch_gpu)
        torch.cuda.synchronize()
    times.append(round(time.perf_counter() - t, 4))

print(f"min, avg, 95p, and max latency, {min(times)}, {sum(times) / len(times)}, {np.percentile(times, 95)}, {max(times)}")

del batch_gpu
del output
del times

p.kill()
time.sleep(2)

lst = []
for _ in range(q.qsize()):
    lst.append(q.get())
gpu_batch_4 = max(lst)

time.sleep(2)

p = multiprocessing.Process(target=measure_ram, args=(q, v_before))
p.start()

batch_size = int(8)
sample_image = cv2.imread("zidane.jpg")
sample_image = cv2.resize(sample_image, dsize=(256, 256), interpolation=cv2.INTER_CUBIC)
sample_image = Image.fromarray(sample_image)
sample_image = RW.IMAGENET1K_V1.transforms()(sample_image)
batch = torch.from_numpy(np.array([sample_image for _ in range(batch_size)]))
batch_gpu = batch.to("cuda")
times = []
for _ in range(100):
    time.sleep(0.01)
    t = time.perf_counter()
    with torch.no_grad():
        output = model(batch_gpu)
        torch.cuda.synchronize()
    times.append(round(time.perf_counter() - t, 4))

print(f"min, avg, 95p, and max latency, {min(times)}, {sum(times) / len(times)}, {np.percentile(times, 95)}, {max(times)}")


p.kill()
time.sleep(2)

lst = []
for _ in range(q.qsize()):
    lst.append(q.get())
gpu_batch_8 = max(lst)

dirname = os.path.dirname(__file__)

A = np.array([
    [1, 4],
    [1, 8]
])

b = np.array([gpu_batch_4, gpu_batch_8])
print(b)

solution = np.linalg.solve(A, b)

with open(f"{dirname}/gpu-stats.txt", "w") as f:
    f.write(f"constant={solution[0]}\nper_batch={solution[1]}")

