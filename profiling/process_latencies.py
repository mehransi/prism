import json
import os
import sys

model = sys.argv[1]
percentile = int(sys.argv[2])
dirname = os.path.dirname(__file__)

with open(f"{dirname}/latencies-{model}-{percentile}.json", "r") as f:
    latencies = json.load(f)

prev_lat = float('inf')
max_gpu = 100
for k, v in latencies.items():
    threading, mps, batch = eval(k)
    threading, mps, batch = int(threading), int(mps), int(batch)
    
    if mps == 0:
        continue

    if batch == 16:
        current_lat = v

        diff = (prev_lat - v) / prev_lat
        print(threading, mps, batch, v, diff)
        if diff < 0.1:
            max_gpu = mps - 10
            break
        prev_lat = v

print(model, "max_gpu", max_gpu)