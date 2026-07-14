import json
import os
import sys
import numpy as np

model = sys.argv[1]
percentile = int(sys.argv[2])
dirname = os.path.dirname(__file__)

with open(f"{dirname}/latencies-{model}-{percentile}.json", "r") as f:
    latencies = json.load(f)

lg102 = latencies["(1, 10, 2, 128)"]
lg108 = latencies["(1, 10, 8, 128)"]
lg508 = latencies["(1, 50, 8, 128)"]

coeffs = np.array([
    [2, 1],
    [8, 1]
])
vals = np.array([lg102, lg108])
alphag, betag = np.linalg.solve(coeffs, vals)

su5x = lg108 / lg508
ppg = (1 - 1 / su5x) / (1 - 1 / 5)

prev_lat = float('inf')
max_gpu = 100
for k, v in latencies.items():
    threading, mps, batch, seq_len = eval(k)
    threading, mps, batch, seq_len = int(threading), int(mps), int(batch), int(seq_len)
    
    if mps == 0 or seq_len != 128:
        continue

    if batch == 16:
        current_lat = v

        diff = (prev_lat - v) / prev_lat
        print(threading, mps, batch, seq_len, v, diff)
        if diff < 0.1:
            max_gpu = mps - 10
            break
        prev_lat = v


with open(f"{dirname}/performance-model-{model}-{percentile}.json", "w") as f:
    json.dump(
        {
            "alpha_gpu": alphag, "beta_gpu": betag, "ppg": ppg,
            "max_gpu": max_gpu
        },
        f, indent=2
    )
print(model, "gpu alpha beta ppg", alphag, betag, ppg)
print(model, "max_gpu", max_gpu)