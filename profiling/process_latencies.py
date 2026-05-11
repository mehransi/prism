import json
import os
import sys
import numpy as np

model = sys.argv[1]
percentile = int(sys.argv[2])
dirname = os.path.dirname(__file__)

with open(f"{dirname}/latencies-{model}-{percentile}.json", "r") as f:
    latencies = json.load(f)

lc12 = latencies["(1, 0, 2)"]
lc14 = latencies["(1, 0, 4)"]
lc44 = latencies["(4, 0, 4)"]

coeffs = np.array([
    [2, 1],
    [4, 1]
])
vals = np.array([lc12, lc14])
alphac, betac = np.linalg.solve(coeffs, vals)

su4x = lc14 / lc44
ppc = (1 - 1 / su4x) / (1 - 1 / 4)

lg102 = latencies["(1, 10, 2)"]
lg108 = latencies["(1, 10, 8)"]
lg508 = latencies["(1, 50, 8)"]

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


with open(f"{dirname}/performance-model-{model}-{percentile}.json", "w") as f:
    json.dump(
        {
            "alpha_cpu": alphac, "beta_cpu": betac, "ppc": ppc,
            "alpha_gpu": alphag, "beta_gpu": betag, "ppg": ppg,
            "max_gpu": max_gpu
        },
        f, indent=2
    )
print(model, "cpu alpha beta ppc", alphac, betac, ppc)
print(model, "gpu alpha beta ppg", alphag, betag, ppg)
print(model, "max_gpu", max_gpu)