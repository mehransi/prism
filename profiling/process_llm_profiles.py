import json
import os
import sys
import numpy as np


model = sys.argv[1]
percentile = int(sys.argv[2])
dirname = os.path.dirname(__file__)


latencies = {}
with open(f"{dirname}/profiles-{model}.json", "r") as f:
    profiling = json.load(f)

for k, v in profiling.items():
    threading, mps, batch, seq_len = eval(k)
    threading, mps, batch, seq_len = int(threading), int(mps), int(batch), int(seq_len)
    latencies[k] = round(float(np.percentile(v, percentile)) * 1000)

with open(f"{dirname}/latencies-{model}-{percentile}.json", "w") as f:
    json.dump(latencies, f, indent=2)