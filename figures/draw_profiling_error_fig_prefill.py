import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

percentile = int(sys.argv[1])
SEQ_LEN = 128
MODEL = "Prefill"

legend_fontsize = 12
plt.rc("legend", fontsize=legend_fontsize)
font_small_size = 18
plt.rcParams.update({"font.size": font_small_size})
canvas_size = 4
plt.rcParams["figure.figsize"] = 2 * canvas_size, 12
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["hatch.linewidth"] = 0.7
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

profiling_dir = os.path.join(os.path.dirname(__file__), "..", "profiling")
with open(f"{profiling_dir}/profiles-{MODEL}.json", "r") as f:
    profiling = json.load(f)

CPU_vals_per_batch = {}
GPU_vals_per_batch = {}
values_cpu = []
preds_cpu = []
values_gpu = []
preds_gpu = []

for k, v in profiling.items():
    threading, mps, batch, seq_len = eval(k)
    threading, mps, batch, seq_len = int(threading), int(mps), int(batch), int(seq_len)
    if seq_len != SEQ_LEN:
        continue
    lat_ms = round(float(np.percentile(v, percentile)) * 1000)
    if mps == 0:
        CPU_vals_per_batch.setdefault(batch, {})[threading] = lat_ms
    else:
        GPU_vals_per_batch.setdefault(batch, {})[mps] = lat_ms

print(CPU_vals_per_batch)
print(GPU_vals_per_batch)

colors = ["#2c7bb6", "#abd9e9", "#fdae61", "#d7191c", "#ffffbf"]

cpu_configs = [(2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4), (4, 2), (4, 3), (4, 4)]
gpu_configs = [(10, 2), (10, 8), (10, 16), (20, 2), (20, 8), (20, 16), (50, 2), (50, 8), (50, 16)]

for cfg in cpu_configs:
    c, b = cfg
    values_cpu.append(CPU_vals_per_batch[b][c])

    l12 = CPU_vals_per_batch[2][1]
    l14 = CPU_vals_per_batch[4][1]
    l44 = CPU_vals_per_batch[4][4]
    coeffs = np.array([
        [2, 1],
        [4, 1],
    ])
    vals = np.array([l12, l14])
    alpha, beta = np.linalg.solve(coeffs, vals)

    su4x = l14 / l44
    ppc = (1 - 1 / su4x) / (1 - 1 / 4)
    print(MODEL, "cpu alpha beta ppc", alpha, beta, ppc)

    l1b = alpha * b + beta
    suc = 1 / (1 - ppc + ppc / c)
    preds_cpu.append(l1b / suc)

for cfg in gpu_configs:
    g, b = cfg
    values_gpu.append(GPU_vals_per_batch[b][g])

    l102 = GPU_vals_per_batch[2][10]
    l108 = GPU_vals_per_batch[8][10]
    l508 = GPU_vals_per_batch[8][50]
    coeffs = np.array([
        [2, 1],
        [8, 1],
    ])
    vals = np.array([l102, l108])
    alpha, beta = np.linalg.solve(coeffs, vals)

    su5x = l108 / l508
    ppg = (1 - 1 / su5x) / (1 - 1 / 5)
    print(MODEL, "gpu alpha beta ppg", alpha, beta, ppg)
    l10b = alpha * b + beta
    sug = 1 / (1 - ppg + ppg / (g / 10))
    preds_gpu.append(l10b / sug)


fig, ax = plt.subplots(nrows=1, figsize=(8, 3))
fig.text(0.5, 0.02, f"(CPU, batch) @ seq_len={SEQ_LEN}", ha="center", va="center")

x1 = np.arange(len(cpu_configs))
ax.plot(x1, values_cpu, color=colors[0], label="profiling")
ax.plot(x1, preds_cpu, color=colors[2], label="prediction")
ax.set_xticks(x1, labels=cpu_configs, rotation=45)
ax.set_title(MODEL)
ax.set_ylabel("Latency (ms)")
ax.grid(axis="y")
ax.legend()
plt.tight_layout(pad=0)
plt.savefig(f"profiling_error_cpu_pl{percentile}_{MODEL}.pdf", format="pdf", dpi=600)


fig, ax = plt.subplots(nrows=1, figsize=(8, 3))
fig.text(0.5, 0.02, f"(GPU%, batch) @ seq_len={SEQ_LEN}", ha="center", va="center")

x1 = np.arange(len(gpu_configs))
ax.plot(x1, values_gpu, color=colors[0], label="profiling")
ax.plot(x1, preds_gpu, color=colors[2], label="prediction")
ax.set_xticks(x1, labels=gpu_configs, rotation=45)
ax.set_title(MODEL)
ax.set_ylabel("Latency (ms)")
ax.grid(axis="y")
ax.legend()
plt.tight_layout(pad=0.6)
plt.savefig(f"profiling_error_gpu_pl{percentile}_{MODEL}.pdf", format="pdf", dpi=600)
