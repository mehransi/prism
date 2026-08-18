import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

percentile = int(sys.argv[1])
SEQ_LEN = 128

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

FIRST_MODEL = "Classifier"
SECOND_MODEL = "PrefillQwen"
figures_dir = os.path.dirname(__file__)
profiling_dir = os.path.join(figures_dir, "..", "profiling")

PROFILE_PATHS = {
    FIRST_MODEL: os.path.join(profiling_dir, f"profiles-{FIRST_MODEL}.json"),
    SECOND_MODEL: os.path.join(profiling_dir, f"profiles-{SECOND_MODEL}.json"),
}

profiling = {}
CPU_vals_per_batch = {}
GPU_vals_per_batch = {}
values_cpu = {}
preds_cpu = {}
values_gpu = {}
preds_gpu = {}

for model in (FIRST_MODEL, SECOND_MODEL):
    CPU_vals_per_batch[model] = {}
    GPU_vals_per_batch[model] = {}
    values_cpu[model] = []
    preds_cpu[model] = []
    values_gpu[model] = []
    preds_gpu[model] = []
    with open(PROFILE_PATHS[model], "r") as f:
        profiling[model] = json.load(f)

for model in (FIRST_MODEL, SECOND_MODEL):
    for k, v in profiling[model].items():
        parts = eval(k)
        if len(parts) == 4:
            threading, mps, batch, seq_len = parts
            if int(seq_len) != SEQ_LEN:
                continue
        else:
            threading, mps, batch = parts
        threading, mps, batch = int(threading), int(mps), int(batch)
        lat_ms = round(float(np.percentile(v, percentile)) * 1000)
        if mps == 0:
            CPU_vals_per_batch[model].setdefault(batch, {})[threading] = lat_ms
        else:
            GPU_vals_per_batch[model].setdefault(batch, {})[mps] = lat_ms

print(CPU_vals_per_batch)
print(GPU_vals_per_batch)

colors = ["#2c7bb6", "#abd9e9", "#fdae61", "#d7191c", "#ffffbf"]

gpu_configs = [(10, 2), (10, 8), (10, 16), (20, 2), (20, 8), (20, 16), (50, 2), (50, 8), (50, 16)]

for model in (FIRST_MODEL, SECOND_MODEL):
    
    for cfg in gpu_configs:
        g, b = cfg
        values_gpu[model].append(GPU_vals_per_batch[model][b][g])

        l102 = GPU_vals_per_batch[model][2][10]
        l108 = GPU_vals_per_batch[model][8][10]
        l508 = GPU_vals_per_batch[model][8][50]
        coeffs = np.array([
            [2, 1],
            [8, 1],
        ])
        vals = np.array([l102, l108])
        alpha, beta = np.linalg.solve(coeffs, vals)

        su5x = l108 / l508
        ppg = (1 - 1 / su5x) / (1 - 1 / 5)
        print(model, "gpu alpha beta ppg", alpha, beta, ppg)
        l10b = alpha * b + beta
        sug = 1 / (1 - ppg + ppg / (g / 10))
        preds_gpu[model].append(l10b / sug)


fig, axs = plt.subplots(nrows=2, figsize=(8, 5))
count = 0
fig.text(0.5, 0.02, f"(GPU%, batch) — Prefill @ seq_len={SEQ_LEN}", ha="center", va="center")

for model in (FIRST_MODEL, SECOND_MODEL):
    x1 = np.arange(len(gpu_configs))
    ax = axs[count]
    ax.plot(x1, values_gpu[model], color=colors[0], marker="s", label="profiling")
    ax.plot(x1, preds_gpu[model], color=colors[2], marker="o", label="prediction")
    ax.set_xticks(x1, labels=gpu_configs, rotation=45)
    if model == SECOND_MODEL:
        ax.set_yticks([0, 300, 600, 900])
    else:
        ax.set_yticks([0, 25, 50, 75])
    ax.set_title(model)
    ax.set_ylabel("Latency (ms)")
    ax.grid(axis="y")
    if count == 1:
        ax.legend(ncol=2, loc="upper right")
    count += 1
plt.tight_layout(pad=0.6)
plt.savefig(
    f"profiling_error_gpu_pl{percentile}_{FIRST_MODEL}_{SECOND_MODEL}.pdf",
    format="pdf",
    dpi=600,
)
