import matplotlib.pyplot as plt
import sys
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import json
import os


percentile = int(sys.argv[1])

legend_fontsize = 12
plt.rc('legend', fontsize=legend_fontsize)
font_small_size = 18
plt.rcParams.update({'font.size': font_small_size})
canvas_size = 4
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams['hatch.linewidth'] = 0.7
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

dirname = os.path.dirname(__file__)
profiling = {"Detector": None, "Classifier": None}
CPU_vals_per_batch = {}
GPU_vals_per_batch = {}
for k in profiling:
    CPU_vals_per_batch[k] = {}
    GPU_vals_per_batch[k] = {}
    with open(f"{dirname}/../profiling/profiles-{k}.json", "r") as f:
        profiling[k] = json.load(f)


for model in list(profiling.keys()):
    for k, v in profiling[model].items():
        threading, mps, batch = eval(k)
        threading, mps, batch = int(threading), int(mps), int(batch)
        if mps == 0:
            if CPU_vals_per_batch[model].get(batch) is None:
                CPU_vals_per_batch[model][batch] = {}
            CPU_vals_per_batch[model][batch][threading] = round(float(np.percentile(v, percentile)) * 1000)
        else:
            if GPU_vals_per_batch[model].get(batch) is None:
                GPU_vals_per_batch[model][batch] = {}
            GPU_vals_per_batch[model][batch][mps] = round(float(np.percentile(v, percentile)) * 1000)


print(CPU_vals_per_batch)
print(GPU_vals_per_batch)

colors = ['#2c7bb6', '#abd9e9', '#fdae61', '#d7191c', '#ffffbf']
 

group1_labels = ["1", "2", "3", "4"]
group2_labels = ["10%", "20%", "50%", "100%"]

# Concatenate labels with an empty string as spacer

# X positions
x1 = np.arange(len(group1_labels))
x2 = np.arange(len(group2_labels))


fig, axs = plt.subplots(nrows=1, ncols=len(profiling), figsize=(8, 2.5))
c = 0

ax_model1 = axs[0]
ax_model2 = axs[1]
ax_model1.set_title(list(profiling.keys())[0])
ax_model2.set_title(list(profiling.keys())[1])
ax_model1.plot(x1, [CPU_vals_per_batch[list(profiling.keys())[0]][1][tr] for tr in [1, 2, 3, 4]], color=colors[0], label="batch=1")
ax_model1.plot(x1, [CPU_vals_per_batch[list(profiling.keys())[0]][4][tr] for tr in [1, 2, 3, 4]], color=colors[2], label="batch=4")

ax_model2.plot(x1, [CPU_vals_per_batch[list(profiling.keys())[1]][1][tr] for tr in [1, 2, 3, 4]], color=colors[0], label="batch=1")
ax_model2.plot(x1, [CPU_vals_per_batch[list(profiling.keys())[1]][4][tr] for tr in [1, 2, 3, 4]], color=colors[2], label="batch=4")

ax_model1.set_xticks(x1, labels=group1_labels)
ax_model2.set_xticks(x1, labels=group1_labels)
ax_model1.set_ylim(0, 1000)
ax_model2.set_ylim(0, 1000)
ax_model1.set_yticks(list(range(0, 1001, 200)))
ax_model2.set_yticks(list(range(0, 1001, 200)))

ax_model1.legend()
ax_model1.set_ylabel("Latency (ms)")
ax_model1.grid(axis='y')
ax_model2.grid(axis='y')

fig.tight_layout(pad=0.2)
fig.subplots_adjust(bottom=0.15)  # add extra space only at bottom
fig.savefig(f"motif_cpu_pl{percentile}.pdf", format="pdf", dpi=600)



fig, axs = plt.subplots(nrows=1, ncols=len(profiling), figsize=(8, 2.5))

ax_model1 = axs[0]
ax_model2 = axs[1]
ax_model1.set_title(list(profiling.keys())[0])
ax_model1.plot(x2, [GPU_vals_per_batch[list(profiling.keys())[0]][4][mpp] for mpp in [10, 20, 50, 100]], color=colors[2], label="batch=4")
ax_model1.plot(x2, [GPU_vals_per_batch[list(profiling.keys())[0]][16][mpp] for mpp in [10, 20, 50, 100]], color=colors[3], label="batch=16")

ax_model2.set_title(list(profiling.keys())[1])
ax_model2.plot(x2, [GPU_vals_per_batch[list(profiling.keys())[1]][4][mpp] for mpp in [10, 20, 50, 100]], color=colors[2], label="batch=4")
ax_model2.plot(x2, [GPU_vals_per_batch[list(profiling.keys())[1]][16][mpp] for mpp in [10, 20, 50, 100]], color=colors[3], label="batch=16")

ax_model1.set_xticks(x1, labels=group2_labels)
ax_model2.set_xticks(x1, labels=group2_labels)
ax_model1.set_ylim(0, 400)
ax_model2.set_ylim(0, 400)
ax_model1.set_yticks(list(range(0, 401, 100)))
ax_model2.set_yticks(list(range(0, 401, 100)))
ax_model1.legend()
ax_model1.set_ylabel("Latency (ms)")
ax_model1.grid(axis='y')
ax_model2.grid(axis='y')

fig.tight_layout(pad=0.2)
fig.subplots_adjust(bottom=0.15)  # add extra space only at bottom
fig.savefig(f"motif_gpu_pl{percentile}.pdf", format="pdf", dpi=600)
