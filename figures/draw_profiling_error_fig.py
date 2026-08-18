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
plt.rcParams['figure.figsize'] = 2 * canvas_size, 12
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams['hatch.linewidth'] = 0.7
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42


FIRST_MODEL = "Detector"
SECOND_MODEL = "Classifier"
profiling = {FIRST_MODEL: None, SECOND_MODEL: None}
CPU_vals_per_batch = {}
GPU_vals_per_batch = {}
values_cpu = {}
preds_cpu = {}
values_gpu = {}
preds_gpu = {}
pps = {}
for k in profiling:
    CPU_vals_per_batch[k] = {}
    GPU_vals_per_batch[k] = {}
    values_cpu[k] = []
    values_gpu[k] = []
    preds_cpu[k] = []
    preds_gpu[k] = []
    with open(f"{os.path.dirname(__file__)}/profiles-{k}.json", "r") as f:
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
 



cpu_configs = [(2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4), (4, 2), (4, 3), (4, 4)]
gpu_configs = [(10, 2), (10, 8), (10, 16), (20, 2), (20, 8), (20, 16), (50, 2), (50, 8), (50, 16)]

for model in list(profiling.keys()):
    for cfg in cpu_configs:
        c, b = cfg
        values_cpu[model].append(CPU_vals_per_batch[model][b][c])
        
        l12 = CPU_vals_per_batch[model][2][1]
        l14 = CPU_vals_per_batch[model][4][1]
        l44 = CPU_vals_per_batch[model][4][4]
        coeffs = np.array([
            [2, 1],
            [4, 1]
        ])
        vals = np.array([l12, l14])
        alpha, beta = np.linalg.solve(coeffs, vals)
        
        su4x = l14 / l44
        ppc = (1 - 1 / su4x) / (1 - 1 / 4)
        print(model, "cpu alpha beta ppc", alpha, beta, ppc)
        
        l1b = alpha * b + beta
        suc = 1 / (1 - ppc + ppc / c)
        preds_cpu[model].append(l1b / suc)
        

    for cfg in gpu_configs:
        g, b = cfg
        values_gpu[model].append(GPU_vals_per_batch[model][b][g])
        
        l102 = GPU_vals_per_batch[model][2][10]
        l108 = GPU_vals_per_batch[model][8][10]
        l508 = GPU_vals_per_batch[model][8][50]
        coeffs = np.array([
            [2, 1],
            [8, 1]
        ])
        vals = np.array([l102, l108])
        alpha, beta = np.linalg.solve(coeffs, vals)
        
        su5x = l108 / l508
        ppg = (1 - 1 / su5x) / (1 - 1 / 5)
        print(model, "gpu alpha beta ppg", alpha, beta, ppg)
        l10b = alpha * b + beta
        sug = 1 / (1 - ppg + ppg / (g / 10))
        preds_gpu[model].append(l10b / sug)


fig, axs = plt.subplots(nrows=2, figsize=(8, 6))

count = 0
fig.text(0.5, 0.02, "(CPU, batch)", ha='center', va='center')

for model in list(profiling.keys()):
    # X positions
    x1 = np.arange(len(cpu_configs))  
    
    ax = axs[count]
    
    ax.plot(x1, values_cpu[model] ,color=colors[0], label="profiling")
    ax.plot(x1, preds_cpu[model], color=colors[2], label="prediction")
    
    # Apply labels
    ax.set_xticks(x1, labels=cpu_configs, rotation=45)
    # ax.set_xticklabels(cpu_configs)

    # ax.set_yticks([10, 20, 30, 40, 50, 60])

    ax.set_title(model)
    ax.set_ylabel("Latency (ms)")
    ax.grid(axis='y')
    if count == 0:
        ax.legend()
    count += 1
plt.tight_layout(pad=0)
plt.savefig(f"profiling_error_cpu_pl{percentile}_{FIRST_MODEL}_{SECOND_MODEL}.pdf", format="pdf", dpi=600)



fig, axs = plt.subplots(nrows=2, figsize=(8, 6))

count = 0

fig.text(0.5, 0.02, "(GPU%, batch)", ha='center', va='center')

for model in list(profiling.keys()):
    # X positions
    x1 = np.arange(len(gpu_configs))  
    
    ax = axs[count]
    
    ax.plot(x1, values_gpu[model] ,color=colors[0], label="profiling")
    ax.plot(x1, preds_gpu[model], color=colors[2], label="prediction")
    
    # Apply labels
    ax.set_xticks(x1, labels=gpu_configs, rotation=45)

    ax.set_title(model)
    ax.set_ylabel("Latency (ms)")
    ax.grid(axis='y')
    if count == 0:
        ax.legend()
    count += 1
plt.tight_layout(pad=0.6)
plt.savefig(f"profiling_error_gpu_pl{percentile}_{FIRST_MODEL}_{SECOND_MODEL}.pdf", format="pdf", dpi=600)