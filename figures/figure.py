import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import sys
import csv
import os
import math
import json


model_name = sys.argv[1]
workload_type = sys.argv[2]
repeats = sys.argv[3]
if "-" in repeats:
    repeats = repeats.split("-")
    start_r = int(repeats[0])
    end_r = int(repeats[1])
else:
    start_r = end_r = int(repeats)
    repeats = [repeats]

SLOS = {"video":  600, "prefillonlyqwen": 285}
DEFAULT_SLO = SLOS[model_name]

paper_name = "PRISM"
fa2_name = "FA2"
inferline_name = "Inferline"
VCG_NAME = "VCG+"


legend_fontsize = 12
plt.rc('legend', fontsize=legend_fontsize)
font_small_size = 18
plt.rcParams.update({'font.size': font_small_size})
canvas_size = 4
plt.rcParams['figure.figsize'] = 2 * canvas_size, 5
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams['hatch.linewidth'] = 0.7
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
colors_by_work = {
    paper_name: '#2c7bb6',
    inferline_name: '#d7191c',
    fa2_name: '#fdae61',
    VCG_NAME: '#41b6c4',
    None: '#ffffbf'
}



def get_data_from_csv(filename_csv, start_range=0, end_range=645, model_name=model_name,  iter_range=646):
    directory = os.path.dirname(__file__)
    data_dict = {}
    for r in range(start_r, end_r + 1):
        data_dict[r] = csv.DictReader(
            open(
                f"{directory}/../final_results/results_{model_name}_{workload_type}/results_{model_name}_{workload_type}_r{r}/{filename_csv}_r{r}.csv",
                newline=''
            )
    )

    p99_list = []
    cost_list = []
    violation_list = []
    rps_list = []
    p95_list = []
    p90_list = []
    p50_list = []
    total_requests = []
    total_violations = []
    within_slo_reqs_list = []
    
    for _ in range(iter_range):
        violated_reqs = 0
        within_slo_reqs = 0
        cost = 0
        p99 = 0
        rps = 0
        length = (end_r - start_r + 1)
        for r in range(start_r, end_r + 1):
            try:
                row_r = next(data_dict[r])
            except:
                row_r = None
                break
            if (row_r['rate'] == '' or float(row_r['rate']) == 0 or row_r['99'] == '' or row_r['cost'] == '' or row_r['drop_rate'] == '' or row_r['processed_rate'] == '' or row_r['within_slo'] == ''):
                raise Exception(f"Missing data, {len(rps_list)}, {row_r}, {filename_csv} r{r}")
            violated_reqs += float(row_r['drop_rate']) + float(row_r['processed_rate']) * (1 - float(row_r['within_slo']))
            rps += float(row_r["rate"])
            within_slo_reqs += float(row_r['processed_rate']) * float(row_r['within_slo'])
            cost += float(row_r["cost"])
            p99 += float(row_r["99"])

        if row_r is None:
            break
        
        rps_list.append(rps / length)
        within_slo_reqs_list.append(within_slo_reqs / length)
        total_violations.append(violated_reqs / length)
        cost_list.append(cost / length)
        p99_list.append(p99 / length)
        total_requests.append(float(row_r["total_requests"]))
        
    while len(rps_list) < 650:
        rps_list.append(0)
        p99_list.append(0)
        p95_list.append(0)
        p90_list.append(0)
        p50_list.append(0)
        violation_list.append(0)
        cost_list.append(min(cost_list))
    
    
    return (
        p99_list[start_range: end_range],
        cost_list[start_range: end_range],
        rps_list[start_range: end_range],
        total_violations[start_range: end_range],
        within_slo_reqs_list[start_range: end_range]
    )



def draw_experiment_results():
    fig, (ax1, ax3) = plt.subplots(2, 1)
    saeed_thickness = 1.5
    rps_steps = 100
    if workload_type == "azure":
        hw = "cpu"
    else:
        hw = "gpu"
    p99_list_adaip, cost_list_adaip, rps_list_adaip, total_violations_adaip, within_slo_adaip = get_data_from_csv(
        model_name + f'_adaip_{workload_type}_{DEFAULT_SLO}_0_series'
    )
    p99_list_fa2, cost_list_fa2, rps_list_fa2, total_violations_fa2, within_slo_fa2 = get_data_from_csv(
        model_name + f'_fa2_{workload_type}_{DEFAULT_SLO}_0_series'
    )

    p99_list_inferline, cost_list_inferline, rps_list_inferline, total_violations_inferline, within_slo_inferline = get_data_from_csv(
        model_name + f'_il_{workload_type}_{DEFAULT_SLO}_0_series'
    )

    # p99_list_vcg, cost_list_vcg, rps_list_vcg, total_violations_vcg, within_slo_vcg = get_data_from_csv(
    #     model_name + f'_vcg_{workload_type}_{DEFAULT_SLO}_0_series'
    # )
    
    print(
        'Total Cost###',
        'AdaIP:', round(sum(cost_list_adaip)),
        f'FA2-{hw}:', round(sum(cost_list_fa2)), 
        f'Inferline-{hw}:', round(sum(cost_list_inferline)),
        # f'VCG+:', round(sum(cost_list_vcg)),
    )
    print(
        'Total Requests###', 
        'AdaIP:', round(sum(rps_list_adaip)), 
        f'FA2-{hw}:', round(sum(rps_list_fa2)),
        f'Inferline-{hw}:', round(sum(rps_list_inferline)),
        # f'VCG+:', round(sum(rps_list_vcg)),
    )
    print(
        'Violations###', 
        'AdaIP:', round(sum(total_violations_adaip)), round(sum(total_violations_adaip) / sum(rps_list_adaip), 3),
        f'FA2-{hw}:', round(sum(total_violations_fa2)), round(sum(total_violations_fa2) / sum(rps_list_fa2), 3),
        f'Inferline-{hw}:', round(sum(total_violations_inferline)), round(sum(total_violations_inferline) / sum(rps_list_inferline), 3),
        # f'VCG+:', round(sum(total_violations_vcg)), round(sum(total_violations_vcg) / sum(rps_list_vcg), 3),
    )

    fig_length = len(p99_list_adaip)
    ax1.set_ylabel('SLO Violations (RPS)')
    ax1.set_xlim([0, fig_length])
    ax1.set_ylim([0, int(max(rps_list_adaip)) + 5])
    ax1.set_yticks([x for x in range(0, int(max(rps_list_adaip)) + 50, rps_steps)])
    ax1.set_xticks([])
    line1, = ax1.plot(rps_list_adaip, color='black', linewidth=saeed_thickness, label="Workload")
    line2, = ax1.plot(total_violations_adaip, color=colors_by_work[paper_name], label=paper_name, linewidth=saeed_thickness)
    line3, = ax1.plot(total_violations_fa2, color=colors_by_work[fa2_name], label=fa2_name + "_" + hw.upper(), linewidth=saeed_thickness)
    line4, = ax1.plot(total_violations_inferline, color=colors_by_work[inferline_name], label=inferline_name, linewidth=saeed_thickness)
    # line5, = ax1.plot(total_violations_vcg, color=colors_by_work[VCG_NAME], label=VCG_NAME, linewidth=saeed_thickness)
    # ax1.plot([0], '--', color='dimgray', linewidth=saeed_thickness * 2, label='SLO')
    # ax1.plot([0], color=colors[0], linewidth=saeed_thickness, label=paper_name)
    # ax1.plot([0], color=colors[1], linewidth=saeed_thickness, label=horizontal_name)
    # ax1.plot([0], color=colors[2], linewidth=saeed_thickness, label=vertical_name)
    # ax1.plot([0], color=colors[3], linewidth=saeed_thickness, label=inferline_name)
    ax1.grid()
    fig.legend(
        handles=[line2, line3, line4],
        loc='upper center', 
        # prop={'size': 12}, 
        bbox_to_anchor=(0.49, 1.03), 
        fancybox=True,
        shadow=True, 
        ncol=4, 
        columnspacing=2
    )
    ax1.legend(handles=[line1])
    

    # ax2.set_ylabel('P99 Latency (s)')
    # ax2.set_xlim([0, fig_length])
    # ax2.set_ylim([0, DEFAULT_SLO / 1000 + 0.1])
    # ax2.set_yticks([i/1000 for i in range(0, math.ceil(DEFAULT_SLO / 100) * 100 + 5, 100)])
    # ax2.set_xticks([])
    # ax2.plot([DEFAULT_SLO / 1000] * fig_length, '--', color='dimgray', linewidth=saeed_thickness, label='SLO')
    # ax2.legend()
    # ax2.plot(p99_list_vcg, color=colors_by_work[paper_name], linewidth=saeed_thickness)
    # ax2.plot(p99_list_fa2, color=colors_by_work[fa2_name], linewidth=saeed_thickness)
    # ax2.plot(p99_list_sponge, color=colors_by_work[sponge_name], linewidth=saeed_thickness)
    # ax2.grid()

    ax3.set_ylabel('Cost (cu)')
    ax3.set_xlim([0, fig_length])
    ax3.set_ylim([0, max(cost_list_inferline) + 10])
    ax3.set_yticks([x for x in range(0, int(max(cost_list_inferline)) + 4, 100)])
    ax3.set_xticks([])
    ax3.plot(cost_list_adaip, color=colors_by_work[paper_name], linewidth=saeed_thickness)
    ax3.plot(cost_list_fa2, color=colors_by_work[fa2_name], linewidth=saeed_thickness)
    ax3.plot(cost_list_inferline, color=colors_by_work[inferline_name], linewidth=saeed_thickness)
    # ax3.plot(cost_list_vcg, color=colors_by_work[VCG_NAME], linewidth=saeed_thickness)
    ax3.grid(axis='y')
    ax3.set_xticks([x for x in range(0, fig_length + 1, 100)])
    ax3.set_xlabel('Time (s)')

    # ax4.set_ylabel('Violation (%)')
    # ax4.set_xlim([0, fig_length])
    # ax4.set_ylim([0, 100])
    # ax4.set_yticks([0, 20, 40, 60, 80, 99])
    # ax4.set_xticks([x for x in range(0, fig_length + 1, 200)])
    # ax4.set_xlabel('Time (s)')
    # ax4.plot(violation_list_hv, color=colors[0], linewidth=saeed_thickness)
    # ax4.plot(violation_list_ho, color=colors[1], linewidth=saeed_thickness)
    # ax4.plot(violation_list_vo, color=colors[2], linewidth=saeed_thickness)
    # ax4.plot(violation_list_il, color=colors[3], linewidth=saeed_thickness)
    # ax4.grid(axis='y')

    fig.tight_layout()
    where_to_save_pdf = os.path.dirname(__file__) + '/e2e_evaluation_' + model_name + f"_{workload_type}_{DEFAULT_SLO}_{'_'.join(repeats)}.pdf"
    fig.savefig(where_to_save_pdf, dpi=600, format="pdf", pad_inches=0.1, bbox_inches="tight")
    fig.clear()
    plt.close()



def draw_one_experiment_results():
    fig, (ax1, ax3) = plt.subplots(2, 1)
    saeed_thickness = 1.5
    
    if workload_type == "azure":
        hw = "cpu"
        rps_steps = 100
    else:
        hw = "gpu"
        rps_steps = 200
    p99_list_adaip, cost_list_adaip, rps_list_adaip, total_violations_adaip, within_slo_adaip = get_data_from_csv(
        model_name + f'_adaip_{workload_type}_{DEFAULT_SLO}_0_series'
    )
    
    
    print(
        'Total Cost###',
        'AdaIP:', round(sum(cost_list_adaip)),
    )
    print(
        'Total Requests###', 
        'AdaIP:', round(sum(rps_list_adaip)), 
    )
    print(
        'Violations###', 
        'AdaIP:', round(sum(total_violations_adaip)), round(sum(total_violations_adaip) / sum(rps_list_adaip), 3),
    )

    fig_length = len(p99_list_adaip)
    ax1.set_ylabel('SLO Violations (RPS)')
    ax1.set_xlim([0, fig_length])
    ax1.set_ylim([0, int(max(rps_list_adaip)) + 5])
    ax1.set_yticks([x for x in range(0, int(max(rps_list_adaip)) + 50, rps_steps)])
    ax1.set_xticks([])
    line1, = ax1.plot(rps_list_adaip, color='black', linewidth=saeed_thickness, label="Workload")
    line2, = ax1.plot(total_violations_adaip, color=colors_by_work[paper_name], label=paper_name, linewidth=saeed_thickness)
   
    ax1.grid()
    fig.legend(
        handles=[line2, ],
        loc='upper center', 
        bbox_to_anchor=(0.49, 1.03), 
        fancybox=True,
        shadow=True, 
        ncol=4, 
        columnspacing=2
    )
    ax1.legend(handles=[line1])

    ax3.set_ylabel('Cost (cu)')
    ax3.set_xlim([0, fig_length])
    ax3.set_ylim([0, max(cost_list_adaip) + 10])
    ax3.set_yticks([x for x in range(0, int(max(cost_list_adaip)) + 4, 100)])
    ax3.set_xticks([])
    ax3.plot(cost_list_adaip, color=colors_by_work[paper_name], linewidth=saeed_thickness)
    ax3.grid(axis='y')
    ax3.set_xticks([x for x in range(0, fig_length + 1, 100)])
    ax3.set_xlabel('Time (s)')

    fig.tight_layout()
    where_to_save_pdf = os.path.dirname(__file__) + '/e2e_evaluation_' + model_name + f"_{workload_type}_{DEFAULT_SLO}_{'_'.join(repeats)}.pdf"
    fig.savefig(where_to_save_pdf, dpi=600, format="pdf", pad_inches=0.1, bbox_inches="tight")
    fig.clear()
    plt.close()


def _count_slo_violations_from_json(json_path, slo_ms):
    slo_s = slo_ms / 1000.0
    with open(json_path) as f:
        requests = json.load(f)
    return sum(1 for req in requests if req.get("e2e", 0) > slo_s)


def _total_cost_from_csv(csv_path):
    total = 0.0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row.get("cost"):
                total += float(row["cost"])
    return total


def _get_prefillonlyqwen_mode_data_from_csv(reps, slo_ms):
    directory = os.path.dirname(__file__)
    results_base = os.path.join(directory, "..", "final_results", "results_prefillonlyqwen_manual")
    data_dict = {}
    for r in reps:
        csv_path = os.path.join(
            results_base,
            f"results_prefillonlyqwen_manual_r{r}",
            f"prefillonlyqwen_adaip_manual_{slo_ms}_0_series_r{r}.csv",
        )
        data_dict[r] = csv.DictReader(open(csv_path, newline=""))

    p99_list = []
    p95_list = []
    cost_list = []
    rps_list = []
    total_violations = []
    within_slo_reqs_list = []
    length = len(reps)

    while True:
        violated_reqs = 0
        within_slo_reqs = 0
        cost = 0
        p99 = 0
        p95 = 0
        rps = 0
        row_r = None
        for r in reps:
            try:
                row_r = next(data_dict[r])
            except StopIteration:
                row_r = None
                break
            if (
                row_r["rate"] == ""
                or float(row_r["rate"]) == 0
                or row_r["99"] == ""
                or row_r["95"] == ""
                or row_r["cost"] == ""
                or row_r["drop_rate"] == ""
                or row_r["processed_rate"] == ""
                or row_r["within_slo"] == ""
            ):
                row_r = None
                break
            violated_reqs += float(row_r["drop_rate"]) + float(row_r["processed_rate"]) * (1 - float(row_r["within_slo"]))
            rps += float(row_r["rate"])
            within_slo_reqs += float(row_r["processed_rate"]) * float(row_r["within_slo"])
            cost += float(row_r["cost"])
            p99 += float(row_r["99"])
            p95 += float(row_r["95"])

        if row_r is None:
            break

        rps_list.append(rps / length)
        within_slo_reqs_list.append(within_slo_reqs / length)
        total_violations.append(violated_reqs / length)
        cost_list.append(cost / length)
        p99_list.append(p99 / length)
        p95_list.append(p95 / length)

    return p99_list, p95_list, cost_list, rps_list, total_violations, within_slo_reqs_list


def draw_prefillonlyqwen_colocation_comparison():
    plt.rcParams['figure.figsize'] = 2 * canvas_size, 2.5
    directory = os.path.dirname(__file__)
    slo_ms = DEFAULT_SLO

    results_base = os.path.join(directory, "..", "final_results", "results_prefillonlyqwen_manual")
    modes = [
        ("Solo", [1, 2, 3]),
        ("Col-NoIA", [10, 11, 12]),
        ("Col-IA", [20, 21, 22]),
    ]

    violation_averages = []
    violation_stds = []
    cost_averages = []
    cost_stds = []
    for mode_name, reps in modes:
        counts = []
        costs = []
        for r in reps:
            json_path = os.path.join(
                results_base,
                f"results_prefillonlyqwen_manual_r{r}",
                f"prefillonly_qwen_adaip_manual_{slo_ms}_0_r{r}.json",
            )
            csv_path = os.path.join(
                results_base,
                f"results_prefillonlyqwen_manual_r{r}",
                f"prefillonlyqwen_adaip_manual_{slo_ms}_0_series_r{r}.csv",
            )
            counts.append(_count_slo_violations_from_json(json_path, slo_ms))
            costs.append(_total_cost_from_csv(csv_path))
        violation_averages.append(np.mean(counts))
        violation_stds.append(np.std(counts))
        cost_averages.append(np.mean(costs))
        cost_stds.append(np.std(costs))
        print(
            f"{mode_name.replace(chr(10), ' ')}: "
            f"violations={counts}, avg={violation_averages[-1]:.1f}, std={violation_stds[-1]:.1f}; "
            f"cost={costs}, avg={cost_averages[-1]:.1f}, std={cost_stds[-1]:.1f}"
        )

    fig, ax = plt.subplots(1, 1)
    x = np.arange(len(modes))
    labels = [mode_name for mode_name, _ in modes]
    bar_colors = [colors_by_work[inferline_name], colors_by_work[fa2_name], colors_by_work[paper_name]]
    violation_bars = ax.bar(
        x,
        violation_averages,
        yerr=violation_stds,
        capsize=6,
        color=bar_colors,
        width=0.55,
        edgecolor="black",
        linewidth=0.8,
        error_kw={"elinewidth": 1.2, "ecolor": "black"},
        label="SLO violations",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(f"#Violations")
    # ax.set_xlabel("Run mode")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y")

    ax2 = ax.twinx()
    cost_line = ax2.errorbar(
        x,
        cost_averages,
        yerr=cost_stds,
        color="dimgray",
        marker="D",
        markersize=7,
        linewidth=2,
        capsize=6,
        label="Cost",
    )
    ax2.set_ylabel("Cost (cu)")
    ax2.set_ylim(0, 10000)
    ax2.set_yticks([0, 2500, 5000, 7500, 10000])

    violation_legend = Patch(facecolor="black", edgecolor="black", label="#Violations")
    ax.legend(handles=[violation_legend, cost_line], loc="upper left", ncol=2)

    fig.tight_layout()
    out_path = os.path.join(directory, "prefillonlyqwen_colocation_slo_violations.pdf")
    fig.savefig(out_path, dpi=600, format="pdf", pad_inches=0.1, bbox_inches="tight")
    fig.clear()
    plt.close()
    print(f"Saved figure to {out_path}")


def draw_prefillonlyqwen_colocation_timeseries():
    directory = os.path.dirname(__file__)
    slo_ms = DEFAULT_SLO
    saeed_thickness = 1.5
    start_second = 10
    modes = [
        ("Solo", [1, 2, 3], colors_by_work[inferline_name]),
        ("Col-NoIA", [10, 11, 12], colors_by_work[fa2_name]),
        ("Col-IA", [20, 21, 22], colors_by_work[paper_name]),
    ]

    mode_data = {}
    for mode_name, reps, _ in modes:
        mode_data[mode_name] = _get_prefillonlyqwen_mode_data_from_csv(reps, slo_ms)

    fig_length = len(mode_data["Solo"][3]) - start_second
    time_x = range(start_second, start_second + fig_length)
    slo_s = slo_ms / 1000
    fig, (ax1, ax3) = plt.subplots(2, 1)

    for mode_name, _, _ in modes:
        _, p95_list, cost_list, _, total_violations, _ = mode_data[mode_name]
        p95_list = p95_list[start_second:]
        print(
            f"{mode_name} Total Cost### {round(sum(cost_list[start_second:]))} "
            f"Violations### {round(sum(total_violations[start_second:]))} "
            f"max p95### {max(p95_list):.3f}s"
        )

    ax1.set_ylabel("P95 Latency (s)")
    ax1.set_xlim([start_second, start_second + fig_length])
    ax1.set_ylim([0.2, 0.3])
    ax1.set_yticks([0.2, 0.25, 0.3])
    ax1.set_xticks([])
    slo_line, = ax1.plot(
        time_x,
        [slo_s] * fig_length,
        "--",
        color="dimgray",
        linewidth=saeed_thickness,
        label="SLO",
    )
    mode_lines = []
    for mode_name, _, color in modes:
        _, p95_list, _, _, _, _ = mode_data[mode_name]
        plot_kwargs = {"linewidth": saeed_thickness}
        if mode_name == "Solo":
            plot_kwargs.update(marker="s", markersize=5, markevery=5)
        line, = ax1.plot(time_x, p95_list[start_second:], color=color, label=mode_name, **plot_kwargs)
        mode_lines.append(line)
    ax1.grid()
    fig.legend(
        handles=mode_lines + [slo_line],
        loc="upper center",
        bbox_to_anchor=(0.49, 1.03),
        fancybox=True,
        shadow=True,
        ncol=4,
        columnspacing=2,
    )

    ax3.set_ylabel("Cost (cu)")
    ax3.set_xlim([start_second, start_second + fig_length])
    ax3.set_ylim([40, 100])
    ax3.set_yticks([40, 60, 80, 100])
    ax3.set_xticks([])
    for mode_name, _, color in modes:
        _, _, cost_list, _, _, _ = mode_data[mode_name]
        plot_kwargs = {"linewidth": saeed_thickness}
        if mode_name == "Solo":
            plot_kwargs.update(marker="s", markersize=5, markevery=5)
        ax3.plot(time_x, cost_list[start_second:], color=color, **plot_kwargs)
    ax3.grid(axis="y")
    ax3.set_xticks([x for x in range(start_second, start_second + fig_length + 1, 10)])
    ax3.set_xlabel("Time (s)")

    fig.tight_layout()
    out_path = os.path.join(directory, "prefillonlyqwen_colocation_timeseries.pdf")
    fig.savefig(out_path, dpi=600, format="pdf", pad_inches=0.1, bbox_inches="tight")
    fig.clear()
    plt.close()
    print(f"Saved figure to {out_path}")


draw_experiment_results()
# draw_one_experiment_results()
# draw_prefillonlyqwen_colocation_comparison()
# draw_prefillonlyqwen_colocation_timeseries()

"""
python figures/figure.py video twitter 1-20
Total Cost### AdaIP: 181991 FA2-gpu: 143214 Inferline-gpu: 248263
Total Requests### AdaIP: 93170 FA2-gpu: 93165 Inferline-gpu: 93164
Violations### AdaIP: 670 0.007 FA2-gpu: 6169 0.066 Inferline-gpu: 4528 0.049
"""