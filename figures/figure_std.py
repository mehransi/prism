import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np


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

SLOS = {"video": 600, "prefillonlyqwen": 285}
DEFAULT_SLO = SLOS[model_name]

paper_name = "AdaIP"
fa2_name = "FA2"
inferline_name = "Inferline"

legend_fontsize = 12
plt.rc("legend", fontsize=legend_fontsize)
font_small_size = 18
plt.rcParams.update({"font.size": font_small_size})
canvas_size = 4
plt.rcParams["figure.figsize"] = 2 * canvas_size, 5
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["hatch.linewidth"] = 0.7
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
colors_by_work = {
    paper_name: "#2c7bb6",
    inferline_name: "#d7191c",
    fa2_name: "#fdae61",
}


def get_data_from_csv(
    filename_csv,
    start_range=0,
    end_range=645,
    model_name=model_name,
    iter_range=646,
):
    directory = os.path.dirname(__file__)
    data_dict = {}
    for r in range(start_r, end_r + 1):
        data_dict[r] = csv.DictReader(
            open(
                f"{directory}/../final_results/results_{model_name}_{workload_type}/"
                f"results_{model_name}_{workload_type}_r{r}/{filename_csv}_r{r}.csv",
                newline="",
            )
        )

    p99_list = []
    cost_list = []
    rps_list = []
    total_violations = []
    within_slo_reqs_list = []
    p99_std_list = []
    cost_std_list = []
    rps_std_list = []
    total_violations_std_list = []
    within_slo_reqs_std_list = []

    num_runs = end_r - start_r + 1
    show_std = num_runs > 1

    for _ in range(iter_range):
        per_run = {
            "rps": [],
            "within_slo_reqs": [],
            "total_violations": [],
            "cost": [],
            "p99": [],
        }
        row_r = None
        for r in range(start_r, end_r + 1):
            try:
                row_r = next(data_dict[r])
            except StopIteration:
                row_r = None
                break
            if (
                row_r["rate"] == ""
                or float(row_r["rate"]) == 0
                or row_r["99"] == ""
                or row_r["cost"] == ""
                or row_r["drop_rate"] == ""
                or row_r["processed_rate"] == ""
                or row_r["within_slo"] == ""
            ):
                raise Exception(f"Missing data, {len(rps_list)}, {row_r}, {filename_csv} r{r}")
            per_run["rps"].append(float(row_r["rate"]))
            per_run["within_slo_reqs"].append(
                float(row_r["processed_rate"]) * float(row_r["within_slo"])
            )
            per_run["total_violations"].append(
                float(row_r["drop_rate"])
                + float(row_r["processed_rate"]) * (1 - float(row_r["within_slo"]))
            )
            per_run["cost"].append(float(row_r["cost"]))
            per_run["p99"].append(float(row_r["99"]))

        if row_r is None:
            break

        rps_list.append(float(np.mean(per_run["rps"])))
        within_slo_reqs_list.append(float(np.mean(per_run["within_slo_reqs"])))
        total_violations.append(float(np.mean(per_run["total_violations"])))
        cost_list.append(float(np.mean(per_run["cost"])))
        p99_list.append(float(np.mean(per_run["p99"])))
        if show_std:
            rps_std_list.append(float(np.std(per_run["rps"])))
            within_slo_reqs_std_list.append(float(np.std(per_run["within_slo_reqs"])))
            total_violations_std_list.append(float(np.std(per_run["total_violations"])))
            cost_std_list.append(float(np.std(per_run["cost"])))
            p99_std_list.append(float(np.std(per_run["p99"])))

    while len(rps_list) < 650:
        rps_list.append(0)
        p99_list.append(0)
        cost_list.append(min(cost_list) if cost_list else 0)
        total_violations.append(0)
        within_slo_reqs_list.append(0)
        if show_std:
            rps_std_list.append(0)
            p99_std_list.append(0)
            cost_std_list.append(0)
            total_violations_std_list.append(0)
            within_slo_reqs_std_list.append(0)

    result = (
        p99_list[start_range:end_range],
        cost_list[start_range:end_range],
        rps_list[start_range:end_range],
        total_violations[start_range:end_range],
        within_slo_reqs_list[start_range:end_range],
    )
    if not show_std:
        return result
    return result + (
        p99_std_list[start_range:end_range],
        cost_std_list[start_range:end_range],
        rps_std_list[start_range:end_range],
        total_violations_std_list[start_range:end_range],
        within_slo_reqs_std_list[start_range:end_range],
    )


def _cv_percent(values):
    mean = float(np.mean(values))
    if abs(mean) < 1e-9:
        return 0.0
    return float(np.std(values) / mean * 100.0)


def _cv_percent_series(mean, std):
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    cv = np.zeros_like(mean)
    mask = np.abs(mean) > 1e-9
    cv[mask] = std[mask] / mean[mask] * 100.0
    return cv


def _plot_mean_with_cv(ax, mean, std, color, label, linewidth):
    mean = np.asarray(mean, dtype=float)
    x = np.arange(len(mean))
    line, = ax.plot(x, mean, color=color, linewidth=linewidth, label=label)
    if std is not None:
        cv = _cv_percent_series(mean, std)
        lower = mean * (1.0 - cv / 100.0)
        upper = mean * (1.0 + cv / 100.0)
        lower = np.maximum(lower, 0.0)
        ax.fill_between(x, lower, upper, color=color, alpha=0.2)
    return line


def _aggregate_run_totals(filename_csv, value_key):
    directory = os.path.dirname(__file__)
    totals = []
    for r in range(start_r, end_r + 1):
        csv_path = (
            f"{directory}/../final_results/results_{model_name}_{workload_type}/"
            f"results_{model_name}_{workload_type}_r{r}/{filename_csv}_r{r}.csv"
        )
        total = 0.0
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                if (
                    row.get("rate", "") == ""
                    or float(row.get("rate") or 0) == 0
                    or row.get("cost", "") == ""
                    or row.get("drop_rate", "") == ""
                    or row.get("processed_rate", "") == ""
                    or row.get("within_slo", "") == ""
                ):
                    continue
                if value_key == "cost":
                    total += float(row["cost"])
                elif value_key == "violations":
                    total += float(row["drop_rate"]) + float(row["processed_rate"]) * (
                        1 - float(row["within_slo"])
                    )
                elif value_key == "requests":
                    total += float(row["rate"])
        totals.append(total)
    return totals


def draw_experiment_results_with_std():
    if end_r - start_r + 1 < 2:
        raise SystemExit("figure_std.py expects multiple runs, e.g. python figures/figure_std.py video twitter 1-15")

    fig, (ax1, ax3) = plt.subplots(2, 1)
    saeed_thickness = 1.5

    if workload_type == "azure":
        hw = "cpu"
        rps_steps = 100
    else:
        hw = "gpu"
        rps_steps = 200

    adaip_csv = model_name + f"_adaip_{workload_type}_{DEFAULT_SLO}_0_series"
    fa2_csv = model_name + f"_fa2_{workload_type}_{DEFAULT_SLO}_0_series"
    il_csv = model_name + f"_il_{workload_type}_{DEFAULT_SLO}_0_series"

    (
        p99_list_adaip,
        cost_list_adaip,
        rps_list_adaip,
        total_violations_adaip,
        within_slo_adaip,
        _,
        cost_std_adaip,
        _,
        total_violations_std_adaip,
        _,
    ) = get_data_from_csv(adaip_csv)
    (
        p99_list_fa2,
        cost_list_fa2,
        rps_list_fa2,
        total_violations_fa2,
        within_slo_fa2,
        _,
        cost_std_fa2,
        _,
        total_violations_std_fa2,
        _,
    ) = get_data_from_csv(fa2_csv)
    (
        p99_list_inferline,
        cost_list_inferline,
        rps_list_inferline,
        total_violations_inferline,
        within_slo_inferline,
        _,
        cost_std_inferline,
        _,
        total_violations_std_inferline,
        _,
    ) = get_data_from_csv(il_csv)

    adaip_costs = _aggregate_run_totals(adaip_csv, "cost")
    fa2_costs = _aggregate_run_totals(fa2_csv, "cost")
    il_costs = _aggregate_run_totals(il_csv, "cost")
    adaip_reqs = _aggregate_run_totals(adaip_csv, "requests")
    fa2_reqs = _aggregate_run_totals(fa2_csv, "requests")
    il_reqs = _aggregate_run_totals(il_csv, "requests")
    adaip_viols = _aggregate_run_totals(adaip_csv, "violations")
    fa2_viols = _aggregate_run_totals(fa2_csv, "violations")
    il_viols = _aggregate_run_totals(il_csv, "violations")

    print(
        "Total Cost###",
        f"AdaIP: {round(np.mean(adaip_costs))} (CV: {_cv_percent(adaip_costs):.1f}%)",
        f"FA2-{hw}: {round(np.mean(fa2_costs))} (CV: {_cv_percent(fa2_costs):.1f}%)",
        f"Inferline-{hw}: {round(np.mean(il_costs))} (CV: {_cv_percent(il_costs):.1f}%)",
    )
    print(
        "Total Requests###",
        f"AdaIP: {round(np.mean(adaip_reqs))} (CV: {_cv_percent(adaip_reqs):.1f}%)",
        f"FA2-{hw}: {round(np.mean(fa2_reqs))} (CV: {_cv_percent(fa2_reqs):.1f}%)",
        f"Inferline-{hw}: {round(np.mean(il_reqs))} (CV: {_cv_percent(il_reqs):.1f}%)",
    )
    print(
        "Violations###",
        f"AdaIP: {round(np.mean(adaip_viols))} (CV: {_cv_percent(adaip_viols):.1f}%, rate: {np.mean(adaip_viols) / np.mean(adaip_reqs):.3f})",
        f"FA2-{hw}: {round(np.mean(fa2_viols))} (CV: {_cv_percent(fa2_viols):.1f}%, rate: {np.mean(fa2_viols) / np.mean(fa2_reqs):.3f})",
        f"Inferline-{hw}: {round(np.mean(il_viols))} (CV: {_cv_percent(il_viols):.1f}%, rate: {np.mean(il_viols) / np.mean(il_reqs):.3f})",
    )

    fig_length = len(p99_list_adaip)
    ax1.set_ylabel("SLO Violations (RPS)")
    ax1.set_xlim([0, fig_length])
    ax1.set_ylim([0, int(max(rps_list_adaip)) + 5])
    ax1.set_yticks([x for x in range(0, int(max(rps_list_adaip)) + 50, rps_steps)])
    ax1.set_xticks([])
    line1, = ax1.plot(rps_list_adaip, color="black", linewidth=saeed_thickness, label="Workload")
    line2 = _plot_mean_with_cv(
        ax1,
        total_violations_adaip,
        total_violations_std_adaip,
        colors_by_work[paper_name],
        paper_name,
        saeed_thickness,
    )
    line3 = _plot_mean_with_cv(
        ax1,
        total_violations_fa2,
        total_violations_std_fa2,
        colors_by_work[fa2_name],
        fa2_name + "_" + hw.upper(),
        saeed_thickness,
    )
    line4 = _plot_mean_with_cv(
        ax1,
        total_violations_inferline,
        total_violations_std_inferline,
        colors_by_work[inferline_name],
        inferline_name,
        saeed_thickness,
    )
    ax1.grid()
    fig.legend(
        handles=[line2, line3, line4],
        loc="upper center",
        bbox_to_anchor=(0.49, 1.03),
        fancybox=True,
        shadow=True,
        ncol=4,
        columnspacing=2,
    )
    ax1.legend(handles=[line1])

    ax3.set_ylabel("Cost (cu)")
    ax3.set_xlim([0, fig_length])
    ax3.set_ylim([0, max(cost_list_inferline) + 10])
    ax3.set_yticks([x for x in range(0, int(max(cost_list_inferline)) + 4, 100)])
    ax3.set_xticks([])
    _plot_mean_with_cv(
        ax3, cost_list_adaip, cost_std_adaip, colors_by_work[paper_name], paper_name, saeed_thickness
    )
    _plot_mean_with_cv(
        ax3, cost_list_fa2, cost_std_fa2, colors_by_work[fa2_name], fa2_name, saeed_thickness
    )
    _plot_mean_with_cv(
        ax3,
        cost_list_inferline,
        cost_std_inferline,
        colors_by_work[inferline_name],
        inferline_name,
        saeed_thickness,
    )
    ax3.grid(axis="y")
    ax3.set_xticks([x for x in range(0, fig_length + 1, 100)])
    ax3.set_xlabel("Time (s)")

    fig.tight_layout()
    where_to_save_pdf = (
        os.path.dirname(__file__)
        + "/e2e_evaluation_"
        + model_name
        + f"_{workload_type}_{DEFAULT_SLO}_{'_'.join(repeats)}_cv.pdf"
    )
    fig.savefig(where_to_save_pdf, dpi=600, format="pdf", pad_inches=0.1, bbox_inches="tight")
    fig.clear()
    plt.close()
    print(f"Saved figure to {where_to_save_pdf}")


draw_experiment_results_with_std()

"""
python figures/figure_std.py video twitter 1-15
Total Cost### AdaIP: 184549 (CV: 3.6%) FA2-gpu: 143844 (CV: 0.2%) Inferline-gpu: 249317 (CV: 0.6%)
Total Requests### AdaIP: 93451 (CV: 0.0%) FA2-gpu: 93447 (CV: 0.0%) Inferline-gpu: 93433 (CV: 0.0%)
Violations### AdaIP: 703 (CV: 32.1%, rate: 0.008) FA2-gpu: 6080 (CV: 30.9%, rate: 0.065) ...
Shaded bands on the figure denote mean +/- CV% at each second.
"""
