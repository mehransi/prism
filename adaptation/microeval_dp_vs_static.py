
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

legend_fontsize = 12
plt.rc("legend", fontsize=legend_fontsize)
font_small_size = 18
plt.rcParams.update({"font.size": font_small_size})
canvas_size = 4
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["hatch.linewidth"] = 0.7
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# Match production defaults unless the caller already set them.
os.environ.setdefault("LATENCY_STEP", "5")
os.environ.setdefault("GPU_SCALING_STEP", "10")
os.environ.setdefault("DEVICE_MEMORY", "20000")
os.environ.setdefault("COST_C", "8")
os.environ.setdefault("COST_G", "260")
os.environ.setdefault("LATENCY_MULTIPLIER", "1.0")
os.environ.setdefault("LATENCY_SLO_PERCENTILE", "99")

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import optimizer as opt  # noqa: E402

RATE_START = 100
RATE_STOP = 350
RATE_STEP = 50


def load_pipeline(path: Path, slo_override: Optional[int] = None) -> Tuple[int, Dict[int, dict], List[str]]:
    cfg = json.loads(path.read_text())
    slo = int(slo_override if slo_override is not None else cfg["SLO"])
    model_params = {i: stage["model_params"] for i, stage in enumerate(cfg["stages"])}
    names = [stage["stage_name"] for stage in cfg["stages"]]
    return slo, model_params, names


def base_instance(gpu: int = 10, batch: int = 1, cpu: int = 1) -> dict:
    return {
        "cpu": cpu,
        "gpu": gpu,
        "batch": batch,
        "batch_timeout": 0,
        "interference_delta": 0.0,
    }


def make_state(
    model_params: Dict[int, dict],
    replicas: List[int],
    gpu: Optional[List[int]] = None,
    batch: Optional[List[int]] = None,
) -> Dict[int, List[dict]]:
    n = len(model_params)
    gpu = gpu or [model_params[i]["base_gpu"] for i in range(n)]
    batch = batch or [1] * n
    return {
        i: [base_instance(gpu=gpu[i], batch=batch[i]) for _ in range(replicas[i])]
        for i in range(n)
    }


def total_cost(state: Optional[Dict[int, List[dict]]], model_params: Dict[int, dict]) -> Optional[int]:
    if state is None:
        return None
    return sum(
        opt.get_cost([(0, 0, x) for x in state[s]], model_params[s]) for s in state
    )


def equal_budgets(slo: int, num_stages: int) -> Dict[int, int]:
    base = slo // num_stages
    budgets = {s: base for s in range(num_stages)}
    budgets[num_stages - 1] += slo % num_stages
    return budgets


def proportional_budgets(
    slo: int, model_params: Dict[int, dict], probe: Optional[dict] = None
) -> Dict[int, int]:
    probe = probe or {"cpu": 1, "gpu": 10, "batch": 1, "interference_delta": 0.0}
    lat = {s: opt.get_latency(probe, model_params[s]) for s in model_params}
    lat_min = min(lat.values())
    shares = {s: lat[s] / lat_min for s in lat}
    total_share = sum(shares.values())
    step = opt.LATENCY_STEP

    budgets = {
        s: max(step, int(round((slo * shares[s] / total_share) / step) * step))
        for s in shares
    }
    # Fix sum to SLO in LATENCY_STEP increments on the largest-share stage.
    anchor = max(shares, key=shares.get)
    while sum(budgets.values()) > slo and budgets[anchor] > step:
        budgets[anchor] -= step
    while sum(budgets.values()) < slo:
        budgets[anchor] += step
    return budgets


def upscaler_with_budgets(
    rates: List[int],
    queue_sizes: List[int],
    instances_by_stage: Dict[int, List[dict]],
    model_params_by_stage: Dict[int, dict],
    pipeline_params: dict,
) -> Tuple[Optional[Dict[int, List[dict]]], Optional[Dict[int, int]]]:
    """Like upscaler, but also returns the chosen per-stage latency budgets."""
    slo_end = pipeline_params["SLO"] + 1
    cache_map = {}
    num_stages = len(instances_by_stage)
    dp = [[(math.inf, None, 0) for _ in range(slo_end)] for _ in range(num_stages)]

    for s in range(num_stages):
        instances = [
            (opt.get_throughput(x, model_params_by_stage[s]), next(opt.counter), x)
            for x in instances_by_stage[s]
        ]
        for j in range(opt.LATENCY_STEP, slo_end, opt.LATENCY_STEP):
            prev_lat = 1 if s == 0 else j
            for k in range(0, prev_lat, opt.LATENCY_STEP):
                if s > 0 and dp[s - 1][k][0] == math.inf:
                    continue
                heap = opt.find_config_for_stage(
                    rates[s],
                    queue_sizes[s],
                    s,
                    instances,
                    model_params_by_stage,
                    j - k,
                    cache_map,
                )
                if heap is None:
                    continue
                new_cost = opt.get_cost(heap, model_params_by_stage[s])
                if s > 0:
                    new_cost += dp[s - 1][k][0]
                if new_cost < dp[s][j][0]:
                    dp[s][j] = (new_cost, heap, k)

    best = slo_end - 1
    for j in range(opt.LATENCY_STEP, slo_end, opt.LATENCY_STEP):
        if dp[num_stages - 1][j][0] < dp[num_stages - 1][best][0]:
            best = j

    new_state: Dict[int, List[dict]] = {}
    budgets: Dict[int, int] = {}
    cursor = best
    for s in range(num_stages - 1, -1, -1):
        if dp[s][cursor][1] is None:
            return None, None
        new_state[s] = [x[2] for x in dp[s][cursor][1]]
        prev = dp[s][cursor][2]
        budgets[s] = cursor - prev
        cursor = prev
    return new_state, budgets


def fmt_budgets(budgets: Optional[Dict[int, int]]) -> str:
    if budgets is None:
        return "-"
    return "{" + ", ".join(f"{k}:{budgets[k]}" for k in sorted(budgets)) + "}"


def fmt_cost(cost: Optional[int]) -> str:
    return "inf" if cost is None else str(cost)


def resolve_state(
    result: Optional[Dict[int, List[dict]]],
    current: Dict[int, List[dict]],
) -> Dict[int, List[dict]]:
    if result is None:
        return current
    return result


def initial_replicas_for_sweep(num_stages: int) -> List[int]:
    if num_stages == 2:
        return [5, 3]
    return [3] * num_stages


def run(
    pipeline_path: Path,
    slo_override: Optional[int] = None,
    print_table: bool = True,
) -> dict:
    slo, model_params, names = load_pipeline(pipeline_path, slo_override=slo_override)
    num_stages = len(model_params)

    static_policies = {
        "equal": equal_budgets(slo, num_stages),
        "proportional": proportional_budgets(slo, model_params),
    }
    replicas = initial_replicas_for_sweep(num_stages)
    queues = [0] * num_stages
    gpus = [model_params[i]["base_gpu"] for i in range(num_stages)]
    batches = [1] * num_stages

    if print_table:
        print(f"pipeline={pipeline_path}  stages={names}  SLO={slo}")
        print(f"LATENCY_STEP={opt.LATENCY_STEP}  DEVICE_MEMORY={opt.DEVICE_MEMORY}")
        print(f"rate sweep: {RATE_START}..{RATE_STOP} step {RATE_STEP} (same rate all stages)")
        print(f"initial replicas={replicas} gpu={gpus} batch={batches} queues={queues}")
        for name, budgets in static_policies.items():
            print(f"  static[{name}] = {fmt_budgets(budgets)}")
        print()

        header = (
            f"{'rate':>5} {'DP_cost':>8} {'eq_cost':>8} {'prop_cost':>9} "
            f"{'DP_ms':>7} {'eq_ms':>7} {'prop_ms':>8} "
            f"{'DP_budgets':<16} {'prop_budgets':<16}"
        )
        print(header)
        print("-" * len(header))

    rates_to_try = list(range(RATE_START, RATE_STOP + 1, RATE_STEP))
    if rates_to_try[-1] != RATE_STOP:
        rates_to_try.append(RATE_STOP)

    plot_rates = []
    plot_dp, plot_eq, plot_prop = [], [], []

    for rate in rates_to_try:
        rates = [rate] * num_stages
        state0 = make_state(model_params, replicas, gpus, batches)
        prop_budgets = static_policies["proportional"]

        t0 = time.perf_counter()
        dp_state, dp_budgets = upscaler_with_budgets(
            rates, queues, copy.deepcopy(state0), model_params, {"SLO": slo}
        )
        dp_ms = (time.perf_counter() - t0) * 1000.0
        dp_cost = total_cost(dp_state, model_params) if dp_state is not None else None

        t0 = time.perf_counter()
        eq_raw = opt.vcg_upscaler(
            rates, queues, copy.deepcopy(state0), model_params, static_policies["equal"]
        )
        eq_ms = (time.perf_counter() - t0) * 1000.0
        eq_state = resolve_state(eq_raw, state0)
        eq_cost = total_cost(eq_state, model_params)

        t0 = time.perf_counter()
        prop_raw = opt.vcg_upscaler(
            rates, queues, copy.deepcopy(state0), model_params, prop_budgets
        )
        prop_ms = (time.perf_counter() - t0) * 1000.0
        prop_state = resolve_state(prop_raw, state0)
        prop_cost = total_cost(prop_state, model_params)

        if print_table:
            print(
                f"{rate:>5} {fmt_cost(dp_cost):>8} {fmt_cost(eq_cost):>8} {fmt_cost(prop_cost):>9} "
                f"{dp_ms:7.1f} {eq_ms:7.1f} {prop_ms:8.1f} "
                f"{fmt_budgets(dp_budgets):<16} {fmt_budgets(prop_budgets):<16}"
            )

        plot_rates.append(rate)
        plot_dp.append(dp_cost)
        plot_eq.append(eq_cost)
        plot_prop.append(prop_cost)

    return {
        "slo": slo,
        "rates": plot_rates,
        "dp": plot_dp,
        "eq": plot_eq,
        "prop": plot_prop,
    }


def plot_costs_multi_slo(results: List[dict], out_path: Path) -> None:
    # Match figures/figure.py palette.
    colors = {
        "DP": "#2c7bb6",           # paper_name / PRISM
        "Equal": "#fdae61",        # FA2
        "Proportional": "#41b6c4", # VCG+
    }
    saeed_thickness = 1.5

    def _finite(xs):
        return [x if x is not None else float("nan") for x in xs]

    n = len(results)
    plt.rcParams["figure.figsize"] = canvas_size * 2, 2.5
    fig, axes = plt.subplots(1, n, sharey=True)
    if n == 1:
        axes = [axes]

    legend_handles = None
    for ax, result in zip(axes, results):
        rates = result["rates"]
        line_dp, = ax.plot(
            rates,
            _finite(result["dp"]),
            color=colors["DP"],
            linewidth=saeed_thickness,
            marker="o",
            markersize=5,
            label="DP",
        )
        line_eq, = ax.plot(
            rates,
            _finite(result["eq"]),
            color=colors["Equal"],
            linewidth=saeed_thickness,
            marker="s",
            markersize=5,
            label="Equal",
        )
        line_prop, = ax.plot(
            rates,
            _finite(result["prop"]),
            color=colors["Proportional"],
            linewidth=saeed_thickness,
            marker="^",
            markersize=5,
            label="Proportional",
        )
        if legend_handles is None:
            legend_handles = [line_dp, line_eq, line_prop]

        ax.set_title(f"SLO = {result['slo']} ms")
        ax.set_xlabel("Rate (RPS)")
        ax.grid()
        ax.set_xlim([min(rates), max(rates)])

    axes[0].set_ylabel("Cost (cu)")
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
        fancybox=True,
        shadow=True,
        ncol=3,
        columnspacing=2,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600, format="pdf", pad_inches=0.1, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote plot: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        type=Path,
        default=_HERE.parent / "experiment_params" / "video.json",
        help="Path to pipeline experiment JSON",
    )
    parser.add_argument(
        "--slo",
        type=int,
        default=None,
        help="If set, run only this SLO and skip the combined 100/300/600 figure",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Output PDF path (default: figures/microeval_dp_vs_static_slos.pdf)",
    )
    parser.add_argument(
        "--quiet-tables",
        action="store_true",
        help="Skip printing per-SLO tables",
    )
    args = parser.parse_args()
    pipeline = args.pipeline.resolve()

    if args.slo is not None:
        result = run(pipeline, slo_override=args.slo, print_table=not args.quiet_tables)
        out = (
            args.plot.resolve()
            if args.plot is not None
            else _HERE.parent / "figures" / f"microeval_dp_vs_static_slo{args.slo}.pdf"
        )
        plot_costs_multi_slo([result], out)
        return

    slos = [100, 300, 600]
    results = []
    for slo in slos:
        if not args.quiet_tables:
            print()
        results.append(run(pipeline, slo_override=slo, print_table=not args.quiet_tables))

    out = (
        args.plot.resolve()
        if args.plot is not None
        else _HERE.parent / "figures" / "microeval_dp_vs_static_slos.pdf"
    )
    plot_costs_multi_slo(results, out)


if __name__ == "__main__":
    main()
