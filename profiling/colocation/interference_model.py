import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

COLOC_DIR = Path(__file__).resolve().parent
ROOT = COLOC_DIR.parents[1]
sys.path.insert(0, str(ROOT))

from profiling.demand import DEFAULT_COEFFICIENTS, CoefficientTable  # noqa: E402

RESULT_FILES = ("results_v2.json", )
# NVIDIA RTX 4070 Ti SUPER — peak specs for feature normalization
GPU_MEM_BW = 672.0   # GB/s
GPU_TFLOPS = 44.1
GPU_SM = 100.0       # MPS percentage scale (unchanged)
BYTES_PER_GB = 1e9
FLOPS_PER_TFLOP = 1e12

FEATURE_NAMES = [
    "total_b", "total_f", "f_share", "b_share", "pct_self", "pct_cot",
]

_EPS = 1e-12

HOLDOUT_MODELS = (
    "yolov8s",
    "resnet34",
    # "qwen2.5-1.5B-Instruct-decode",
    "qwen2.5-1.5B-Instruct-prefill",
)


@dataclass
class Workload:
    model: str
    batch: int
    pct: float
    seq: int
    out: int
    wid: str = ""
    q: float = 0.0  # logical DRAM bytes per inference (GB)
    b: float = 0.0  # q / L (GB/s)
    f: float = 0.0
    L: float = 0.0


@dataclass
class Sample:
    group: str
    target_id: str
    L: float
    hp: float
    obs_lat: float
    active: list[Workload] = field(default_factory=list)


# LLM decode steps are poor interference targets (high variance, memory-bound bursts).
# Keep them as cotenants only — never as training/eval victims.
EXCLUDE_TARGET_SUFFIXES = ("-decode",)


def _wkey(w: Workload) -> tuple:
    return (w.wid,) if w.wid else (w.model, w.batch, w.pct, w.seq, w.out)


def _parse_w(j: dict) -> Workload:
    return Workload(
        model=j["model"],
        batch=int(j.get("batch_size", 1)),
        pct=float(j.get("percentage", 0)),
        seq=int(j.get("seq_len", 0) or 0),
        out=int(j.get("output_len", 0) or j.get("steps", 0) or 0),
        wid=str(j.get("workload_id", "")),
    )


def _baseline_key(w: Workload) -> tuple:
    return (w.model, w.batch, w.pct, w.seq, w.out)


def load_baselines(paths: list[Path]) -> dict[tuple, float]:
    baselines: dict[tuple, float] = {}
    for path in paths:
        for exp in json.loads(path.read_text()):
            wls = exp.get("workloads", [])
            if len(wls) != 1:
                continue
            w = _parse_w(wls[0])
            lat = float(wls[0].get("latency", 0))
            if lat > 0:
                baselines.setdefault(_baseline_key(w), lat)
    return baselines


def _fill_demand(w: Workload, coeffs: CoefficientTable, baselines: dict) -> bool:
    feat = coeffs.get(w.model, w.batch, w.seq, w.out)
    if not feat:
        return False
    L = baselines.get(_baseline_key(w))
    if not L or L <= 0:
        return False
    w.L = L
    w.q = feat["bytes"] / BYTES_PER_GB
    w.b = w.q / L
    w.f = feat["flops"] / FLOPS_PER_TFLOP / L
    return True


def load_samples(coeffs: CoefficientTable, paths: list[Path]) -> list[Sample]:
    baselines = load_baselines(paths)
    samples: list[Sample] = []

    for path in paths:
        for exp in json.loads(path.read_text()):
            group = exp.get("group", "")
            if group == "baseline":
                continue

            tagged: list[tuple[Workload, float]] = []
            for wj in exp.get("workloads", []):
                lat = float(wj.get("latency", 0))
                if lat <= 0:
                    continue
                w = _parse_w(wj)
                if not _fill_demand(w, coeffs, baselines):
                    continue
                tagged.append((w, lat))

            if len(tagged) < 2:
                continue

            active = [w for w, _ in tagged]
            by_cfg: dict[tuple, list[tuple[Workload, float]]] = defaultdict(list)
            for w, lat in tagged:
                by_cfg[_wkey(w)].append((w, lat))

            for runs in by_cfg.values():
                rep, _ = runs[0]
                hp = float(np.median([lat / rep.L - 1.0 for _, lat in runs]))
                obs = float(np.median([lat for _, lat in runs]))
                samples.append(
                    Sample(
                        group=group,
                        target_id=rep.wid,
                        L=rep.L,
                        hp=max(0.0, hp),
                        obs_lat=obs,
                        active=active,
                    )
                )
    return samples


def _target(sample: Sample) -> Workload:
    if sample.target_id:
        for w in sample.active:
            if w.wid == sample.target_id:
                return w
    return sample.active[0]


def _is_excluded_target(sample: Sample) -> bool:
    model = _target(sample).model
    return any(model.endswith(suffix) for suffix in EXCLUDE_TARGET_SUFFIXES)


def _is_holdout(sample: Sample) -> bool:
    return _target(sample).model in HOLDOUT_MODELS


def split_train_holdout(samples: list[Sample]) -> tuple[list[Sample], list[Sample]]:
    train, holdout = [], []
    for s in samples:
        if _is_excluded_target(s):
            continue
        (holdout if _is_holdout(s) else train).append(s)
    return train, holdout


def _cotenants(target: Workload, active: list[Workload]) -> list[Workload]:
    tk = _wkey(target)
    return [w for w in active if _wkey(w) != tk]


def feature_vector(sample: Sample) -> np.ndarray:
    t = _target(sample)
    cot = _cotenants(t, sample.active)
    active = [t, *cot]
    total_b = sum(w.b for w in active)
    total_f = sum(w.f for w in active)
    return np.array([
        total_b / GPU_MEM_BW,
        total_f / GPU_TFLOPS,
        t.f / max(total_f, _EPS),
        t.b / max(total_b, _EPS),
        t.pct / GPU_SM,
        sum(w.pct for w in cot) / GPU_SM,
    ], dtype=float)


def predict_hp(rf: RandomForestRegressor, x: np.ndarray) -> float:
    return float(max(0.0, rf.predict(x.reshape(1, -1))[0]))


def latency_mape(samples: list[Sample], rf: RandomForestRegressor) -> float:
    errs = []
    for s in samples:
        x = feature_vector(s)
        pred = s.L * (1.0 + predict_hp(rf, x))
        errs.append(abs(pred - s.obs_lat) / s.obs_lat)
    return 100.0 * float(np.mean(errs)) if errs else 0.0


def eval_holdout(samples: list[Sample], rf: RandomForestRegressor) -> dict:
    """Latency error on holdout targets: one entry per config, plus averages."""
    if not samples:
        return {"n": 0, "latency_mape_pct": 0.0, "by_model": {}, "by_config": []}

    by_model: dict[str, list[float]] = defaultdict(list)
    by_config: list[dict] = []

    for s in samples:
        t = _target(s)
        x = feature_vector(s)
        hp_pred = predict_hp(rf, x)
        pred_lat = s.L * (1.0 + hp_pred)
        ape = abs(pred_lat - s.obs_lat) / s.obs_lat
        by_model[t.model].append(ape)
        by_config.append({
            "group": s.group,
            "model": t.model,
            "pct": t.pct,
            "batch": t.batch,
            "obs_lat": s.obs_lat,
            "pred_lat": pred_lat,
            "hp_obs": s.hp,
            "hp_pred": hp_pred,
            "latency_ape_pct": 100.0 * ape,
        })

    by_config.sort(key=lambda r: (r["model"], r["group"], r["pct"], r["batch"]))
    all_ape = [r["latency_ape_pct"] for r in by_config]
    return {
        "n": len(by_config),
        "latency_mape_pct": float(np.mean(all_ape)),
        "by_model": {
            model: {"n": len(errs), "latency_mape_pct": 100.0 * float(np.mean(errs))}
            for model, errs in sorted(by_model.items())
        },
        "by_config": by_config,
    }


def main() -> None:
    coeff_path = COLOC_DIR / "coefficients.json"
    if not coeff_path.exists():
        sys.exit(f"missing {coeff_path} — run: cd profiling/features && python3 collect_all.py")

    paths = [COLOC_DIR / name for name in RESULT_FILES if (COLOC_DIR / name).exists()]
    if not paths:
        sys.exit(f"no result files in {COLOC_DIR}")

    coeffs = CoefficientTable(coeff_path)
    samples = load_samples(coeffs, paths)
    if not samples:
        sys.exit("no training samples (need colocation runs + matching baselines/coefficients)")

    n_excluded = sum(1 for s in samples if _is_excluded_target(s))
    train, holdout = split_train_holdout(samples)
    if not train:
        sys.exit("no training samples after excluding HOLDOUT_MODELS and EXCLUDE_TARGET_SUFFIXES")

    X = np.vstack([feature_vector(s) for s in train])
    y = [s.hp for s in train]

    rf = RandomForestRegressor(n_estimators=100, oob_score=True, random_state=0, n_jobs=-1)
    rf.fit(X, y)

    train_mape = latency_mape(train, rf)
    holdout_eval = eval_holdout(holdout, rf)

    print(f"samples: {len(train)} train + {len(holdout)} holdout = {len(train) + len(holdout)} "
          f"({n_excluded} decode-target excluded)")
    print(f"holdout models: {', '.join(HOLDOUT_MODELS)}")
    print(f"train latency MAPE: {train_mape:.1f}%")
    print(f"OOB R² (hp): {rf.oob_score_:.3f}")
    if holdout:
        print(f"\nholdout eval ({holdout_eval['n']} configs):")
        for row in holdout_eval["by_config"]:
            print(
                f"  {row['group']:32} {row['model']}@{row['pct']}%/b{row['batch']}  "
                f"obs={row['obs_lat']:.4f}s pred={row['pred_lat']:.4f}s  "
                f"ape={row['latency_ape_pct']:.1f}%"
            )
        print(f"\nholdout latency MAPE (mean): {holdout_eval['latency_mape_pct']:.1f}%")
        for model, stats in holdout_eval["by_model"].items():
            print(f"  {model} mean: {stats['latency_mape_pct']:.1f}%  (n={stats['n']})")
    else:
        print("holdout: no samples (no colocation runs with holdout targets)")

    model_path = COLOC_DIR / "interference-model.joblib"
    meta_path = COLOC_DIR / "interference-model.json"
    joblib.dump({"model": rf, "feature_names": FEATURE_NAMES}, model_path)
    meta_path.write_text(json.dumps({
        "feature_names": FEATURE_NAMES,
        "holdout_models": list(HOLDOUT_MODELS),
        "n_train_samples": len(train),
        "n_holdout_samples": len(holdout),
        "train_latency_mape_pct": train_mape,
        "holdout_eval": holdout_eval,
        "oob_score_hp": float(rf.oob_score_),
    }, indent=2))
    print(f"wrote {model_path}")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
