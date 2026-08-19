"""
Latency measurement (profiling/colocation/models/*):
  Matches production model_server GPU worker — CPU preprocessing and H2D are untimed;
  only the GPU forward pass is timed (see models/_mps.py gpu_timed).

Usage (GPU node, MPS daemon active):
    python download_models.py     # once, populate pipelines/model_store
    python collect.py
    python collect.py --skip-existing
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

from registry import REGISTRY, llm_extras, sd_extras

COLOCATION_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = COLOCATION_DIR / "results_v2.json"

# --------------------------------------------------------------------------- #
# Sweep constants
# --------------------------------------------------------------------------- #
PCTS = list(range(10, 100, 10))  # 10 … 90
BATCHES = [1, 2, 4, 8, 16]
LLM_SEQS = [64, 128, 256]
DECODE_OUTS = [8, 16]
SD_STEPS = 4

# Vision / SD
SD = "stable-diffusion-v1-5"
R18, R34, R50, R152 = "resnet18", "resnet34", "resnet50", "resnet152"
V16, V19 = "vgg16", "vgg19"
MOB = "mobilenet_v3_small"
YOLO = "yolov8s"
YOLOM = "yolov8m"

TRAIN_VISION = (R18, R50, R152, V16, V19, MOB, YOLOM)
ALL_VISION = TRAIN_VISION + (YOLO, R34)
HOLDOUT_VISION = (YOLO, R34)

# LLM phase registry names
QWEN_PREFILL = "qwen2.5-1.5B-Instruct-prefill"
QWEN_DECODE = "qwen2.5-1.5B-Instruct-decode"
MOE_PREFILL = "OLMoE-1B-7B-0924-prefill"
MOE_DECODE = "OLMoE-1B-7B-0924-decode"
S135_PREFILL = "SmolLM2-135M-prefill"
S135_DECODE = "SmolLM2-135M-decode"
S360_PREFILL = "SmolLM2-360M-prefill"
S360_DECODE = "SmolLM2-360M-decode"

ALL_PREFILL = (QWEN_PREFILL, MOE_PREFILL, S135_PREFILL, S360_PREFILL)
ALL_DECODE = (QWEN_DECODE, MOE_DECODE, S135_DECODE, S360_DECODE)
TRAIN_PREFILL = (MOE_PREFILL, S135_PREFILL, S360_PREFILL)
TRAIN_DECODE = (QWEN_DECODE, MOE_DECODE, S135_DECODE, S360_DECODE)
HOLDOUT_PREFILL = (QWEN_PREFILL,)

LLM_PD_FAMILIES = (
    ("qwen25", QWEN_PREFILL, QWEN_DECODE),
    ("sm360", S360_PREFILL, S360_DECODE),
    ("sm135", S135_PREFILL, S135_DECODE),
    # OLMoE omitted: each MPS client loads the full ~14GB weights; prefill+decode
    # pairs need ~28GB and do not fit on a 16GB GPU alongside other workloads.
)

LOO_HARD_VISION = (YOLOM, R50, R152)
LOO_HARD_PREFILL = (MOE_PREFILL,)
LOO_HARD_ALL = LOO_HARD_VISION + LOO_HARD_PREFILL

# OLMoE loads ~14GB per MPS client; never colocate with another LLM on 16GB GPUs.
OLMOE_MODELS = frozenset({MOE_PREFILL, MOE_DECODE})


def _is_llm(model: str) -> bool:
    return model.endswith("-prefill") or model.endswith("-decode")


def _olmoe_colocation_ok(workloads: list[dict]) -> bool:
    models = [w["model"] for w in workloads]
    if not any(m in OLMOE_MODELS for m in models):
        return True
    return sum(1 for m in models if _is_llm(m)) <= 1


# Cotenant archetypes: (model, batch, tag) — f_cot / b_cot diversity
COT_LIGHT = (MOB, 8, "mob")
COT_BALANCED = (R50, 1, "r50")
COT_HEAVY = (R152, 1, "r152")
COT_DETECT = (YOLOM, 1, "yolom")
COT_ARCHETYPES = (COT_LIGHT, COT_BALANCED, COT_HEAVY, COT_DETECT)


# --------------------------------------------------------------------------- #
# Workload builders
# --------------------------------------------------------------------------- #
def W(model: str, pct: float, batch: int = 1, **extra) -> dict:
    if model.endswith("-prefill") or model.endswith("-decode"):
        extra = {**llm_extras(model), **extra}
    if model.startswith("stable-diffusion"):
        steps = extra.pop("steps", SD_STEPS)
        extra = {**sd_extras(steps), **extra}
    return {"model": model, "percentage": pct, "batch_size": batch, **extra}


def LP(seq: int = 64) -> dict:
    return {"seq_len": seq, "output_len": 0}


def LD(seq: int = 64, out: int = 16) -> dict:
    return {"seq_len": seq, "output_len": out}


def sd(steps: int = SD_STEPS) -> dict:
    return sd_extras(steps)


def _pct_ok(*pcts: float) -> bool:
    return sum(pcts) <= 100 + 1e-6 and all(p in PCTS for p in pcts)


def _add(coloc: list, group: str, workloads: list[dict]) -> None:
    total = sum(float(w["percentage"]) for w in workloads)
    if total > 100 + 1e-6:
        return
    if not _olmoe_colocation_ok(workloads):
        return
    coloc.append((group, workloads))


def _dedupe(coloc: list[tuple[str, list[dict]]]) -> list[tuple[str, list[dict]]]:
    seen: set[tuple] = set()
    out: list[tuple[str, list[dict]]] = []
    for group, wls in coloc:
        key = (
            group,
            tuple(
                (
                    w["model"],
                    w["percentage"],
                    w["batch_size"],
                    w.get("seq_len"),
                    w.get("output_len"),
                    w.get("steps"),
                )
                for w in wls
            ),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append((group, wls))
    return out


# --------------------------------------------------------------------------- #
# Sweep blocks
# --------------------------------------------------------------------------- #
def _pct_self_sweeps(coloc: list) -> None:
    """Fix cotenant pct/batch/model; sweep victim pct (pct_self axis)."""
    cot_pct = 30
    victim_pcts = [p for p in PCTS if p + cot_pct <= 100]

    for vp in victim_pcts:
        for victim in ALL_VISION:
            _add(
                coloc,
                f"pct_self_{victim}_p{vp}_mob",
                [W(victim, vp, 1), W(MOB, cot_pct, 8)],
            )
        for pre in ALL_PREFILL:
            _add(
                coloc,
                f"pct_self_{pre}_p{vp}_mob",
                [W(pre, vp, 1, **LP()), W(MOB, cot_pct, 8)],
            )
        for dec in ALL_DECODE:
            _add(
                coloc,
                f"pct_self_{dec}_p{vp}_r50",
                [W(dec, vp, 1, **LD()), W(R50, cot_pct, 1)],
            )

    # Second cot archetype for holdout + heavy-compute anchor (f_cot diversity)
    for cot_m, cot_b, cot_tag in (COT_HEAVY, COT_DETECT):
        for vp in victim_pcts:
            for victim in HOLDOUT_VISION + HOLDOUT_PREFILL:
                _add(
                    coloc,
                    f"pct_self_{victim}_p{vp}_{cot_tag}",
                    [W(victim, vp, 1), W(cot_m, cot_pct, cot_b)],
                )
            for pre in TRAIN_PREFILL:
                _add(
                    coloc,
                    f"pct_self_{pre}_p{vp}_{cot_tag}",
                    [W(pre, vp, 1, **LP()), W(cot_m, cot_pct, cot_b)],
                )


def _pct_cot_sweeps(coloc: list) -> None:
    """Fix victim pct/batch; sweep cotenant pct (pct_cot axis)."""
    victim_pct = 40
    cot_pcts = [p for p in PCTS if victim_pct + p <= 100]
    for cp in cot_pcts:
        for victim in ALL_VISION:
            _add(
                coloc,
                f"pct_cot_{victim}_c{cp}_mob",
                [W(victim, victim_pct, 1), W(MOB, cp, 8)],
            )
        for pre in ALL_PREFILL:
            _add(
                coloc,
                f"pct_cot_{pre}_c{cp}_r50",
                [W(pre, victim_pct, 1, **LP()), W(R50, cp, 1)],
            )
        for dec in TRAIN_DECODE + (QWEN_DECODE,):
            _add(
                coloc,
                f"pct_cot_{dec}_c{cp}_r152",
                [W(dec, victim_pct, 1, **LD()), W(R152, cp, 1)],
            )


def _b_self_sweeps(coloc: list) -> None:
    """Fix pct split; sweep victim batch (b_self axis)."""
    vp, cp = 40, 40
    for vb in BATCHES:
        for victim in TRAIN_VISION + HOLDOUT_VISION:
            _add(
                coloc,
                f"b_self_{victim}_b{vb}",
                [W(victim, vp, vb), W(MOB, cp, 8)],
            )
        for pre in ALL_PREFILL:
            _add(
                coloc,
                f"b_self_{pre}_b{vb}",
                [W(pre, vp, vb, **LP()), W(R50, cp, 1)],
            )
        for dec in ALL_DECODE:
            _add(
                coloc,
                f"b_self_{dec}_b{vb}",
                [W(dec, vp, vb, **LD()), W(R152, cp, 1)],
            )


def _b_cot_sweeps(coloc: list) -> None:
    """Fix victim; sweep cotenant batch (b_cot axis)."""
    vp, cp = 40, 40
    for cb in BATCHES:
        for victim in TRAIN_VISION + HOLDOUT_VISION:
            _add(
                coloc,
                f"b_cot_{victim}_cb{cb}",
                [W(victim, vp, 1), W(MOB, cp, cb)],
            )
        for pre in ALL_PREFILL:
            _add(
                coloc,
                f"b_cot_{pre}_cb{cb}",
                [W(pre, vp, 1, **LP()), W(MOB, cp, cb)],
            )
        for dec in ALL_DECODE:
            _add(
                coloc,
                f"b_cot_{dec}_cb{cb}",
                [W(dec, vp, 1, **LD()), W(R18, cp, cb)],
            )


def _f_diversity_pairs(coloc: list) -> None:
    """Curated cross-family pairs — f_self/f_cot and m_i/c_i diversity."""
    # (model_a, pct_a, batch_a, extra_a, model_b, pct_b, batch_b, extra_b)
    curated = [
        (R18, 50, 1, {}, MOB, 50, 8, {}),
        (R50, 40, 1, {}, R152, 40, 1, {}),
        (R152, 30, 1, {}, V16, 30, 1, {}),
        (V19, 50, 1, {}, MOB, 50, 8, {}),
        (YOLOM, 40, 1, {}, R50, 40, 1, {}),
        (YOLO, 50, 1, {}, R34, 50, 1, {}),
        (R34, 40, 4, {}, R18, 40, 1, {}),
        (MOB, 60, 8, {}, R152, 30, 1, {}),
        (QWEN_DECODE, 40, 1, LD(), R50, 40, 1, {}),
        (QWEN_DECODE, 50, 8, LD(), MOB, 50, 8, {}),
        (MOE_DECODE, 40, 1, LD(), R152, 40, 1, {}),
        (MOE_PREFILL, 50, 1, LP(), MOB, 50, 8, {}),
        (S360_PREFILL, 40, 1, LP(), R18, 40, 4, {}),
        (S135_DECODE, 40, 8, LD(), YOLOM, 40, 1, {}),
        (QWEN_PREFILL, 50, 1, LP(), R34, 50, 1, {}),
        (S360_DECODE, 40, 16, LD(), V16, 40, 1, {}),
        (R18, 30, 4, {}, YOLO, 30, 1, {}),
        (R50, 30, 1, {}, R34, 30, 4, {}),
        (V16, 40, 1, {}, V19, 40, 1, {}),
        (MOE_DECODE, 30, 8, LD(128, 16), R50, 30, 1, {}),
        (S135_PREFILL, 40, 1, LP(128), MOB, 40, 8, {}),
        (QWEN_DECODE, 30, 16, LD(), R18, 30, 4, {}),
    ]
    for i, (a, pa, ba, ea, b, pb, bb, eb) in enumerate(curated):
        _add(coloc, f"pair_cur_{i}", [W(a, pa, ba, **ea), W(b, pb, bb, **eb)])


def _dup_batch_pairs(coloc: list) -> None:
    """Same model, different batch — b_self diversity at fixed pct."""
    specs = [
        (R18, 30, 1, 16),
        (R50, 30, 1, 8),
        (R152, 25, 1, 4),
        (V16, 30, 1, 4),
        (MOB, 30, 1, 8),
        (YOLOM, 30, 1, 4),
        (YOLO, 30, 1, 4),
        (R34, 30, 1, 4),
    ]
    for model, pct, b1, b2 in specs:
        half = pct // 2
        if half not in PCTS:
            continue
        _add(coloc, f"dup_{model}_b{b1}_b{b2}", [W(model, half, b1), W(model, half, b2)])


def _llm_seq_sweeps(coloc: list) -> None:
    """LLM seq/out grid with fixed vision cotenant."""
    for seq in LLM_SEQS:
        for pre in ALL_PREFILL:
            for cot_m, cot_b, cot_tag in (COT_LIGHT, COT_BALANCED):
                _add(
                    coloc,
                    f"llm_pre_{pre}_s{seq}_{cot_tag}",
                    [W(pre, 40, 1, **LP(seq)), W(cot_m, 40, cot_b)],
                )
        for out in DECODE_OUTS:
            for dec in ALL_DECODE:
                for cot_m, cot_b, cot_tag in (COT_BALANCED, COT_HEAVY):
                    _add(
                        coloc,
                        f"llm_dec_{dec}_s{seq}_o{out}_{cot_tag}",
                        [W(dec, 40, 1, **LD(seq, out)), W(cot_m, 40, cot_b)],
                    )


def _pd_sweeps(coloc: list) -> None:
    """Prefill + decode colocated (PD disaggregation on one GPU)."""
    batch_pairs = [(1, 1), (1, 8), (2, 8), (4, 16), (8, 16)]
    pct_pairs = [(30, 30), (40, 20), (20, 40), (50, 50)]
    for tag, pre, dec in LLM_PD_FAMILIES:
        for pre_b, dec_b in batch_pairs:
            for pre_p, dec_p in pct_pairs:
                if not _pct_ok(pre_p, dec_p):
                    continue
                _add(
                    coloc,
                    f"pd_{tag}_b{pre_b}x{dec_b}_p{pre_p}_{dec_p}",
                    [
                        W(pre, pre_p, pre_b, **LP()),
                        W(dec, dec_p, dec_b, **LD()),
                    ],
                )
        for seq in LLM_SEQS:
            _add(
                coloc,
                f"pd_{tag}_s{seq}_p40_20",
                [
                    W(pre, 40, 1, **LP(seq)),
                    W(dec, 20, 8, **LD(seq, 16)),
                ],
            )


def _pd_vision_trios(coloc: list) -> None:
    """PD + one vision cotenant."""
    vision_partners = [
        (MOB, 8, "mob"),
        (R50, 1, "r50"),
        (R18, 4, "r18"),
        (YOLOM, 1, "yolom"),
        (YOLO, 1, "yolo"),
        (R34, 1, "r34"),
    ]
    for tag, pre, dec in LLM_PD_FAMILIES:
        for pre_b, dec_b in [(1, 8), (2, 16), (4, 16)]:
            for vis, vb, vtag in vision_partners[:4]:
                _add(
                    coloc,
                    f"pd3_{tag}_b{pre_b}x{dec_b}_{vtag}",
                    [
                        W(pre, 25, pre_b, **LP()),
                        W(dec, 25, dec_b, **LD()),
                        W(vis, 25, vb),
                    ],
                )
        # Holdout vision partners for qwen25 family only
        for vis, vb, vtag in vision_partners[4:]:
            _add(
                coloc,
                f"pd3_qwen25_hold_{vtag}",
                [
                    W(QWEN_PREFILL, 25, 1, **LP()),
                    W(QWEN_DECODE, 25, 8, **LD()),
                    W(vis, 25, vb),
                ],
            )


def _three_way_mixes(coloc: list) -> None:
    """Victim + two cotenants — asymmetric pct and batch."""
    layouts = [
        (40, 30, 30),
        (30, 40, 30),
        (30, 30, 40),
        (50, 25, 25),
        (20, 40, 40),
    ]
    triples = [
        (R50, {}, MOB, 8, R152, 1),
        (R18, {}, YOLOM, 1, V16, 1),
        (QWEN_DECODE, LD(), R50, 1, MOB, 8),
        (S360_PREFILL, LP(), R18, 4, V19, 1),
        (MOE_DECODE, LD(), R152, 1, YOLOM, 1),
        (YOLO, {}, R34, 1, MOB, 8),
        (R34, {}, R50, 1, V16, 1),
        (QWEN_PREFILL, LP(), R34, 1, MOB, 8),
    ]
    for i, (a, ae, b, bb, c, cb) in enumerate(triples):
        for p1, p2, p3 in layouts:
            if not _pct_ok(p1, p2, p3):
                continue
            _add(
                coloc,
                f"trio_{i}_p{p1}_{p2}_{p3}",
                [
                    W(a, p1, 1, **ae),
                    W(b, p2, bb),
                    W(c, p3, cb),
                ],
            )


def _four_way_mixes(coloc: list) -> None:
    """PD + vision, or 4 diverse CNN/LLM clients."""
    for tag, pre, dec in LLM_PD_FAMILIES:
        for vis, vb in [(MOB, 8), (R50, 1), (R18, 4), (YOLOM, 1)]:
            _add(
                coloc,
                f"quad_pd_{tag}_{vis}",
                [
                    W(pre, 20, 2, **LP()),
                    W(dec, 20, 8, **LD()),
                    W(vis, 20, vb),
                    W(R152, 20, 1),
                ],
            )
    quads = [
        [W(R18, 25, 1), W(R50, 25, 1), W(V16, 25, 1), W(V19, 25, 1)],
        [W(QWEN_DECODE, 25, 1, **LD()), W(S360_PREFILL, 25, 1, **LP()), W(MOB, 25, 8), W(YOLOM, 25, 1)],
        [W(MOE_PREFILL, 25, 1, **LP(128)), W(R50, 25, 1), W(R18, 25, 4), W(MOB, 25, 8)],
        [W(YOLO, 25, 1), W(R34, 25, 1), W(QWEN_PREFILL, 25, 1, **LP()), W(MOB, 25, 8)],
        [W(S135_DECODE, 25, 8, **LD()), W(S360_PREFILL, 25, 2, **LP()), W(R152, 25, 1), W(V16, 25, 1)],
    ]
    for i, wls in enumerate(quads):
        _add(coloc, f"quad_mix_{i}", wls)


def _five_way_mixes(coloc: list) -> None:
    """Five concurrent clients — stress aggregated pct_cot / f_cot."""
    quints = [
        ("quint_cnn_equal", [W(m, 10, 1) for m in (R18, R50, R152, V16, V19)]),
        (
            "quint_pd_qwen_vision",
            [
                W(QWEN_PREFILL, 14, 1, **LP()),
                W(QWEN_DECODE, 14, 1, **LD()),
                W(YOLOM, 14, 1),
                W(R34, 14, 1),
                W(MOB, 14, 8),
            ],
        ),
        (
            "quint_mixed_llm",
            [
                W(QWEN_DECODE, 15, 1, **LD()),
                W(S360_PREFILL, 15, 1, **LP()),
                W(S135_DECODE, 12, 8, **LD()),
                W(R50, 12, 1),
                W(MOB, 16, 8),
            ],
        ),
        (
            "quint_asym",
            [
                W(QWEN_PREFILL, 10, 1, **LP()),
                W(QWEN_DECODE, 10, 16, **LD()),
                W(YOLO, 15, 1),
                W(R152, 20, 1),
                W(MOB, 20, 8),
            ],
        ),
        (
            "quint_dual_prefill",
            [
                W(QWEN_PREFILL, 18, 1, **LP()),
                W(S135_PREFILL, 18, 1, **LP(128)),
                W(YOLO, 18, 1),
                W(R152, 18, 1),
                W(V16, 18, 1),
            ],
        ),
        (
            "quint_sd_llm",
            [
                W(SD, 22, 1, **sd()),
                W(QWEN_PREFILL, 10, 1, **LP()),
                W(QWEN_DECODE, 10, 8, **LD()),
                W(R50, 14, 1),
                W(R18, 14, 4),
            ],
        ),
    ]
    for name, wls in quints:
        _add(coloc, name, wls)


def _nway_same_model(coloc: list) -> None:
    """N replicas of same model — pct_cot as sum of equal shares."""
    for model in (R18, R50, R152, YOLOM, YOLO, R34, MOB):
        for n, pct_each in [(2, 50), (3, 30), (4, 20), (5, 10)]:
            if n * pct_each > 100:
                continue
            batch = 4 if model == MOB else 1
            _add(coloc, f"n{n}_{model}_p{pct_each}", [W(model, pct_each, batch) for _ in range(n)])


def _sd_experiments(coloc: list) -> None:
    """Stable Diffusion at steps=4; partners use pct multiples of 10."""
    for partner, pb, tag in [
        (MOB, 30, "mob"),
        (R18, 30, "r18"),
        (R50, 30, "r50"),
        (YOLOM, 30, "yolom"),
        (R34, 30, "r34"),
    ]:
        for sd_pct in (50, 60, 70):
            cot_pct = 100 - sd_pct
            if cot_pct not in PCTS:
                continue
            _add(coloc, f"sd_{tag}_p{sd_pct}", [W(SD, sd_pct, 1, **sd()), W(partner, cot_pct, pb)])
    for pre_p, dec_p in [(20, 20), (30, 20)]:
        if not _pct_ok(40, pre_p, dec_p):
            continue
        _add(
            coloc,
            f"sd_pd_qwen_p{pre_p}_{dec_p}",
            [
                W(SD, 40, 1, **sd()),
                W(QWEN_PREFILL, pre_p, 1, **LP()),
                W(QWEN_DECODE, dec_p, 8, **LD()),
            ],
        )
    _add(
        coloc,
        "sd_trio_vision",
        [W(SD, 50, 1, **sd()), W(MOB, 30, 8), W(R18, 20, 4)],
    )


def _vision_cross_batches(coloc: list) -> None:
    """Train vision pairs with mixed batch sizes."""
    for a, b in combinations(TRAIN_VISION[:5], 2):
        for pa, pb in [(40, 40), (50, 50)]:
            for ba, bb in [(1, 4), (1, 8)]:
                _add(coloc, f"cross_{a}_{b}_p{pa}_b{ba}x{bb}", [W(a, pa, ba), W(b, pb, bb)])


def _decode_prefill_cross(coloc: list) -> None:
    """Decode victim with prefill cotenant (cross-phase interference)."""
    for dec_b, pre_b in [(1, 2), (8, 2), (16, 4)]:
        for dp, pp in [(30, 30), (40, 20), (20, 40)]:
            if not _pct_ok(dp, pp):
                continue
            for tag, pre, dec in LLM_PD_FAMILIES:
                _add(
                    coloc,
                    f"dp_{tag}_b{dec_b}x{pre_b}_p{dp}_{pp}",
                    [
                        W(dec, dp, dec_b, **LD()),
                        W(pre, pp, pre_b, **LP()),
                    ],
                )


def _low_impact_multiway(coloc: list) -> None:
    """Light heterogeneous n=3–5 mixes at moderate total GPU pct.

    Fills the dataset gap behind n_cot: diverse multi-way configs where
    interference should stay low (vision-only or small-LLM + light vision).
    Avoids heavy cotenants (R152, YOLOM, large LLM @ high pct).
    """
    # (model, batch) — memory-light vision partners
    light = [
        (MOB, 8),
        (R18, 4),
        (R34, 1),
        (YOLO, 1),
        (V16, 1),
    ]
    triples = [
        (MOB, 8, R18, 4, R34, 1),
        (MOB, 8, R34, 1, YOLO, 1),
        (MOB, 8, R18, 4, V16, 1),
        (R18, 4, R34, 1, YOLO, 1),
    ]
    quads = [
        (MOB, 8, R18, 4, R34, 1, YOLO, 1),
        (MOB, 8, R18, 4, V16, 1, R34, 1),
        (MOB, 8, R34, 1, YOLO, 1, V16, 1),
        (R18, 4, R34, 1, YOLO, 1, V16, 1),
    ]

    layouts_3 = [(20, 20, 20), (10, 20, 30), (20, 30, 30)]
    layouts_4 = [
        (20, 20, 20, 20),
        (10, 10, 20, 20),
        (10, 20, 20, 30),
        (20, 10, 20, 30),
    ]
    layouts_5 = [
        (10, 10, 10, 10, 10),
        (10, 10, 10, 10, 20),
        (10, 10, 10, 20, 20),
    ]

    for i, (a, ab, b, bb, c, cb) in enumerate(triples):
        for p1, p2, p3 in layouts_3:
            if not _pct_ok(p1, p2, p3):
                continue
            _add(
                coloc,
                f"li3_{i}_p{p1}_{p2}_{p3}",
                [W(a, p1, ab), W(b, p2, bb), W(c, p3, cb)],
            )

    for i, (a, ab, b, bb, c, cb, d, db) in enumerate(quads):
        for p1, p2, p3, p4 in layouts_4:
            if not _pct_ok(p1, p2, p3, p4):
                continue
            _add(
                coloc,
                f"li4_{i}_p{p1}_{p2}_{p3}_{p4}",
                [W(a, p1, ab), W(b, p2, bb), W(c, p3, cb), W(d, p4, db)],
            )

    for p1, p2, p3, p4, p5 in layouts_5:
        if not _pct_ok(p1, p2, p3, p4, p5):
            continue
        _add(
            coloc,
            f"li5_vision_p{p1}_{p2}_{p3}_{p4}_{p5}",
            [W(m, p, b) for (m, b), p in zip(light, (p1, p2, p3, p4, p5))],
        )

    # Fixed total pct, vary n — same light models, increasing cotenant count.
    fix80 = [
        ("n2", [(MOB, 40, 8), (R18, 40, 4)]),
        ("n3", [(MOB, 30, 8), (R18, 30, 4), (R34, 20, 1)]),
        ("n4", [(MOB, 20, 8), (R18, 20, 4), (R34, 20, 1), (YOLO, 20, 1)]),
        ("n5", [(MOB, 20, 8), (R18, 20, 4), (R34, 10, 1), (YOLO, 10, 1), (V16, 20, 1)]),
    ]
    for tag, specs in fix80:
        wls = [W(m, p, b) for m, p, b in specs]
        if sum(w["percentage"] for w in wls) <= 100:
            _add(coloc, f"li_fix80_{tag}", wls)

    fix60 = [
        ("n3", [(MOB, 20, 8), (R18, 20, 4), (R34, 20, 1)]),
        ("n4", [(MOB, 10, 8), (R18, 10, 4), (R34, 20, 1), (YOLO, 20, 1)]),
        ("n5", [(MOB, 10, 8), (R18, 10, 4), (R34, 10, 1), (YOLO, 10, 1), (V16, 20, 1)]),
    ]
    for tag, specs in fix60:
        wls = [W(m, p, b) for m, p, b in specs]
        if sum(w["percentage"] for w in wls) <= 100:
            _add(coloc, f"li_fix60_{tag}", wls)

    # Holdout / LOO victim + three light vision cotenants.
    li_victims = HOLDOUT_VISION + HOLDOUT_PREFILL + LOO_HARD_VISION[:2]
    cot3_light = [
        (MOB, 8, {}),
        (R18, 4, {}),
        (R34, 1, {}),
    ]
    for victim in li_victims:
        extra = LP() if victim.endswith("-prefill") else {}
        for vp, p2, p3, p4 in [(20, 20, 20, 20), (10, 20, 20, 30), (10, 10, 20, 20)]:
            if not _pct_ok(vp, p2, p3, p4):
                continue
            (b, bb, be), (c, cb, ce), (d, db, de) = cot3_light
            _add(
                coloc,
                f"li_hold4_{victim}_p{vp}_{p2}_{p3}_{p4}",
                [
                    W(victim, vp, 1, **extra),
                    W(b, p2, bb, **be),
                    W(c, p3, cb, **ce),
                    W(d, p4, db, **de),
                ],
            )

    # Small LLM PD + two light vision @ ~60% total (extends low-hp quad_pd_sm* pattern).
    for tag, pre, dec in (("sm135", S135_PREFILL, S135_DECODE), ("sm360", S360_PREFILL, S360_DECODE)):
        for vis_a, vba, vtag_a, vis_b, vbb, vtag_b in [
            (MOB, 8, "mob", R18, 4, "r18"),
            (MOB, 8, "mob", R34, 1, "r34"),
            (R18, 4, "r18", R34, 1, "r34"),
        ]:
            for pre_p, dec_p, va_p, vb_p in [(15, 15, 15, 15), (10, 10, 20, 20)]:
                if not _pct_ok(pre_p, dec_p, va_p, vb_p):
                    continue
                vp = 100 - (pre_p + dec_p + va_p + vb_p)
                if vp not in PCTS or vp <= 0:
                    continue
                for victim in (YOLOM, YOLO, R34):
                    _add(
                        coloc,
                        f"li_pd4_{tag}_{victim}_{vtag_a}_{vtag_b}_p{pre_p}_{dec_p}_{va_p}_{vb_p}",
                        [
                            W(victim, vp, 1),
                            W(pre, pre_p, 1, **LP()),
                            W(dec, dec_p, 8, **LD()),
                            W(vis_a, va_p, vba),
                            W(vis_b, vb_p, vbb),
                        ],
                    )


def _six_way(coloc: list) -> None:
    """Six clients — maximum diversity stress test."""
    _add(
        coloc,
        "six_pd_vision",
        [
            W(QWEN_PREFILL, 12, 1, **LP()),
            W(QWEN_DECODE, 12, 8, **LD()),
            W(R50, 12, 1),
            W(R152, 12, 1),
            W(MOB, 12, 8),
            W(YOLOM, 12, 1),
        ],
    )
    _add(
        coloc,
        "six_cnn",
        [W(m, 10, 1) for m in (R18, R34, R50, R152, V16, V19)],
    )


def _multiway_holdout_focus(coloc: list) -> None:
    """3–5 way mixes with holdout victims (yolov8s, resnet34, qwen-prefill).

    Targets the 16.3% MAPE gap on 3+ way holdout configs vs 9.4% on pairs.
    """
    layouts_3 = [
        (40, 30, 30),
        (30, 40, 30),
        (30, 30, 40),
        (50, 25, 25),
        (20, 40, 40),
        (25, 35, 40),
    ]
    layouts_4 = [
        (25, 25, 25, 25),
        (20, 20, 30, 30),
        (30, 20, 20, 30),
        (15, 25, 30, 30),
    ]
    layouts_5 = [
        (20, 20, 20, 20, 20),
        (18, 18, 18, 18, 28),
        (10, 15, 20, 25, 30),
        (15, 15, 20, 25, 25),
    ]

    cot_triples = [
        (MOB, 8, {}, R152, 1, {}),
        (R50, 1, {}, YOLOM, 1, {}),
        (R152, 1, {}, MOB, 8, {}),
        (YOLOM, 1, {}, V16, 1, {}),
        (R18, 4, {}, R50, 1, {}),
        (S135_PREFILL, 1, LP(128), MOB, 8, {}),
    ]
    cot_quads = [
        (MOB, 8, {}, R50, 1, {}, R152, 1, {}),
        (R152, 1, {}, YOLOM, 1, {}, V16, 1, {}),
        (R50, 1, {}, R18, 4, {}, MOB, 8, {}),
        (S360_PREFILL, 1, LP(), R152, 1, {}, MOB, 8, {}),
    ]
    cot_quint = [
        (MOB, 8, {}, R50, 1, {}, R152, 1, {}, YOLOM, 1, {}),
        (R18, 4, {}, R50, 1, {}, V16, 1, {}, MOB, 8, {}),
    ]

    for victim in HOLDOUT_VISION:
        for i, (b, bb, be, c, cb, ce) in enumerate(cot_triples):
            for p1, p2, p3 in layouts_3:
                if not _pct_ok(p1, p2, p3):
                    continue
                _add(
                    coloc,
                    f"mwh3_{victim}_t{i}_p{p1}_{p2}_{p3}",
                    [W(victim, p1, 1), W(b, p2, bb, **be), W(c, p3, cb, **ce)],
                )
        for i, (b, bb, be, c, cb, ce, d, db, de) in enumerate(cot_quads):
            for p1, p2, p3, p4 in layouts_4:
                if not _pct_ok(p1, p2, p3, p4):
                    continue
                _add(
                    coloc,
                    f"mwh4_{victim}_q{i}_p{p1}_{p2}_{p3}_{p4}",
                    [
                        W(victim, p1, 1),
                        W(b, p2, bb, **be),
                        W(c, p3, cb, **ce),
                        W(d, p4, db, **de),
                    ],
                )
        for i, (b, bb, be, c, cb, ce, d, db, de, e, eb, ee) in enumerate(cot_quint):
            for p1, p2, p3, p4, p5 in layouts_5:
                if not _pct_ok(p1, p2, p3, p4, p5):
                    continue
                _add(
                    coloc,
                    f"mwh5_{victim}_q{i}_p{p1}_{p2}_{p3}_{p4}_{p5}",
                    [
                        W(victim, p1, 1),
                        W(b, p2, bb, **be),
                        W(c, p3, cb, **ce),
                        W(d, p4, db, **de),
                        W(e, p5, eb, **ee),
                    ],
                )

    for victim in HOLDOUT_PREFILL:
        for i, (b, bb, be, c, cb, ce) in enumerate(cot_triples):
            for p1, p2, p3 in layouts_3:
                if not _pct_ok(p1, p2, p3):
                    continue
                _add(
                    coloc,
                    f"mwh3_{victim}_t{i}_p{p1}_{p2}_{p3}",
                    [W(victim, p1, 1, **LP()), W(b, p2, bb, **be), W(c, p3, cb, **ce)],
                )
        for i, (b, bb, be, c, cb, ce, d, db, de) in enumerate(cot_quads):
            for p1, p2, p3, p4 in layouts_4:
                if not _pct_ok(p1, p2, p3, p4):
                    continue
                _add(
                    coloc,
                    f"mwh4_{victim}_q{i}_p{p1}_{p2}_{p3}_{p4}",
                    [
                        W(victim, p1, 1, **LP()),
                        W(b, p2, bb, **be),
                        W(c, p3, cb, **ce),
                        W(d, p4, db, **de),
                    ],
                )
        for i, (b, bb, be, c, cb, ce, d, db, de, e, eb, ee) in enumerate(cot_quint):
            for p1, p2, p3, p4, p5 in layouts_5:
                if not _pct_ok(p1, p2, p3, p4, p5):
                    continue
                _add(
                    coloc,
                    f"mwh5_{victim}_q{i}_p{p1}_{p2}_{p3}_{p4}_{p5}",
                    [
                        W(victim, p1, 1, **LP()),
                        W(b, p2, bb, **be),
                        W(c, p3, cb, **ce),
                        W(d, p4, db, **de),
                        W(e, p5, eb, **ee),
                    ],
                )


def _loo_hard_victim_focus(coloc: list) -> None:
    """Extra colocation coverage for LOO-hard families (yolov8m, resnet50/152, OLMoE-prefill).

    Pair grids plus 3–5 way mixes where these models are victims.
    """
    cot_pct = 30
    victim_pcts = [p for p in PCTS if p + cot_pct <= 100]

    for victim in LOO_HARD_VISION:
        for cot_m, cot_b, cot_tag in COT_ARCHETYPES:
            for vp in victim_pcts:
                _add(
                    coloc,
                    f"lh_pct_{victim}_p{vp}_{cot_tag}",
                    [W(victim, vp, 1), W(cot_m, cot_pct, cot_b)],
                )
        victim_pct = 40
        for cp in [p for p in PCTS if victim_pct + p <= 100]:
            for cot_m, cot_b, cot_tag in (COT_LIGHT, COT_HEAVY, COT_DETECT):
                _add(
                    coloc,
                    f"lh_pcot_{victim}_c{cp}_{cot_tag}",
                    [W(victim, victim_pct, 1), W(cot_m, cp, cot_b)],
                )
        for vb in BATCHES:
            _add(
                coloc,
                f"lh_bself_{victim}_b{vb}",
                [W(victim, 40, vb), W(MOB, 40, 8)],
            )
            _add(
                coloc,
                f"lh_bcot_{victim}_cb{vb}",
                [W(victim, 40, 1), W(R152, 40, vb)],
            )

    for victim in LOO_HARD_PREFILL:
        for cot_m, cot_b, cot_tag in COT_ARCHETYPES:
            for vp in victim_pcts:
                _add(
                    coloc,
                    f"lh_pct_{victim}_p{vp}_{cot_tag}",
                    [W(victim, vp, 1, **LP()), W(cot_m, cot_pct, cot_b)],
                )
        victim_pct = 40
        for cp in [p for p in PCTS if victim_pct + p <= 100]:
            for cot_m, cot_b, cot_tag in (COT_BALANCED, COT_HEAVY, COT_DETECT):
                _add(
                    coloc,
                    f"lh_pcot_{victim}_c{cp}_{cot_tag}",
                    [W(victim, victim_pct, 1, **LP()), W(cot_m, cp, cot_b)],
                )
        for vb in BATCHES:
            _add(
                coloc,
                f"lh_bself_{victim}_b{vb}",
                [W(victim, 40, vb, **LP()), W(R50, 40, 1)],
            )
            _add(
                coloc,
                f"lh_bcot_{victim}_cb{vb}",
                [W(victim, 40, 1, **LP()), W(MOB, 40, vb)],
            )

    layouts_3 = [(40, 30, 30), (30, 30, 40), (20, 40, 40), (25, 35, 40)]
    layouts_4 = [(25, 25, 25, 25), (20, 20, 30, 30)]
    layouts_5 = [(20, 20, 20, 20, 20), (15, 15, 20, 25, 25)]

    cot_triples_vision = [
        (MOB, 8, {}, R152, 1, {}),
        (R50, 1, {}, YOLOM, 1, {}),
        (YOLO, 1, {}, R34, 1, {}),
        (V16, 1, {}, MOB, 8, {}),
        (R18, 4, {}, R50, 1, {}),
        (R152, 1, {}, V16, 1, {}),
    ]
    cot_triples_mixed = cot_triples_vision + [
        (QWEN_PREFILL, 1, LP(), MOB, 8, {}),
        (S360_PREFILL, 1, LP(), R18, 4, {}),
    ]
    cot_quads = [
        (MOB, 8, {}, R50, 1, {}, R152, 1, {}),
        (YOLO, 1, {}, R34, 1, {}, MOB, 8, {}),
        (R18, 4, {}, V16, 1, {}, YOLOM, 1, {}),
    ]
    cot_quint = [
        (MOB, 8, {}, R50, 1, {}, R152, 1, {}, YOLOM, 1, {}),
    ]

    pair_cots_vision = [
        (MOB, 50, 8, {}),
        (R50, 40, 1, {}),
        (R152, 40, 1, {}),
        (YOLOM, 40, 1, {}),
        (YOLO, 40, 1, {}),
    ]
    pair_cots_mixed = pair_cots_vision + [
        (QWEN_PREFILL, 40, 1, LP()),
        (S135_PREFILL, 40, 1, LP(128)),
    ]

    for victim in LOO_HARD_VISION:
        cot_triples = cot_triples_mixed
        pair_cots = pair_cots_mixed
        extra: dict = {}
        _loo_hard_multiway(coloc, victim, extra, cot_triples, cot_quads, cot_quint, layouts_3, layouts_4, layouts_5)
        _loo_hard_pairs(coloc, victim, extra, pair_cots)

    for victim in LOO_HARD_PREFILL:
        extra = LP()
        _loo_hard_multiway(coloc, victim, extra, cot_triples_vision, cot_quads, cot_quint, layouts_3, layouts_4, layouts_5)
        _loo_hard_pairs(coloc, victim, extra, pair_cots_vision)


def _loo_hard_multiway(
    coloc: list,
    victim: str,
    extra: dict,
    cot_triples: list,
    cot_quads: list,
    cot_quint: list,
    layouts_3: list,
    layouts_4: list,
    layouts_5: list,
) -> None:
    for i, (b, bb, be, c, cb, ce) in enumerate(cot_triples):
        for p1, p2, p3 in layouts_3:
            if not _pct_ok(p1, p2, p3):
                continue
            _add(
                coloc,
                f"lh3_{victim}_t{i}_p{p1}_{p2}_{p3}",
                [W(victim, p1, 1, **extra), W(b, p2, bb, **be), W(c, p3, cb, **ce)],
            )
    for i, (b, bb, be, c, cb, ce, d, db, de) in enumerate(cot_quads):
        for p1, p2, p3, p4 in layouts_4:
            if not _pct_ok(p1, p2, p3, p4):
                continue
            _add(
                coloc,
                f"lh4_{victim}_q{i}_p{p1}_{p2}_{p3}_{p4}",
                [
                    W(victim, p1, 1, **extra),
                    W(b, p2, bb, **be),
                    W(c, p3, cb, **ce),
                    W(d, p4, db, **de),
                ],
            )
    for i, (b, bb, be, c, cb, ce, d, db, de, e, eb, ee) in enumerate(cot_quint):
        for p1, p2, p3, p4, p5 in layouts_5:
            if not _pct_ok(p1, p2, p3, p4, p5):
                continue
            _add(
                coloc,
                f"lh5_{victim}_q{i}_p{p1}_{p2}_{p3}_{p4}_{p5}",
                [
                    W(victim, p1, 1, **extra),
                    W(b, p2, bb, **be),
                    W(c, p3, cb, **ce),
                    W(d, p4, db, **de),
                    W(e, p5, eb, **ee),
                ],
            )


def _loo_hard_pairs(
    coloc: list,
    victim: str,
    extra: dict,
    pair_cots: list,
) -> None:
    for j, (cot_m, cp, cb, ce) in enumerate(pair_cots):
        if cot_m == victim:
            continue
        if not _pct_ok(100 - cp, cp):
            continue
        vp = 100 - cp
        if vp not in PCTS:
            continue
        _add(
            coloc,
            f"lh_pair_{victim}_c{j}",
            [W(victim, vp, 1, **extra), W(cot_m, cp, cb, **ce)],
        )


def all_experiments() -> list[tuple[str, list[dict]]]:
    """Build the full v2 colocation sweep."""
    coloc: list[tuple[str, list[dict]]] = []

    _pct_self_sweeps(coloc)
    _pct_cot_sweeps(coloc)
    _b_self_sweeps(coloc)
    _b_cot_sweeps(coloc)
    _f_diversity_pairs(coloc)
    _dup_batch_pairs(coloc)
    _llm_seq_sweeps(coloc)
    _pd_sweeps(coloc)
    _pd_vision_trios(coloc)
    _three_way_mixes(coloc)
    _four_way_mixes(coloc)
    _five_way_mixes(coloc)
    _nway_same_model(coloc)
    _sd_experiments(coloc)
    _vision_cross_batches(coloc)
    _decode_prefill_cross(coloc)
    _six_way(coloc)
    _low_impact_multiway(coloc)
    _multiway_holdout_focus(coloc)
    _loo_hard_victim_focus(coloc)

    return _dedupe(coloc)


def _is_heavy(item: dict) -> bool:
    return any(
        w["model"].endswith("-prefill")
        or w["model"].endswith("-decode")
        or "qwen" in w["model"].lower()
        or "OLMoE" in w["model"]
        or "SmolLM" in w["model"]
        or w["model"].startswith("stable-diffusion")
        for w in item["workloads"]
    )


def build_sweep(*, baselines: bool = True) -> list[dict]:
    coloc = all_experiments()
    items = sorted(
        [{"group": g, "workloads": ws} for g, ws in coloc],
        key=_is_heavy,
        reverse=True,
    )
    if not baselines:
        return items
    seen: set[tuple] = set()
    baselines_out: list[dict] = []
    for item in items:
        for w in item["workloads"]:
            key = _workload_key(w)
            if key in seen:
                continue
            seen.add(key)
            baselines_out.append({"group": "baseline", "workloads": [dict(w)]})
    return sorted(baselines_out, key=_is_heavy, reverse=True) + items


# --------------------------------------------------------------------------- #
# Runner (unchanged from v1)
# --------------------------------------------------------------------------- #
def _gpu_name() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _validate(workloads: list[dict]) -> None:
    total_pct = sum(float(w["percentage"]) for w in workloads)
    if total_pct > 100 + 1e-6:
        raise ValueError(
            f"MPS oversubscription: sum(percentage) = {total_pct:.0f}% > 100%. "
            f"Config: {[(w['model'], w['percentage']) for w in workloads]}"
        )
    for w in workloads:
        if w["model"] not in REGISTRY:
            raise KeyError(f"unknown model {w['model']!r}; known: {sorted(REGISTRY)}")


def _wait_ready(proc: subprocess.Popen, label: str, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.stdout is None:
            raise RuntimeError(f"{label}: stdout pipe missing")
        line = proc.stdout.readline()
        if line == "" and proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else "") or ""
            msg = f"{label}: exited with code {proc.returncode} before READY"
            if err.strip():
                msg += f"\n  stderr: {err.strip()[:800]}"
            raise RuntimeError(msg)
        if line.strip() == "READY":
            return
    raise TimeoutError(f"{label}: no READY within {timeout:.0f}s (still loading model?)")


def _wait_all_ready(procs: list[tuple[int, subprocess.Popen]], workloads: list[dict], timeout: float) -> None:
    errors: list[Exception] = []

    def _wait(idx: int, proc: subprocess.Popen) -> None:
        try:
            _wait_ready(proc, workloads[idx]["model"], timeout=timeout)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_wait, args=(idx, p)) for idx, p in procs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 5)
    if errors:
        for _, p in procs:
            if p.poll() is None:
                p.kill()
        raise errors[0]


def run_experiment(
    workloads: list[dict],
    group: str = "default",
    warmup_s: float = 0.0,
    window_s: float = 22.0,
    ready_timeout: float = 300.0,
) -> dict:
    _validate(workloads)

    procs: list[tuple[int, subprocess.Popen]] = []
    for idx, w in enumerate(workloads):
        script, argv_builder = REGISTRY[w["model"]]
        argv = [sys.executable, "-u", str(script)] + argv_builder(w)
        env = dict(os.environ, CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(w["percentage"]))
        print(f"  launch w{idx} {w['model']} @ {w['percentage']}% batch={w['batch_size']}", flush=True)
        procs.append((
            idx,
            subprocess.Popen(
                argv,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(script.parent),
            ),
        ))

    print(f"  waiting for READY (timeout {ready_timeout:.0f}s)...", flush=True)
    _wait_all_ready(procs, workloads, timeout=ready_timeout)

    if warmup_s > 0:
        print(f"  extra settle {warmup_s:.0f}s...", flush=True)
        time.sleep(warmup_s)

    print(f"  measuring {window_s:.0f}s (clients keep warmup until SIGUSR1)...", flush=True)
    for _, p in procs:
        p.send_signal(signal.SIGUSR1)
    time.sleep(window_s)
    for _, p in procs:
        p.send_signal(signal.SIGUSR2)

    done_timeout = max(120.0, window_s + 60.0)
    latencies: dict[int, float] = {}
    for idx, p in procs:
        try:
            out, err = p.communicate(timeout=done_timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
            print(f"  w{idx} ERROR: timed out after SIGUSR2", flush=True)
            latencies[idx] = 0.0
            continue
        if err and err.strip():
            print(f"  w{idx} stderr: {err.strip()[:200]}", flush=True)
        lines = [ln for ln in (out or "").strip().splitlines() if ln.strip() and ln.strip() != "READY"]
        try:
            latencies[idx] = float(lines[-1])
        except (IndexError, ValueError):
            latencies[idx] = 0.0
            print(f"  w{idx} WARNING: no latency in stdout: {out!r}", flush=True)

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "group": group,
        "gpu": _gpu_name(),
        "workloads": [],
    }
    for idx, w in enumerate(workloads):
        wl = {
            "workload_id": f"w{idx}",
            "model": w["model"],
            "percentage": w["percentage"],
            "batch_size": w["batch_size"],
            "latency": latencies.get(idx, 0.0),
        }
        for opt in ("seq_len", "output_len", "steps"):
            if opt in w:
                wl[opt] = w[opt]
        if w.get("steps") and "stable-diffusion" in w["model"]:
            wl.setdefault("output_len", w["steps"])
        entry["workloads"].append(wl)
    return entry


def append_result(results_file: Path, entry: dict) -> None:
    results_file.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(results_file.read_text()) if results_file.exists() else []
    data.append(entry)
    results_file.write_text(json.dumps(data, indent=2))


def _workload_key(w: dict) -> tuple:
    steps = w.get("steps")
    output_len = w.get("output_len")
    if "stable-diffusion" in w["model"]:
        steps = steps if steps is not None else output_len
        output_len = None
    return (
        w["model"],
        w["percentage"],
        w["batch_size"],
        w.get("seq_len"),
        output_len,
        steps,
    )


def _experiment_key(group: str, workloads: list[dict]) -> tuple:
    return (group, tuple(_workload_key(w) for w in workloads))


def _done_keys(results_file: Path) -> set[tuple]:
    if not results_file.exists():
        return set()
    data = json.loads(results_file.read_text())
    keys: set[tuple] = set()
    for entry in data:
        wls = entry.get("workloads", [])
        specs = [{k: wl[k] for k in wl if k not in ("workload_id", "latency")} for wl in wls]
        keys.add(_experiment_key(entry.get("group", "custom"), specs))
    return keys


def _describe(workloads: list[dict]) -> str:
    return ", ".join(f"{w['model']}@{w['percentage']}%/b{w['batch_size']}" for w in workloads)


def _normalize_sweep(raw) -> list[dict]:
    if not raw:
        return []
    if isinstance(raw[0], dict) and "workloads" in raw[0]:
        return raw
    return [{"group": "custom", "workloads": exp} for exp in raw]


def _sweep_stats(sweep: list[dict]) -> None:
    """Print block counts for dry-run summary."""
    from collections import Counter

    coloc = [item for item in sweep if item.get("group") != "baseline"]
    prefixes = Counter()
    for item in coloc:
        g = item["group"]
        prefix = g.split("_")[0]
        if g.startswith("pct_"):
            prefix = "_".join(g.split("_")[:2])
        elif g.startswith("b_"):
            prefix = "_".join(g.split("_")[:2])
        elif g.startswith("llm_"):
            prefix = "_".join(g.split("_")[:2])
        elif g.startswith("pd") or g.startswith("dp_"):
            prefix = g.split("_")[0]
        elif g.startswith("mwh") or g.startswith("lh"):
            prefix = g.split("_")[0]
        prefixes[prefix] += 1
    print("  block breakdown:")
    for name, count in sorted(prefixes.items(), key=lambda x: (-x[1], x[0])):
        print(f"    {name:20} {count:4}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect MPS colocation experiments (v2 sweep).")
    parser.add_argument("--results-file", default=str(DEFAULT_RESULTS))
    parser.add_argument("--config", default=None, help="JSON sweep file (default: built-in sweep)")
    parser.add_argument("--no-baselines", action="store_true", help="skip solo baseline runs")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip experiments already present in --results-file",
    )
    parser.add_argument("--dry-run", action="store_true", help="print sweep and exit")
    parser.add_argument(
        "--warmup",
        type=float,
        default=0.0,
        help="optional idle seconds after all READY, before SIGUSR1 (default: none)",
    )
    parser.add_argument("--window", type=float, default=22.0)
    parser.add_argument("--ready-timeout", type=float, default=600.0)
    args = parser.parse_args()

    sweep = _normalize_sweep(
        json.loads(Path(args.config).read_text()) if args.config else build_sweep(baselines=not args.no_baselines)
    )
    n_coloc = sum(1 for item in sweep if item.get("group") != "baseline")
    n_base = len(sweep) - n_coloc
    print(f"sweep: {n_coloc} colocation + {n_base} baseline = {len(sweep)} total")

    if args.dry_run:
        _sweep_stats(sweep)
        for i, item in enumerate(sweep):
            print(f"  [{i + 1}] {item['group']}: {_describe(item['workloads'])}")
        return

    results_file = Path(args.results_file)
    done = _done_keys(results_file) if args.skip_existing else set()
    if done:
        print(f"skip-existing: {len(done)} experiments already in {results_file.name}")

    ran = 0
    skipped = 0
    for i, item in enumerate(sweep):
        workloads = item["workloads"]
        group = item.get("group", "custom")
        key = _experiment_key(group, workloads)
        if key in done:
            skipped += 1
            print(f"[{i + 1}/{len(sweep)}] ({group}) skip: {_describe(workloads)}")
            continue
        print(f"[{i + 1}/{len(sweep)}] ({group}) {_describe(workloads)}")
        entry = run_experiment(
            workloads,
            group=group,
            warmup_s=args.warmup,
            window_s=args.window,
            ready_timeout=args.ready_timeout,
        )
        append_result(results_file, entry)
        done.add(key)
        ran += 1
        lat = ", ".join(f"{wl['model']}={wl['latency']:.4f}s" for wl in entry["workloads"])
        print(f"  done: {lat}", flush=True)
        time.sleep(2)
    if args.skip_existing:
        print(f"ran {ran}, skipped {skipped} -> {results_file}")
    else:
        print(f"wrote {ran} experiments -> {results_file}")


if __name__ == "__main__":
    main()
