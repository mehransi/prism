from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from base import batch_coefficients, entry, print_coefficients, run_capture
from profiling.model_paths import llm_dir, offline_hf, require_dir

DTYPE_BYTES = 2

LLM_BASES = (
    "qwen2.5-1.5B-Instruct",
    "OLMoE-1B-7B-0924",
    "SmolLM2-135M",
    "SmolLM2-360M",
)

CONFIGS: tuple[tuple[int, int], ...] = (
    (1, 1),
    (64, 16),
    (128, 16),
    (256, 32),
    (512, 64),
    (1024, 128),
)

DECODE_CONFIGS: tuple[tuple[int, int], ...] = CONFIGS + (
    (64, 8),
    (128, 8),
    (256, 8),
    (256, 16),
)


def _trace_prefill(model, seq_len: int, batch: int) -> tuple[float, float]:
    ids = torch.randint(0, model.config.vocab_size, (batch, seq_len))
    return run_capture(
        model, lambda: model(input_ids=ids, use_cache=True), dtype_bytes=DTYPE_BYTES
    )[:2]


def _trace_decode(model, seq_len: int, output_len: int, batch: int) -> tuple[float, float]:
    ids = torch.randint(0, model.config.vocab_size, (batch, seq_len))
    _, _, out = run_capture(
        model, lambda: model(input_ids=ids, use_cache=True), dtype_bytes=DTYPE_BYTES
    )
    past = out.past_key_values
    nxt = torch.randint(0, model.config.vocab_size, (batch, 1))
    step_q, step_f, _ = run_capture(
        model,
        lambda: model(input_ids=nxt, past_key_values=past, use_cache=True),
        dtype_bytes=DTYPE_BYTES,
    )
    return output_len * step_q, output_len * step_f


def _model_from_config(cfg):
    if getattr(cfg, "model_type", "") == "olmoe":
        try:
            from transformers import OlmoeForCausalLM

            from_config = getattr(OlmoeForCausalLM, "from_config", None)
            if from_config is not None:
                return from_config(cfg).eval()
            return OlmoeForCausalLM._from_config(cfg).eval()
        except ImportError:
            pass
    return AutoModelForCausalLM.from_config(cfg).eval()


def _entries_for_base(base: str) -> list[dict]:
    model_dir = require_dir(llm_dir(base), base)
    with offline_hf():
        cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    model = _model_from_config(cfg)
    rows: list[dict] = []

    def prefill_batch(batch: int, seq_len: int):
        q, f = _trace_prefill(model, seq_len, batch)
        return q, f

    for seq_len, _out in CONFIGS:
        coeffs = batch_coefficients(lambda b, s=seq_len: prefill_batch(b, s))
        rows.append(
            entry(f"{base}-prefill", coeffs, seq_len=seq_len, output_len=0)
        )

    for seq_len, output_len in DECODE_CONFIGS:
        def decode_batch(batch: int, s=seq_len, o=output_len):
            return _trace_decode(model, s, o, batch)

        coeffs = batch_coefficients(decode_batch)
        rows.append(
            entry(f"{base}-decode", coeffs, seq_len=seq_len, output_len=output_len)
        )

    return rows


def extract() -> list[dict]:
    out: list[dict] = []
    for base in LLM_BASES:
        out.extend(_entries_for_base(base))
    return out


def main() -> None:
    for row in extract():
        print_coefficients(row["model"], row)


if __name__ == "__main__":
    main()
