from __future__ import annotations

import sys
import warnings

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from _mps import gpu_timed, run_warmup_phase, should_stop
from model_paths import llm_dir, offline_hf, require_dir

warnings.simplefilter("ignore")


def _causal_lm_cls(config):
    if getattr(config, "model_type", "") == "olmoe":
        try:
            from transformers import OlmoeForCausalLM

            return OlmoeForCausalLM
        except ImportError:
            pass
    return AutoModelForCausalLM


def load_llm(base: str, device: str = "cuda"):
    model_dir = require_dir(llm_dir(base), base)
    with offline_hf():
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        load_kwargs: dict = {
            "torch_dtype": torch.float16,
            "local_files_only": True,
        }
        if getattr(config, "model_type", "") == "olmoe":
            load_kwargs["attn_implementation"] = "sdpa"
        cls = _causal_lm_cls(config)
        model = cls.from_pretrained(model_dir, **load_kwargs).to(device)
    model.eval()
    return model, tokenizer


def make_inputs(tokenizer, batch_size: int, seq_len: int, device: str):
    input_ids = torch.randint(
        low=0,
        high=tokenizer.vocab_size,
        size=(batch_size, seq_len),
        device=device,
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def prefill_step(model, tokenizer, batch_size: int, seq_len: int, device: str) -> float:
    inputs = make_inputs(tokenizer, batch_size, seq_len, device)
    with torch.inference_mode():
        return gpu_timed(lambda: model(**inputs, use_cache=True))


def decode_step(
    model, tokenizer, batch_size: int, seq_len: int, output_len: int, device: str
) -> float:
    """Untimed prefill + timed output_len decode token forwards."""
    inputs = make_inputs(tokenizer, batch_size, seq_len, device)
    with torch.inference_mode():
        out = model(**inputs, use_cache=True)
        past = out.past_key_values
        torch.cuda.synchronize()

        def _decode():
            next_ids = torch.randint(
                0, tokenizer.vocab_size, (batch_size, 1), device=device, dtype=torch.long
            )
            kv = past
            for _ in range(output_len):
                step = model(input_ids=next_ids, past_key_values=kv, use_cache=True)
                kv = step.past_key_values
                next_ids = torch.randint(
                    0, tokenizer.vocab_size, (batch_size, 1), device=device, dtype=torch.long
                )

        return gpu_timed(_decode)


def llm_infer(
    base: str,
    phase: str,
    batch_size: int,
    seq_len: int,
    output_len: int,
    device: str = "cuda",
) -> list[float]:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, tokenizer = load_llm(base, device=device)

    if phase == "prefill":
        step = lambda: prefill_step(model, tokenizer, batch_size, seq_len, device)
        with torch.inference_mode():
            run_warmup_phase(step)
        latencies = []
        with torch.inference_mode():
            while not should_stop():
                latencies.append(step())
        return latencies

    if phase == "decode":
        if output_len < 1:
            raise ValueError("decode phase requires output_len >= 1")
        step = lambda: decode_step(model, tokenizer, batch_size, seq_len, output_len, device)
        with torch.inference_mode():
            run_warmup_phase(step)
        latencies = []
        with torch.inference_mode():
            while not should_stop():
                latencies.append(step())
        return latencies

    raise ValueError(f"unknown phase {phase!r}; expected prefill or decode")


if __name__ == "__main__":
    base = sys.argv[1]
    phase = sys.argv[2]
    batch_size = int(sys.argv[3])
    seq_len = int(sys.argv[4])
    output_len = int(sys.argv[5])
    print(np.percentile(llm_infer(base, phase, batch_size, seq_len, output_len), 95))
