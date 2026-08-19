import json

import torch

from trace import count_forward_qf

torch.manual_seed(0)


def scale_q(bytes_fp32: float, dtype_bytes: int = 4) -> float:
    return bytes_fp32 * (dtype_bytes / 4.0)


def trace_qf(model, forward_fn, *, dtype_bytes: int = 4) -> tuple[float, float]:
    r = count_forward_qf(model, forward_fn)
    return scale_q(r["total"], dtype_bytes), float(r["flops"])


def run_capture(model, forward_fn, *, dtype_bytes: int = 4):
    out_holder = {}

    def wrapped():
        out_holder["out"] = forward_fn()

    q, f = trace_qf(model, wrapped, dtype_bytes=dtype_bytes)
    return q, f, out_holder.get("out")


def fit_q_alpha_beta(q_b1: float, q_b2: float, *, b1: int = 1, b2: int = 2) -> tuple[float, float]:
    q_alpha = (q_b2 - q_b1) / (b2 - b1)
    q_beta = q_b1 - q_alpha * b1
    return q_alpha, q_beta


def q_at_batch(q_alpha: float, q_beta: float, batch: int) -> float:
    return q_alpha * batch + q_beta


def f_at_batch(f1: float, batch: int) -> float:
    return f1 * batch


def batch_coefficients(trace_batch, *, b1: int = 1, b2: int = 2) -> dict:
    """trace_batch(b) -> (Q, F) at that batch size."""
    q1, f1 = trace_batch(b1)
    q2, _ = trace_batch(b2)
    q_alpha, q_beta = fit_q_alpha_beta(q1, q2, b1=b1, b2=b2)
    return {"q_alpha": q_alpha, "q_beta": q_beta, "f1": f1}


def vision_trace(model, batch: int, *, dtype_bytes: int = 4) -> tuple[float, float]:
    x = torch.zeros(batch, 3, 224, 224)
    return trace_qf(model, lambda: model(x), dtype_bytes=dtype_bytes)


def encoder_decoder_qf(
    model,
    encoder_inputs: dict,
    batch: int,
    output_len: int,
    *,
    dtype_bytes: int = 4,
) -> tuple[float, float]:
    """Encoder once + decoder prefill + (output_len-1) decode steps."""
    encoder = model.get_encoder()
    enc_q, enc_f, enc_out = run_capture(encoder, lambda: encoder(**encoder_inputs), dtype_bytes=dtype_bytes)

    dec_ids = torch.randint(0, model.config.vocab_size, (batch, 1))
    pre_q, pre_f, dec_out = run_capture(
        model,
        lambda: model(decoder_input_ids=dec_ids, encoder_outputs=enc_out, use_cache=True),
        dtype_bytes=dtype_bytes,
    )
    past = dec_out.past_key_values

    nxt = torch.randint(0, model.config.vocab_size, (batch, 1))
    step_q, step_f, _ = run_capture(
        model,
        lambda: model(
            decoder_input_ids=nxt,
            encoder_outputs=enc_out,
            past_key_values=past,
            use_cache=True,
        ),
        dtype_bytes=dtype_bytes,
    )

    steps = max(1, output_len)
    q = enc_q + pre_q + (steps - 1) * step_q
    f = enc_f + pre_f + (steps - 1) * step_f
    return q, f


def print_coefficients(name: str, coeffs: dict) -> None:
    print(json.dumps({"model": name, **coeffs}, indent=2))


def entry(model: str, coeffs: dict, *, seq_len: int = 0, output_len: int = 0) -> dict:
    """One coefficients.json row."""
    return {"model": model, "seq_len": seq_len, "output_len": output_len, **coeffs}
