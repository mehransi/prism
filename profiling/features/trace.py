import torch
from torch.utils.flop_counter import FlopCounterMode


def _register_byte_hooks(model: torch.nn.Module, totals: dict) -> list:
    hooks = []

    def add_bytes(x, key: str) -> None:
        if isinstance(x, torch.Tensor):
            totals[key] += x.nbytes
        elif isinstance(x, (list, tuple)):
            for y in x:
                add_bytes(y, key)
        elif isinstance(x, dict):
            for y in x.values():
                add_bytes(y, key)

    def hook_fn(_mod, inputs, output):
        for inp in inputs:
            add_bytes(inp, "input")
        for p in _mod.parameters(recurse=False):
            totals["param"] += p.nbytes
        add_bytes(output, "output")

    for m in model.modules():
        if not list(m.children()):
            hooks.append(m.register_forward_hook(hook_fn))
    return hooks


def count_forward_qf(model: torch.nn.Module, forward_fn) -> dict:
    """Return {input, param, output, total, flops} for one forward pass."""
    totals = {"input": 0, "param": 0, "output": 0}
    hooks = _register_byte_hooks(model, totals)
    model.eval()
    flop_counter = FlopCounterMode(display=False)
    with torch.inference_mode(), flop_counter:
        forward_fn()
    for h in hooks:
        h.remove()
    totals["total"] = totals["input"] + totals["param"] + totals["output"]
    totals["flops"] = int(flop_counter.get_total_flops())
    return totals
