import signal
import time

import torch

released = False
stop = False


def _start_handler(_signum, _frame):
    global released
    released = True


def _stop_handler(_signum, _frame):
    global stop
    stop = True


def install_handlers() -> None:
    signal.signal(signal.SIGUSR1, _start_handler)
    signal.signal(signal.SIGUSR2, _stop_handler)


def signal_ready() -> None:
    """Inform collect.py that this client finished initial warmup and can receive SIGUSR1."""
    print("READY", flush=True)


def should_measure() -> bool:
    """True after collect.py sends SIGUSR1 (measurement phase)."""
    return released


def should_stop() -> bool:
    """True after collect.py sends SIGUSR2."""
    return stop


def run_warmup_phase(step_fn, min_iters: int = 3) -> None:
    """Run warmup, then signal READY, then keep stepping until SIGUSR1."""
    for _ in range(min_iters):
        step_fn()
    signal_ready()
    while not should_measure():
        step_fn()


def wait_for_start() -> None:
    """Block until SIGUSR1. Prefer run_warmup_phase for active warmup while waiting."""
    while not should_measure():
        time.sleep(0.01)


def gpu_timed(forward_fn) -> float:
    """Time a single GPU forward pass; caller must finish CPU prep / H2D first."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    forward_fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


# Register before any model loads weights (matches legacy resnet_run.py behaviour).
install_handlers()
