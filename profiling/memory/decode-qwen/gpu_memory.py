"""GPU memory model for Qwen2.5-1.5B decode (seq_len=128, output_len=16).

Untimed prefill builds the KV cache, then ``OUTPUT_LEN`` single-token decode
steps run while a side process samples ``nvidia-smi`` memory. Peak usage at
batch=2 and batch=8 is fit to ``constant + per_batch * batch`` (MiB), matching
``profiling/memory/prefill-qwen/gpu_memory.py``.
"""

import os
import time
import multiprocessing

import numpy as np
import torch
from transformers import AutoModelForCausalLM


SEQ_LEN = 128
OUTPUT_LEN = 16
percent = 100
os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(percent)
v_before = os.popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader").read().strip().split()[0]

dirname = os.path.dirname(__file__)
MODEL_DIR = os.getenv(
    "MODEL_DIR",
    os.path.abspath(
        os.path.join(
            dirname, "..", "..", "..", "pipelines", "model_store", "qwen2.5-1.5B-Instruct"
        )
    ),
)

VOCAB_SIZE = int(os.getenv("VOCAB_SIZE", "151936"))

q = multiprocessing.Queue()


def measure_ram(q, v_before):
    while True:
        v = os.popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader").read().strip().split()[0]
        q.put(int(v) - int(v_before))
        time.sleep(0.1)


def make_prefill_batch(batch_size):
    input_ids = torch.randint(1, VOCAB_SIZE, (batch_size, SEQ_LEN), device="cuda")
    attention_mask = torch.ones(batch_size, SEQ_LEN, dtype=torch.long, device="cuda")
    return input_ids, attention_mask


def run_batch(model, batch_size):
    input_ids, attention_mask = make_prefill_batch(batch_size)
    with torch.no_grad():
        # Untimed prefill to establish KV at SEQ_LEN.
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        past = out.past_key_values
        torch.cuda.synchronize()

        # Warmup decode steps (hold peak KV during growth to SEQ_LEN+OUTPUT_LEN).
        next_ids = torch.randint(1, VOCAB_SIZE, (batch_size, 1), device="cuda")
        for _ in range(OUTPUT_LEN):
            out = model(input_ids=next_ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_ids = torch.randint(1, VOCAB_SIZE, (batch_size, 1), device="cuda")
        torch.cuda.synchronize()

    # Timed decode: rebuild KV each trial so memory samples cover the steady loop.
    times = []
    for _ in range(50):
        time.sleep(0.01)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            past = out.past_key_values
            torch.cuda.synchronize()
            next_ids = torch.randint(1, VOCAB_SIZE, (batch_size, 1), device="cuda")
            t = time.perf_counter()
            for _ in range(OUTPUT_LEN):
                out = model(input_ids=next_ids, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_ids = torch.randint(1, VOCAB_SIZE, (batch_size, 1), device="cuda")
            torch.cuda.synchronize()
        times.append(round(time.perf_counter() - t, 4))

    print(
        f"batch={batch_size}, seq_len={SEQ_LEN}, output_len={OUTPUT_LEN}, "
        f"min, avg, 95p, max decode latency: {min(times)}, {sum(times) / len(times)}, "
        f"{np.percentile(times, 95)}, {max(times)}"
    )
    del input_ids, attention_mask, out, past, next_ids, times


p = multiprocessing.Process(target=measure_ram, args=(q, v_before))
p.start()

model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float16)
model.eval()
model.to("cuda")

print(v_before, "seq_len", SEQ_LEN, "output_len", OUTPUT_LEN, "percent", percent, MODEL_DIR)

batch_size = 2
run_batch(model, batch_size)

p.kill()
time.sleep(2)

lst = []
for _ in range(q.qsize()):
    lst.append(q.get())
gpu_batch_2 = max(lst)

time.sleep(2)

p = multiprocessing.Process(target=measure_ram, args=(q, v_before))
p.start()

batch_size = 8
run_batch(model, batch_size)

p.kill()
time.sleep(2)

lst = []
for _ in range(q.qsize()):
    lst.append(q.get())
gpu_batch_8 = max(lst)

A = np.array([
    [1, 2],
    [1, 8],
])
b = np.array([gpu_batch_2, gpu_batch_8])
print(b)

solution = np.linalg.solve(A, b)

with open(f"{dirname}/gpu-stats.txt", "w") as f:
    f.write(f"constant={solution[0]}\nper_batch={solution[1]}\n")

print(f"constant={solution[0]}, per_batch={solution[1]}")
