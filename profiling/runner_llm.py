import asyncio
import base64
import io
import json
import math
import os
import sys
import threading
import time

import requests
from aiohttp import web

from kube_resources.pods import create_pod, get_pod, update_pod
from kube_resources.deployments import create_deployment
from kube_resources.services import create_service, get_service


dirname = os.path.dirname(__file__)

stage_arg = sys.argv[1].lower() if len(sys.argv) > 1 else "prefill"
assert stage_arg in ("prefill", "decode"), "stage must be 'prefill' or 'decode'"
CLS = "Prefill" if stage_arg == "prefill" else "Decode"

namespace = "mehran"
project_name = "adaip"
QUEUE_PORT = 8000
MODEL_PORT = 8000
EXPORTER_IP = os.environ["NODE_IP"]
EXPORTER_PORT = int(os.getenv("EXPORTER_PORT", "8008"))

# Some environments run a side-car CPU manager (see runner.py). Kept for parity.
SCHEDULER_ENDPOINT = os.getenv("SCHEDULER_ENDPOINT", "192.168.0.105:9999")

with open(f"{dirname}/../experiment_params/{stage_arg}.json") as f:
    container_config = json.load(f)

gpu_mem_stats = {
    "prefill": dict(constant=311, per_batch=63),  # FIXME: Make sure consistent with the model params
    "decode": dict(constant=353, per_batch=19.5),  # FIXME: Make sure consistent with the model params
}

GPU_MEM_CONSTANT = gpu_mem_stats[stage_arg]["constant"]
GPU_MEM_PER_BATCH = gpu_mem_stats[stage_arg]["per_batch"]

SEQ_LENS = [16, 32, 64, 128, 256]

CPU_LIST = [1, 2, 3, 4]
CPU_BATCHES = [1, 2, 3, 4]

MPS_LIST = list(range(10, 101, 10))
GPU_BATCHES = list(range(1, 17))

# How many samples to gather per (config) key.
PREFILL_REQUESTS_PER_KEY = int(os.getenv("PREFILL_REQUESTS_PER_KEY", "64"))
DECODE_SAMPLES_PER_KEY = int(os.getenv("DECODE_SAMPLES_PER_KEY", "48"))
DECODE_WARMUP_ROUNDS = int(os.getenv("DECODE_WARMUP_ROUNDS", "1"))

# Decode: number of generated tokens per request. Kept modest so the context
# length stays close to the target L (context grows L .. L+DECODE_STEPS-1); the
# reported per-step latency is the steady-state TPOT averaged over that window.
DECODE_STEPS = int(os.getenv("DECODE_STEPS", "16"))

# SmolLM2-135M KV geometry (values don't affect latency, only shapes do).
KV_NUM_LAYERS = int(os.getenv("KV_NUM_LAYERS", "30"))
KV_HEADS = int(os.getenv("KV_HEADS", "3"))
KV_HEAD_DIM = int(os.getenv("KV_HEAD_DIM", "64"))

# Weights/tokenizer are baked into the image but also live in the host model
# store (see download_models.py). Prefill prompts are built with this exact
# tokenizer so the profiled prompt length matches what the pod tokenizes.
MODEL_DIR = os.getenv(
    "MODEL_DIR",
    os.path.abspath(os.path.join(dirname, "..", "pipelines", "model_store", "SmolLM2-135M-Instruct")),
)

# Cool-down between configs so pods settle after a reconfig.
SETTLE_SECONDS = float(os.getenv("SETTLE_SECONDS", "3"))

MAX_BODY = int(os.getenv("MAX_BODY", str(1024 ** 3)))  # 1 GiB for big KV payloads


# ---------------------------------------------------------------------------
# In-process result receiver (the pods' NEXT_TARGET_ENDPOINT).
# ---------------------------------------------------------------------------
samples = {}                     # str((threading, mps, batch, seq_len)) -> [seconds]
samples_lock = threading.Lock()


def _record(key, latency_seconds):
    with samples_lock:
        samples.setdefault(key, []).append(latency_seconds)


async def _receive(request):
    data = await request.json()
    # KV payloads are huge; never keep them around.
    data.pop("data", None)
    try:
        if CLS == "Prefill":
            batch = None
            latency = None
            for k, v in data.items():
                if k.startswith("Prefill-overall-"):
                    batch = int(k.rsplit("-", 1)[1])
                    latency = float(v)  # seconds
                    break
            if batch is None:
                return web.json_response({"saved": False})
            res = json.loads(data["Prefill"])
            key = str((int(res["threading"]), int(res["mps"]), batch, int(data["prof_seq_len"])))
            _record(key, latency)
        else:  # Decode
            steps = int(data["decode-tokens"]) - 1
            dur = float(data["leaving-Decode"]) - float(data["arrival-Decode"])
            per_step = dur / steps if steps > 0 else dur
            key = str(
                (
                    int(data["prof_threading"]),
                    int(data["prof_mps"]),
                    int(data["prof_batch"]),
                    int(data["prof_seq_len"]),
                )
            )
            _record(key, per_step)
    except Exception as exc:  # noqa: BLE001 - profiling helper, keep going
        print("receiver error:", exc, sorted(data.keys()))
    return web.json_response({"saved": True})


def start_receiver():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = web.Application(client_max_size=MAX_BODY)
    app.add_routes([web.post("/submit", _receive)])
    runner = web.AppRunner(app)
    loop.run_until_complete(runner.setup())
    site = web.TCPSite(runner, "0.0.0.0", EXPORTER_PORT)
    loop.run_until_complete(site.start())
    print(f"receiver listening on 0.0.0.0:{EXPORTER_PORT}")
    loop.run_forever()


# ---------------------------------------------------------------------------
# Deployment (mirrors runner.py).
# ---------------------------------------------------------------------------
def deploy_queue():
    queue_labels = {"component": "queue", "stage": f"queue-{stage_arg}"}
    env_vars = {
        "QUEUE_PORT": f"{QUEUE_PORT}", "STAGE_INDEX": str(0), "PYTHONUNBUFFERED": "1",
        "DROP_AFTER": "0", "PIPELINE_SLO": "1000000", "EXPORT_REQUESTS_TOTAL": "1",
        "QUEUE_MAX_BODY": str(MAX_BODY),
    }
    create_deployment(
        f"queue-{stage_arg}",
        [
            {
                "name": f"queue-{stage_arg}-container",
                "image": f"mehransi/main:{project_name}-queue",
                "request_mem": "1G", "request_cpu": "1", "limit_mem": "1G", "limit_cpu": "1",
                "image_pull_policy": "Always",
                "env_vars": env_vars,
                "container_ports": [QUEUE_PORT],
            }
        ],
        replicas=1, namespace=namespace, labels=queue_labels,
    )
    svc_name = f"queue-{stage_arg}-svc"
    create_service(
        svc_name, target_port=QUEUE_PORT, port=QUEUE_PORT,
        selector=queue_labels, namespace=namespace,
    )
    return svc_name


def deploy_model(queue_endpoint):
    container_config["env_vars"]["QUEUE_ENDPOINT"] = f"http://{queue_endpoint}"
    container_config["env_vars"]["NEXT_TARGET_ENDPOINT"] = f"http://{EXPORTER_IP}:{EXPORTER_PORT}"
    if stage_arg == "decode":
        container_config["env_vars"]["MAX_NEW_TOKENS"] = str(DECODE_STEPS)

    create_pod(
        stage_arg,
        [{
            **container_config,
            "request_cpu": 1, "limit_cpu": 1, "limit_gpu": "1",
        }],
        volumes=[{"name": "mps-pipe", "host_path": {"path": "/tmp/nvidia-mps"}}],
        namespace=namespace,
        runtime_class_name="nvidia",
        scheduler_name="my-gpu-scheduler",
        annotations={"cpu.cores/request": "1"},
    )
    while True:
        time.sleep(0.05)
        pod = get_pod(stage_arg, namespace=namespace)
        if pod["pod_ip"] and pod["pod_ip"].lower() != "none":
            break
    while True:
        time.sleep(0.05)
        try:
            initialize_pod(f"{pod['pod_ip']}:{MODEL_PORT}", 1, 1, 10000)
            break
        except Exception:
            pass
    return f"{pod['pod_ip']}:{MODEL_PORT}"


def initialize_pod(pod_endpoint, cpu, b, bt):
    response = requests.post(
        f"http://{pod_endpoint}/initialize",
        json={"threads": cpu, "batch_size": b, "batch_timeout": bt, "gpu_memory": 10000},
    )
    print("initialization", response.text)


def promote(model_endpoint, mps, threading_, batching):
    additional_kwargs = {}
    if mps != 0:
        threading_ = 1
        mem = GPU_MEM_CONSTANT + batching * GPU_MEM_PER_BATCH
        additional_kwargs["gpu_memory"] = math.ceil(1.1 * mem / 1000) * 1000

    requests.post(
        f"http://{SCHEDULER_ENDPOINT}/crupdate",
        json={"pod_name": stage_arg, "namespace": namespace, "cpu": threading_, "gpu": mps},
    )
    update_pod(
        stage_arg,
        containers=[
            {
                "name": container_config["name"], "image": container_config["image"],
                "request_cpu": threading_, "limit_cpu": threading_,
            }
        ],
        namespace=namespace,
    )
    return requests.post(
        f"http://{model_endpoint}/reconfig",
        data=json.dumps(
            {"mps_percent": mps, "threading": threading_, "batch_size": batching, **additional_kwargs}
        ),
    )


# ---------------------------------------------------------------------------
# Request construction.
# ---------------------------------------------------------------------------
_count = 0


def _next_id():
    global _count
    _count += 1
    return str(_count)


_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    return _tokenizer


def _tok_len(text):
    # Same call prefill uses: cls.tokenizer(data).input_ids (special tokens on).
    return len(get_tokenizer()(text).input_ids)


def make_prompt(target_len):
    """Return (prompt, actual_len) where the prompt tokenizes to exactly
    `target_len` tokens under prefill's tokenizer, if achievable.

    Uses a single-token filler word and adjusts the word count until the
    tokenized length matches, absorbing any fixed special-token offset (e.g. a
    leading BOS). Falls back to the closest achievable length.
    """
    word = "the"
    count = max(0, target_len)
    text = " ".join([word] * count)
    length = _tok_len(text)
    guard = 0
    while length != target_len and guard < 4 * target_len + 64:
        count = max(0, count + (1 if length < target_len else -1))
        text = " ".join([word] * count)
        length = _tok_len(text)
        guard += 1
    if length != target_len:
        print(f"  warn: prompt for target {target_len} tokenizes to {length}")
    return text, length


def make_kv_payload(seq_len):
    import torch

    kv = []
    for _ in range(KV_NUM_LAYERS):
        k = torch.zeros(1, KV_HEADS, seq_len, KV_HEAD_DIM, dtype=torch.float16)
        v = torch.zeros(1, KV_HEADS, seq_len, KV_HEAD_DIM, dtype=torch.float16)
        kv.append((k, v))
    buffer = io.BytesIO()
    torch.save({"kv": kv, "first_token": 1, "prompt_len": seq_len}, buffer)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def submit(queue_endpoint, data, extra):
    payload = {"data": data, "ID": _next_id(), **extra}
    requests.post(f"http://{queue_endpoint}/submit", data=json.dumps(payload))


def key_len(key):
    with samples_lock:
        return len(samples.get(key, []))


def wait_for(key, target, timeout):
    deadline = time.perf_counter() + timeout
    while key_len(key) < target:
        if time.perf_counter() > deadline:
            print(f"  timeout waiting for {key}: {key_len(key)}/{target}")
            return False
        time.sleep(0.05)
    return True


# ---------------------------------------------------------------------------
# Per-stage sweeps.
# ---------------------------------------------------------------------------
def profile_prefill(queue_endpoint, model_endpoint):
    # Build exact-length prompts once; key by the true tokenized length.
    prompts = {}
    for L in SEQ_LENS:
        text, actual = make_prompt(L)
        prompts[L] = (text, actual)
        print(f"prompt target={L} actual={actual} tokens")
    configs = [(cpu, 0, b) for cpu in CPU_LIST for b in CPU_BATCHES]
    configs += [(1, mps, b) for mps in MPS_LIST for b in GPU_BATCHES]

    for threading_, mps, batch in configs:
        resp = promote(model_endpoint, mps, threading_, batch)
        print("promote", threading_, mps, batch, resp.text[:120])
        time.sleep(SETTLE_SECONDS)
        for L in SEQ_LENS:
            text, actual = prompts[L]
            key = str((threading_, mps, batch, actual))
            n = PREFILL_REQUESTS_PER_KEY
            for _ in range(n):
                submit(queue_endpoint, text, {"prof_seq_len": actual})
                time.sleep(0.002)
            wait_for(key, max(1, int(0.8 * n)), timeout=60 + 2 * n)
            print("  ", key, "->", key_len(key), "samples")


def profile_decode(queue_endpoint, model_endpoint):
    payload_cache = {L: make_kv_payload(L) for L in SEQ_LENS}
    configs = [(cpu, 0, b) for cpu in CPU_LIST for b in CPU_BATCHES]
    configs += [(1, mps, b) for mps in MPS_LIST for b in GPU_BATCHES]

    for threading_, mps, batch in configs:
        resp = promote(model_endpoint, mps, threading_, batch)
        print("promote", threading_, mps, batch, resp.text[:120])
        time.sleep(SETTLE_SECONDS)
        for L in SEQ_LENS:
            key = str((threading_, mps, batch, L))
            extra = {
                "prof_seq_len": L, "prof_batch": batch,
                "prof_mps": mps, "prof_threading": threading_,
            }

            def send_round():
                for _ in range(batch):
                    submit(queue_endpoint, payload_cache[L], extra)

            # Per-round timeout: a step can take ~1s on CPU; be generous.
            round_timeout = 30 + DECODE_STEPS * (5 if mps == 0 else 1) * batch

            for _ in range(DECODE_WARMUP_ROUNDS):
                base = key_len(key)
                send_round()
                wait_for(key, base + batch, timeout=round_timeout)
            with samples_lock:
                samples[key] = []  # drop warmup rounds

            rounds = max(1, math.ceil(DECODE_SAMPLES_PER_KEY / batch))
            for _ in range(rounds):
                base = key_len(key)
                send_round()
                wait_for(key, base + batch, timeout=round_timeout)
            print("  ", key, "->", key_len(key), "per-step samples")


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    threading.Thread(target=start_receiver, daemon=True).start()
    time.sleep(1)

    os.system(f"microk8s kubectl create ns {namespace}")

    queue_svc_name = deploy_queue()
    queue_svc = get_service(queue_svc_name, namespace=namespace)
    queue_endpoint = f"{queue_svc['cluster_ip']}:{QUEUE_PORT}"

    model_endpoint = deploy_model(queue_endpoint)
    time.sleep(3)

    try:
        if stage_arg == "prefill":
            profile_prefill(queue_endpoint, model_endpoint)
        else:
            profile_decode(queue_endpoint, model_endpoint)
    finally:
        with samples_lock:
            out = {k: v for k, v in samples.items() if v}
        with open(f"{dirname}/profiles-{CLS}.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote profiles-{CLS}.json with {len(out)} keys")
        os.system(f"microk8s kubectl delete ns {namespace}")
        time.sleep(1)
