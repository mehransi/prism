import asyncio
import json
import math
import os
import threading
import time

import requests
from aiohttp import web

from kube_resources.pods import create_pod, get_pod, update_pod
from kube_resources.deployments import create_deployment
from kube_resources.services import create_service, get_service


dirname = os.path.dirname(__file__)

namespace = "mehran"
project_name = "adaip"
POD_NAME = "prefill-qwen"
QUEUE_NAME = "queue-prefill-qwen"
PROFILES_PATH = f"{dirname}/profiles-PrefillQwen.json"

QUEUE_PORT = 8000
MODEL_PORT = 8000
EXPORTER_IP = os.environ["NODE_IP"]
EXPORTER_PORT = int(os.getenv("EXPORTER_PORT", "8008"))
SCHEDULER_ENDPOINT = os.getenv("SCHEDULER_ENDPOINT", "192.168.0.105:9999")

with open(f"{dirname}/../experiment_params/prefillqwen.json") as f:
    container_config = json.load(f)

# Tokenizer is downloaded from the Hub (must match the model baked into the
# prefill image) so we don't depend on a local model store on the host.
MODEL_ID = os.getenv("MODEL_ID", "qwen/Qwen2.5-1.5B-Instruct")

# GPU memory model for MPS promotion (Qwen2.5-1.5B prefill, 128 seq_len)
GPU_MEM_CONSTANT = 3382
GPU_MEM_PER_BATCH = 106

# --- hard-coded sweep grid ---
SEQ_LENS = [128]
GPU_BATCH_SIZES = list(range(1, 17))
CPU_LIST = [1, 2, 3, 4]
MPS_LIST = list(range(10, 101, 10))
REQUESTS_PER_KEY = 128

SETTLE_SECONDS = 3


# ---------------------------------------------------------------------------
# In-process result receiver (the pod's NEXT_TARGET_ENDPOINT).
# ---------------------------------------------------------------------------
samples = {}  # str((threading, mps, batch, seq_len)) -> [seconds]
samples_lock = threading.Lock()


async def _receive(request):
    data = await request.json()
    data.pop("data", None)  # drop the (large) KV payload
    try:
        batch = latency = None
        for k, v in data.items():
            if k.startswith("Prefill-overall-"):
                batch, latency = int(k.rsplit("-", 1)[1]), float(v)
                break
        if batch is not None:
            res = json.loads(data["Prefill"])
            key = str((int(res["threading"]), int(res["mps"]), batch, int(data["prof_seq_len"])))
            with samples_lock:
                samples.setdefault(key, []).append(latency)
    except Exception as exc:  # noqa: BLE001 - profiling helper, keep going
        print("receiver error:", exc, sorted(data.keys()))
    return web.json_response({"saved": True})


def start_receiver():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = web.Application(client_max_size=1024 ** 3)  # big KV payloads
    app.add_routes([web.post("/submit", _receive)])
    runner = web.AppRunner(app)
    loop.run_until_complete(runner.setup())
    loop.run_until_complete(web.TCPSite(runner, "0.0.0.0", EXPORTER_PORT).start())
    print(f"receiver listening on 0.0.0.0:{EXPORTER_PORT}")
    loop.run_forever()


# ---------------------------------------------------------------------------
# Deployment.
# ---------------------------------------------------------------------------
def deploy_queue():
    labels = {"component": "queue", "stage": QUEUE_NAME}
    create_deployment(
        QUEUE_NAME,
        [{
            "name": f"{QUEUE_NAME}-container",
            "image": f"mehransi/main:{project_name}-queue",
            "request_mem": "1G", "request_cpu": "1", "limit_mem": "1G", "limit_cpu": "1",
            "image_pull_policy": "Always",
            "env_vars": {
                "QUEUE_PORT": str(QUEUE_PORT), "STAGE_INDEX": "0", "PYTHONUNBUFFERED": "1",
                "DROP_AFTER": "0", "PIPELINE_SLO": "1000000", "EXPORT_REQUESTS_TOTAL": "1",
                "QUEUE_MAX_BODY": str(1024 ** 3),
            },
            "container_ports": [QUEUE_PORT],
        }],
        replicas=1, namespace=namespace, labels=labels,
    )
    create_service(f"{QUEUE_NAME}-svc", target_port=QUEUE_PORT, port=QUEUE_PORT, selector=labels, namespace=namespace)
    return f"{QUEUE_NAME}-svc"


def deploy_model(queue_endpoint):
    container_config["env_vars"]["QUEUE_ENDPOINT"] = f"http://{queue_endpoint}"
    container_config["env_vars"]["NEXT_TARGET_ENDPOINT"] = f"http://{EXPORTER_IP}:{EXPORTER_PORT}"
    create_pod(
        POD_NAME,
        [{**container_config, "request_cpu": 1, "limit_cpu": 1, "limit_gpu": "1"}],
        volumes=[{"name": "mps-pipe", "host_path": {"path": "/tmp/nvidia-mps"}}],
        namespace=namespace, runtime_class_name="nvidia",
        scheduler_name="my-gpu-scheduler", annotations={"cpu.cores/request": "1"},
    )
    while True:
        time.sleep(0.05)
        pod = get_pod(POD_NAME, namespace=namespace)
        if pod["pod_ip"] and pod["pod_ip"].lower() != "none":
            break
    endpoint = f"{pod['pod_ip']}:{MODEL_PORT}"
    while True:
        time.sleep(0.05)
        try:
            requests.post(
                f"http://{endpoint}/initialize",
                json={"threads": 1, "batch_size": 1, "batch_timeout": 10000, "gpu_memory": 16000},
            )
            break
        except Exception:
            pass
    return endpoint


def promote(model_endpoint, mps, threading_, batch):
    extra = {}
    if mps != 0:
        threading_ = 1
        mem = GPU_MEM_CONSTANT + batch * GPU_MEM_PER_BATCH
        extra["gpu_memory"] = math.ceil(1.1 * mem / 1000) * 1000
    requests.post(
        f"http://{SCHEDULER_ENDPOINT}/crupdate",
        json={"pod_name": POD_NAME, "namespace": namespace, "cpu": threading_, "gpu": mps},
    )
    update_pod(
        POD_NAME,
        containers=[{
            "name": container_config["name"], "image": container_config["image"],
            "request_cpu": threading_, "limit_cpu": threading_,
        }],
        namespace=namespace,
    )
    return requests.post(
        f"http://{model_endpoint}/reconfig",
        data=json.dumps({"mps_percent": mps, "threading": threading_, "batch_size": batch, **extra}),
    )


# ---------------------------------------------------------------------------
# Prompt construction (exact token length via the real tokenizer).
# ---------------------------------------------------------------------------
_tokenizer = None
_count = 0


def _tok_len(text):
    global _tokenizer
    if _tokenizer is None:
        import transformers.tokenization_utils_base as tub

        _orig = tub.PreTrainedTokenizerBase._set_model_specific_special_tokens
        if not getattr(_orig, "_adaip_patched", False):
            def _patched(self, special_tokens=None, _orig=_orig):
                if isinstance(special_tokens, list):
                    special_tokens = {t: t for t in special_tokens}
                elif special_tokens is None and isinstance(getattr(self, "extra_special_tokens", None), list):
                    self.extra_special_tokens = {t: t for t in self.extra_special_tokens}
                    special_tokens = self.extra_special_tokens
                return _orig(self, special_tokens=special_tokens)
            _patched._adaip_patched = True
            tub.PreTrainedTokenizerBase._set_model_specific_special_tokens = _patched

        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    return len(_tokenizer(text).input_ids)


def make_prompt(target_len):
    best = None
    count = target_len
    for _ in range(4 * target_len + 64):
        text = " ".join(["the"] * count)
        length = _tok_len(text)
        if best is None or abs(length - target_len) < abs(best[1] - target_len):
            best = (text, length)
        if length == target_len:
            return text, length
        count = max(0, count + (1 if length < target_len else -1))
    print(f"  warn: target {target_len} tokenizes to {best[1]}")
    return best


def submit(queue_endpoint, text, seq_len):
    global _count
    _count += 1
    requests.post(
        f"http://{queue_endpoint}/submit",
        data=json.dumps({"data": text, "ID": str(_count), "prof_seq_len": seq_len}),
    )


def wait_for(key, target, timeout):
    deadline = time.perf_counter() + timeout
    while True:
        with samples_lock:
            n = len(samples.get(key, []))
        if n >= target or time.perf_counter() > deadline:
            return n


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    threading.Thread(target=start_receiver, daemon=True).start()
    time.sleep(1)

    os.system(f"microk8s kubectl create ns {namespace}")
    queue_svc = get_service(deploy_queue(), namespace=namespace)
    queue_endpoint = f"{queue_svc['cluster_ip']}:{QUEUE_PORT}"
    model_endpoint = deploy_model(queue_endpoint)
    time.sleep(3)

    prompts = {}
    for L in SEQ_LENS:
        prompts[L] = make_prompt(L)
        print(f"prompt target={L} actual={prompts[L][1]} tokens")

    configs = [(cpu, 0, b) for cpu in CPU_LIST for b in range(1, cpu + 1)]
    configs += [(1, mps, b) for mps in MPS_LIST for b in GPU_BATCH_SIZES]

    try:
        for threading_, mps, batch in configs:
            resp = promote(model_endpoint, mps, threading_, batch)
            print("promote", threading_, mps, batch, resp.text[:120])
            time.sleep(SETTLE_SECONDS)
            for L in SEQ_LENS:
                text, actual = prompts[L]
                key = str((threading_, mps, batch, actual))
                for _ in range(REQUESTS_PER_KEY * batch):
                    submit(queue_endpoint, text, actual)
                    time.sleep(0.01)
                got = wait_for(key, int(0.8 * REQUESTS_PER_KEY), timeout=60 + 2 * REQUESTS_PER_KEY)
                print("  ", key, "->", got, "samples")
    finally:
        with samples_lock:
            out = {k: v for k, v in samples.items() if v}
        with open(PROFILES_PATH, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {PROFILES_PATH} with {len(out)} keys")
        os.system(f"microk8s kubectl delete ns {namespace}")
        time.sleep(1)
