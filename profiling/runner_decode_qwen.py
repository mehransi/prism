import asyncio
import base64
import io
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
POD_NAME = "decode-qwen"
QUEUE_NAME = "queue-decode-qwen"
PROFILES_PATH = f"{dirname}/profiles-DecodeQwen.json"

QUEUE_PORT = 8000
MODEL_PORT = 8000
EXPORTER_IP = os.environ["NODE_IP"]
EXPORTER_PORT = int(os.getenv("EXPORTER_PORT", "8008"))
SCHEDULER_ENDPOINT = os.getenv("SCHEDULER_ENDPOINT", "192.168.0.105:9999")
MAX_BODY = int(os.getenv("MAX_BODY", str(1024 ** 3)))

with open(f"{dirname}/../experiment_params/decodeqwen.json") as f:
    container_config = json.load(f)

GPU_MEM_CONSTANT = 3405
GPU_MEM_PER_BATCH = 57

SEQ_LENS = [128]
GPU_BATCH_SIZES = list(range(1, 17))
CPU_LIST = [1]
MPS_LIST = list(range(10, 101, 10))

DECODE_STEPS = int(os.getenv("DECODE_STEPS", "16"))
DECODE_SAMPLES_PER_KEY = int(os.getenv("DECODE_SAMPLES_PER_KEY", "32"))
SETTLE_SECONDS = float(os.getenv("SETTLE_SECONDS", "3"))

# Qwen2.5-1.5B-Instruct KV geometry (shapes drive latency; values are zeros).
KV_NUM_LAYERS = int(os.getenv("KV_NUM_LAYERS", "28"))
KV_HEADS = int(os.getenv("KV_HEADS", "2"))
KV_HEAD_DIM = int(os.getenv("KV_HEAD_DIM", "128"))

samples = {}
samples_lock = threading.Lock()
responses = {}
responses_lock = threading.Lock()


def _record(key, latency_seconds):
    with samples_lock:
        samples.setdefault(key, []).append(latency_seconds)


async def _receive(request):
    data = await request.json()
    req_id = str(data.get("ID", data.get("id", "")))
    data.pop("data", None)
    try:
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
        if req_id:
            with responses_lock:
                responses[req_id] = True
    except Exception as exc:
        print("receiver error:", exc, sorted(data.keys()))
    return web.json_response({"saved": True})


async def _get_result(request):
    """Block until the given ID has been received (same idea as profiler_exporter)."""
    data = await request.json()
    req_id = str(data["ID"])
    while True:
        with responses_lock:
            if responses.pop(req_id, None):
                return web.json_response({"result": True})
        await asyncio.sleep(2)
        print("waiting for response", req_id)


def start_receiver():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = web.Application(client_max_size=MAX_BODY)
    app.add_routes([
        web.post("/submit", _receive),
        web.post("/get-result", _get_result),
    ])
    runner = web.AppRunner(app)
    loop.run_until_complete(runner.setup())
    loop.run_until_complete(web.TCPSite(runner, "0.0.0.0", EXPORTER_PORT).start())
    print(f"receiver listening on 0.0.0.0:{EXPORTER_PORT}")
    loop.run_forever()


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
                "QUEUE_MAX_BODY": str(MAX_BODY),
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
    container_config["env_vars"]["MAX_NEW_TOKENS"] = str(DECODE_STEPS)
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
        data=json.dumps({
            "mps_percent": mps, "threading": threading_, "batch_size": batch,
            **extra,
        }),
    )


_count = 0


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


def submit(queue_endpoint, data, extra, wait_response=False):
    """Submit one request; optionally block until that ID finishes (runner.py style)."""
    global _count
    _count += 1
    req_id = str(_count)
    requests.post(
        f"http://{queue_endpoint}/submit",
        data=json.dumps({"data": data, "ID": req_id, **extra}),
    )
    if wait_response:
        requests.post(
            f"http://{EXPORTER_IP}:{EXPORTER_PORT}/get-result",
            json={"ID": req_id},
            timeout=None,
        )
    return req_id


def key_len(key):
    with samples_lock:
        return len(samples.get(key, []))


def send_batch(queue_endpoint, payload, extra, batch):
    """Send ``batch`` requests; wait only on the last ID (like runner.py)."""
    last_id = None
    for i in range(batch):
        wait = i == batch - 1
        last_id = submit(queue_endpoint, payload, extra, wait_response=wait)
    return last_id


def profile_decode(queue_endpoint, model_endpoint):
    payload_cache = {L: make_kv_payload(L) for L in SEQ_LENS}
    configs = [(cpu, 0, b) for cpu in CPU_LIST for b in range(1, cpu + 1)]
    configs += [(1, mps, b) for mps in MPS_LIST for b in GPU_BATCH_SIZES]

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
            payload = payload_cache[L]

            with samples_lock:
                samples[key] = []

            for _ in range(DECODE_SAMPLES_PER_KEY):
                send_batch(queue_endpoint, payload, extra, batch)
            print("  ", key, "->", key_len(key), "per-step samples")


if __name__ == "__main__":
    threading.Thread(target=start_receiver, daemon=True).start()
    time.sleep(1)

    os.system(f"microk8s kubectl create ns {namespace}")
    queue_svc = get_service(deploy_queue(), namespace=namespace)
    queue_endpoint = f"{queue_svc['cluster_ip']}:{QUEUE_PORT}"
    model_endpoint = deploy_model(queue_endpoint)
    time.sleep(3)

    try:
        profile_decode(queue_endpoint, model_endpoint)
    finally:
        with samples_lock:
            out = {k: v for k, v in samples.items() if v}
        with open(PROFILES_PATH, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {PROFILES_PATH} with {len(out)} keys")
        os.system(f"microk8s kubectl delete ns {namespace}")
        time.sleep(1)
