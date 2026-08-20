import asyncio
import base64
import csv
import cv2
import requests
import subprocess
import redis
import json
import math
import os
import sys
import time

from barazmoon import BarAzmoon
from datetime import datetime
from multiprocessing import Manager
from threading import Thread, Event

from utils import PrometheusClient
from scipy.stats import gamma

os.system(f"mkdir -p {os.environ['HOME']}/.kube")
os.system(f"microk8s config > {os.environ['HOME']}/.kube/config")


from kube_resources.deployments import create_deployment
from kube_resources.services import create_service, get_service

from utils import wait_till_pod_is_ready


project_name = "adaip"

DEVICE_MEMORY = int(os.getenv("DEVICE_MEMORY", 20000))  # 0.001$/h per 1GB - Assumption: One specific GPU device type requested by developer
COST_C = float(os.getenv("COST_C", 8))  # 0.008$/h per physical
COST_G = float(os.getenv("COST_G", 260))  # 0.26$/h per device (RTX 4070 Ti Super)

GPU_SCALING_STEP = int(os.getenv("GPU_SCALING_STEP", 10))

pipeline_name = sys.argv[1]
PREFILL_ONLY_PIPELINES = frozenset({"prefillonly", "prefillonlyqwen"})
DECODE_ONLY_PIPELINES = frozenset({"decodeonlyqwen"})
LLM_PIPELINES = frozenset({"llm", *PREFILL_ONLY_PIPELINES, *DECODE_ONLY_PIPELINES})
TOKENIZER_BY_PIPELINE = {
    "llm": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "prefillonly": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "prefillonlyqwen": "qwen/Qwen2.5-1.5B-Instruct",
    "decodeonlyqwen": "qwen/Qwen2.5-1.5B-Instruct",
}
# Qwen2.5-1.5B KV geometry for decode-only fabricated caches.
DECODE_KV_BY_PIPELINE = {
    "decodeonlyqwen": {"num_layers": 28, "num_heads": 2, "head_dim": 128},
}
adapter_type = sys.argv[2]
assert adapter_type in [project_name, "fa2", "il", "vcg"], (
    f"Adapter type must be one of {{{project_name}, fa2, il, vcg}}"
)
workload_type = sys.argv[3]
assert workload_type in ["azure", "twitter", "manual"]

repetition = sys.argv[4]

POD_SCHEDULER_NAME = "default-scheduler"
if adapter_type in ["fa2", project_name, "il", "vcg"]:
    POD_SCHEDULER_NAME = "my-gpu-scheduler"

with open(f"experiment_params/{pipeline_name}.json") as f:
    pipeline_config = json.load(f)
    for stage in pipeline_config["stages"]:
        stage["container_config"] = json.load(open(f"experiment_params/{stage['stage_name']}.json"))


STD_ADDITION = 2
QUEUEING_DIST = "gamma"

namespace = os.environ["K8S_NAMESPACE"]
assert namespace in ["mehran", "mehran1", "mehran2"]

GET_METRICS_INTERVAL = 1
FIRST_DECIDE_DELAY_MINUTES = 0.5

DROP_MULTIPLIER = 0  # zero means no drop

DECISION_INTERVAL = 1
VERTICAL_STABILIZATION_STEPS = round(
    int(pipeline_config["vertical_stabilization"]) / DECISION_INTERVAL
)

workload_file = f"workload-{workload_type}.txt"
with open(workload_file) as f:
    wl = f.read()


DEFAULT_DELTA_ZERO = "false"

wl_divider = 1
if workload_type == "twitter":
    wl_divider = 1
elif workload_type == "azure":
    wl_divider = 8
else:
    DEFAULT_DELTA_ZERO = "true"
    if pipeline_name == "prefillonlyqwen":
        wl_divider = 22
    elif pipeline_name == "decodeonlyqwen":
        wl_divider = 60
    elif pipeline_name == "prefillonly":
        wl_divider = 3.75
    else:
        wl_divider = 5.85


# if pipeline_name == "prefillonly":
#     wl_divider *= .5


wl = list(map(lambda x: round(max(1, int(x) / wl_divider)), wl.split()))

if workload_type == "twitter":
    day = 60 * 60 * 24
    workload = wl[15 * day + 84 * 60 + 450: 15 * day + 95 * 60 + 450]
elif workload_type == "azure":
    workload = wl[120:]
    workload = [
        round((workload[i] + workload[i + 1]) / 2)
        for i in range(0, len(workload) - 1, 2)
    ]
else:
    workload = wl


SLO = pipeline_config.get("SLO") or (pipeline_config["ttft"] + pipeline_config["tpot"])
SLO_PERCENTILE = pipeline_config.get("SLO_PERCENTILE", 99)
num_stages = len(pipeline_config["stages"])

TTFT_SLO = pipeline_config.get("ttft")
TPOT_SLO = pipeline_config.get("tpot")
IS_LLM = TTFT_SLO is not None and TPOT_SLO is not None


def latency_cpu(c, b, mp):
    cpu_latency_map = mp["cpu_latency_map"]
    key = str((c, b))
    if key in cpu_latency_map:
        return float(cpu_latency_map[key])
    raise KeyError(f"Missing cpu latency profile for cpu={c}, batch={b}")


def latency_gpu(g, b, mp):
    sug = 1 / (1 - mp["ppg"] + mp["ppg"] / (g / mp["base_gpu"]))
    lbb = mp["alpha_gpu"] * b + mp["beta_gpu"]
    return lbb / sug


LATENCY_MULTIPLIER = 1.02

def stage_latency(instance, mp):
    if instance["gpu"] > 0:
        lat =  latency_gpu(instance["gpu"], instance["batch"], mp)
    else:
        lat = latency_cpu(instance["cpu"], instance["batch"], mp)
    return lat * LATENCY_MULTIPLIER + 3 # Consider 3ms for queue and network overhead


def stage_throughput(instance, mp):
    return int(1000 * instance["batch"] / stage_latency(instance, mp))


def get_queuing(batch, rate):
    if batch == 1:
        return 0
    return math.ceil(1000 * gamma.ppf(SLO_PERCENTILE / 100, a=batch-1, scale=1/rate))


def rate_confidence(rate: int):
    # 99%
    return rate + 2.576 * rate ** 0.5

initial_replicas = [1] * num_stages
initial_batches = [1] * num_stages
initial_cpus = [pipeline_config["stages"][i]["model_params"]["base_cpu"] for i in range(num_stages)]
initial_gpus = [0] * num_stages
inferline_base_arrival = max(workload[:30])
inferline_average_arrival = sum(workload[:30]) / 30

print("heererererer")
print(f"{inferline_base_arrival=}")
print(f"{inferline_average_arrival=}")
print(get_queuing(10, inferline_average_arrival))

if adapter_type == "fa2":
    for i in range(num_stages):
        mp = pipeline_config["stages"][i]["model_params"]
        initial_gpus[i] = mp["base_gpu"]
        ins = {"cpu": 1, "gpu": mp["base_gpu"], "batch": 1}
        tp = stage_throughput(ins, mp)
        initial_replicas[i] = max(1, math.ceil(rate_confidence(inferline_base_arrival) / tp))
elif adapter_type == "il":
    initial_cpus = [1] * num_stages
    initial_batches = [1] * num_stages
    initial_gpus = [pipeline_config["stages"][stage]["model_params"]["max_gpu"] for stage in range(num_stages)]
    for i in range(num_stages):
        tp = 1000 // stage_latency({"cpu": initial_cpus[i], "gpu": initial_gpus[i], "batch": 1}, pipeline_config["stages"][i]["model_params"])
        initial_replicas[i] = max(1, math.ceil(rate_confidence(inferline_base_arrival) / tp))
    
    def get_cost(replicas, gpus, cpus):
        cost = 0
        for i in range(num_stages):
            cost += replicas[i] * ((gpus[i] * 0.01) * COST_G + cpus[i] * COST_C + pipeline_config["stages"][i]["model_params"]["RAM"])
        return cost
    
    def check_feasiblity(batch_list, gpu_list, cpu_list, replica_list):
        e2e = 0
        for stage in range(num_stages):
            if gpu_list[stage] > 0:
                max_batch = pipeline_config["stages"][stage]["model_params"]["max_gpu_batch"]
            else:
                max_batch = pipeline_config["stages"][stage]["model_params"]["max_cpu_batch"]
            if batch_list[stage] > max_batch:
                return False
            l = stage_latency({"cpu": cpu_list[stage], "gpu": gpu_list[stage], "batch": batch_list[stage]}, pipeline_config["stages"][stage]["model_params"])
            tp = replica_list[stage] * int(1000 * batch_list[stage] / l)
            print("hhhhhhhhhhhhhhhh", tp,  rate_confidence(inferline_base_arrival), replica_list, batch_list, l)
            if tp < rate_confidence(inferline_base_arrival):
                return False
            e2e += l + get_queuing(batch_list[stage], inferline_average_arrival)
        if e2e > SLO:
            return False
        return True
    
    
    actions = ["IB", "RR", "DH"]
    while True:
        best = None
        for stage in range(num_stages):
            for action in actions:
                if action == "IB":
                    batches_clone = initial_batches[:]
                    batches_clone[stage] += 1
                    if initial_gpus[stage] > 0:
                        max_batch = pipeline_config["stages"][stage]["model_params"]["max_gpu_batch"]
                    else:
                        max_batch = pipeline_config["stages"][stage]["model_params"]["max_cpu_batch"]
                    if batches_clone[stage] > max_batch:
                        continue
                    if check_feasiblity(batches_clone, initial_gpus, initial_cpus, initial_replicas):
                        if best is None:
                            best = {"batch": batches_clone, "gpu": initial_gpus, "cpu": initial_cpus, "replica": initial_replicas}
                elif action == "RR":
                    replicas_clone = initial_replicas[:]
                    replicas_clone[stage] -= 1
                    if replicas_clone[stage] < 1:
                        continue
                    if check_feasiblity(initial_batches, initial_gpus, initial_cpus, replicas_clone):
                        if best is None:
                            best = {"batch": initial_batches, "gpu": initial_gpus, "cpu": initial_cpus, "replica": replicas_clone}
                        elif get_cost(replicas_clone, initial_gpus, initial_cpus) < get_cost(best["replica"], best["gpu"], best["cpu"]):
                            best = {"batch": initial_batches, "gpu": initial_gpus, "cpu": initial_cpus, "replica": replicas_clone}
                elif action == "DH":
                    gpu_clone = initial_gpus[:]
                    cpu_clone = initial_cpus[:]
                    if gpu_clone[stage] > GPU_SCALING_STEP:
                        gpu_clone[stage] -= GPU_SCALING_STEP
                    elif gpu_clone[stage] == pipeline_config["stages"][stage]["model_params"]["base_gpu"]:
                        if pipeline_config["stages"][stage]["model_params"].get("disable_cpu", "false").lower() == "true":
                            continue
                        gpu_clone[stage] = 0
                        cpu_clone[stage] = pipeline_config["stages"][stage]["model_params"]["max_cpu"]
                    else:
                        cpu_clone[stage] -= 1
                        if cpu_clone[stage] < 1:
                            continue
                    if check_feasiblity(initial_batches, gpu_clone, cpu_clone, initial_replicas):
                        if best is None:
                            best = {"batch": initial_batches, "gpu": gpu_clone, "cpu": cpu_clone, "replica": initial_replicas}
                        elif get_cost(initial_replicas, gpu_clone, cpu_clone) < get_cost(best["replica"], best["gpu"], best["cpu"]):
                            best = {"batch": initial_batches, "gpu": gpu_clone, "cpu": cpu_clone, "replica": initial_replicas}
        if best is None:
            break
        initial_batches = best["batch"]
        initial_gpus = best["gpu"]
        initial_cpus = best["cpu"]
        initial_replicas = best["replica"]
elif adapter_type in [project_name, "vcg"]:
    if workload_type == "twitter":
        for i in range(num_stages):
            mp = pipeline_config["stages"][i]["model_params"]
            initial_gpus[i] = mp["base_gpu"]
            ins = {"cpu": 1, "gpu": mp["base_gpu"], "batch": 1}
            tp = stage_throughput(ins, mp)
            initial_replicas[i] = max(1, math.ceil(rate_confidence(inferline_base_arrival) / tp))
    elif workload_type == "manual":
        for i in range(num_stages):
            mp = pipeline_config["stages"][i]["model_params"]
            if pipeline_name == "prefillonlyqwen":
                initial_gpus[i] = 20
                initial_batches[i] = 2
            elif pipeline_name == "decodeonlyqwen":
                initial_gpus[i] = 10
                initial_batches[i] = 16
            elif pipeline_name == "prefillonly":
                initial_gpus[i] = 20
                initial_batches[i] = 2
            elif pipeline_name == "video":
                pipeline_config["INTERFERENCE_DELTA_THRESHOLD"] = 0.4
                if i == 0:
                    initial_gpus[i] = 30
                    initial_batches[i] = 14
                else:
                    initial_gpus[i] = mp["base_gpu"]
                    initial_batches[i] = 14
            initial_replicas[i] = 1

drop_after = int(SLO * DROP_MULTIPLIER)

ADAPTER_DEPLOY_NAME = f"{project_name}-pipeline-{pipeline_name}-adapter"

QUEUE_PORT = 8000
ADAPTER_PORT = 8000

REDIS_SERVICE_NAME = f"{project_name}-redis"
REDIS_PORT = 6379

EXPORTER_IP = os.environ["NODE_IP"]
EXPORTER_PORT = os.environ["EXPORTER_PORT"]
EXPORTER_METRICS_PORT = os.environ["EXPORTER_METRICS_PORT"]
assert int(EXPORTER_METRICS_PORT) in [8009, 8019, 8029]  # targets in prometheus.yml

print(f"{initial_cpus=}")
print(f"{initial_gpus=}")
print(f"{initial_batches=}")
print(f"{initial_replicas=}")
print(f"inferline_base_arrival={inferline_base_arrival}")
print(f"max workload={max(workload)}")


REDIS_PIPELINE_KEY = f"{project_name}-pipeline-{pipeline_name}"

def get_redis():
    try:
        service = get_service(REDIS_SERVICE_NAME, "default")
    except Exception as e:
        raise RuntimeError(
            f"{REDIS_SERVICE_NAME} not found in namespace default. "
            "Start scheduler/scheduler_extender.py first."
        ) from e
    return service["cluster_ip"], service["port"]


def clear_redis_pipeline_state(redis_host, redis_port):
    redis.Redis(redis_host, redis_port).delete(REDIS_PIPELINE_KEY)


def deploy_queues():
    """Deploy one queue Deployment per stage (queue-<stage_name>)."""
    for i in range(num_stages):
        stage_name = pipeline_config["stages"][i]["stage_name"]
        queue_labels = {
            "pipeline": pipeline_name,
            "component": "queue",
            "project": project_name,
            "stage": f"queue-{stage_name}",
        }
        env_vars = {
            "QUEUE_PORT": f"{QUEUE_PORT}",
            "STAGE_INDEX": str(i),
            "PYTHONUNBUFFERED": "1",
            "DROP_AFTER": drop_after,
            "PIPELINE_SLO": SLO,
            "EXPORT_REQUESTS_TOTAL": 1,
        }
        # Decode-only submits base64 KV caches; allow large queue bodies.
        if pipeline_name in DECODE_ONLY_PIPELINES:
            env_vars["QUEUE_MAX_BODY"] = str(1024 ** 3)

        create_deployment(
            f"queue-{stage_name}",
            [
                {
                    "name": f"queue-{stage_name}-container",
                    "image": f"mehransi/main:{project_name}-queue",
                    "request_mem": "1G",
                    "request_cpu": "1",
                    "limit_mem": "1G",
                    "limit_cpu": "1",
                    "image_pull_policy": "Always",
                    "env_vars": env_vars,
                    "container_ports": [QUEUE_PORT],
                }
            ],
            replicas=1,
            namespace=namespace,
            labels=queue_labels,
        )
        create_service(
            f"queue-{stage_name}-svc",
            target_port=QUEUE_PORT,
            port=QUEUE_PORT,
            selector=queue_labels,
            namespace=namespace,
        )


def deploy_adapter(next_target_endpoints, prometheus_endpoint, queue_endpoints, redis_host, redis_port):
    dns_server = get_service("kube-dns", namespace="kube-system")["cluster_ip"]
    dns_port = 53
    adapter_labels = {
        "project": project_name,
        "pipeline": pipeline_name,
        "component": "adapter",
    }
    for i in range(num_stages):
        env_vars = pipeline_config["stages"][i]["container_config"]["env_vars"]
        env_vars["NEXT_TARGET_ENDPOINT"] = f"http://{next_target_endpoints[i]}"
        env_vars["QUEUE_ENDPOINT"] = f"http://{queue_endpoints[i]}"

    create_deployment(
        ADAPTER_DEPLOY_NAME,
        [
            {
                "name": f"{ADAPTER_DEPLOY_NAME}-container",
                "image": f"mehransi/main:{project_name}-adapter",
                "request_mem": "1G",
                "request_cpu": "1",
                "limit_mem": "1G",
                "limit_cpu": "1",
                "image_pull_policy": "Always",
                "env_vars": {
                    "ADAPTER_MODE": "pipeline",
                    "PIPELINE_NAME": pipeline_name,
                    "FIRST_DECIDE_DELAY_MINUTES": f"{FIRST_DECIDE_DELAY_MINUTES}",
                    "ADAPTER_TYPE": adapter_type,
                    "DECISION_INTERVAL": str(DECISION_INTERVAL),
                    "STD_ADDITION": str(STD_ADDITION),
                    "QUEUEING_DIST": str(QUEUEING_DIST),
                    "VERTICAL_STABILIZATION": str(VERTICAL_STABILIZATION_STEPS),
                    "K8S_IN_CLUSTER_CLIENT": "true",
                    "PYTHONUNBUFFERED": "1",
                    "DNS_SERVER_IP": dns_server,
                    "DNS_SERVER_PORT": dns_port,
                    "PROMETHEUS_ENDPOINT": f"http://{prometheus_endpoint}",
                    "REDIS_HOST": redis_host,
                    "REDIS_PORT": redis_port,
                    "SCHEDULER_NAME": POD_SCHEDULER_NAME,
                    "SCHEDULER_HOST": f"{os.environ['NODE_IP']}",
                    "SCHEDULER_PORT": "9999",
                    "K8S_NAMESPACE": namespace,
                    "LATENCY_SLO": SLO,
                    "LATENCY_SLO_PERCENTILE": str(SLO_PERCENTILE),
                    "LATENCY_MULTIPLIER": str(LATENCY_MULTIPLIER),
                    "DEVICE_MEMORY": str(DEVICE_MEMORY),
                    "INTERFERENCE_DELTA_THRESHOLD": str(pipeline_config.get("INTERFERENCE_DELTA_THRESHOLD", 0.1)),
                    "SCALE_OUT_THRESHOLD": str(pipeline_config.get("scale_out_threshold", 0.75)),
                    "DEFAULT_DELTA_ZERO": DEFAULT_DELTA_ZERO,
                    "COST_C": COST_C,
                    "COST_G": COST_G,
                    "GPU_SCALING_STEP": GPU_SCALING_STEP,

                    "MODEL_PARAMS_BY_STAGE": json.dumps(
                        {i: pipeline_config["stages"][i]["model_params"] for i in range(num_stages)}
                    ),
                    "CONTAINER_CONFIG_BY_STAGE": json.dumps(
                        {i: pipeline_config["stages"][i]["container_config"] for i in range(num_stages)}
                    ),
                    "POD_VOLUMES_BY_STAGE": json.dumps(
                        {i: pipeline_config["stages"][i]["pod_volumes"] for i in range(num_stages)}
                    ),
                    "POD_LABELS_BY_STAGE": json.dumps(
                        {i: pipeline_config["stages"][i]["pod_labels"] for i in range(num_stages)}
                    ),
                    "STAGE_NAMES": json.dumps(
                        {i: pipeline_config["stages"][i]["stage_name"] for i in range(num_stages)}
                    ),
                    "POD_PORTS": json.dumps(
                        {i: pipeline_config["stages"][i]["port"] for i in range(num_stages)}
                    ),
                },
                "container_ports": [ADAPTER_PORT],
            }
        ],
        replicas=1,
        namespace=namespace,
        labels=adapter_labels,
    )
    create_service(
        f"{ADAPTER_DEPLOY_NAME}-svc",
        target_port=ADAPTER_PORT,
        port=ADAPTER_PORT,
        selector=adapter_labels,
        namespace=namespace,
    )


def initialize_adapter(adapter_ip):
    initial_per_stage = {}
    for i in range(num_stages):
        initial_per_stage[i] = [
            {
                "cpu": initial_cpus[i],
                "gpu": initial_gpus[i],
                "batch": initial_batches[i],
                "batch_timeout": get_queuing(initial_batches[i], inferline_base_arrival)
            }
            for _ in range(initial_replicas[i])
        ]
    adict = {"inferline_base_arrival": inferline_base_arrival, "configs": initial_per_stage}
    if adapter_type == "vcg":
        sl = {}
        for i in range(num_stages):
            sl[i] = stage_latency({"cpu": initial_cpus[i], "gpu": initial_gpus[i], "batch": 1}, pipeline_config["stages"][i]["model_params"])
        sl_min = min(sl.values())

        shares = {}
        for i in range(num_stages):
            shares[i] = sl[i] / sl_min
        latency_budgets = {}
        for i in range(num_stages):
            latency_budgets[i] = int(pipeline_config["SLO"] * shares[i] / (sum(shares.values())))
        adict["latency_budgets"] = latency_budgets
        print(f"{latency_budgets=}")

    response = requests.post(
        f"http://{adapter_ip}:{ADAPTER_PORT}/initialize",
        data=json.dumps(adict),
        headers={"Content-type": "application/json", "Accept": "application/json"},
    )
    response.raise_for_status()
    body = response.json()
    if not body.get("success"):
        raise RuntimeError(f"Adapter initialize failed: {body.get('message', body)}")


def _get_value(prom_res, divide_by=1, should_round=True):
    for tup in prom_res:
        if tup[1] != "NaN":
            v = float(tup[1]) / divide_by
            if should_round:
                return round(v, 3)
            return v


def query_metrics(prom_endpoint, event: Event):
    async def get_metrics(prom: PrometheusClient):
        loop = asyncio.get_event_loop()
        percentiles = {99: None, 95: None, 90: None, 50: None}
        models = {}

        for pl in percentiles.keys():
            percentiles[pl] = loop.run_in_executor(
                None,
                lambda pl=pl: prom.get_instant(
                    f'histogram_quantile(0.{pl}, sum(rate({pipeline_name}_e2e_latency_bucket[{2}s])) by (le))'
                ),
            )
        models[f"queue_stage0"] = loop.run_in_executor(
            None,
            lambda: prom.get_instant(
                f'histogram_quantile(0.99, sum(rate(queue_stage0_latency_bucket[{2}s])) by (le))'
            )
        )
        for s in range(num_stages):
            stage_name = pipeline_config["stages"][s]["stage_name"]
            
            models[f"{stage_name}_latency"] = loop.run_in_executor(
                None,
                lambda stage_name=stage_name: prom.get_instant(
                    f'histogram_quantile(0.99, sum(rate({stage_name}_latency_bucket[{2}s])) by (le))'
                ),
            )

        if IS_LLM:
            for m in ["ttft", "tpot"]:
                models[m] = loop.run_in_executor(
                    None,
                    lambda m=m: prom.get_instant(
                        f'histogram_quantile(0.99, sum(rate(llm_{m}_latency_bucket[{2}s])) by (le))'
                    ),
                )

        cost = loop.run_in_executor(
            None,
            lambda: prom.get_instant(
                f'sum(last_over_time({project_name}_cost{{pipeline="{pipeline_name}"}}[{2}s]))'
            ),
        )

        rate = loop.run_in_executor(
            None,
            lambda: prom.get_instant(
                f'sum(rate(queue_requests_total{{stage="stage-0"}}[{2}s]))'
            ),
        )

        total_requests = loop.run_in_executor(
            None,
            lambda: prom.get_instant(f'queue_requests_total{{stage="stage-0"}}'),
        )

        if IS_LLM:
            within_ttft = loop.run_in_executor(
                None,
                lambda: prom.get_instant(
                    f'sum(rate(llm_ttft_latency_bucket{{le="{TTFT_SLO / 1000}"}}[2s])) / '
                    f'sum(rate(llm_ttft_latency_count[2s]))'
                ),
            )
            within_tpot = loop.run_in_executor(
                None,
                lambda: prom.get_instant(
                    f'sum(rate(llm_tpot_latency_bucket{{le="{TPOT_SLO / 1000}"}}[2s])) / '
                    f'sum(rate(llm_tpot_latency_count[2s]))'
                ),
            )
        else:
            within_slo = loop.run_in_executor(
                None,
                lambda: prom.get_instant(
                    f'sum(rate({pipeline_name}_e2e_latency_bucket{{le="{SLO / 1000}"}}[2s])) / '
                    f'sum(rate({pipeline_name}_e2e_latency_count[2s]))'
                ),
            )

        processed_rate = loop.run_in_executor(
            None,
            lambda: prom.get_instant(
                f'sum(rate({pipeline_name}_e2e_latency_count[2s]))'
            ),
        )

        drop_rate = loop.run_in_executor(
            None,
            lambda: prom.get_instant(f"sum(rate(queue_dropped_total[{2}s]))"),
        )

        for pl in percentiles.keys():
            percentiles[pl] = _get_value(await percentiles[pl])
        for m in models.keys():
            models[m] = _get_value(await models[m])

        result = {
            **percentiles,
            **models,
            "cost": _get_value(await cost),
            "rate": _get_value(await rate),
            "total_requests": _get_value(await total_requests),
            "processed_rate": _get_value(await processed_rate),
            "drop_rate": _get_value(await drop_rate),
            "timestamp": datetime.now().isoformat(),
        }
        if IS_LLM:
            result["within_ttft"] = _get_value(await within_ttft)
            result["within_tpot"] = _get_value(await within_tpot)
        else:
            result["within_slo"] = _get_value(await within_slo)
        return result

    prom = PrometheusClient(prom_endpoint)
    time.sleep(1)
    while True:
        if event.is_set():
            break
        time.sleep(GET_METRICS_INTERVAL)
        metrics = asyncio.run(get_metrics(prom))
        filepath = (
            f"./{pipeline_name}_{adapter_type}_{workload_type}_{SLO}_{drop_after}_series_r{repetition}.csv"
        )
        file_exists = os.path.exists(filepath)
        with open(filepath, "a") as f:
            field_names = [*list(metrics.keys())]
            writer = csv.DictWriter(f, fieldnames=field_names)
            if not file_exists:
                writer.writeheader()

            writer.writerow(metrics)



def _tokenizer_for_pipeline(name):
    from transformers import AutoTokenizer

    model_id = TOKENIZER_BY_PIPELINE.get(name)
    if model_id is None:
        raise NotImplementedError(f"No tokenizer configured for pipeline {name}")
    return AutoTokenizer.from_pretrained(model_id)


def _tok_len(text, pipeline):
    return len(_tokenizer_for_pipeline(pipeline)(text).input_ids)


def make_prompt(target_len, pipeline=pipeline_name):
    best = None
    count = target_len
    for _ in range(4 * target_len + 64):
        text = " ".join(["the"] * count)
        length = _tok_len(text, pipeline)
        if best is None or abs(length - target_len) < abs(best[1] - target_len):
            best = (text, length)
        if length == target_len:
            return text, length
        count = max(0, count + (1 if length < target_len else -1))
    print(f"  warn: target {target_len} tokenizes to {best[1]}")
    return best


def make_kv_payload(seq_len, pipeline=pipeline_name):
    """Fabricate a zero KV cache for decode-only load generation.

    Only tensor shapes matter for decode latency; values are zeros.
    """
    import io
    import torch

    geom = DECODE_KV_BY_PIPELINE.get(pipeline)
    if geom is None:
        raise NotImplementedError(f"No KV geometry configured for pipeline {pipeline}")
    kv = []
    for _ in range(geom["num_layers"]):
        k = torch.zeros(1, geom["num_heads"], seq_len, geom["head_dim"], dtype=torch.float16)
        v = torch.zeros(1, geom["num_heads"], seq_len, geom["head_dim"], dtype=torch.float16)
        kv.append((k, v))
    buffer = io.BytesIO()
    torch.save({"kv": kv, "first_token": 1, "prompt_len": seq_len}, buffer)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def write_prometheus_config(metrics_port: int, k8s_namespace: str, path: str) -> None:
    """Write a Prometheus config scoped to one experiment."""
    config = f"""global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: adaip-latency
    metrics_path: /metrics
    scrape_interval: 1s
    static_configs:
      - targets: ["localhost:{metrics_port}"]
  - job_name: kubernetes-pods
    scrape_interval: 1s
    kubernetes_sd_configs:
      - kubeconfig_file: /etc/kube.config
        role: pod
        namespaces:
          names: [{k8s_namespace}]
"""
    with open(path, "w") as f:
        f.write(config)


if __name__ == "__main__":
    os.system(f"microk8s kubectl create ns {namespace}")
    os.system(
        f"microk8s kubectl create rolebinding default-pod-access --clusterrole=edit "
        f"--serviceaccount={namespace}:default --namespace={namespace}"
    )
    os.system(
        f"microk8s kubectl create clusterrole pod-resizer --verb=patch,update --resource=pods/resize"
    )
    os.system(
        f"microk8s kubectl create clusterrolebinding pod-resizer-binding "
        f"--clusterrole=pod-resizer --serviceaccount={namespace}:default"
    )

    prometheus_port = os.environ["PROMETHEUS_PORT"]  # e.g., 32000
    prometheus_container_name = f"{project_name}_{pipeline_name}_prometheus"
    prom_config_path = f"./prom/prometheus_{namespace}_{pipeline_name}.yml"
    kube_config_path = f"./prom/kube_{namespace}_{pipeline_name}.config"
    write_prometheus_config(int(EXPORTER_METRICS_PORT), namespace, prom_config_path)

    os.system(f"docker stop {prometheus_container_name}")
    time.sleep(1)
    os.system(f"docker rm {prometheus_container_name}")
    time.sleep(1)

    os.system(f"microk8s config > {kube_config_path}")

    os.system(
        f"docker run --name {prometheus_container_name} -d --net=host "
        f"-v {kube_config_path}:/etc/kube.config "
        f"-v {prom_config_path}:/etc/prometheus.yml "
        f"prom/prometheus --config.file=/etc/prometheus.yml --web.listen-address=0.0.0.0:{prometheus_port}"
    )

    deploy_queues()

    for i in range(num_stages):
        wait_till_pod_is_ready(
            f"queue-{pipeline_config['stages'][i]['stage_name']}", namespace
        )

    queue_endpoints = {}
    for i in range(num_stages):
        stage_name = pipeline_config["stages"][i]["stage_name"]
        queue_endpoints[i] = (
            get_service(f"queue-{stage_name}-svc", namespace=namespace)["cluster_ip"]
            + f":{QUEUE_PORT}"
        )

    next_target_endpoints = {}
    for i in range(num_stages - 1):
        next_target_endpoints[i] = queue_endpoints[i + 1]
    next_target_endpoints[num_stages - 1] = f"{EXPORTER_IP}:{EXPORTER_PORT}"

    redis_host, redis_port = get_redis()
    # Clear stale adapter state before deploy so a crashed prior run cannot
    # skip /initialize or shorten the adaptation_signal warm-up delay.
    clear_redis_pipeline_state(redis_host, redis_port)

    prometheus_endpoint = f"{os.environ['NODE_IP']}:{prometheus_port}"

    deploy_adapter(next_target_endpoints, prometheus_endpoint, queue_endpoints, redis_host, redis_port)
    wait_till_pod_is_ready(ADAPTER_DEPLOY_NAME, namespace)
    adapter_ip = get_service(f"{ADAPTER_DEPLOY_NAME}-svc", namespace=namespace)["cluster_ip"]

    time.sleep(10)
    initialize_adapter(adapter_ip)
    time.sleep(2)

    if pipeline_name == "video":
        im = cv2.imread(f"./zidane.jpg")
        im = cv2.resize(im, dsize=(640, 640), interpolation=cv2.INTER_CUBIC)
        encoded = base64.b64encode(cv2.imencode(".jpeg", im)[1].tobytes()).decode("utf-8")
    elif pipeline_name in DECODE_ONLY_PIPELINES:
        seq_len = pipeline_config["stages"][0]["model_params"].get("seq_len", 128)
        encoded = make_kv_payload(seq_len, pipeline=pipeline_name)
    elif pipeline_name in LLM_PIPELINES:
        seq_len = pipeline_config["stages"][0]["model_params"].get("seq_len", 128)
        encoded, _ = make_prompt(seq_len, pipeline=pipeline_name)
    else:
        raise NotImplementedError(f"Workload encoding not defined for pipeline {pipeline_name}")

    counter = Manager().Value("i", value=0)

    class MyLoadTester(BarAzmoon):
        def get_request_data(self):
            global counter
            counter.value += 1
            return counter.value, json.dumps(
                {"data": encoded, "id": counter.value, "sent_at": str(datetime.now())}
            )

        def process_response(self, sent_data_id: str, response: json):
            pass

    if IS_LLM:
        exporter_args = [str(TTFT_SLO / 1000), str(TPOT_SLO / 1000)]
    else:
        exporter_args = [str(SLO / 1000)]
    exporter = subprocess.Popen(
        ["python", f"pipelines/exporter_pipeline_{pipeline_name}.py", *exporter_args, str(EXPORTER_PORT), str(EXPORTER_METRICS_PORT)]
    )
    time.sleep(FIRST_DECIDE_DELAY_MINUTES * 10)
    event = Event()
    query_task = Thread(target=query_metrics, args=(prometheus_endpoint, event))
    query_task.start()

    svc = get_service(
        f"queue-{pipeline_config['stages'][0]['stage_name']}-svc", namespace
    )

    tester = MyLoadTester(
        workload=workload,
        endpoint=f"http://{svc['cluster_ip']}:{svc['port']}/submit",
        http_method="post",
    )
    count, success = tester.start()
    print("Load tester finished", count, success)
    event.set()
    query_task.join()
    utcnow = str(datetime.utcnow().timestamp())
    requests.post(
        f"http://{EXPORTER_IP}:{EXPORTER_PORT}/save",
        data=json.dumps(
            {"adapter": f"{adapter_type}_{workload_type}_{SLO}_{drop_after}_r{repetition}"}
        ),
    )
    os.system(
        f"microk8s kubectl logs -n {namespace} deployment/{ADAPTER_DEPLOY_NAME} > "
        f"./{pipeline_name}_{adapter_type}_{workload_type}_adapter_logs_r{repetition}_{utcnow}.log"
    )
    for i in range(num_stages):
        stage_name = pipeline_config["stages"][i]["stage_name"]
        os.system(
            f"microk8s kubectl logs -n {namespace} deployment/queue-{stage_name} > "
            f"./{pipeline_name}_{adapter_type}_{workload_type}_stage{i}_queue_logs_r{repetition}_{utcnow}.log"
        )
    os.system(f"microk8s kubectl delete ns {namespace}")
    os.system(f"docker stop {prometheus_container_name}")
    time.sleep(1)
    os.system(f"docker rm {prometheus_container_name}")
    time.sleep(1)
    os.system(f"kill -9 {exporter.pid}")
    clear_redis_pipeline_state(redis_host, redis_port)
    time.sleep(10)


#  NODE_IP="192.168.0.105" K8S_NAMESPACE="mehran" EXPORTER_PORT="8008" EXPORTER_METRICS_PORT="8009" PROMETHEUS_PORT="32000" python starter.py prefillonly adaip twitter 1