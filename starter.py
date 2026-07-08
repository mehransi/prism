import asyncio
import base64
import csv
import cv2
import requests
import subprocess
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


os.system(f"mkdir -p {os.environ['HOME']}/.kube")
os.system(f"microk8s config > {os.environ['HOME']}/.kube/config")


from kube_resources.deployments import create_deployment
from kube_resources.services import create_service, get_service

from utils import wait_till_pod_is_ready


project_name = "adaip"

pipeline_name = sys.argv[1]
adapter_type = sys.argv[2]
assert adapter_type in [project_name, "fa2-cpu", "fa2-gpu", "rs"], (
    f"Adapter type must be one of {{{project_name}, fa2-cpu, fa2-gpu, rs}}"
)
workload_type = sys.argv[3]
assert workload_type in ["azure", "twitter", "manual"]

repetition = sys.argv[4]

POD_SCHEDULER_NAME = "default-scheduler"
if adapter_type in ["fa2-gpu", project_name, "rs"]:
    POD_SCHEDULER_NAME = "my-gpu-scheduler"

with open(f"experiment_params/{pipeline_name}.json") as f:
    pipeline_config = json.load(f)
    for stage in pipeline_config["stages"]:
        stage["container_config"] = json.load(open(f"experiment_params/{stage['stage_name']}.json"))


STD_ADDITION = 2
QUEUEING_DIST = "gamma"

namespace = "mehran"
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

wl_divider = 1
if workload_type == "twitter":
    wl_divider = 2 / 3
elif workload_type == "azure":
    wl_divider = 8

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


def stage_latency(instance, mp):
    if instance["gpu"] > 0:
        lat =  latency_gpu(instance["gpu"], instance["batch"], mp)
    else:
        lat = latency_cpu(instance["cpu"], instance["batch"], mp)
    return lat + 3 # Consider 3ms for queue and network overhead


def stage_throughput(instance, mp):
    return int(1000 * instance["batch"] / stage_latency(instance, mp))


initial_replicas = [1] * num_stages
initial_batches = [1] * num_stages
initial_cpus = [pipeline_config["stages"][i]["model_params"]["base_cpu"] for i in range(num_stages)]
initial_gpus = [0] * num_stages

if adapter_type == "fa2-cpu":
    for i in range(num_stages):
        mp = pipeline_config["stages"][i]["model_params"]
        ins = {"cpu": mp["base_cpu"], "gpu": 0, "batch": 1}
        tp = stage_throughput(ins, mp)
        initial_replicas[i] = max(1, math.ceil(max(workload[:30]) / max(1, tp)))
elif adapter_type == "fa2-gpu":
    for i in range(num_stages):
        mp = pipeline_config["stages"][i]["model_params"]
        initial_gpus[i] = mp["base_gpu"]
        ins = {"cpu": 1, "gpu": mp["base_gpu"], "batch": 1}
        tp = stage_throughput(ins, mp)
        initial_replicas[i] = max(1, math.ceil(max(workload[:30]) / max(1, tp)))
        if workload_type == "twitter":
            initial_batches[i] = 4
elif adapter_type == "rs":
    for i in range(num_stages):
        mp = pipeline_config["stages"][i]["model_params"]
        ins = {"cpu": mp["max_cpu"], "gpu": 0, "batch": 1}
        tp = stage_throughput(ins, mp)
        initial_cpus[i] = mp["max_cpu"]
        initial_replicas[i] = max(1, math.ceil(max(workload) / max(1, tp)))
elif adapter_type == project_name:
    if workload_type == "twitter":
        for i in range(num_stages):
            mp = pipeline_config["stages"][i]["model_params"]
            initial_gpus[i] = mp["base_gpu"]
            initial_replicas[i] = 2
            initial_batches[i] = 4
    else:
        for i in range(num_stages):
            mp = pipeline_config["stages"][i]["model_params"]
            ins = {"cpu": mp["min_cpu"], "gpu": 0, "batch": 1}
            tp = stage_throughput(ins, mp)
            initial_replicas[i] = max(1, math.ceil(max(workload[:30]) / max(1, tp)))


drop_after = int(SLO * DROP_MULTIPLIER)

ADAPTER_DEPLOY_NAME = f"{project_name}-pipeline-adapter"

QUEUE_PORT = 8000
ADAPTER_PORT = 8000

REDIS_SERVICE_NAME = f"{project_name}-redis"
REDIS_PORT = 6379

EXPORTER_IP = os.environ["NODE_IP"]
EXPORTER_PORT = 8008

print(f"{initial_cpus=}")
print(f"{initial_gpus=}")
print(f"{initial_batches=}")
print(f"{initial_replicas=}")
print(f"max workload={max(workload)}")


def deploy_or_get_redis():
    try:
        service = get_service(REDIS_SERVICE_NAME, namespace)
    except Exception:
        service = None

    if service:
        return service["cluster_ip"], service["port"]

    redis_labels = {"project": project_name, "component": "memory-db"}
    create_deployment(
        REDIS_SERVICE_NAME,
        [
            {
                "name": REDIS_SERVICE_NAME,
                "image": "redis:8.2.1",
                "request_mem": "1G",
                "request_cpu": "1",
                "limit_mem": "1G",
                "limit_cpu": "1",
                "container_ports": [REDIS_PORT],
            }
        ],
        replicas=1,
        namespace=namespace,
        labels=redis_labels,
    )
    service = create_service(
        REDIS_SERVICE_NAME,
        target_port=REDIS_PORT,
        port=REDIS_PORT,
        selector=redis_labels,
        namespace=namespace,
    )
    wait_till_pod_is_ready(REDIS_SERVICE_NAME, namespace)
    return service["cluster_ip"], service["port"]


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
                "batch_timeout": 0,
            }
            for _ in range(initial_replicas[i])
        ]
    requests.post(
        f"http://{adapter_ip}:{ADAPTER_PORT}/initialize",
        data=json.dumps(initial_per_stage),
        headers={"Content-type": "application/json", "Accept": "application/json"},
    )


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

    prometheus_port = 32000
    prometheus_container_name = f"{project_name}_prometheus"
    os.system(f"microk8s config > ./prom/kube.config")
    os.system(
        f"docker run --name {prometheus_container_name} -d --net=host -v ./prom:/etc "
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

    redis_host, redis_port = deploy_or_get_redis()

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
    elif pipeline_name == "llm":
        encoded = (
            "Explain the theory of relativity in simple terms that a curious "
            "high-school student would understand."
        )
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
        ["python", f"pipelines/exporter_pipeline_{pipeline_name}.py", *exporter_args]
    )
    time.sleep(FIRST_DECIDE_DELAY_MINUTES * 10)
    event = Event()
    query_task = Thread(target=query_metrics, args=(prometheus_endpoint, event))
    query_task.start()

    svc = get_service(
        f"queue-{pipeline_config['stages'][0]['stage_name']}-svc", "mehran"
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
