
import os
import sys
import subprocess
import time
import json
import requests
import cv2
import base64
import math


from kube_resources.pods import create_pod, get_pod, update_pod
from kube_resources.deployments import create_deployment
from kube_resources.services import create_service, get_service


dirname = os.path.dirname(__file__)

namespace = "mehran"
model_name_cc = sys.argv[1]
model_name = model_name_cc.lower()
model_variant = sys.argv[2]
QUEUE_PORT = 8000
EXPORTER_IP = os.environ["NODE_IP"]
EXPORTER_PORT = 8008
MODEL_PORT = 8000

with open(f"{dirname}/../experiment_params/{model_name}.json") as f:
    container_config = json.load(f)

gpu_mem_stats = {
    "detector": dict(constant=311, per_batch=63),  # FIXME: Make sure consistent with the model params
    "classifier": dict(constant=340, per_batch=13)
    # "classifier": dict(constant=353, per_batch=19.5), ResNet50 # FIXME: Make sure consistent with the model params
}

project_name = "adaip"
def deploy_queue():
    queue_labels = {
        "component": "queue",
        "stage": f"queue-{model_name}"
    }
    env_vars = {
        "QUEUE_PORT": f"{QUEUE_PORT}", "STAGE_INDEX": str(0), "PYTHONUNBUFFERED": "1", 
        "DROP_AFTER": "0", "PIPELINE_SLO": "1000", "EXPORT_REQUESTS_TOTAL": "1"
    }
    
    create_deployment(
        f"queue-{model_name}",
        [
            {
                "name": f"queue-{model_name}-container",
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
        labels=queue_labels
    )
    svc_name = f"queue-{model_name}-svc"
    create_service(
        svc_name,
        target_port=QUEUE_PORT,
        port=QUEUE_PORT,
        selector=queue_labels,
        namespace=namespace
    )
    return svc_name


def deploy_model(queue_endpoint):
    container_config["env_vars"]["MODEL_VARIANT"] = model_variant
    container_config["env_vars"]["QUEUE_ENDPOINT"] = f"http://{queue_endpoint}"
    container_config["env_vars"]["NEXT_TARGET_ENDPOINT"] = f"http://{EXPORTER_IP}:{EXPORTER_PORT}"
    create_pod(
        model_name,
        [{
            **container_config,
            "request_cpu": 1,
            "limit_cpu": 1,
            "limit_gpu": "1",
        }],
        volumes=[{"name": "mps-pipe", "host_path": {"path": "/tmp/nvidia-mps"}}],
        namespace=namespace, 
        runtime_class_name="nvidia",
        scheduler_name="my-gpu-scheduler", 
        annotations={"cpu.cores/request": "1"},
    )
    while True:
        time.sleep(0.05)
        pod = get_pod(model_name, namespace=namespace)
        if pod["pod_ip"] and pod["pod_ip"].lower() != "none":
            break

    while True:
        time.sleep(0.05)
        try:
            initialize_pod(f"{pod['pod_ip']}:{MODEL_PORT}", 1, 1, 10000)
            break
        except:
            pass
    
    return f"{pod['pod_ip']}:{MODEL_PORT}"


def initialize_pod(pod_endpoint, cpu, b, bt):
    response = requests.post(f"http://{pod_endpoint}/initialize", json={"threads": cpu, "batch_size": b, "batch_timeout": bt, "gpu_memory": 10000})
    print("initialization", response.text)
        

count = 0
def send(queue_endpoint, encoded, wait_response=False):
    global count
    count += 1
    ID = str(count)
    input_dict = {"data": encoded, "ID": ID}

    response = requests.post(f"http://{queue_endpoint}/submit", data=json.dumps(input_dict))
    
    if wait_response:
        response = requests.post(f"http://{EXPORTER_IP}:{EXPORTER_PORT}/get-result", json={"ID": ID})
    return ID, response


def promote(model_endpoint, mps, threading, batching):
    additional_kwargs = {}
    if mps != 0:
        threading = 1
        additional_kwargs["gpu_memory"] = gpu_mem_stats[model_name]["constant"] + batching * gpu_mem_stats[model_name]["per_batch"]
        additional_kwargs["gpu_memory"] = math.ceil(1.1 * additional_kwargs["gpu_memory"] / 1000) * 1000
    
    updating_configs = {**container_config}
    updating_configs.pop("env_vars")
    
    requests.post(f"http://192.168.0.105:9999/crupdate", json={"pod_name": model_name, "namespace": "mehran", "cpu": threading, "gpu": mps})
    update_pod(
        model_name,
        containers=[
            {
                "name": container_config["name"], "image": container_config["image"],
                "request_cpu": threading, "limit_cpu": threading
            }
        ],
        namespace=namespace
    )
    return requests.post(f"http://{model_endpoint}/reconfig", data=json.dumps({"mps_percent": mps, "threading": threading, "batch_size": batching, **additional_kwargs}))


if __name__ == "__main__":
    os.system(f"microk8s kubectl create ns {namespace}")
    
    queue_svc_name = deploy_queue()
    queue_svc = get_service(queue_svc_name, namespace=namespace)
    
    exporter = subprocess.Popen(["python", f"{dirname}/profiler_exporter.py", model_name_cc])
    
    model_endpoint = deploy_model(f"{queue_svc['cluster_ip']}:{QUEUE_PORT}")
    time.sleep(3)
    
    im = cv2.imread("zidane.jpg")
    if model_name == "classifier":
        # Preprocessing time is affected (minorly) by the image size
        im = cv2.resize(im, dsize=(486, 462), interpolation=cv2.INTER_CUBIC)
    if model_name == "detector":
        im = cv2.resize(im, dsize=(640, 640), interpolation=cv2.INTER_CUBIC)
    encoded = base64.b64encode(cv2.imencode(".jpeg", im)[1].tobytes()).decode("utf-8")


    if model_name in ["language_identification", "translation"]:
        encoded = "あなたの名前は何ですか？"
    
    for cpu in [1, 2, 3, 4]:
        for batch in [1, 2, 3, 4]:
            repeat = 128 * batch
            if batch == 1:
                repeat += 32
            start = time.perf_counter()
            response = promote(model_endpoint, 0, cpu, batch)
            print(response.text, round(time.perf_counter() - start, 3))
            
            c = 0
            for i in range(repeat):
                c += 1
                start = time.perf_counter()
                time.sleep(0.002)
                if c < repeat:
                    
                    ID, response = send(f"{queue_svc['cluster_ip']}:{QUEUE_PORT}", encoded)
                else:
                    time.sleep(0.1)
                    ID, response = send(f"{queue_svc['cluster_ip']}:{QUEUE_PORT}", encoded, wait_response=True)
                    if model_name != "detector":
                        print("Received for last", ID, json.loads(response.text), round(time.perf_counter() - start, 3), cpu, batch, c)
                    else:
                        print("Received for last", ID, round(time.perf_counter() - start, 3), cpu, batch, c)
            time.sleep(5)
    
    for mps in range(10, 101, 10):
        for batch in range(1, 17):
            repeat = 128 * batch
            start = time.perf_counter()
            response = promote(model_endpoint, mps, 1, batch)
            print(response.text, round(time.perf_counter() - start, 3))
            
            c = 0
            for i in range(repeat):
                c += 1
                start = time.perf_counter()
                if c < repeat:
                    ID, response = send(f"{queue_svc['cluster_ip']}:{QUEUE_PORT}", encoded)
                else:
                    ID, response = send(f"{queue_svc['cluster_ip']}:{QUEUE_PORT}", encoded, wait_response=True)
                    print(response.text if model_name != "detector" else "", round(time.perf_counter() - start, 3), mps, batch, c)
            time.sleep(5)
    
    requests.post(f"http://{EXPORTER_IP}:{EXPORTER_PORT}/save")
    
    os.system(f"microk8s kubectl delete ns {namespace}")
    time.sleep(1)
    os.system(f"kill -9 {exporter.pid}")
