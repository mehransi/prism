from aiohttp import web
import json
import os
from kubernetes import client, config, watch
from kube_resources.pods import get_pod, update_pod
import multiprocessing
from filelock import FileLock

LOCK_FILE = "/tmp/mylock.lock"
lock = FileLock(LOCK_FILE)

config.load_kube_config()
v1 = client.CoreV1Api()
w = watch.Watch()

NAMESPACE = "mehran"
directory = os.path.dirname(__file__)
STATE_FILE = f"{directory}/cluster_resources.json"
pod_requests = {}

async def filter_nodes(data):
    global pod_requests
    print("in filter", data.keys())
    pod = data["Pod"]
    requested_gpu = int(pod.get("metadata", {}).get("annotations", {}).get("gpu.mps/request", 0))
    requested_cpu = int(pod.get("metadata", {}).get("annotations", {}).get("cpu.cores/request", 0))
    pod_requests[pod["metadata"]["name"] + "-" + pod["metadata"]["namespace"]] = {"gpu": requested_gpu, "cpu": requested_cpu}
    filtered = []

    for node in data["NodeNames"]:
        available_gpu = get_node_resource(node, "gpu")
        available_cpu = get_node_resource(node, "cpu")
        if available_gpu >= requested_gpu and available_cpu >= requested_cpu:
            filtered.append(node)
    print(filtered)
    return {
        "nodenames": filtered,
    }

async def prioritize_nodes(data):
    print("in score", data.keys())
    scores = []
    for node in data["NodeNames"]:
        available_gpu = get_node_resource(node, "gpu")
        score = min(available_gpu, 100)
        score += get_node_resource(node, "cpu")
        scores.append({"Host": node, "Score": score})

    print(scores)
    return scores

async def bind_node(data):
    global pod_requests
    print(f"Attempting to bind Pod {'PodName'} to Node {data['Node']}...\n")
    requested_gpu = pod_requests.pop(data["PodName"] + "-" + data["PodNamespace"])
    requested_cpu = requested_gpu["cpu"]
    requested_gpu = requested_gpu["gpu"]
    available_cpu = get_node_resource(data["Node"], "cpu")
    available_gpu = get_node_resource(data["Node"], "gpu")
    if requested_cpu > available_cpu or requested_gpu > available_gpu:
        return {"Error": "Not enough resources on the node!"}
    
    
    target = client.V1ObjectReference(
        api_version="v1",
        kind="Node",
        name=data["Node"]
    )
    
    binding_body = client.V1Binding(
        api_version="v1",
        kind="Binding",
        target=target,
        metadata=client.V1ObjectMeta(
            name=data["PodName"],
            namespace=data["PodNamespace"]
        )
    )
    try:
        v1.create_namespaced_pod_binding(
            name=data["PodName"],
            namespace=data["PodNamespace"], 
            body=binding_body,
            _preload_content=False,
        )
        update_node_resource(data["Node"], requested_cpu, requested_gpu)
        
        return {}
    except client.ApiException as e:
        print(f"❌ K8s API Bind failed (Status: {e.status}): {e.reason}")
        return {"Error": e.reason}
    except Exception as e:
        print(f"❌ An unexpected error occurred during K8s API Bind: {e}")
        return {"Error": str(e)}


async def crupdate(data):
    pod_name = data["pod_name"]
    namespace = data["namespace"]
    updating_cpu = data["cpu"]
    updating_gpu = data["gpu"]
    pod = get_pod(pod_name, namespace)
    available_cpu = get_node_resource(pod["node"], "cpu")
    available_gpu = get_node_resource(pod["node"], "gpu")
    current_gpu = int(pod.get("annotations", {}).get("gpu.mps/request", 0))
    current_cpu = int(pod.get("annotations", {}).get("cpu.cores/request", 0))
    if available_cpu < (updating_cpu - current_cpu) or available_gpu < (updating_gpu - current_gpu):
        return {"success": False, "message": "Not enough resources!"}
    
    
    if updating_cpu != current_cpu or updating_gpu != current_gpu:
        update_pod(
            pod_name,
            containers=[
                {
                    "name": pod["containers"][0]["name"], "image": pod["containers"][0]["image"],
                }
            ],
            namespace=namespace,
            annotations={"gpu.mps/request": str(updating_gpu), "cpu.cores/request": str(updating_cpu)},
            resize=False  # Ignoring metadata when resize True
        )
        update_node_resource(pod["node"], updating_cpu - current_cpu, updating_gpu - current_gpu)
        
    return {"success": True}


def get_node_resource(node_name, resource_type):
    with lock:
        with open(STATE_FILE, "r") as f:
            data = json.load(f)
        return data[node_name][resource_type]["capacity"] - data[node_name][resource_type]["used"]

def update_node_resource(node_name, modif_cpu, modif_gpu):
    with lock:
        with open(STATE_FILE, "r") as f:
            resources = json.load(f)
            resources[node_name]["cpu"]["used"] += modif_cpu
            resources[node_name]["gpu"]["used"] += modif_gpu
        with open(STATE_FILE, "w") as f:
            json.dump(resources, f, indent=2)

app = web.Application()

async def filter_endpoint(request):
    data = await request.json()
    return web.json_response(await filter_nodes(data))


async def score_endpoint(request):
    data = await request.json()
    return web.json_response(await prioritize_nodes(data))

async def bind_endpoint(request):
    data = await request.json()
    return web.json_response(await bind_node(data))

async def crupdate_endpoint(request):
    data = await request.json()
    return web.json_response(await crupdate(data))

app.add_routes(
    [
        web.post("/filter", filter_endpoint),
        web.post("/prioritize", score_endpoint),
        web.post("/bind", bind_endpoint),
        web.post("/crupdate", crupdate_endpoint),
    ]
)

def event_watcher():
    # Watch for pod deletion events and update file dynamically
    for event in w.stream(v1.list_namespaced_pod, namespace=NAMESPACE):
        obj = event["object"]
        print("Event:", event["type"], "kind:", obj.kind, "namespace:", obj.metadata.namespace, "name:", obj.metadata.name, "node:", obj.spec.node_name)

        print(obj.metadata.annotations, obj.spec.scheduler_name)
        print()
        if obj.spec.scheduler_name != "default-scheduler" and event["type"] == "DELETED" and obj.spec.node_name:
            using_gpu = int(obj.metadata.annotations.get("gpu.mps/request", 0))
            using_cpu = int(obj.metadata.annotations.get("cpu.cores/request", 0))
            update_node_resource(obj.spec.node_name, -using_cpu, -using_gpu)
        

if __name__ == '__main__':
    p = multiprocessing.Process(target=event_watcher,)
    p.start()
    web.run_app(app, host="0.0.0.0", port=9999)
    p.join()
