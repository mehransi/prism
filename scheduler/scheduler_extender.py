from aiohttp import web
import asyncio
import json
import os
import redis
import joblib
import time
from kubernetes import client, config, watch
from kube_resources.pods import get_pod, update_pod
import multiprocessing
from filelock import FileLock
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from dataclasses import dataclass


project_name = "adaip"
LOCK_FILE = "/tmp/mylock.lock"
lock = FileLock(LOCK_FILE)

config.load_kube_config()
v1 = client.CoreV1Api()
w = watch.Watch()

NAMESPACE = "default"  # Redis pod namespace
directory = os.path.dirname(__file__)
STATE_FILE = f"{directory}/cluster_resources.json"
pod_requests = {}

DESCRIPTOR_FILE = f"{directory}/node_descriptors.json"
DESCRIPTOR_LOCK_FILE = "/tmp/adaip_descriptors.lock"
desc_lock = FileLock(DESCRIPTOR_LOCK_FILE)

NODE_CHANGED_CHANNEL = "adaip-node-changed"
REDIS_SERVICE_NAME = f"{project_name}-redis"
REDIS_POD_NAME = REDIS_SERVICE_NAME
REDIS_NAMESPACE = "default"
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))

NOTIFY_DEFAULT = False if os.environ.get("NOTIFY_DEFAULT") == "0" else True
print("NOTIFY_DEFAULT", NOTIFY_DEFAULT)

time.sleep(2)

INTERFERENCE_ANN = {
    "model": f"{project_name}.interference/model",
    "batch": f"{project_name}.interference/batch",
    "seq": f"{project_name}.interference/seq",
    "out": f"{project_name}.interference/out",
    "latency": f"{project_name}.interference/latency",
}

DEFAULT_COEFFICIENTS = f"{directory}/coefficients.json"

BYTES_PER_GB = 1e9
FLOPS_PER_TFLOP = 1e12

_RF = None
_COEFFS = None
_redis_client = None
_redis_host = None
_redis_port = None


def _pod_key(pod_name: str, namespace: str) -> str:
    return f"{pod_name}-{namespace}"


def _load_descriptors() -> dict:
    if not os.path.exists(DESCRIPTOR_FILE):
        return {}
    try:
        with open(DESCRIPTOR_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return {}


def _write_descriptors(data: dict):
    with open(DESCRIPTOR_FILE, "w") as f:
        json.dump(data, f, indent=2)


def _interference_snapshot(desc: dict) -> tuple:
    return (
        desc.get("node"),
        desc.get("model"),
        int(desc.get("batch", 1)),
        int(desc.get("gpu", 0)),
        int(desc.get("seq", 0) or 0),
        int(desc.get("out", 0) or 0),
        round(float(desc.get("latency", 0) or 0), 9),
    )


def _get_existing_descriptor(pod_key: str) -> dict | None:
    with desc_lock:
        for node_descs in _load_descriptors().values():
            if pod_key in node_descs:
                return node_descs[pod_key]
    return None


def _upsert_descriptor(desc: dict):
    node = desc.get("node")
    pod_key = _pod_key(desc["pod_name"], desc["namespace"])
    desc["pod_key"] = pod_key
    with desc_lock:
        data = _load_descriptors()
        # Drop any stale entry for this pod (e.g. it moved nodes).
        for existing_node in list(data.keys()):
            data[existing_node].pop(pod_key, None)
        if node is not None:
            data.setdefault(node, {})[pod_key] = desc
        _write_descriptors(data)
    return node


def register_descriptor(desc: dict, *, notify: bool = NOTIFY_DEFAULT):
    """Store/refresh a pod's interference descriptor; optionally notify adapters."""
    if not notify:
        return
    node = _upsert_descriptor(desc)
    if notify:
        publish_node_changed(node)


def remove_descriptor(pod_name: str, namespace: str):
    if not NOTIFY_DEFAULT:
        return
    pod_key = _pod_key(pod_name, namespace)
    changed_nodes = []
    with desc_lock:
        data = _load_descriptors()
        for node in list(data.keys()):
            if pod_key in data[node]:
                del data[node][pod_key]
                changed_nodes.append(node)
        _write_descriptors(data)
    for node in changed_nodes:
        publish_node_changed(node)


def deploy_or_get_redis():
    redis_labels = {"project": project_name, "component": "memory-db"}

    try:
        v1.read_namespaced_pod(REDIS_POD_NAME, REDIS_NAMESPACE)
    except client.ApiException as e:
        if e.status != 404:
            raise
    else:
        v1.delete_namespaced_pod(REDIS_POD_NAME, REDIS_NAMESPACE)
        while True:
            try:
                v1.read_namespaced_pod(REDIS_POD_NAME, REDIS_NAMESPACE)
                time.sleep(1)
            except client.ApiException as e:
                if e.status == 404:
                    break
                raise

    v1.create_namespaced_pod(
        namespace=REDIS_NAMESPACE,
        body=client.V1Pod(
            metadata=client.V1ObjectMeta(
                name=REDIS_POD_NAME,
                labels=redis_labels,
            ),
            spec=client.V1PodSpec(
                containers=[
                    client.V1Container(
                        name=REDIS_POD_NAME,
                        image="redis:8.2.1",
                        ports=[client.V1ContainerPort(container_port=REDIS_PORT)],
                        resources=client.V1ResourceRequirements(
                            requests={"cpu": "1", "memory": "1G"},
                            limits={"cpu": "1", "memory": "1G"},
                        ),
                    )
                ]
            ),
        ),
    )

    try:
        v1.read_namespaced_service(REDIS_SERVICE_NAME, REDIS_NAMESPACE)
    except client.ApiException as e:
        if e.status != 404:
            raise
        v1.create_namespaced_service(
            namespace=REDIS_NAMESPACE,
            body=client.V1Service(
                metadata=client.V1ObjectMeta(name=REDIS_SERVICE_NAME),
                spec=client.V1ServiceSpec(
                    selector=redis_labels,
                    ports=[
                        client.V1ServicePort(
                            port=REDIS_PORT,
                            target_port=REDIS_PORT,
                        )
                    ],
                ),
            ),
        )

    while True:
        pod = v1.read_namespaced_pod(REDIS_POD_NAME, REDIS_NAMESPACE)
        statuses = pod.status.container_statuses or []
        if pod.status.phase == "Running" and any(status.ready for status in statuses):
            break
        time.sleep(1)

    service = v1.read_namespaced_service(REDIS_SERVICE_NAME, REDIS_NAMESPACE)
    return service.spec.cluster_ip, service.spec.ports[0].port



def _get_redis():
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.Redis(_redis_host, _redis_port)
    return _redis_client


def publish_node_changed(node):
    if node is None:
        return
    try:
        _get_redis().publish(NODE_CHANGED_CHANNEL, node)
    except Exception as e:
        print(f"publish node-changed failed: {e}")


class CoefficientTable:
    def __init__(self, path: str = DEFAULT_COEFFICIENTS):
        with open(path, "r") as f:
            self.coeffs = json.load(f)
    
    def _coeff_key(self, model: str, seq_len=0, output_len=0) -> str:
        s = int(seq_len) if seq_len else 0
        o = int(output_len) if output_len else 0
        return f"{model}|s{s}|o{o}"


    def _q_from_coeffs(self, coeffs: dict, batch: int) -> float:
        return coeffs["q_alpha"] * batch + coeffs["q_beta"]


    def _f_from_coeffs(self, coeffs: dict, batch: int) -> float:
        return coeffs["f1"] * batch


    def _demand_from_coeffs(self, coeffs: dict, batch: int) -> dict:
        return {"bytes": self._q_from_coeffs(coeffs, batch), "flops": self._f_from_coeffs(coeffs, batch)}

    def get(self, model, batch, seq_len, output_len):
        coeffs = self.coeffs.get(self._coeff_key(model, seq_len, output_len))
        if coeffs is None:
            return None
        return self._demand_from_coeffs(coeffs, int(batch))


def _ensure_interference_model():
    """Lazily load the interference RF model + demand coefficients."""
    global _RF, _COEFFS
    if _RF is not None:
        return
    _RF = joblib.load(f"{directory}/interference-model.joblib")["model"]
    _COEFFS = CoefficientTable()


@dataclass
class Workload:
    model: str
    batch: int
    pct: float
    seq: int
    out: int
    wid: str = ""
    q: float = 0.0  # logical DRAM bytes per inference (GB)
    b: float = 0.0  # q / L (GB/s)
    f: float = 0.0
    L: float = 0.0


def _build_workload(desc: dict):
    model = desc.get("model")
    if not model:
        return None
    batch = int(desc.get("batch", 1))
    seq = int(desc.get("seq", 0) or 0)
    out = int(desc.get("out", 0) or 0)
    latency = float(desc.get("latency", 0) or 0)
    feat = _COEFFS.get(model, batch, seq, out)
    if not feat or latency <= 0:
        return None
    w = Workload(
        model=model, batch=batch, pct=float(desc.get("gpu", 0)),
        seq=seq, out=out, wid=desc.get("pod_key", model),
    )
    w.L = latency
    w.q = feat["bytes"] / BYTES_PER_GB
    w.b = w.q / latency
    w.f = feat["flops"] / FLOPS_PER_TFLOP / latency
    return w


GPU_SPEC = {}

def feature_vector(target: Workload, cotenant: list[Workload], node: str) -> np.ndarray:
    if GPU_SPEC.get(node) is None:
        GPU_SPEC[node] = {"mem_bw_gbps": 672, "sm": 100, "tflops": 44.1}  # TODO: Should be dynamically loaded from the node

    m_time = min(target.q / GPU_SPEC[node]["mem_bw_gbps"], target.L)
    m_i = m_time / target.L
    c_i = 1.0 - m_i
    cot = Workload("", 0, 0.0, 0, 0)
    for w in cotenant:
        cot.b += w.b
        cot.f += w.f
        cot.pct += w.pct
    return np.array([
        target.b / GPU_SPEC[node]["mem_bw_gbps"],
        target.pct / GPU_SPEC[node]["sm"],
        target.f / GPU_SPEC[node]["tflops"],
        cot.b / GPU_SPEC[node]["mem_bw_gbps"],
        cot.pct / GPU_SPEC[node]["sm"],
        cot.f / GPU_SPEC[node]["tflops"],
        m_i, c_i,
    ], dtype=float)


def predict_hp(rf: RandomForestRegressor, x: np.ndarray) -> float:
    return float(np.clip(rf.predict(x.reshape(1, -1))[0], 0.0, 1.0))


def compute_delta(target_desc: dict) -> float:
    """Interference slowdown (hp) for the target given its co-located GPU pods."""
    _ensure_interference_model()
    if _RF is None or _COEFFS is None:
        return 0.0
    if int(target_desc.get("gpu", 0)) <= 0:
        return 0.0

    target_desc["pod_key"] = _pod_key(target_desc["pod_name"], target_desc["namespace"])
    target = _build_workload(target_desc)
    if target is None:
        return 0.0

    cotenant = []
    node = target_desc.get("node")
    with desc_lock:
        node_descs = _load_descriptors().get(node, {}) if node is not None else {}
    for pod_key, d in node_descs.items():
        if pod_key == target_desc["pod_key"]:
            continue
        if int(d.get("gpu", 0)) <= 0:
            continue
        w = _build_workload(d)
        if w is not None:
            cotenant.append(w)

    if len(cotenant) < 1:
        return 0.0

    return float(predict_hp(_RF, feature_vector(target, cotenant, node)))


def _interference_fields_from_pod_ann(pod: dict) -> dict | None:
    """Parse interference placement fields from pod annotations, if complete."""
    ann = pod.get("metadata", {}).get("annotations", {}) or {}
    model = ann.get(INTERFERENCE_ANN["model"])
    batch = ann.get(INTERFERENCE_ANN["batch"])
    latency = ann.get(INTERFERENCE_ANN["latency"])
    if not model or batch is None or latency is None:
        return None
    try:
        gpu = int(ann.get("gpu.mps/request", 0))
        if gpu <= 0:
            return None
        meta = pod["metadata"]
        return {
            "pod_name": meta["name"],
            "namespace": meta["namespace"],
            "model": model,
            "batch": int(batch),
            "gpu": gpu,
            "seq": int(ann.get(INTERFERENCE_ANN["seq"], 0) or 0),
            "out": int(ann.get(INTERFERENCE_ANN["out"], 0) or 0),
            "latency": float(latency),
        }
    except (TypeError, ValueError, KeyError):
        return None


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
    pod = data["Pod"]
    interference_fields = _interference_fields_from_pod_ann(pod)
    scores = []
    for node in data["NodeNames"]:
        available_gpu = get_node_resource(node, "gpu")
        score = min(available_gpu, 100)
        score += get_node_resource(node, "cpu")
        if interference_fields is not None:
            delta = compute_delta({**interference_fields, "node": node})
            score += int(100 * (1 - delta))
        scores.append({"Host": node, "Score": score})

    print(scores)
    return scores

async def bind_node(data):
    global pod_requests
    print(f"Attempting to bind Pod {data['PodName']} to Node {data['Node']}...")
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
        print("Node bound successfully...\n")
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

    def _register_interference():
        if data.get("model") is None:
            return
        desc = {
            "node": pod["node"],
            "pod_name": pod_name,
            "namespace": namespace,
            "model": data["model"],
            "batch": data["batch"],
            "gpu": updating_gpu,
            "seq": data.get("seq", 0),
            "out": data.get("out", 0),
            "latency": data["latency"],
        }
        pod_key = _pod_key(pod_name, namespace)
        existing = _get_existing_descriptor(pod_key)
        if existing is not None and _interference_snapshot(existing) == _interference_snapshot(desc):
            return
        register_descriptor(desc)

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
    
    _register_interference()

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


async def register_workload_endpoint(request):
    desc = await request.json()
    register_descriptor(desc)
    return web.json_response({"success": True})


async def interference_endpoint(request):
    desc = await request.json()
    loop = asyncio.get_event_loop()
    delta = await loop.run_in_executor(None, compute_delta, desc)
    return web.json_response({"delta": delta})


app.add_routes(
    [
        web.post("/filter", filter_endpoint),
        web.post("/prioritize", score_endpoint),
        web.post("/bind", bind_endpoint),
        web.post("/crupdate", crupdate_endpoint),
        web.post("/register_workload", register_workload_endpoint),
        web.post("/interference", interference_endpoint),
    ]
)

def event_watcher():
    while True:
        try:
            for event in w.stream(v1.list_pod_for_all_namespaces):
                obj = event["object"]
                if obj.metadata.namespace.startswith("mehran"):
                    print("Event:", event["type"], "kind:", obj.kind, "namespace:", obj.metadata.namespace, "name:", obj.metadata.name, "node:", obj.spec.node_name)

                    print(obj.metadata.annotations, obj.spec.scheduler_name)
                    print()
                    if obj.spec.scheduler_name != "default-scheduler" and event["type"] == "DELETED" and obj.spec.node_name:
                        using_gpu = int(obj.metadata.annotations.get("gpu.mps/request", 0))
                        using_cpu = int(obj.metadata.annotations.get("cpu.cores/request", 0))
                        update_node_resource(obj.spec.node_name, -using_cpu, -using_gpu)
                        remove_descriptor(obj.metadata.name, obj.metadata.namespace)
        except Exception as e:
            print(f"watch error, reconnecting: {e}")
            time.sleep(2)

if __name__ == '__main__':
    if not NOTIFY_DEFAULT:
        _write_descriptors({})
    _redis_host, _redis_port = deploy_or_get_redis()
    print(f"redis at {_redis_host}:{_redis_port}")
    p = multiprocessing.Process(target=event_watcher,)
    p.start()
    web.run_app(app, host="0.0.0.0", port=9999)
    p.join()
