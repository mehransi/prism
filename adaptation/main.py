import asyncio
import json
import logging
import math
import os
import random
import sys
import string
import threading
import time
from aiohttp import ClientSession, web
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import redis
from kube_resources.pods import create_pod, get_pod, delete_pod, get_pods, update_pod

from optimizer import (
    upscaler,
    downscaler,
    rightsizing,
    fa2,
    get_throughput,
    get_cost,
    calculate_gpu_memory,
    base_gpu_latency_seconds,
)

project_name = "adaip"
NODE_CHANGED_CHANNEL = "adaip-node-changed"

def _load_indexed_dict(env_var: str) -> dict:
    raw = json.loads(os.environ[env_var])
    return {int(k): v for k, v in raw.items()}


class PipelineAdapter:

    def __init__(self) -> None:
        self.pipeline_name = os.environ["PIPELINE_NAME"]
        self.scheduler_name = os.environ["SCHEDULER_NAME"]
        self.vertical_stabilization = int(os.getenv("VERTICAL_STABILIZATION", 5))
        self.vertical_stabilization_counter = 0
        self.k8s_namespace = os.environ["K8S_NAMESPACE"]
        self.pipeline_slo = int(os.environ["LATENCY_SLO"])
        self.scale_out_threshold = float(os.getenv("SCALE_OUT_THRESHOLD", 0.7))
        self.interference_delta_threshold = float(os.getenv("INTERFERENCE_DELTA_THRESHOLD", "0.05"))
        self.model_params_by_stage = _load_indexed_dict("MODEL_PARAMS_BY_STAGE")
        self.container_config_by_stage = _load_indexed_dict("CONTAINER_CONFIG_BY_STAGE")
        self.pod_volumes_by_stage = _load_indexed_dict("POD_VOLUMES_BY_STAGE")
        self.pod_labels_by_stage = _load_indexed_dict("POD_LABELS_BY_STAGE")
        self.stage_names = _load_indexed_dict("STAGE_NAMES")
        self.pod_ports = _load_indexed_dict("POD_PORTS")

        self.num_stages = len(self.model_params_by_stage)

        self.scale_out_in_progress = {i: False for i in range(self.num_stages)}
        self.scale_out_lock = asyncio.Lock()
        self.state_lock = asyncio.Lock()

        self.memory_per_replica = {}
        for i in range(self.num_stages):
            mem = self.container_config_by_stage[i]["request_mem"]
            self.memory_per_replica[i] = int(mem[: mem.index("G")])

        self.prometheus_session = None
        self.redis = redis.Redis(os.environ["REDIS_HOST"], os.environ["REDIS_PORT"])
        self.scheduler_endpoint = (
            f"{os.environ['SCHEDULER_HOST']}:{os.environ['SCHEDULER_PORT']}"
        )

        self.__thread_executor = ThreadPoolExecutor(max_workers=5 * self.num_stages)

        self.redis_key = f"{project_name}-pipeline-{self.pipeline_name}"
        # current_state is {stage_idx (int): [instance_dicts]}
        self.current_state: dict = self.get_state_from_redis()

        # Interference tracking: nodes whose deployment state changed since we
        # last refreshed their instances' interference delta. Populated by a
        # background thread subscribed to the scheduler's node-changed channel.
        self.dirty_nodes: set = set()
        self.dirty_lock = threading.Lock()
        self._start_node_event_subscriber()

        logging.basicConfig(level=logging.INFO, stream=sys.stderr)
        self.logger = logging.getLogger(__name__)


    def get_state_from_redis(self) -> dict:
        raw = self.redis.get(self.redis_key)
        if not raw:
            return {}
        loaded = json.loads(raw)
        return {int(k): v for k, v in loaded.items()}

    # ------------------------------------------------------------------ #
    # Interference tracking                                              #
    # ------------------------------------------------------------------ #

    def _start_node_event_subscriber(self):
        """Subscribe to scheduler node-changed events in a daemon thread.

        Each event marks a node dirty so the next adaptation cycle re-queries
        the scheduler for the interference delta of instances on that node.
        """
        def _run():
            while True:
                try:
                    pubsub = self.redis.pubsub()
                    pubsub.subscribe(NODE_CHANGED_CHANNEL)
                    for message in pubsub.listen():
                        if message.get("type") != "message":
                            continue
                        node = message["data"]
                        if isinstance(node, bytes):
                            node = node.decode()
                        with self.dirty_lock:
                            self.logger.info(
                                f"datetime={str(datetime.now())}, Adding node {node} to dirty nodes."
                            )
                            self.dirty_nodes.add(node)
                except Exception:
                    time.sleep(1)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()

    def _interference_descriptor(self, stage_idx: int, instance: dict) -> dict:
        mp = self.model_params_by_stage[stage_idx]
        return {
            "node": instance.get("node"),
            "pod_name": instance["name"],
            "namespace": self.k8s_namespace,
            "model": mp.get("model"),
            "batch": instance["batch"],
            "gpu": instance.get("gpu", 0),
            "seq": mp.get("seq_len", 0),
            "out": mp.get("output_len", 0),
            "latency": base_gpu_latency_seconds(instance, mp),
        }

    async def register_workload(self, stage_idx: int, instance: dict):
        """Register/refresh an instance's interference descriptor with the scheduler."""
        if instance.get("node") is None:
            return
        try:
            async with ClientSession() as session:
                async with session.post(
                    f"http://{self.scheduler_endpoint}/register_workload",
                    json=self._interference_descriptor(stage_idx, instance),
                ) as response:
                    await response.json()
        except Exception as e:
            self.logger.info(
                f"datetime={str(datetime.now())}, register_workload failed stage {stage_idx}. "
                f"name: {instance.get('name')}, error: {e}"
            )

    async def _fetch_delta(self, stage_idx: int, instance: dict):
        try:
            async with ClientSession() as session:
                async with session.post(
                    f"http://{self.scheduler_endpoint}/interference",
                    json=self._interference_descriptor(stage_idx, instance),
                ) as response:
                    data = await response.json()
                    new_delta = float(data.get("delta", 0.0))
        except Exception:
            instance.setdefault("interference_delta", 0.0)
            return
        old_delta = instance.get("interference_delta")
        self.logger.info(f"datetime={str(datetime.now())}, new_delta: {new_delta}, old_delta: {old_delta}, threshold: {self.interference_delta_threshold}, instance: {instance['name']}")
        if (
            old_delta is not None
            and abs(new_delta - old_delta) < self.interference_delta_threshold
        ):
            return
        instance["interference_delta"] = new_delta

    async def refresh_interference(self):
        with self.dirty_lock:
            dirty = set(self.dirty_nodes)

        tasks = []
        for s in range(self.num_stages):
            for instance in self.current_state.get(s, []):
                if instance.get("gpu", 0) <= 0:
                    instance["interference_delta"] = 0.0
                    continue
                node = instance.get("node")
                if node is None:
                    continue
                if node in dirty or "interference_delta" not in instance:
                    tasks.append(self._fetch_delta(s, instance))

        if tasks:
            await asyncio.gather(*tasks)

        with self.dirty_lock:
            self.dirty_nodes -= dirty

    async def initialize(self, data: dict):
        """Bring up the initial set of replicas for every stage.

        `data` is `{stage_idx: [instance_config, ...]}` where each
        `instance_config` is a dict with at least cpu, gpu, batch, batch_timeout.
        """
        self.prometheus_session = ClientSession(base_url=os.environ["PROMETHEUS_ENDPOINT"])

        # Reset state in memory; pods will be appended via create_pod under state_lock.
        self.current_state = {i: [] for i in range(self.num_stages)}

        tasks = []
        for stage_key, configs in data.items():
            stage_idx = int(stage_key)
            for cfg in configs:
                tasks.append(asyncio.create_task(self.create_pod(stage_idx, cfg)))

        await asyncio.gather(*tasks)

        async with self.state_lock:
            self.redis.set(self.redis_key, json.dumps(self.current_state))

    async def adapt(self):
        start_time = time.perf_counter()

        await self.refresh_interference()

        rates = await asyncio.gather(*(self.get_current_rps(i) for i in range(self.num_stages)))
        for i in range(1, self.num_stages):
            rates[i] = max(rates[i], rates[i - 1])
        current_tp = [
            sum(
                get_throughput(x, self.model_params_by_stage[s])
                for x in self.current_state[s]
            ) for s in range(self.num_stages)
        ]
        queue_sizes = await asyncio.gather(*(self.get_stage_queue_size(i) for i in range(self.num_stages)))

        pods = get_pods(self.k8s_namespace)["pods"]
        pods = [
            p
            for p in pods
            if p["phase"] == "Running" and p["terminating"] is False
            and any(p["name"].startswith(self.stage_names[i]) for i in range(self.num_stages))
        ]
        
        self.logger.info(
            f"datetime={str(datetime.now())}, starting adapt. "
            f"current_state: {json.dumps(self.current_state)}"
        )
        self.logger.info(
            f"datetime={str(datetime.now())}, {rates=}, q_by_stage={queue_sizes}, "
            f"{current_tp=}, stabilization_counter: {self.vertical_stabilization_counter}"
        )

        # Stabilization: only scale down after N consecutive low-load decisions.
        if self._is_over_provisioned(rates, queue_sizes):
            if self.vertical_stabilization_counter < self.vertical_stabilization:
                self.vertical_stabilization_counter += 1
                return
        self.vertical_stabilization_counter = 0

        new_state = None
        scaled_in_stage = None

        if self._is_over_provisioned(rates, queue_sizes):
            # Try a per-stage scale-in: if any stage has avg-cpu near min_cpu and
            # removing one replica still meets the rate, drop one pod from that stage.
            scaled_in_stage = self._try_pick_scale_in_stage(rates)
            if scaled_in_stage is not None:
                pod_to_delete = self.current_state[scaled_in_stage][-1]
                async with self.state_lock:
                    self.logger.info(
                        f"datetime={str(datetime.now())}, scaling in stage {scaled_in_stage}: "
                        f"deleting pod: {pod_to_delete['name']}"
                    )
                    delete_pod(pod_to_delete["name"], namespace=self.k8s_namespace)
                    self.current_state[scaled_in_stage] = self.current_state[scaled_in_stage][:-1]
                    self.redis.set(self.redis_key, json.dumps(self.current_state))
                return

            # Otherwise call downscaler to lower per-replica resources.
            new_state = downscaler(
                rates, queue_sizes, self.current_state, self.model_params_by_stage,
                {"SLO": self.pipeline_slo},
            )
            self.logger.info(
                f"datetime={str(datetime.now())}, scaling down action: {json.dumps(new_state)}"
            )
            if new_state is None:
                return
        else:
            new_state = upscaler(
                rates, queue_sizes, self.current_state, self.model_params_by_stage,
                {"SLO": self.pipeline_slo},
            )
            self.logger.info(
                f"datetime={str(datetime.now())}, scaling up action: {json.dumps(new_state)}"
            )
            if new_state is None:
                # Saturate every stage at its max gpu as last resort.
                new_state = {
                    i: [
                        {**ins, "cpu": 1, "gpu": self.model_params_by_stage[i]["max_gpu"], "batch": self.model_params_by_stage[i]["max_gpu_batch"]}
                         if current_tp[i] < rates[i] + 2 * (rates[i] ** 0.5) + queue_sizes[i]
                         else {**ins}
                        for ins in self.current_state[i]
                    ]
                    for i in range(self.num_stages)
                }

        await self.apply_changes(new_state, pods)

        # Per-stage scale-out: if avg gpu allocated above threshold for a stage,
        # spawn a fresh minimal-CPU replica for that stage.
        for i in range(self.num_stages):
            if not new_state[i]:
                continue
            average_gpu_allocated = sum(x["gpu"] for x in new_state[i]) / len(new_state[i])
            if average_gpu_allocated > self.scale_out_threshold * self.model_params_by_stage[i]["max_gpu"]:
                async with self.scale_out_lock:
                    if not self.scale_out_in_progress[i]:
                        self.scale_out_in_progress[i] = True
                        self.logger.info(
                            f"datetime={str(datetime.now())}, creating scale_out task for stage {i}"
                        )
                        asyncio.create_task(self.scale_out(i))

        self.logger.info(
            f"datetime={str(datetime.now())}, adaptation took: {time.perf_counter() - start_time:.3f}"
        )
    

    def _is_over_provisioned(self, rates: list[int], queue_sizes: list[int]) -> bool:
        res = True
        for s in range(self.num_stages):
            stage_tp = sum(
                get_throughput(x, self.model_params_by_stage[s])
                for x in self.current_state[s]
            )
            if stage_tp <= rates[s] + 2 * (rates[s] ** 0.5) + queue_sizes[s]:
                res = False
                break
        return res

    def _try_pick_scale_in_stage(self, rates: list[int]) -> int | None:
        """
        Pick a stage that can lose a replica without breaking the rate.
        """
        for s in range(self.num_stages):
            instances = self.current_state[s]
            if len(instances) <= 1:
                continue
            mp = self.model_params_by_stage[s]
            avg_cpu = sum(
                mp["max_cpu"] if x["gpu"] > 0 else x["cpu"] for x in instances
            ) / len(instances)
            if avg_cpu > mp["base_cpu"]:
                continue
            tp_after = sum(get_throughput(x, mp) for x in instances[:-1])
            if tp_after >= rates[s] + 2 * (rates[s] ** 0.5):
                return s
        return None

    async def adapt_fa2_cpu(self):
        """from-scratch fa2 with no GPU."""
        await self._adapt_from_scratch_fa2(use_gpu=False)

    async def adapt_fa2_gpu(self):
        """from-scratch fa2 with base_gpu per stage and 1 cpu."""
        await self._adapt_from_scratch_fa2(use_gpu=True)

    async def _adapt_from_scratch_fa2(self, use_gpu: bool):
        start_time = time.perf_counter()
        rate = await self.get_current_rps()
        rates = [rate] * self.num_stages
        pods = get_pods(self.k8s_namespace)["pods"]
        pods = [
            p
            for p in pods
            if p["phase"] == "Running" and p["terminating"] is False
            and any(p["name"].startswith(self.stage_names[i]) for i in range(self.num_stages))
        ]

        if use_gpu:
            gpus = [self.model_params_by_stage[i]["base_gpu"] for i in range(self.num_stages)]
            cpus = [1] * self.num_stages
        else:
            gpus = [0] * self.num_stages
            cpus = [self.model_params_by_stage[i]["base_cpu"] for i in range(self.num_stages)]
            for i in range(self.num_stages):
                if self.current_state.get(i):
                    cur = max(x["cpu"] for x in self.current_state[i])
                    cpus[i] = max(cpus[i], cur)

        new_config = fa2(
            rates, self.model_params_by_stage,
            {"SLO": self.pipeline_slo}, gpus, cpus,
        )
        self.logger.info(
            f"datetime={str(datetime.now())}, fa2_{'gpu' if use_gpu else 'cpu'} new_config="
            f"{json.dumps(new_config)}"
        )
        if new_config is None:
            return
        await self._reconcile_from_scratch(new_config, pods, rate)
        self.logger.info(
            f"datetime={str(datetime.now())}, adaptation took: {time.perf_counter() - start_time:.3f}"
        )

    async def adapt_rs(self):
        """from-scratch rightsizing: jointly pick best (cpu, gpu, batch, replicas) per stage."""
        start_time = time.perf_counter()
        rate = await self.get_current_rps()
        rates = [rate] * self.num_stages
        pods = get_pods(self.k8s_namespace)["pods"]
        pods = [
            p
            for p in pods
            if p["phase"] == "Running" and p["terminating"] is False
            and any(p["name"].startswith(self.stage_names[i]) for i in range(self.num_stages))
        ]

        new_config = rightsizing(
            rates, self.model_params_by_stage, {"SLO": self.pipeline_slo}
        )
        self.logger.info(
            f"datetime={str(datetime.now())}, rightsizing new_config={json.dumps(new_config)}"
        )
        if new_config is None:
            return
        await self._reconcile_from_scratch(new_config, pods, rate)
        self.logger.info(
            f"datetime={str(datetime.now())}, adaptation took: {time.perf_counter() - start_time:.3f}"
        )

    async def _reconcile_from_scratch(self, new_config: dict, pods: list, rate: int):
        """Reconcile current state with a from-scratch config returned by
        rightsizing/fa2 (instances do NOT carry names yet)."""
        from optimizer_pipeline import get_queuing

        desired_state = {}
        for s in range(self.num_stages):
            cur = list(self.current_state.get(s, []))
            new_list = [{**x} for x in new_config[s]]
            for ins in new_list:
                ins["batch_timeout"] = get_queuing(rate, ins["batch"])

            for i, new_ins in enumerate(new_list):
                if i < len(cur):
                    new_ins["name"] = cur[i]["name"]
            desired_state[s] = new_list

        create_tasks = []
        delete_pod_names = {s: [] for s in range(self.num_stages)}

        for s in range(self.num_stages):
            cur = self.current_state.get(s, [])
            new = desired_state[s]
            if len(new) > len(cur):
                for new_ins in new[len(cur):]:
                    create_tasks.append(asyncio.create_task(self.create_pod(s, new_ins)))
            elif len(new) < len(cur):
                for old_ins in cur[len(new):]:
                    delete_pod_names[s].append(old_ins["name"])

        survivors = {
            s: desired_state[s][: len(self.current_state.get(s, []))]
            for s in range(self.num_stages)
        }
        await self.apply_changes(survivors, pods)
        await asyncio.gather(*create_tasks)

        for s, names in delete_pod_names.items():
            for name in names:
                delete_pod(name, namespace=self.k8s_namespace)
                async with self.state_lock:
                    self.current_state[s] = [
                        x for x in self.current_state[s] if x["name"] != name
                    ]
                    self.redis.set(self.redis_key, json.dumps(self.current_state))

    async def get_current_rps(self, stage_idx: int) -> int:
        t = time.perf_counter()
        history = await self.get_rps_history(stage_idx, 10)
        rps = max(history) if history else 0
        self.logger.info(
            f"datetime={str(datetime.now())}, get_current_rps_took: {time.perf_counter() - t:.3f}"
        )
        return max(1, math.ceil(rps))

    async def get_stage_queue_size(self, stage_idx: int) -> int:
        async with self.prometheus_session.post(
            "/api/v1/query",
            params={
                "query": f'sum(last_over_time(queue_size{{stage="stage-{stage_idx}"}}[2s]))',
            },
        ) as response:
            response = await response.json()
            try:
                v = float(response["data"]["result"][0]["value"][1])
                return math.ceil(v)
            except Exception:
                return 0

    async def get_rps_history(self, stage_idx: int, seconds: int):
        now = datetime.now().timestamp()
        if self.prometheus_session is None:
            self.prometheus_session = ClientSession(base_url=os.environ["PROMETHEUS_ENDPOINT"])
        async with self.prometheus_session.post(
            "/api/v1/query_range",
            params={
                "query": f'queue_requests_total{{stage="stage-{stage_idx}"}}',
                "start": now - seconds,
                "end": now,
                "step": 1,
            },
        ) as response:
            response = await response.json()
            try:
                history_rps = response["data"]["result"][0].get("values")
            except Exception:
                return []
        history_rps = list(map(lambda x: int(x[1]), history_rps))
        history_rps = [history_rps[i] - history_rps[i - 1] for i in range(1, len(history_rps))]
        return history_rps

    # ------------------------------------------------------------------ #
    # Apply changes                                                      #
    # ------------------------------------------------------------------ #

    async def apply_changes(self, new_state: dict, pods: list):
        tasks = []
        for s in range(self.num_stages):
            cur = self.current_state.get(s, [])
            for instance in new_state.get(s, []):
                corresponding_instance = next(
                    (x for x in cur if x.get("name") == instance.get("name")), None
                )
                corresponding_pod = next(
                    (x for x in pods if x["name"] == instance.get("name")), None
                )
                if corresponding_instance is None or corresponding_pod is None:
                    continue
                tasks.append(
                    asyncio.create_task(
                        self.update_instance(
                            s, corresponding_pod, corresponding_instance, instance
                        )
                    )
                )
        await asyncio.gather(*tasks)

    async def update_instance(
        self,
        stage_idx: int,
        corresponding_pod: dict,
        corresponding_instance: dict,
        instance: dict,
    ):
        if (
            corresponding_instance["gpu"] == instance["gpu"]
            and corresponding_instance["cpu"] == instance["cpu"]
            and corresponding_instance["batch"] == instance["batch"]
            and corresponding_instance.get("batch_timeout", 0) == instance.get("batch_timeout", 0)
        ):
            return
        await self.crupdate(stage_idx, corresponding_pod, instance)

    # ------------------------------------------------------------------ #
    # Pod lifecycle (per stage)                                          #
    # ------------------------------------------------------------------ #

    async def scale_out(self, stage_idx: int):
        self.logger.info(
            f"datetime={str(datetime.now())}, inside scale_out stage {stage_idx}"
        )
        mp = self.model_params_by_stage[stage_idx]
        config = {
            "gpu": 0,
            "cpu": mp["base_cpu"],
            "batch": 1,
            "batch_timeout": 0,
        }
        await self.create_pod(stage_idx, config)
        async with self.scale_out_lock:
            self.scale_out_in_progress[stage_idx] = False

    def generate_pod_name(self, stage_idx: int) -> str:
        return f"{self.stage_names[stage_idx]}-{''.join(random.choices(string.ascii_lowercase + string.digits, k=5))}"

    def _interference_annotations(self, stage_idx: int, instance_config: dict) -> dict:
        mp = self.model_params_by_stage[stage_idx]
        if not mp.get("model") or instance_config.get("gpu", 0) <= 0:
            return {}
        return {
            f"{project_name}.interference/model": mp["model"],
            f"{project_name}.interference/batch": str(instance_config["batch"]),
            f"{project_name}.interference/seq": str(mp.get("seq_len", 0)),
            f"{project_name}.interference/out": str(mp.get("output_len", 0)),
            f"{project_name}.interference/latency": str(base_gpu_latency_seconds(instance_config, mp)),
        }

    async def create_pod(self, stage_idx: int, instance_config: dict):
        if instance_config.get("name") is None:
            instance_config["name"] = self.generate_pod_name(stage_idx)
        instance_config.setdefault("batch_timeout", 0)
        mp = self.model_params_by_stage[stage_idx]
        container_config = self.container_config_by_stage[stage_idx]   
        pod_volumes = self.pod_volumes_by_stage[stage_idx]
        pod_labels = self.pod_labels_by_stage[stage_idx]

        loop = asyncio.get_event_loop()
        t = time.perf_counter()
        await loop.run_in_executor(
            self.__thread_executor,
            lambda: create_pod(
                instance_config["name"],
                [
                    {
                        **container_config,
                        "request_cpu": instance_config["cpu"],
                        "limit_cpu": instance_config["cpu"],
                    }
                ],
                runtime_class_name="nvidia",
                scheduler_name=self.scheduler_name,
                namespace=self.k8s_namespace,
                volumes=pod_volumes,
                annotations={
                    "gpu.mps/request": str(instance_config.get("gpu", 0)),
                    "cpu.cores/request": str(instance_config["cpu"]),
                    **self._interference_annotations(stage_idx, instance_config),
                },
                labels=pod_labels,
            ),
        )
        pod_creation_time = time.perf_counter() - t
        t = time.perf_counter()
        while True:
            await asyncio.sleep(0.05)
            pod = await loop.run_in_executor(
                self.__thread_executor,
                lambda: get_pod(instance_config["name"], namespace=self.k8s_namespace),
            )
            if pod["pod_ip"] and pod["pod_ip"].lower() != "none":
                break
        instance_config["node"] = pod.get("node")
        pod_wait_for_ip_time = time.perf_counter() - t
        t = time.perf_counter()
        while True:
            await asyncio.sleep(0.05)
            try:
                await self.initialize_pod(
                    f"{pod['pod_ip']}:{self.pod_ports[stage_idx]}",
                    stage_idx,
                    instance_config,
                )
                break
            except Exception:
                pass
        if instance_config.get("gpu", 0) > 0:
            await self.update_parallelism(stage_idx, pod, instance_config)
            self.logger.info(
                f"datetime={str(datetime.now())}, instance GPU initialized stage {stage_idx}. "
                f"name: {pod['name']}, gpu: {instance_config['gpu']}"
            )

        async with self.state_lock:
            self.current_state.setdefault(stage_idx, [])
            self.current_state[stage_idx].append(instance_config)
            self.redis.set(self.redis_key, json.dumps(self.current_state))
        await self.register_workload(stage_idx, instance_config)
        pod_initialization_time = time.perf_counter() - t
        self.logger.info(
            f"datetime={str(datetime.now())}, New pod created stage {stage_idx}. "
            f"name: {pod['name']}, cpu: {instance_config['cpu']}, "
            f"creation={pod_creation_time:.3f}, ip={pod_wait_for_ip_time:.3f}, "
            f"init={pod_initialization_time:.3f}"
        )
        return pod

    async def initialize_pod(self, pod_endpoint, stage_idx: int, instance_config: dict):
        gpu_memory = calculate_gpu_memory(
            instance_config["batch"], self.model_params_by_stage[stage_idx]
        )
        async with ClientSession() as session:
            async with session.post(
                f"http://{pod_endpoint}/initialize",
                json={
                    "threads": instance_config["cpu"],
                    "batch_size": instance_config["batch"],
                    "batch_timeout": instance_config.get("batch_timeout", 0),
                    "gpu_memory": gpu_memory,
                },
            ) as response:
                return await response.json()

    async def crupdate(self, stage_idx: int, pod_info: dict, new_config: dict):
        t = time.perf_counter()
        mp = self.model_params_by_stage[stage_idx]
        async with ClientSession() as session:
            async with session.post(
                f"http://{self.scheduler_endpoint}/crupdate",
                json={
                    "pod_name": new_config["name"],
                    "cpu": new_config["cpu"],
                    "gpu": new_config["gpu"],
                    "namespace": self.k8s_namespace,
                    "model": mp["model"],
                    "batch": new_config["batch"],
                    "seq": mp.get("seq_len", 0),
                    "out": mp.get("output_len", 0),
                    "latency": base_gpu_latency_seconds(new_config, mp),
                },
            ) as response:
                response = await response.json()
                if response["success"] is False:
                    self.logger.info(
                        f"datetime={str(datetime.now())}, crupdate failed stage {stage_idx}. {response}"
                        f"Creating new pod. name: {new_config['name']}"
                    )
                    name = new_config.pop("name")
                    await self.create_pod(stage_idx, new_config)
                    async with self.state_lock:
                        delete_pod(name, namespace=self.k8s_namespace)
                        self.current_state[stage_idx] = [
                            x for x in self.current_state[stage_idx] if x["name"] != name
                        ]
                        self.redis.set(self.redis_key, json.dumps(self.current_state))
                    return
                self.logger.info(
                    f"datetime={str(datetime.now())}, crupdate succeeded stage {stage_idx}. "
                    f"name: {new_config['name']}"
                )
        crupdate_time = time.perf_counter() - t
        t = time.perf_counter()
        current_cpu = int(pod_info["containers"][0]["resources"]["requests"]["cpu"])
        if new_config["cpu"] >= current_cpu:
            update_pod(
                new_config["name"],
                containers=[
                    {
                        "name": pod_info["containers"][0]["name"],
                        "image": pod_info["containers"][0]["image"],
                        "request_cpu": new_config["cpu"],
                        "limit_cpu": new_config["cpu"],
                    }
                ],
                namespace=self.k8s_namespace,
            )

        await self.update_parallelism(stage_idx, pod_info, new_config)

        if new_config["cpu"] < current_cpu:
            update_pod(
                new_config["name"],
                containers=[
                    {
                        "name": pod_info["containers"][0]["name"],
                        "image": pod_info["containers"][0]["image"],
                        "request_cpu": new_config["cpu"],
                        "limit_cpu": new_config["cpu"],
                    }
                ],
                namespace=self.k8s_namespace,
            )

        update_parallelism_time = time.perf_counter() - t
        async with self.state_lock:
            prev_state = next(
                (x for x in self.current_state[stage_idx] if x["name"] == new_config["name"]),
                None,
            )
            if new_config.get("node") is None and prev_state is not None:
                new_config["node"] = prev_state.get("node")
            self.current_state[stage_idx] = [
                x for x in self.current_state[stage_idx] if x["name"] != new_config["name"]
            ]
            self.current_state[stage_idx].append(new_config)
            self.redis.set(self.redis_key, json.dumps(self.current_state))
        self.logger.info(
            f"datetime={str(datetime.now())}, Instance updated stage {stage_idx}. "
            f"name: {new_config['name']}, cpu: {new_config['cpu']}, gpu: {new_config['gpu']}, "
            f"prev_cpu: {prev_state['cpu'] if prev_state else None}, "
            f"prev_gpu: {prev_state['gpu'] if prev_state else None}, "
            f"crupdate={crupdate_time:.3f}, update_parallelism={update_parallelism_time:.3f}"
        )

    async def update_parallelism(self, stage_idx: int, pod_info: dict, new_config: dict):
        gpu_memory = calculate_gpu_memory(
            new_config["batch"], self.model_params_by_stage[stage_idx]
        )
        async with ClientSession() as session:
            async with session.post(
                f"http://{pod_info['pod_ip']}:{self.pod_ports[stage_idx]}/reconfig",
                json={
                    "mps_percent": new_config["gpu"],
                    "threading": new_config["cpu"],
                    "batch_size": new_config["batch"],
                    "batch_timeout": new_config.get("batch_timeout", 0),
                    "gpu_memory": gpu_memory,
                },
            ) as response:
                response = await response.json()
                self.logger.info(
                    f"datetime={str(datetime.now())}, Response from reconfig stage {stage_idx}: "
                    f"{json.dumps(response)}. name: {new_config['name']}"
                )


adapter = PipelineAdapter()

async def initialize(request):
    data = await request.json()
    if not adapter.current_state or not any(adapter.current_state.values()):
        await adapter.initialize(data)
        return web.json_response({"success": True})
    return web.json_response({"success": False, "message": "Already initialized."})


async def export_cost(request):
    content = f"# HELP {project_name}_cost Cost of instances' resources per stage.\n"
    content += f"# TYPE {project_name}_cost gauge\n"
    for s in range(adapter.num_stages):
        instances = adapter.current_state.get(s, [])
        if not instances:
            continue
        stage_cost = get_cost(instances, adapter.model_params_by_stage[s])
        content += (
            f'{project_name}_cost{{pipeline="{adapter.pipeline_name}",stage="{s}"}} {stage_cost}\n'
        )
    return web.Response(body=content)


async def decide(request):
    return web.json_response(await adapter.adapt())


async def decide_fa2_cpu(request):
    return web.json_response(await adapter.adapt_fa2_cpu())


async def decide_fa2_gpu(request):
    return web.json_response(await adapter.adapt_fa2_gpu())


async def decide_rs(request):
    return web.json_response(await adapter.adapt_rs())


app = web.Application()
app.add_routes(
    [
        web.post("/initialize", initialize),
        web.get("/metrics", export_cost),
        web.post("/decide", decide),
        web.post("/decide-fa2-cpu", decide_fa2_cpu),
        web.post("/decide-fa2-gpu", decide_fa2_gpu),
        web.post("/decide-rs", decide_rs),
    ]
)
if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8000, access_log=None)
