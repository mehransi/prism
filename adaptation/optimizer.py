
from typing import Dict, List
from heapq import heappush, heappop
import math
import os
from scipy.stats import gamma
from itertools import count
import time


GPU_SCALING_STEP = int(os.getenv("GPU_SCALING_STEP", 10))
LATENCY_STEP = int(os.getenv("LATENCY_STEP", 5))
LATENCY_MULTIPLIER = float(os.getenv("LATENCY_MULTIPLIER", 1.0))
counter = count()
# https://salad.com/pricing
DEVICE_MEMORY = int(os.getenv("DEVICE_MEMORY", 20000))  # 0.001$/h per 1GB - Assumption: One specific GPU device type requested by developer
COST_C = float(os.getenv("COST_C", 8))  # 0.008$/h per physical
COST_G = float(os.getenv("COST_G", 260))  # 0.26$/h per device (RTX 4070 Ti Super)



def rate_confidence(rate:int):
    # 99%
    return rate + 2.576 * rate ** 0.5

_GAMMA_CACHE = {}
def _get_cached_gamma(b: int, rate: int) -> int:
    if rate == 0:
        return 0
    key = (b, rate)
    if key not in _GAMMA_CACHE:
        q = int(os.getenv("LATENCY_SLO_PERCENTILE", "99")) / 100
        _GAMMA_CACHE[key] = math.ceil(1000 * gamma.ppf(q, a=b-1, scale=1/rate))
    return _GAMMA_CACHE[key]


def latency_cpu(c: int, b: int, model_params: dict) -> float:
    cpu_latency_map = model_params["cpu_latency_map"]
    key = str((c, b))
    if key in cpu_latency_map:
        return float(cpu_latency_map[key])
    raise KeyError(f"Missing cpu latency profile for cpu={c}, batch={b}")



def latency_gpu(g: int, b: int, gpu_base_percent: int, alpha: float, beta: float, ppg: float) -> float:
    lbb = alpha * b + beta
    sug = 1 / (1 - ppg + ppg / (g / gpu_base_percent))
    return lbb / sug


def get_latency(instance: dict, model_params: dict) -> float:
    if instance["gpu"] > 0:
        lat = latency_gpu(
            instance["gpu"], instance["batch"], model_params["base_gpu"],
            model_params["alpha_gpu"], model_params["beta_gpu"], model_params["ppg"]
        )

        lat *= 1.0 + float(instance.get("interference_delta", 0.0))
    else:
        lat = latency_cpu(instance["cpu"], instance["batch"], model_params)

    return lat * LATENCY_MULTIPLIER + 3  # Add 3ms for network overheads


def base_gpu_latency_seconds(instance: dict, model_params: dict) -> float:

    if instance.get("gpu", 0) <= 0:
        return 0.0
    lat_ms = latency_gpu(
        instance["gpu"], instance["batch"], model_params["base_gpu"],
        model_params["alpha_gpu"], model_params["beta_gpu"], model_params["ppg"]
    )
    return lat_ms / 1000.0


def get_cost(instance_list: list, model_params: dict) -> float:
    cost = 0
    for item in instance_list:
        if type(item) is tuple:
            item = item[2]
        cost += (item["gpu"] * 0.01) * COST_G + item["cpu"] * COST_C + model_params["RAM"]
    return math.ceil(cost)


def get_throughput(instance: dict, model_params: dict) -> int:
    lat = get_latency(instance, model_params)
    out = int(model_params.get("output_len", 0))
    steps = max(out, 1)
    return int(1000 * instance["batch"] / (lat * steps))


def upscaler(rates: List[int], queue_sizes: List[int], instances_by_stage: Dict[int, List[dict]], model_params_by_stage: Dict[int, dict], pipeline_params: dict):
    slo_end = pipeline_params["SLO"] + 1
    cache_map = {}
    dp = [[(math.inf, None, 0) for _ in range(slo_end)] for _ in range(len(instances_by_stage))]
    for s in instances_by_stage:
        instances = [
            (get_throughput(x, model_params_by_stage[s]), next(counter), x)
            for x in instances_by_stage[s]
        ]
        
        for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
            prev_lat = 1 if s == 0 else j
            for k in range(0, prev_lat, LATENCY_STEP):
                if s > 0 and dp[s-1][k][0] == math.inf:
                    continue
                
                heap = find_config_for_stage(rates[s], queue_sizes[s], s, instances, model_params_by_stage, j - k, cache_map)
                if heap is None:
                    continue

                new_cost = get_cost(heap, model_params_by_stage[s])
                    
                if s > 0:
                    new_cost += dp[s-1][k][0]

                if new_cost < dp[s][j][0]:
                    dp[s][j] = (new_cost, heap, k)

    new_instances_by_stage = {}
    best_latency_budget = slo_end - 1
    current_stage = len(instances_by_stage) - 1
    for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
        if dp[current_stage][j][0] < dp[current_stage][best_latency_budget][0]:
            best_latency_budget = j
    for s in range(len(instances_by_stage) - 1, -1, -1):
        if dp[s][best_latency_budget][1] is None:
            return None
        new_instances_by_stage[s] = [x[2] for x in dp[s][best_latency_budget][1]]
        best_latency_budget = dp[s][best_latency_budget][2]
        

    return new_instances_by_stage


def find_config_for_stage(rate, queue_size, stage, instances, model_params_by_stage, latency_budget, cache_map, vcg=False):
    if cache_map.get((stage, latency_budget)):
        return cache_map[(stage, latency_budget)]
    
    model_params = model_params_by_stage[stage]
    actions = ["ib", "ic", "ig"]
    if model_params.get("disable_cpu", "false").lower() == "true":
        actions.remove("ic")
    h = []
    for item in instances:
        item = (item[0], item[1], {**item[2]})
        heappush(h, item)
    
    while sum([ins[0] for ins in h]) < queue_size + rate_confidence(rate):
        action_taken = False
        for action in actions:
            item = heappop(h)
            instance = item[2]
            if action == "ib":
                curr_gpu = instance["gpu"]
                instance["batch"] += 1
                requested_gpu_mem = calculate_gpu_memory(instance["batch"], model_params)
                memory_percentage = math.ceil((100 * requested_gpu_mem / DEVICE_MEMORY) / GPU_SCALING_STEP) * GPU_SCALING_STEP
                instance["gpu"] = max(instance["gpu"], model_params["base_gpu"], memory_percentage)
                if not check_feasible(rate, instance, model_params, latency_budget):
                    instance["batch"] -= 1
                    instance["gpu"] = curr_gpu
                    heappush(h, item)
                    continue
                heappush(h, (get_throughput(instance, model_params), item[1], instance))
                action_taken = True
                break
            elif action == "ic":
                instance["cpu"] += 1
                if instance["gpu"] > 0 or not check_feasible(rate, instance, model_params, latency_budget):
                    instance["cpu"] -= 1
                    heappush(h, item)
                    continue
                heappush(h, (get_throughput(instance, model_params), item[1], instance))
                action_taken = True
                break
            elif action == "ig":
                curr_gpu = instance["gpu"]
                curr_cpu = instance["cpu"]
                instance["gpu"] = instance["gpu"] + GPU_SCALING_STEP
                instance["cpu"] = 1
                if not check_feasible(rate, instance, model_params, latency_budget):
                    instance["gpu"] = curr_gpu
                    instance["cpu"] = curr_cpu
                    heappush(h, item)
                    continue
                
                heappush(h, (get_throughput(instance, model_params), item[1], instance))
                action_taken = True
                break
        if action_taken is False:
            break
        
    if sum([ins[0] for ins in h]) >= queue_size + rate_confidence(rate):
        if vcg is False:
            for ins in h:
                if not check_feasible(rate, ins[2], model_params, latency_budget):
                    return None
        for ins in h:
            ins[2]["batch_timeout"] = get_queuing(rate, ins[2]["batch"])
        cache_map[(stage, latency_budget)] = h[:]
        return cache_map[(stage, latency_budget)]
    return None



def downscaler(rates: List[int], queue_sizes: List[int], instances_by_stage: Dict[int, List[dict]], model_params_by_stage: Dict[int, dict], pipeline_params: dict):
    slo_end = pipeline_params["SLO"] + 1
    dp = [[(math.inf, None, -1) for _ in range(slo_end)] for _ in range(len(instances_by_stage))]
    for s in range(len(instances_by_stage)):
        instances = [
            (get_throughput(x, model_params_by_stage[s]), next(counter), x)
            for x in instances_by_stage[s]
        ]
        for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
            prev_lat = 1 if s == 0 else j
            for k in range(0, prev_lat, LATENCY_STEP):
                if s > 0 and dp[s-1][k][0] == math.inf:
                    continue
                
                new_instances = scale_down_action(rates[s], queue_sizes[s], s, instances, model_params_by_stage, j - k)
                if new_instances is None:
                    continue
                new_cost = get_cost(new_instances, model_params_by_stage[s])
                if s > 0:
                    new_cost += dp[s-1][k][0]
                if new_cost < dp[s][j][0]:
                    dp[s][j] = (new_cost, new_instances, k)
                
    new_instances_by_stage = {}
    best_latency_budget = slo_end - 1
    current_stage = len(instances_by_stage) - 1
    for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
        if dp[current_stage][j][0] < dp[current_stage][best_latency_budget][0]:
            best_latency_budget = j
    
    for s in range(len(instances_by_stage) - 1, -1, -1):
        if dp[s][best_latency_budget][1] is None:
            return None
        new_instances_by_stage[s] = [x[2] for x in dp[s][best_latency_budget][1]]
        best_latency_budget = dp[s][best_latency_budget][2]
    
    if not any(_stage_changed(instances_by_stage[s], new_instances_by_stage[s]) for s in instances_by_stage):
        return None

    return new_instances_by_stage

def vcg_upscaler(
    rates: List[int],
    queue_sizes: List[int],
    instances_by_stage: Dict[int, List[dict]],
    model_params_by_stage: Dict[int, dict],
    latency_budgets: Dict[int, int],
):
    cache_map = {}
    new_instances_by_stage = {}
    for s in instances_by_stage:
        mp = model_params_by_stage[s]
        instances = [
            (get_throughput(x, mp), next(counter), x)
            for x in instances_by_stage[s]
        ]
        heap = find_config_for_stage(
            rates[s],
            queue_sizes[s],
            s,
            instances,
            model_params_by_stage,
            latency_budgets[s],
            cache_map,
            vcg=True,
        )
        if heap is None:
            stage_tp = sum(t for t, _, _ in instances)
  
            if stage_tp < queue_sizes[s] + rate_confidence(rates[s]):
                new_instances_by_stage[s] = [
                    {
                        **x,
                        "cpu": 1,
                        "gpu": mp["max_gpu"],
                        "batch": mp["max_gpu_batch"],
                        "batch_timeout": get_queuing(rates[s], mp["max_gpu_batch"]),
                    }
                    for x in instances_by_stage[s]
                ]
            else:
                new_instances_by_stage[s] = [{**x} for x in instances_by_stage[s]]
        else:
            new_instances_by_stage[s] = [x[2] for x in heap]

    if not any(
        _stage_changed(instances_by_stage[s], new_instances_by_stage[s])
        for s in instances_by_stage
    ):
        return None
    return new_instances_by_stage



def vcg_downscaler(
    rates: List[int],
    queue_sizes: List[int],
    instances_by_stage: Dict[int, List[dict]],
    model_params_by_stage: Dict[int, dict],
    latency_budgets: Dict[int, int],
):
    new_instances_by_stage = {}
    for s in range(len(instances_by_stage)):
        instances = [
            (get_throughput(x, model_params_by_stage[s]), next(counter), x)
            for x in instances_by_stage[s]
        ]
        new_instances = scale_down_action(
            rates[s],
            queue_sizes[s],
            s,
            instances,
            model_params_by_stage,
            latency_budgets[s],
        )
        if new_instances is None:
            new_instances_by_stage[s] = [{**x} for x in instances_by_stage[s]]
        else:
            new_instances_by_stage[s] = [x[2] for x in new_instances]

    if not any(
        _stage_changed(instances_by_stage[s], new_instances_by_stage[s])
        for s in instances_by_stage
    ):
        return None

    return new_instances_by_stage


def _stage_changed(old: List[dict], new: List[dict]) -> bool:
    for o, n in zip(old, new):
        if (
            o.get("gpu") != n.get("gpu")
            or o.get("cpu") != n.get("cpu")
            or o.get("batch") != n.get("batch")
            or o.get("batch_timeout", 0) != n.get("batch_timeout", 0)
        ):
            return True
    return False

def scale_down_action(rate, queue_size, stage, instances, model_params_by_stage, latency_budget):
    try:
        model_params = model_params_by_stage[stage]
        cloned_instances = [(x[0], x[1], {**x[2]}) for x in instances]
        highest_tp = -1
        selected_instance = None
        selected_index = -1
        for i in range(len(cloned_instances)):
            item = cloned_instances[i]
            if item[0] > highest_tp:
                highest_tp = item[0]
                selected_instance = {**item[2]}
                selected_index = i
        
        if selected_instance["gpu"] > 0:
            selected_instance["gpu"] -= GPU_SCALING_STEP
            if selected_instance["gpu"] == 0:
                if model_params.get("disable_cpu", "false").lower() == "true":
                    raise ValueError("Downscale not possible")
                selected_instance["cpu"] = model_params["max_cpu"]
        else:
            selected_instance["cpu"] -= 1
            if selected_instance["cpu"] < model_params["base_cpu"]:
                raise ValueError("Downscale not possible")
        
        initial_batch = selected_instance["batch"]
        if selected_instance["gpu"] > 0:
            while initial_batch > 0:
                gpu_memory = calculate_gpu_memory(initial_batch, model_params)
                memory_percentage = math.ceil((100 * gpu_memory / DEVICE_MEMORY) / GPU_SCALING_STEP) * GPU_SCALING_STEP
                if selected_instance["gpu"] < memory_percentage:
                    initial_batch -= 1
                else:
                    break

        for _ in range(initial_batch):
            if check_feasible(rate, selected_instance, model_params, latency_budget):
                break
            selected_instance["batch"] -= 1
            
        if selected_instance["batch"] == 0:
            raise ValueError("Downscale not possible")
        
        selected_instance["batch_timeout"] = get_queuing(rate, selected_instance["batch"])
        cloned_instances[selected_index] = (get_throughput(selected_instance, model_params), cloned_instances[selected_index][1], selected_instance)
        if sum([ins[0] for ins in cloned_instances]) >= rate_confidence(rate):
            return cloned_instances[:]
        else:
            for i in range(len(cloned_instances)):
                if i == selected_index:
                    continue
                instance = cloned_instances[i][2]
                instance["batch"] += 1
                while check_feasible(rate, instance, model_params, latency_budget):
                    requested_gpu_mem = calculate_gpu_memory(instance["batch"], model_params)
                    memory_percentage = math.ceil((100 * requested_gpu_mem / DEVICE_MEMORY) / GPU_SCALING_STEP) * GPU_SCALING_STEP
                    previous_gpu = instance["gpu"]
                    if previous_gpu > 0:
                        if memory_percentage > previous_gpu:
                            break
                    instance["batch"] += 1
                instance["batch"] -= 1
                instance["batch_timeout"] = get_queuing(rate, instance["batch"])
                cloned_instances[i] = (get_throughput(instance, model_params), cloned_instances[i][1], instance)
                if sum([ins[0] for ins in cloned_instances]) >= rate_confidence(rate):
                    return cloned_instances[:]
 
        raise ValueError("Downscale not possible")
    except ValueError:
        for ins in instances:
            if not check_feasible(rate, ins[2], model_params, latency_budget):
                return None
        return instances[:]


# def rightsizing(rates: List[int], model_params_by_stage: Dict[int, dict], pipeline_params: dict):

#     stage_cache: Dict[tuple, list] = {}

#     def stage_min_cost(rate, stage, latency_budget):
#         cache_key = (stage, latency_budget)
#         if cache_key in stage_cache:
#             return stage_cache[cache_key]

#         model_params = model_params_by_stage[stage]
#         best_cost = math.inf
#         best_conf = None

#         for batch in range(1, model_params["max_cpu_batch"] + 1):
#             for cpu in range(1, model_params["max_cpu"] + 1):
#                 candidate = {"gpu": 0, "cpu": cpu, "batch": batch}
#                 if not check_feasible(rate, candidate, model_params, latency_budget):
#                     continue
#                 tp = get_throughput(candidate, model_params)
#                 if tp == 0:
#                     continue
#                 replicas = math.ceil(rate / tp)
#                 cost = replicas * (cpu * COST_C + model_params["RAM"])
#                 if cost < best_cost:
#                     best_cost = cost
#                     best_conf = [
#                         candidate
#                         for _ in range(replicas)
#                     ]

#         for batch in range(1, model_params["max_gpu_batch"] + 1):
#             requested_gpu_mem = calculate_gpu_memory(batch, model_params)
#             memory_percentage = 100 * (requested_gpu_mem / DEVICE_MEMORY)
#             memory_percentage = math.ceil(memory_percentage / GPU_SCALING_STEP) * GPU_SCALING_STEP
#             min_gpu = max(memory_percentage, model_params["base_gpu"])
#             for gpu in range(min_gpu, 101, GPU_SCALING_STEP):
#                 candidate = {"gpu": gpu, "cpu": 1, "batch": batch}
#                 if not check_feasible(rate, candidate, model_params, latency_budget):
#                     continue
#                 tp = get_throughput(candidate, model_params)
#                 if tp == 0:
#                     continue
#                 replicas = math.ceil(rate / tp)
#                 cost = replicas * ((gpu * 0.01) * COST_G + COST_C + model_params["RAM"])
#                 if cost < best_cost:
#                     best_cost = cost
#                     best_conf = [
#                         candidate
#                         for _ in range(replicas)
#                     ]

#         stage_cache[cache_key] = best_conf
#         return best_conf

#     num_stages = len(model_params_by_stage)
#     slo_end = pipeline_params["SLO"] + 1
#     dp = [[(math.inf, None, 0) for _ in range(slo_end)] for _ in range(num_stages)]

#     for s in range(num_stages):
#         for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
#             prev_lat = j if s > 0 else 1
#             for k in range(0, prev_lat, LATENCY_STEP):
#                 if s > 0 and dp[s-1][k][0] == math.inf:
#                     continue
#                 conf = stage_min_cost(rates[s], s, j - k)
#                 if conf is None:
#                     continue

#                 new_cost = get_cost(conf, model_params_by_stage[s])
#                 if s > 0:
#                     new_cost += dp[s-1][k][0]
#                 if new_cost < dp[s][j][0]:               
#                     dp[s][j] = (new_cost, conf, k)

#     new_instances_by_stage = {}
#     best_latency_budget = slo_end - 1
#     current_stage = num_stages - 1
#     for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
#         if dp[current_stage][j][0] < dp[current_stage][best_latency_budget][0]:
#             best_latency_budget = j
#     for s in range(num_stages - 1, -1, -1):
#         print("here", s, best_latency_budget)
#         new_instances_by_stage[s] = dp[s][best_latency_budget][1]
#         best_latency_budget = dp[s][best_latency_budget][2]

#     return new_instances_by_stage


def fa2(rates: List[int], model_params_by_stage: Dict[int, dict], pipeline_params: dict, gpus: List[int], cpus: List[int]):
    stage_cache: Dict[tuple, list] = {}

    def find_stage_config(rate, stage, latency_budget):
        cache_key = (stage, latency_budget)
        if cache_key in stage_cache:
            return stage_cache[cache_key]

        model_params = model_params_by_stage[stage]
        best_cost = math.inf
        best_conf = None

        for batch in range(1, model_params["max_gpu_batch"] + 1):
            candidate = {"gpu": gpus[stage], "cpu": 1 if gpus[stage] > 0 else cpus[stage], "batch": batch, "batch_timeout": get_queuing(rate, batch)}
            gpu_memory = calculate_gpu_memory(batch, model_params)
            memory_percentage = math.ceil((100 * gpu_memory / DEVICE_MEMORY) / GPU_SCALING_STEP) * GPU_SCALING_STEP
            if model_params["base_gpu"] < memory_percentage:
                break
            if not check_feasible(rate, candidate, model_params, latency_budget):
                continue
            tp = get_throughput(candidate, model_params)
            if tp == 0:
                continue
            replicas = math.ceil(rate_confidence(rate) / tp)
            cost = replicas * ((gpus[stage] * 0.01) * COST_G + COST_C * cpus[stage] + model_params["RAM"])
            if cost < best_cost:
                best_cost = cost
                best_conf = [
                    candidate
                    for _ in range(replicas)
                ]

        stage_cache[cache_key] = best_conf
        return best_conf
    
    num_stages = len(model_params_by_stage)
    slo_end = pipeline_params["SLO"] + 1
    dp = [[(math.inf, None, 0) for _ in range(slo_end)] for _ in range(num_stages)]

    for s in range(num_stages):
        for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
            prev_lat = j if s > 0 else 1
            for k in range(0, prev_lat, LATENCY_STEP):
                if s > 0 and dp[s-1][k][0] == math.inf:
                    continue
                conf = find_stage_config(rates[s], s, j - k)
                if conf is None:
                    continue

                new_cost = get_cost(conf, model_params_by_stage[s])
                if s > 0:
                    new_cost += dp[s-1][k][0]
                if new_cost < dp[s][j][0]:               
                    dp[s][j] = (new_cost, conf, k)

    new_instances_by_stage = {}
    best_latency_budget = slo_end - 1
    current_stage = num_stages - 1
    for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
        if dp[current_stage][j][0] < dp[current_stage][best_latency_budget][0]:
            best_latency_budget = j
    for s in range(num_stages - 1, -1, -1):
        new_instances_by_stage[s] = dp[s][best_latency_budget][1]
        best_latency_budget = dp[s][best_latency_budget][2]

    return new_instances_by_stage


def calculate_gpu_memory(batch, model_params):
    requested_gpu_mem = model_params["gpu_mem_constant"] + batch * model_params["gpu_mem_per_batch"]
    return math.ceil(1.1 * requested_gpu_mem / 1000) * 1000

def check_feasible(rate, instance, model_params, latency_budget):
    if instance["gpu"] > 0:
        hw = "g"
    else:
        hw = "c"

    if instance["batch"] > model_params[f"max_{hw}pu_batch"]:
        return False
    if instance["gpu"] > model_params["max_gpu"]:
        return False
    if instance["cpu"] > model_params["max_cpu"]:
        return False
    if instance["gpu"] == 0 and (instance["batch"] > instance["cpu"] or instance["cpu"] < model_params["base_cpu"]):
        return False
    if model_params.get("disable_cpu", "false").lower() == "true" and instance["gpu"] == 0:
        return False
    
    lat = get_latency(instance, model_params)
    q_delay = get_queuing(rate, instance["batch"])
    if lat + q_delay > latency_budget:
        return False
    return True

def get_queuing(rate, b):
    if b == 1:
        return 0
    return _get_cached_gamma(b, rate)

if __name__ == "__main__":
    # Detector - Classifier
    model_params_by_s = {}