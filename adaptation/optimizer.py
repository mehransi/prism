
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


def find_config_for_stage(rate, queue_size, stage, instances, model_params_by_stage, latency_budget, cache_map):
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
                instance["batch"] += 1
                if not check_feasible(rate, instance, model_params, latency_budget):
                    instance["batch"] -= 1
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
                requested_gpu_mem = calculate_gpu_memory(instance["batch"], model_params)
                memory_percentage = math.ceil((100 * requested_gpu_mem / DEVICE_MEMORY) / GPU_SCALING_STEP) * GPU_SCALING_STEP
                instance["gpu"] = max(instance["gpu"] + GPU_SCALING_STEP, model_params["base_gpu"], memory_percentage)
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
        for ins in h:
            ins[2]["batch_timeout"] = get_queuing(rate, ins[2]["batch"])
        cache_map[(stage, latency_budget)] = h[:]
        return cache_map[(stage, latency_budget)]
    return None



def downscaler(rates: List[int], queue_sizes: List[int], instances_by_stage: Dict[int, List[dict]], model_params_by_stage: Dict[int, dict], pipeline_params: dict):
    slo_end = pipeline_params["SLO"] + 1
    dp = [[(None, -1) for _ in range(slo_end)] for _ in range(len(instances_by_stage))]
    for s in range(len(instances_by_stage)):
        instances = [
            (get_throughput(x, model_params_by_stage[s]), next(counter), x)
            for x in instances_by_stage[s]
        ]
        for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
            prev_lat = 1 if s == 0 else j
            for k in range(0, prev_lat, LATENCY_STEP):
                if s > 0 and dp[s-1][k][1] == -1:
                    continue
                
                new_instances = scale_down_action(rates[s], queue_sizes[s], s, instances, model_params_by_stage, j - k)
                if new_instances is None:
                    continue

                dp[s][j] = (new_instances, k)
                break
                
    new_instances_by_stage = {}
    best_latency_budget = slo_end - 1
    current_stage = len(instances_by_stage) - 1
    for j in range(LATENCY_STEP, slo_end, LATENCY_STEP):
        if dp[current_stage][j][1] != -1:
            best_latency_budget = j
            break
    for s in range(len(instances_by_stage) - 1, -1, -1):
        if dp[s][best_latency_budget][0] is None:
            return None
        new_instances_by_stage[s] = [x[2] for x in dp[s][best_latency_budget][0]]
        best_latency_budget = dp[s][best_latency_budget][1]
        
    return new_instances_by_stage


def scale_down_action(rate, queue_size, stage, instances, model_params_by_stage, latency_budget):
    model_params = model_params_by_stage[stage]
    highest_tp = -1
    selected_instance = None
    selected_index = -1
    for i  in range(len(instances)):
        item = instances[i]
        if item[0] > highest_tp:
            highest_tp = item[0]
            selected_instance = {**item[2]}
            selected_index = i
    
    if selected_instance["gpu"] > 0:
        selected_instance["gpu"] -= GPU_SCALING_STEP
        if selected_instance["gpu"] == 0:
            if model_params.get("disable_cpu", "false").lower() == "true":
                return None
            selected_instance["cpu"] = model_params["max_cpu"]
    else:
        selected_instance["cpu"] -= 1
        if selected_instance["cpu"] < model_params["base_cpu"]:
            return None
    
    for _ in range(selected_instance["batch"]):
        if check_feasible(rate, selected_instance, model_params, latency_budget):
            break
        selected_instance["batch"] -= 1
        
    if selected_instance["batch"] == 0:
        return None
    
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
        return None
    
    selected_instance["batch_timeout"] = get_queuing(rate, selected_instance["batch"])
    instances[selected_index] = (get_throughput(selected_instance, model_params), instances[selected_index][1], selected_instance)
    if sum([ins[0] for ins in instances]) >= rate_confidence(rate):
        return instances[:]
    else:
        for i in range(len(instances)):
            if i == selected_index:
                continue
            instance = instances[i][2]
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
            instances[i] = (get_throughput(instance, model_params), instances[i][1], instance)
    if sum([ins[0] for ins in instances]) >=  rate_confidence(rate):
        return instances[:]
    return None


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
    model_params_by_s = {
        0: {
            "gpu_mem_constant": 311,
            "gpu_mem_per_batch": 63,
            "base_gpu": 10,
            "max_gpu": 40,
            "alpha_gpu": 18.666666666666668, 
            "beta_gpu": 4.666666666666667, 
            "ppg": 0.633116883116883,
            "max_gpu_batch": 16,
            "base_cpu": 1,
            "max_cpu": 4,
            "max_cpu_batch": 4,
            "cpu_latency_map": {
                "(1, 1)": 219,
                "(2, 1)": 114,
                "(2, 2)": 224,
                "(3, 1)": 87,
                "(3, 2)": 167,
                "(3, 3)": 257,
                "(4, 1)": 68,
                "(4, 2)": 132,
                "(4, 3)": 199,
                "(4, 4)": 266
            },
            "RAM": 4,  # GB
            
        },
        1: {
            "gpu_mem_constant": 353,
            "gpu_mem_per_batch": 19.5,
            "base_gpu": 10,
            "max_gpu": 40,
            "alpha_gpu": 4.833333333333333, 
            "beta_gpu": 2.3333333333333335, 
            "ppg": 0.7621951219512194,
            "max_gpu_batch": 16,
            "base_cpu": 1,
            "max_cpu": 4,
            "max_cpu_batch": 4,
            "cpu_latency_map": {
                "(1, 1)": 68,
                "(2, 1)": 39,
                "(2, 2)": 79,
                "(3, 1)": 30,
                "(3, 2)": 54,
                "(3, 3)": 85,
                "(4, 1)": 24,
                "(4, 2)": 46,
                "(4, 3)": 70,
                "(4, 4)": 94
            },
            "RAM": 3,  # GB
            
        }
    }
    instances_by_s = {
        0: [
            {"name": "somename01", "gpu": 10, "cpu": 1, "batch": 4, "timeout": 0},
            {"name": "somename02", "gpu": 20, "cpu": 1, "batch": 4, "timeout": 0},
        ],
        1: [
            {"name": "somename11", "gpu": 10, "cpu": 1, "batch": 4, "timeout": 0},
            {"name": "somename12", "gpu": 10, "cpu": 1, "batch": 4, "timeout": 0},
        ]
    }
    
    print("hhhhhhhhhhhhhhhhh")
    sample_ins = {"gpu": 40, "cpu": 1, "batch": 16}
    sample_ins2 = {"gpu": 40, "cpu": 1, "batch": 16}
    print(get_latency(sample_ins, model_params_by_s[0]))
    print(get_queuing(100, sample_ins["batch"]))
    print(get_throughput(sample_ins, model_params_by_s[0]))
    print()
    print(get_latency(sample_ins2, model_params_by_s[1]))
    print(get_queuing(100, sample_ins2["batch"]))
    print(get_throughput(sample_ins2, model_params_by_s[1]))

    print("-" * 50)
    for s in instances_by_s:
        tp = sum([get_throughput(ins, model_params_by_s[s]) for ins in instances_by_s[s]])
        print(tp)
    print("-" * 50)
    
    t = time.perf_counter()
    new_instances = upscaler([120, 104], [5, 0], instances_by_s, model_params_by_s, {"SLO": 500})
    print(new_instances, "upscaler took", time.perf_counter() - t)
    for s in new_instances:
        print("cost", s,get_cost(new_instances[s], model_params_by_s[s]))
        for ins in new_instances[s]:
            print(
                s,
                get_latency(ins, model_params_by_s[s]),
                get_queuing(100, ins["batch"]),
            )
    # tp = sum([ins[0] for ins in new_instances])
    # print(tp)
    print()
    
    t = time.perf_counter()
    new_instances = downscaler([10, 10], [0, 0], new_instances, model_params_by_s, {"SLO": 500})
    print(new_instances, "downscaler took", time.perf_counter() - t)
    for s in new_instances:
        print("cost", s,get_cost(new_instances[s], model_params_by_s[s]))
        for ins in new_instances[s]:
            print(
                s,
                get_latency(ins, model_params_by_s[s]),
                get_queuing(100, ins["batch"]),
            )
    # tp = sum([ins[0] for ins in new_instances])
    # print(tp)
    
    # new_instances = list(map(lambda x: x[1], new_instances))
    print()
    # for ins in new_instances:
    #     print(ins)
    
    # print("RightSizing")
    # t = time.perf_counter()
    # new_instances = rightsizing([125, 125], model_params_by_s, {"SLO": 500})
    # print(new_instances, "rightsizing took", time.perf_counter() - t)
    # for s in new_instances:
    #     print("cost", s,get_cost(new_instances[s], model_params_by_s[s]))
    #     for ins in new_instances[s]:
    #         print(
    #             s,
    #             get_latency(ins, model_params_by_s[s]),
    #             get_queuing(100, ins["batch"])
    #         )
    
    # print()
    print("fa2")
    t = time.perf_counter()
    new_instances = fa2([100, 100], model_params_by_s, {"SLO": 500}, [20, 10], [1, 1])
    print(new_instances, "fa2 took", time.perf_counter() - t)
    for s in new_instances:
        print("cost", s,get_cost(new_instances[s], model_params_by_s[s]))
        for ins in new_instances[s]:
            print(
                s,
                get_latency(ins, model_params_by_s[s]),
                get_queuing(100, ins["batch"])
            )