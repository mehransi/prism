"""Pipeline exporter for the single-stage Qwen decode-only pipeline.

Receives finished requests from the decode stage and exports queue, decode
wall-time, and TPOT histograms. The scalar ``SLO`` from
``experiment_params/decodeonlyqwen.json`` (argv[1], seconds) is checked against
**TPOT** (exported as ``decodeonlyqwen_e2e_latency``), matching how the
performance model and adapter budget decode latency.

Decode expects fabricated KV payloads (seq_len=128, MAX_NEW_TOKENS=16).
"""
import sys
from aiohttp import web
import json
import os
from datetime import datetime
from prometheus_client import start_http_server, Histogram


SLO = float(sys.argv[1])
EXPORTER_PORT = int(sys.argv[2])
EXPORTER_METRICS_PORT = int(sys.argv[3])

DEFAULT_BUCKETS = [
    0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06,
    0.065, 0.07, 0.075, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.17,
    0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8,
    0.9, 1.0, 1.2, 1.5, 1.7, 2, 3, 4, 5, 7, 10, float("inf"),
]
DEFAULT_BUCKETS.append(SLO)
DEFAULT_BUCKETS = sorted(set(DEFAULT_BUCKETS))


queue_stage0_histogram = Histogram(
    "queue_stage0_latency", "queue stage0 latency", buckets=DEFAULT_BUCKETS
)
decodeqwen_histogram = Histogram(
    "decodeqwen_latency", "Decode wall-time latency", buckets=DEFAULT_BUCKETS
)
tpot_histogram = Histogram(
    "decodeonlyqwen_tpot_latency", "Time-per-output-token latency", buckets=DEFAULT_BUCKETS
)
e2e_histogram = Histogram(
    "decodeonlyqwen_e2e_latency",
    "Decode-only Qwen SLO metric (TPOT)",
    buckets=DEFAULT_BUCKETS,
)


class Exporter:
    def __init__(self) -> None:
        self.c = 0
        self.per_request_list = []

    async def receive(self, data: dict):
        self.c += 1
        if self.c == 1:
            print(data)
        data["queue-stage0"] = round(data["leaving-stage-0"] - data["arrival-stage-0"], 3)
        data["decode-e2e"] = round(data["leaving-Decode"] - data["arrival-Decode"], 3)
        steps = max(1, int(data.get("decode-tokens", 1)) - 1)
        data["tpot"] = round(data["decode-e2e"] / steps, 4)
        # Pipeline "e2e" for within_slo / adapter budgeting is TPOT.
        data["e2e"] = data["tpot"]

        queue_stage0_histogram.observe(data["queue-stage0"])
        decodeqwen_histogram.observe(data["decode-e2e"])
        tpot_histogram.observe(data["tpot"])
        e2e_histogram.observe(data["e2e"])

        if self.c == 1:
            print(data)

        per_request = {}
        for k in [
            "queue-stage0", "decode-e2e", "tpot",
            "Decode-node", "decode-tokens", "RID-stage-0", "e2e",
        ]:
            per_request[k] = data.get(k)
        per_request["timestamp"] = str(datetime.now())
        self.per_request_list.append(per_request)

        if data["queue-stage0"] > 0.77:
            print("************************************", data["queue-stage0"])

        print(f"c={self.c}, {per_request}")
        print()

        return {"saved": True}


exporter = Exporter()


async def receive(request):
    data = await request.json()
    return web.json_response(await exporter.receive(data))


filepath = os.path.dirname(os.path.dirname(__file__))


async def save_to_file(request):
    data = await request.json()
    with open(f"{filepath}/decodeonly_qwen_{data['adapter']}.json", "w") as f:
        json.dump(exporter.per_request_list, f, indent=2)
    return web.json_response({"saved": True})


app = web.Application(client_max_size=1024 ** 3)
app.add_routes(
    [
        web.post("/submit", receive),
        web.post("/save", save_to_file),
    ]
)

if __name__ == "__main__":
    start_http_server(EXPORTER_METRICS_PORT)
    web.run_app(app, host="0.0.0.0", port=EXPORTER_PORT)
