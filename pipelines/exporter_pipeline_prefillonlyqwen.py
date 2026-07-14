"""Pipeline exporter for the single-stage Qwen prefill-only pipeline.

Receives finished requests from the prefill stage (last stage) and exports
queue, prefill, and end-to-end latency histograms. Uses the scalar ``SLO``
from ``experiment_params/prefillonlyqwen.json`` (argv[1], seconds).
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
prefill_histogram = Histogram(
    "prefill_latency", "Prefill latency", buckets=DEFAULT_BUCKETS
)
e2e_histogram = Histogram(
    "prefillonlyqwen_e2e_latency",
    "End-to-end Qwen prefill-only pipeline latency",
    buckets=DEFAULT_BUCKETS,
)


class Exporter:
    def __init__(self) -> None:
        self.c = 0
        self.per_request_list = []

    async def receive(self, data: dict):
        self.c += 1
        data["queue-stage0"] = round(data["leaving-stage-0"] - data["arrival-stage-0"], 3)
        data["prefill-e2e"] = round(data["leaving-Prefill"] - data["arrival-Prefill"], 3)
        data["e2e"] = round(data["leaving-Prefill"] - data["arrival-stage-0"], 3)

        queue_stage0_histogram.observe(data["queue-stage0"])
        prefill_histogram.observe(data["prefill-e2e"])
        e2e_histogram.observe(data["e2e"])

        if self.c == 1:
            print(data)

        per_request = {}
        for k in [
            "queue-stage0", "prefill-e2e",
            "Prefill-node", "RID-stage-0", "e2e",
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
    with open(f"{filepath}/prefillonly_qwen_{data['adapter']}.json", "w") as f:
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
