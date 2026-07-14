"""Pipeline exporter for the `llm` pipeline (Prefill -> Decode).

Mirrors `exporter_pipeline_video.py`. Receives the finished requests from the
last (decode) stage and exports per-stage latency histograms plus the two
LLM-specific SLO metrics:

* ``llm_ttft_latency`` (time-to-first-token) = ``leaving-Prefill - arrival-stage-0``
  — the stage-0 queue wait plus prefill compute, i.e. when the first token
  exists. Checked against the ``ttft`` SLO.
* ``llm_tpot_latency`` (time-per-output-token) = ``decode-e2e / (decode-tokens - 1)``
  — the steady-state per-generated-token latency. Checked against the ``tpot``
  SLO.

The end-to-end sum is kept as ``llm_e2e_latency`` for reference only; the two
SLOs above are what result-checking uses.

Args: ``argv[1]`` = ttft SLO (seconds), ``argv[2]`` = tpot SLO (seconds).
"""
import sys
from aiohttp import web
import json
import os
from datetime import datetime
from prometheus_client import start_http_server, Histogram


TTFT_SLO = float(sys.argv[1])
TPOT_SLO = float(sys.argv[2])
EXPORTER_PORT = int(sys.argv[3])
EXPORTER_METRICS_PORT = int(sys.argv[4])
DEFAULT_BUCKETS = [
    0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06,
    0.065, 0.07, 0.075, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.17,
    0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8,
    0.9, 1.0, 1.2, 1.5, 1.7, 2, 3, 4, 5, 7, 10, float("inf"),
]
DEFAULT_BUCKETS.extend([TTFT_SLO, TPOT_SLO])  # Add both SLOs to buckets
DEFAULT_BUCKETS = sorted(set(DEFAULT_BUCKETS))


queue_stage0_histogram = Histogram(
    "queue_stage0_latency", "queue stage0 latency", buckets=DEFAULT_BUCKETS
)
prefill_histogram = Histogram(
    "prefill_latency", "Prefill latency", buckets=DEFAULT_BUCKETS
)
queue_stage1_histogram = Histogram(
    "queue_stage1_latency", "queue stage1 latency", buckets=DEFAULT_BUCKETS
)
decode_histogram = Histogram(
    "decode_latency", "Decode latency", buckets=DEFAULT_BUCKETS
)
ttft_histogram = Histogram(
    "llm_ttft_latency", "Time-to-first-token latency", buckets=DEFAULT_BUCKETS
)
tpot_histogram = Histogram(
    "llm_tpot_latency", "Time-per-output-token latency", buckets=DEFAULT_BUCKETS
)
e2e_histogram = Histogram(
    "llm_e2e_latency", "End-to-end llm pipeline latency (reference only)", buckets=DEFAULT_BUCKETS
)


class Exporter:
    def __init__(self) -> None:
        self.c = 0
        self.per_request_list = []

    async def receive(self, data: dict):
        self.c += 1
        data["queue-stage0"] = round(data["leaving-stage-0"] - data["arrival-stage-0"], 3)
        data["prefill-e2e"] = round(data["leaving-Prefill"] - data["arrival-Prefill"], 3)
        data["queue-stage1"] = round(data["leaving-stage-1"] - data["arrival-stage-1"], 3)
        data["decode-e2e"] = round(data["leaving-Decode"] - data["arrival-Decode"], 3)
        data["e2e"] = round(data["leaving-Decode"] - data["arrival-stage-0"], 3)

        # TTFT: pipeline entry to end of prefill (when the first token exists).
        data["ttft"] = round(data["leaving-Prefill"] - data["arrival-stage-0"], 3)
        # TPOT: steady-state per-generated-token latency in decode.
        steps = max(1, int(data.get("decode-tokens", 1)) - 1)
        data["tpot"] = round((data["leaving-Decode"] - data["arrival-Decode"]) / steps, 4)

        queue_stage0_histogram.observe(data["queue-stage0"])
        prefill_histogram.observe(data["prefill-e2e"])
        queue_stage1_histogram.observe(data["queue-stage1"])
        decode_histogram.observe(data["decode-e2e"])
        ttft_histogram.observe(data["ttft"])
        tpot_histogram.observe(data["tpot"])
        e2e_histogram.observe(data["e2e"])

        if self.c == 1:
            print(data)

        per_request = {}
        for k in [
            "queue-stage0", "prefill-e2e", "queue-stage1", "decode-e2e",
            "ttft", "tpot",
            "Prefill-node", "Decode-node", "decode-tokens",
            "RID-stage-0", "RID-stage-1", "e2e",
        ]:
            per_request[k] = data.get(k)
        per_request["timestamp"] = str(datetime.now())
        self.per_request_list.append(per_request)

        if data["queue-stage0"] > 0.77 or data["queue-stage1"] > 0.77:
            print("************************************", data["queue-stage0"], data["queue-stage1"])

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
    with open(f"{filepath}/llm_{data['adapter']}.json", "w") as f:
        json.dump(exporter.per_request_list, f, indent=2)
    return web.json_response({"saved": True})


app = web.Application()
app.add_routes(
    [
        web.post("/submit", receive),
        web.post("/save", save_to_file),
    ]
)

if __name__ == "__main__":
    start_http_server(EXPORTER_METRICS_PORT)
    web.run_app(app, host="0.0.0.0", port=EXPORTER_PORT)
