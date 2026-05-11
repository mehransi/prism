
import sys
from aiohttp import web
import json
import os
from datetime import datetime
import asyncio


profiling = {}

model = sys.argv[1]

responses = {}
c = 0

lock = asyncio.Lock()

async def receiver(data: dict):
    global responses
    global c
    
    async with lock:
        c += 1
    
    responses[data["ID"]] = data["data"]
    
    if model == "Detector":
        del data["data"]
    if c % 100 == 0:
        print(data["ID"], data)
        
    resources = json.loads(data[model])
    for k, v in data.items():
        if k.startswith(f"{model}-overall"):
            b = int(k.split("-")[2])
            break
    k = str((resources["threading"], resources["mps"], b))
    
    async with lock:
        profiling.update(
            {
                k: profiling.get(k, []) + [data[f"{model}-overall-{b}"]]
            }
        )
    return {"saved": True}


app = web.Application()

async def receive(request):
    data = await request.json()
    return web.json_response(await receiver(data))


async def save(request):
    with open(f"{os.path.dirname(__file__)}/profiles-{model}.json", "a") as f:
        json.dump(profiling, f, indent=2)
    return web.json_response({"success": True})

async def get_result(request):
    global responses
    data = await request.json()
    result_available = False
    
    while not result_available:
        if responses.get(data["ID"]):
            result_available = True
        else:
            await asyncio.sleep(0.01)
    
    result = responses[data["ID"]]
    responses = {}
    for k, v in profiling.items():
        print(k, len(v))
    return web.json_response({"result": result})

app.add_routes(
    [
        web.post("/submit", receive),
        web.post("/save", save),
        web.post("/get-result", get_result)
    ]
)

if __name__ == '__main__':
    web.run_app(app, host="0.0.0.0", port=int(os.getenv("EXPORTER_PORT", 8008)))
