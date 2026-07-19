import asyncio
import os
import torch.multiprocessing as mp
import torch
from aiohttp import ClientSession, web

import time
import json


torch.set_num_interop_threads(1)

stop_event = asyncio.Event()

DEVICE_CPU = "cpu"
DEVICE_GPU = "cuda:0"


class Server:
    def __init__(self):

        self.queue_endpoint = os.environ["QUEUE_ENDPOINT"]
        self.queue_url_path = os.getenv("QUEUE_URL_PATH", "/fetch")
        
        self.next_target_endpoint = os.environ["NEXT_TARGET_ENDPOINT"]
        self.url_path = os.getenv("URL_PATH", "/submit")
        
        self.mps_proc = None
        self.mps_conn = None
        self.goconn = None
        self.gop = None
        self.current_mps = 0
        torch.set_num_threads(1)
        self.__class__.ipc_enabled = True
        self.model = None
        self.model_ipc_queue = mp.Queue()
        self.conn_lock = asyncio.Lock()
    
    @classmethod
    def load_model(cls):
        raise NotImplementedError
    
    @classmethod
    def warmup(cls, model):
        pass
    
    async def initialize(self, request):
        request = await request.json()
        self.model = self.load_model()
        
        torch.set_num_threads(int(request["threads"]))
        self.batch_size = int(request["batch_size"])
        self.batch_timeout = int(request["batch_timeout"])
        self.gpu_memory = int(request["gpu_memory"])
        
        self.queue_session = ClientSession(base_url=self.queue_endpoint)
        self.session = ClientSession(base_url=self.next_target_endpoint)
        
        # warmup
        t = time.perf_counter()
        with torch.no_grad():
            self.__class__.warmup(self.model)
        t = time.perf_counter() - t
        asyncio.create_task(self.main_loop())
        print("warmup", t, next(self.model.parameters()).device)
        
    
    async def main_loop(self):
        global stop_event
        while not stop_event.is_set():
            await asyncio.sleep(0.002)
            request = await self.fetch_request()
            if request:
                t = time.perf_counter()
                for j in range(0, len(request), self.batch_size):  # Sometimes a batch is fetched, and batch size changed after
                    reqs = request[j:j+self.batch_size]
                    outputs = await self.infer(reqs)
                    for output in outputs:
                        output[f"{self.__class__.__name__}-overall-{len(outputs)}"] = round(time.perf_counter() - t, 3)
                        asyncio.create_task(self.send(output))
    
    async def fetch_request(self):
        async with self.queue_session.post(
            self.queue_url_path, json={"batch_size": self.batch_size, "batch_timeout": self.batch_timeout}
        ) as response:
            response = await response.json()
            return response
    
    async def infer(self, req):
        async with self.conn_lock:
            for query in req:
                query[self.__class__.__name__] = json.dumps({"threading": self.current_threading, "mps": self.current_mps})
            if self.mps_conn is None:
                outputs = await self.cpu_infer(req)
            else:
                loop = asyncio.get_event_loop()
                self.mps_conn.send(req)
                await asyncio.sleep(0.001)
                outputs = await loop.run_in_executor(None, self.mps_conn.recv)
            return outputs
        
    async def send(self, data):
        async with self.session.post(self.url_path, data=json.dumps(data)) as response:
            await response.text()
            return
    
    async def cpu_infer(self, req):
        batch = []
        arrival_time = time.time()
        c = 0
        for query in req:
            data = query["data"]
            query[f"arrival-{self.__class__.__name__}"] = arrival_time
            t = time.perf_counter()
            inp = self.__class__.preprocess(data)
            query[f"{self.__class__.__name__}-prep-time"] = round(time.perf_counter() - t, 3)
            batch.append(inp)
            c += 1
        batch = self.__class__.batch_preprocess(batch)
        t = time.perf_counter()
        with torch.no_grad():
            preds = self.__class__.inference(self.model, batch)
        infer_time = round(time.perf_counter() - t, 3)
        await asyncio.sleep(0)
        preds = self.__class__.convert_batch_result(preds)
        await asyncio.sleep(0)
        outputs = []
        for i in range(c):
            to_send = req[i]
            to_send["data"] = self.__class__.get_next_target_data(preds[i])
            to_send[f"{self.__class__.__name__}-batch-inference-time-{c}"] = infer_time
            to_send[f"leaving-{self.__class__.__name__}"] = time.time()
            to_send[f"{self.__class__.__name__}-node"] = os.uname()[1]
            outputs.append(to_send)
        return outputs
    
    
    @classmethod
    def preprocess(cls, data):
        return data
    
    @classmethod
    def batch_preprocess(cls, batch: list):
        return batch
    
    @classmethod
    def inference(cls, model, batch):
        return model(batch)
    
    @classmethod
    def convert_batch_result(cls, preds):
        return preds
    
    @classmethod
    def get_next_target_data(cls, pred):
        return pred
    
    def start_gpu_model_owner(self):
        parent_conn, child_conn = mp.Pipe()
        # print("model on parent", id(self.model), next(self.model.parameters()).device, list(self.model.parameters())[0].data_ptr())
        p = mp.Process(
            target=self.__class__.gpu_model_owner, 
            args=(self.model, child_conn, self.model_ipc_queue)
        )
        p.start()
        return p, parent_conn
    
    @classmethod
    def gpu_model_owner(cls, gpu_model, conn, ipc_queue: mp.Queue):
        cls.after_gpu_active()
        torch.set_num_threads(1)
        gpu_model.to(DEVICE_GPU)
        conn.send("ready")
        while True:
            msg: str = conn.recv() # blocking
            if msg == "populate":
                ipc_queue.put(gpu_model)
                conn.send("done")
            elif msg == "deactivate":
                del gpu_model
                break
    
    def start_worker(self):
        parent_conn, child_conn = mp.Pipe()
        # print("model on parent", id(self.model), next(self.model.parameters()).device, list(self.model.parameters())[0].data_ptr())
        p = mp.Process(
            target=self.__class__.worker, 
            args=(self.gpu_memory, child_conn, self.model_ipc_queue)
        )
        p.start()
        return p, parent_conn
    
    @classmethod
    def after_gpu_active(cls):
        return
    
    @classmethod
    def worker(cls, gpu_memory, conn, ipc_queue: mp.Queue):
        while True:
            msg: str = conn.recv()  # blocking
            if msg == "activate":
                t = time.perf_counter()
                cls.after_gpu_active()
                torch.set_num_threads(1)

                print("memory requirement", gpu_memory)
                os.environ["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = f"0={gpu_memory}MiB"  # torch.OutOfMemoryError:
             
                # Handled by CUDA IPC.
                gpu_model = ipc_queue.get()
                print("ipc_queue get")
                
                # print("model on worker, 2", id(gpu_model), next(gpu_model.parameters()).device, list(gpu_model.parameters())[0].data_ptr())
                
                model_loading = round(time.perf_counter() - t, 3)
                print("model loading took", model_loading)
                t = time.perf_counter()
                with torch.inference_mode():
                    for _ in range(3):
                        cls.warmup(gpu_model)
                        torch.cuda.synchronize()
                warmup_time = round(time.perf_counter() - t, 3)
                print("warmup", warmup_time)
                conn.send([model_loading, warmup_time])
                
                # Do inference
                while True:
                    req = conn.recv()
                    if type(req) is str and req.startswith("deactivate"):
                        print("received deactivate")
                        conn.close()
                        return
                    else:
                        batch = []
                        arrival_time = time.time()
                        c = 0
                        for query in req:
                            data = query["data"]
                            query[f"arrival-{cls.__name__}"] = arrival_time
                            t = time.perf_counter()
                            inp = cls.preprocess(data)
                            query[f"{cls.__name__}-prep-time"] = round(time.perf_counter() - t, 3)
                            batch.append(inp)
                            c += 1

                        batch = cls.batch_preprocess(batch)
                        batch = batch.to(torch.device(DEVICE_GPU))
                        t = time.perf_counter()
                        with torch.inference_mode():
                            preds = cls.inference(gpu_model, batch)
                        torch.cuda.synchronize()
                        infer_time = round(time.perf_counter() - t, 3)
                        preds = cls.convert_batch_result(preds)
                        
                        outputs = []
                        for i in range(c):
                            to_send = req[i]
                            to_send["data"] = cls.get_next_target_data(preds[i])
                            to_send[f"{cls.__name__}-batch-inference-time-{c}"] = infer_time
                            to_send[f"leaving-{cls.__name__}"] = time.time()
                            to_send[f"{cls.__name__}-node"] = os.uname()[1]
                            outputs.append(to_send)
                        conn.send(outputs)
    
    async def recycle_process(self, new_percent: int):
        model_loading, warmup = None, None
        old_conn, old_proc = None, None
        p, conn = None, None
        loop = asyncio.get_event_loop()
        if self.mps_proc:
            old_conn = self.mps_conn
            old_proc = self.mps_proc
        if new_percent:
            if not self.current_mps:
                gop, goconn = await loop.run_in_executor(None, self.start_gpu_model_owner)
                msg = await loop.run_in_executor(None, goconn.recv)
                assert msg == "ready", f"Wrong message received from the GPU model owner. {msg}"
                self.goconn = goconn
                self.gop = gop
                
            await loop.run_in_executor(None, self.goconn.send, "populate")
            msg = await loop.run_in_executor(None, self.goconn.recv)
            assert msg == "done", f"Wrong message received from the GPU model owner. {msg}"
            
            os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(new_percent)
            p, conn = await loop.run_in_executor(None, self.start_worker)
            await loop.run_in_executor(None, conn.send, "activate")
            model_loading, warmup = await loop.run_in_executor(None, conn.recv)
        async with self.conn_lock:
            self.mps_proc = p
            self.mps_conn = conn
            
        print("model on parent", id(self.model), next(self.model.parameters()).device, list(self.model.parameters())[0].data_ptr())
        
        if old_conn:
            print("here sending deactivate")
            await loop.run_in_executor(None, old_conn.send, f"deactivate,{'true' if not new_percent else 'false'}") 
            print("here sent deactivate")
            await loop.run_in_executor(None, old_proc.join)
            await loop.run_in_executor(None, old_conn.close)
            print("here join deactivate")
            if not new_percent:
                await loop.run_in_executor(None, self.goconn.send, f"deactivate")
                await loop.run_in_executor(None, self.gop.join)
                await loop.run_in_executor(None, self.goconn.close)
                print("here gop closed")
                
        
        return model_loading, warmup
    
    @property
    def current_threading(self):
        return torch.get_num_threads()
    
    
    async def reconfig(self, request):  # Or demote!
        t = time.perf_counter()
        data = await request.json()
        model_loading, warmup = None, None
        new_mps = int(data.get("mps_percent", self.current_mps))  # Must pass 0 to disable!
        new_threading = int(data.get("threading", self.current_threading))
        
        new_gpu_memory = int(data.get("gpu_memory", self.gpu_memory))
        if new_mps > 100 or new_mps < 0:
            return {"message": "Wrong MPS requested!"}
        
        if new_mps == 0 and self.current_mps != 0:
            await self.recycle_process(False)
        elif new_mps != self.current_mps or new_gpu_memory != self.gpu_memory:
            self.gpu_memory = new_gpu_memory
            model_loading, warmup = await self.recycle_process(new_mps)
        
        torch.set_num_threads(new_threading)
        self.batch_size = int(data.get("batch_size", self.batch_size))
        self.batch_timeout = int(data.get("batch_timeout", self.batch_timeout))
        self.current_mps = new_mps

        return {
            "total": round(time.perf_counter() - t, 3),
            "model_loading": model_loading,
            "warmup": warmup,
            "current_mps": self.current_mps,
            "current_threading": self.current_threading,
            "model": self.model.__class__.__name__
        }



def add_base_routes(app: web.Application, server: Server):
    async def on_shutdown(app):
        global stop_event
        print("Received shutdown signal, stopping main loop...")
        stop_event.set()
        loop = asyncio.get_event_loop()
        if server.mps_conn:
            await loop.run_in_executor(None, server.mps_conn.send, "deactivate")
            await loop.run_in_executor(None, server.mps_conn.close)
            await loop.run_in_executor(None, server.mps_proc.join)
        if server.goconn:
            await loop.run_in_executor(None, server.goconn.send, "deactivate")
            await loop.run_in_executor(None, server.goconn.close)
            await loop.run_in_executor(None, server.gop.join)
    app.on_shutdown.append(on_shutdown)


    async def initialize(request):
        if server.model is None:
            response = await server.initialize(request)
            return web.json_response(response)
        return web.json_response({"success": False, "message": "Already initialized."})

    async def reconfig(request):
        return web.json_response(await server.reconfig(request))
        
    app.add_routes(
        [
            web.post("/initialize", initialize),
            web.post("/reconfig", reconfig)
        ]
    )
