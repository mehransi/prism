import asyncio
import base64
import io
import os
import time

import torch
import torch.nn.functional as F
from aiohttp import web

from model_server import add_base_routes, DEVICE_GPU, DEVICE_CPU
from llm_base import LLMServer, cache_layers, make_cache


def _max_new_tokens():
    return int(os.getenv("MAX_NEW_TOKENS", "32"))


class ContinuousBatchingEngine:

    def __init__(self, model, tokenizer, device, dtype, max_new_tokens):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens

        self.seqs = []            # list of {req, tokens_done, generated}
        self.past = None          # list of [k, v], each [B, kv_heads, cur_len, head_dim]
        self.attn = None          # [B, cur_len] long, 0 for left padding
        self.next_input = None    # [B, 1] long
        self.cur_len = 0

    @property
    def active_count(self):
        return len(self.seqs)

    def _deserialize(self, data_b64):
        buffer = io.BytesIO(base64.b64decode(data_b64))
        obj = torch.load(buffer, map_location="cpu")
        kv = [
            (
                k.to(self.device, dtype=self.dtype),
                v.to(self.device, dtype=self.dtype),
            )
            for (k, v) in obj["kv"]
        ]
        return kv, obj["first_token"]

    def admit(self, new_reqs):
        if not new_reqs:
            return
        incoming = []
        for req in new_reqs:
            kv, first_token = self._deserialize(req["data"])
            req["arrival-Decode"] = time.time()
            req.pop("data", None)
            incoming.append(
                {
                    "req": req,
                    "kv": kv,
                    "len": kv[0][0].shape[2],
                    "first_token": first_token,
                }
            )

        num_layers = len(incoming[0]["kv"])
        lens = [s["len"] for s in incoming]
        if self.seqs:
            lens.append(self.cur_len)
        new_len = max(lens)

        merged_past = []
        for layer in range(num_layers):
            keys, values = [], []
            if self.seqs:
                k_old, v_old = self.past[layer][0], self.past[layer][1]
                if self.cur_len < new_len:
                    k_old = F.pad(k_old, (0, 0, new_len - self.cur_len, 0))
                    v_old = F.pad(v_old, (0, 0, new_len - self.cur_len, 0))
                keys.append(k_old)
                values.append(v_old)
            for s in incoming:
                k, v = s["kv"][layer]
                if s["len"] < new_len:
                    k = F.pad(k, (0, 0, new_len - s["len"], 0))
                    v = F.pad(v, (0, 0, new_len - s["len"], 0))
                keys.append(k)
                values.append(v)
            merged_past.append([torch.cat(keys, 0), torch.cat(values, 0)])

        masks = []
        if self.seqs:
            m_old = self.attn
            if self.cur_len < new_len:
                m_old = F.pad(m_old, (new_len - self.cur_len, 0), value=0)
            masks.append(m_old)
        for s in incoming:
            m = torch.zeros(1, new_len, dtype=torch.long, device=self.device)
            m[0, new_len - s["len"]:] = 1
            masks.append(m)

        nexts = []
        if self.seqs:
            nexts.append(self.next_input)
        for s in incoming:
            nexts.append(
                torch.tensor([[s["first_token"]]], dtype=torch.long, device=self.device)
            )

        self.past = merged_past
        self.attn = torch.cat(masks, 0)
        self.next_input = torch.cat(nexts, 0)
        self.cur_len = new_len
        for s in incoming:
            self.seqs.append(
                {"req": s["req"], "tokens_done": 1, "generated": [s["first_token"]]}
            )

    def step(self):
        if not self.seqs:
            return []
        length = self.cur_len
        ones = torch.ones(self.attn.shape[0], 1, dtype=torch.long, device=self.device)
        attn_full = torch.cat([self.attn, ones], dim=1)  # covers past + new token
        position_ids = (attn_full.long().cumsum(-1) - 1)[:, -1:].clamp(min=0)

        past = make_cache((k, v) for k, v in self.past)
        with torch.inference_mode():
            out = self.model(
                input_ids=self.next_input,
                attention_mask=attn_full,
                position_ids=position_ids,
                past_key_values=past,
                use_cache=True,
            )

        next_tokens = out.logits[:, -1, :].argmax(dim=-1)
        self.past = [[k, v] for (k, v) in cache_layers(out.past_key_values)]
        self.attn = attn_full
        self.cur_len = length + 1
        self.next_input = next_tokens.view(-1, 1)

        finished_idx = []
        for i, s in enumerate(self.seqs):
            s["tokens_done"] += 1
            s["generated"].append(int(next_tokens[i].item()))
            if s["tokens_done"] >= self.max_new_tokens:
                finished_idx.append(i)

        if finished_idx:
            return self._evict(finished_idx)
        return []

    def _evict(self, finished_idx):
        finished = set(finished_idx)
        outputs = []
        node = os.uname()[1]
        for i in finished_idx:
            s = self.seqs[i]
            req = s["req"]
            req["leaving-Decode"] = time.time()
            req["Decode-node"] = node
            req["decode-tokens"] = len(s["generated"])
            try:
                req["data"] = self.tokenizer.decode(s["generated"], skip_special_tokens=True)
            except Exception:
                req["data"] = ""
            outputs.append(req)

        keep = [i for i in range(len(self.seqs)) if i not in finished]
        if not keep:
            self.seqs = []
            self.past = None
            self.attn = None
            self.next_input = None
            self.cur_len = 0
            return outputs

        keep_t = torch.tensor(keep, device=self.device)
        self.past = [
            [k.index_select(0, keep_t), v.index_select(0, keep_t)] for k, v in self.past
        ]
        self.attn = self.attn.index_select(0, keep_t)
        self.next_input = self.next_input.index_select(0, keep_t)
        self.seqs = [self.seqs[i] for i in keep]
        self._trim_left_padding()
        return outputs

    def _trim_left_padding(self):
        # Drop leading columns that are padding for every remaining sequence.
        if self.attn is None or self.attn.shape[1] == 0:
            return
        col_used = self.attn.sum(dim=0)
        nonzero = (col_used > 0).nonzero()
        if nonzero.numel() == 0:
            return
        start = int(nonzero[0].item())
        if start == 0:
            return
        self.attn = self.attn[:, start:]
        self.past = [[k[:, :, start:, :], v[:, :, start:, :]] for k, v in self.past]
        self.cur_len -= start

    def admit_and_step(self, new_reqs):
        self.admit(new_reqs)
        return self.step()


class Decode(LLMServer):

    def __init__(self):
        super().__init__()
        self._cpu_engine = None
        self._gpu_count = 0
        self._last_conn = None
        self._mnt = _max_new_tokens()

    @classmethod
    def warmup(cls, model):
        dev = next(model.parameters()).device
        ids = torch.randint(0, 100, (1, 8), device=dev)
        with torch.inference_mode():
            out = model(input_ids=ids, use_cache=True)
            nxt = out.logits[:, -1, :].argmax(dim=-1).view(1, 1)
            model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)

    async def fetch_n(self, n):
        if n <= 0:
            return []
        async with self.queue_session.post(
            self.queue_url_path, json={"batch_size": n, "batch_timeout": 1}
        ) as response:
            return await response.json()

    async def engine_step(self, new_reqs):
        loop = asyncio.get_event_loop()
        async with self.conn_lock:
            if self.mps_conn is None:
                if self._cpu_engine is None:
                    self._cpu_engine = ContinuousBatchingEngine(
                        self.model, self.tokenizer, DEVICE_CPU, torch.float32, self._mnt
                    )
                if not new_reqs and self._cpu_engine.active_count == 0:
                    return []
                return await loop.run_in_executor(
                    None, self._cpu_engine.admit_and_step, new_reqs
                )
            if not new_reqs and self._gpu_count == 0:
                return []
            await loop.run_in_executor(None, self.mps_conn.send, ("step", new_reqs))
            finished, count = await loop.run_in_executor(None, self.mps_conn.recv)
            self._gpu_count = count
            self._last_conn = self.mps_conn
            return finished

    async def main_loop(self):
        while True:
            await asyncio.sleep(0.002)
            if self.mps_conn is None:
                active = self._cpu_engine.active_count if self._cpu_engine else 0
            else:
                if self.mps_conn is not self._last_conn:
                    # A new worker (fresh engine) was swapped in by reconfig.
                    self._last_conn = self.mps_conn
                    self._gpu_count = 0
                active = self._gpu_count
            free = self.batch_size - active
            new_reqs = await self.fetch_n(free) if free > 0 else []
            finished = await self.engine_step(new_reqs)
            for output in finished:
                asyncio.create_task(self.send(output))

    @classmethod
    def worker(cls, gpu_memory, conn, ipc_queue):
        while True:
            msg = conn.recv()  # blocking
            if msg == "activate":
                t = time.perf_counter()
                cls.after_gpu_active()
                torch.set_num_threads(1)
                print("memory requirement", gpu_memory)
                os.environ["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = f"0={gpu_memory}MiB"

                gpu_model = ipc_queue.get()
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

                engine = ContinuousBatchingEngine(
                    gpu_model, cls._load_tokenizer(), DEVICE_GPU, torch.float16, _max_new_tokens()
                )
                # Step-driven protocol: the async parent sends one ("step", reqs)
                # message per iteration and receives finished outputs back.
                while True:
                    m = conn.recv()
                    if isinstance(m, str) and m.startswith("deactivate"):
                        print("received deactivate")
                        conn.close()
                        return
                    _, new_reqs = m
                    with torch.inference_mode():
                        finished = engine.admit_and_step(new_reqs)
                    conn.send((finished, engine.active_count))


if __name__ == "__main__":
    server = Decode()

    app = web.Application()
    add_base_routes(app, server)
    web.run_app(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)), access_log=None)
