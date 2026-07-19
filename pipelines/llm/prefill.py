import base64
import io
import os

import torch
import torch.nn.functional as F
from aiohttp import web

from model_server import add_base_routes
from llm_base import LLMServer, cache_layers


class Prefill(LLMServer):

    sample_prompt = "Once upon a time, in a land far away,"

    @classmethod
    def warmup(cls, model):
        dev = next(model.parameters()).device
        ids = cls.tokenizer(cls.sample_prompt, return_tensors="pt").input_ids.to(dev)
        return model(input_ids=ids, use_cache=True)

    @classmethod
    def preprocess(cls, data):
        # `data` is the raw prompt string.
        return cls.tokenizer(data, return_tensors="pt").input_ids[0]

    @classmethod
    def batch_preprocess(cls, batch: list):
        max_len = max(x.shape[0] for x in batch)
        pad_id = cls.pad_token_id
        # Left-pad so real tokens are right-aligned across the batch.
        padded = [F.pad(x, (max_len - x.shape[0], 0), value=pad_id) for x in batch]
        return torch.stack(padded, 0)

    @classmethod
    def inference(cls, model, batch):
        attention_mask = (batch != cls.pad_token_id).long()
        out = model(input_ids=batch, attention_mask=attention_mask, use_cache=True)
        return {"logits": out.logits, "past": out.past_key_values, "attn": attention_mask}

    @classmethod
    def convert_batch_result(cls, preds):
        last_logits = preds["logits"][:, -1, :]
        first_tokens = last_logits.argmax(dim=-1)
        layers = cache_layers(preds["past"])
        attn = preds["attn"]
        batch_size = attn.shape[0]

        results = []
        for b in range(batch_size):
            real_len = int(attn[b].sum().item())
            # Strip left padding: keep the last `real_len` positions per sample.
            seq_kv = tuple(
                (
                    k[b : b + 1, :, -real_len:, :].contiguous().to("cpu"),
                    v[b : b + 1, :, -real_len:, :].contiguous().to("cpu"),
                )
                for (k, v) in layers
            )
            results.append(
                {
                    "kv": seq_kv,
                    "first_token": int(first_tokens[b].item()),
                    "prompt_len": real_len,
                }
            )
        return results

    @classmethod
    def get_next_target_data(cls, pred):
        buffer = io.BytesIO()
        torch.save(
            {
                "kv": pred["kv"],
                "first_token": pred["first_token"],
                "prompt_len": pred["prompt_len"],
            },
            buffer,
        )
        return "Skipped sending KV cache"


if __name__ == "__main__":
    server = Prefill()

    app = web.Application()
    add_base_routes(app, server)
    web.run_app(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)), access_log=None)
