import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from model_server import Server, DEVICE_GPU, DEVICE_CPU  # noqa: F401


# Weights are baked into the image (see build_llm_images.sh) and loaded offline.
MODEL_DIR = os.getenv("MODEL_DIR", "./model_store/SmolLM2-135M-Instruct")


def _patch_extra_special_tokens():
    import transformers.tokenization_utils_base as tub

    original = tub.PreTrainedTokenizerBase._set_model_specific_special_tokens
    if getattr(original, "_adaip_patched", False):
        return

    def patched(self, special_tokens=None):
        if isinstance(special_tokens, list):
            special_tokens = {t: t for t in special_tokens}
        elif special_tokens is None and isinstance(getattr(self, "extra_special_tokens", None), list):
            self.extra_special_tokens = {t: t for t in self.extra_special_tokens}
            special_tokens = self.extra_special_tokens
        return original(self, special_tokens=special_tokens)

    patched._adaip_patched = True
    tub.PreTrainedTokenizerBase._set_model_specific_special_tokens = patched


# Apply before any tokenizer is constructed (including worker subprocess imports).
_patch_extra_special_tokens()


def cache_layers(cache):
    if cache is None:
        return []
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return [(k, v) for (k, v) in cache]


def make_cache(layers):
    cache = DynamicCache()
    for idx, (k, v) in enumerate(layers):
        cache.update(k, v, idx)
    return cache


class LLMServer(Server):
    tokenizer = None
    pad_token_id = None

    @classmethod
    def load_model(cls):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        # Keep the parent process off the GPU; the CUDA-IPC worker owns the GPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

        tokenizer = cls._load_tokenizer()
        cls.tokenizer = tokenizer
        cls.pad_token_id = tokenizer.pad_token_id

        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32)
        model.eval()
        return model

    @classmethod
    def _load_tokenizer(cls):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # Left padding keeps the most recent token right-aligned across the batch,
        # which is what the decode step assumes for its KV / attention masks.
        tokenizer.padding_side = "left"
        return tokenizer

    @classmethod
    def after_gpu_active(cls):
        os.environ.pop("PYTORCH_NVML_BASED_CUDA_CHECK", None)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        return super().after_gpu_active()

    @classmethod
    def gpu_model_owner(cls, gpu_model, conn, ipc_queue):
        cls.after_gpu_active()
        torch.set_num_threads(1)
        gpu_model.to(DEVICE_GPU, dtype=torch.float16)
        conn.send("ready")
        while True:
            msg = conn.recv()
            if msg == "populate":
                ipc_queue.put(gpu_model)
                conn.send("done")
            elif msg == "deactivate":
                del gpu_model
                break
