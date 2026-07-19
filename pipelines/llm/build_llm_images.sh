#!/bin/bash

set -euo pipefail

path=$(realpath "$0")
path=$(dirname "$path")

# Stage shared model_server.py + baked weights into the build context.
cp "$path/../model_server.py" "$path/"
cp -r "$path/../model_store/SmolLM2-135M-Instruct" "$path/"

# SmolLM2 prefill image
prefill_image="mehransi/main:adaip-llm-prefill"
docker build -t "$prefill_image" -f "$path/prefill.Dockerfile" "$path"
docker push "$prefill_image"

# Qwen prefill image
cp -r "$path/../model_store/qwen2.5-1.5B-Instruct" "$path/"
prefill_qwen_image="mehransi/main:adaip-llm-prefill-qwen"
docker build -t "$prefill_qwen_image" -f "$path/prefillqwen.Dockerfile" "$path"
docker push "$prefill_qwen_image"
rm -rf "$path/qwen2.5-1.5B-Instruct"

# Decode image (SmolLM2)
decode_image="mehransi/main:adaip-llm-decode"
docker build -t "$decode_image" -f "$path/decode.Dockerfile" "$path"
docker push "$decode_image"

# Decode image (Qwen2.5-1.5B)
cp -r "$path/../model_store/qwen2.5-1.5B-Instruct" "$path/"
decode_qwen_image="mehransi/main:adaip-llm-decode-qwen"
docker build -t "$decode_qwen_image" -f "$path/decodeqwen.Dockerfile" "$path"
docker push "$decode_qwen_image"
rm -rf "$path/qwen2.5-1.5B-Instruct"

# Cleanup
rm -f "$path/model_server.py"
rm -rf "$path/SmolLM2-135M-Instruct"
