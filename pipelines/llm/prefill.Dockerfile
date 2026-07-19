FROM python:3.12.3-slim

WORKDIR /app
RUN pip install --upgrade pip
RUN pip install numpy==2.2.6
RUN pip install torch==2.11.0
RUN pip install aiohttp==3.13.5
RUN pip install transformers==4.57.1
RUN pip install safetensors==0.6.2
RUN pip install protobuf==5.29.3
RUN pip install sentencepiece==0.2.0

COPY SmolLM2-135M-Instruct model_store/SmolLM2-135M-Instruct
COPY model_server.py model_server.py
COPY llm_base.py llm_base.py
COPY prefill.py prefill.py

ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

ENTRYPOINT ["python", "prefill.py"]
