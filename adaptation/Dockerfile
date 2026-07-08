FROM python:3.12-slim

WORKDIR /app

RUN apt-get -y update && apt-get -y install git

RUN pip install --upgrade pip

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        gcc \
        python3-dev \
        build-essential && \
    rm -rf /var/lib/apt/lists/*

RUN pip install aiohttp==3.12.15
RUN pip install scipy==1.17.1
RUN pip install redis==7.4.0
RUN pip install git+https://github.com/reconfigurable-ml-pipeline/kubernetes-python-client.git

COPY optimizer.py optimizer.py
COPY main.py main.py
COPY runner.sh runner.sh
COPY adaptation_signal.py adaptation_signal.py

ENTRYPOINT ["bash", "runner.sh"]
