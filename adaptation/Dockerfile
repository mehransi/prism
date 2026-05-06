FROM python:3.12-slim

WORKDIR /app

RUN apt-get -y update && apt-get -y install git

RUN pip install --upgrade pip

RUN pip install aiohttp==3.9.5
RUN pip install scipy==1.13.0
RUN pip install redis==6.4.0
RUN pip install dnspython==2.8.0
RUN pip install git+https://github.com/reconfigurable-ml-pipeline/kubernetes-python-client.git

COPY optimizer.py optimizer.py
COPY main.py main.py
COPY runner.sh runner.sh
COPY adaptation_signal.py adaptation_signal.py

ENTRYPOINT ["bash", "runner.sh"]
