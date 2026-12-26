# Build from monorepo root: docker build -f services/trainer/Dockerfile .
FROM python:3.12-slim

WORKDIR /app/services/trainer

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY shared/schemas /app/shared/schemas
COPY shared/python /app/shared/python
COPY services/trainer/requirements.txt /app/services/trainer/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY services/trainer/ /app/services/trainer/

RUN mkdir -p /data/hydrated /data/duckdb /data/models \
    && chmod +x trainer_cli.py

ENV SPORT=football
ENV DUCKDB_PATH=/data/duckdb/haruspex.duckdb
ENV MODEL_OUTPUT_DIR=/data/models
ENV MODEL_TYPE=all
ENV N_SPLITS=5
ENV SEED=42

ENTRYPOINT ["python", "trainer_cli.py"]
CMD ["--model-type", "all"]
