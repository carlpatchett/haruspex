# Build from monorepo root: docker build -f services/trainer/Dockerfile .
FROM python:3.10-slim

WORKDIR /app/services/trainer

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy shared package and requirements first for layer caching
COPY shared/python /app/shared/python
COPY services/trainer/requirements.txt /app/services/trainer/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

# Copy service code
COPY services/trainer/ /app/services/trainer/

RUN mkdir -p /data/hydrated /data/duckdb /data/models \
    && chmod +x trainer_cli.py

ENV DATA_DIR=/data/hydrated
ENV DUCKDB_PATH=/data/duckdb/hydrated_races.duckdb
ENV MODEL_OUTPUT_DIR=/data/models
ENV MODEL_TYPE=catboost
ENV N_SPLITS=5
ENV SEED=42

ENTRYPOINT ["python", "trainer_cli.py"]
CMD ["--model-type", "catboost"]
