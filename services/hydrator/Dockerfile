# Build from monorepo root: docker build -f services/hydrator/Dockerfile .
FROM python:3.10-slim

WORKDIR /app/services/hydrator

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy shared package and requirements first for layer caching
COPY shared/python /app/shared/python
COPY services/hydrator/requirements.txt /app/services/hydrator/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

# Copy service code
COPY services/hydrator/ /app/services/hydrator/

RUN mkdir -p /data/raw /data/hydrated /data/duckdb \
    && chmod +x hydrator_cli.py

ENV INPUT_DIR=/data/raw
ENV OUTPUT_DIR=/data/hydrated
ENV DUCKDB_PATH=/data/duckdb/hydrated_races.duckdb

ENTRYPOINT ["python", "hydrator_cli.py"]
CMD ["--mode", "both"]
