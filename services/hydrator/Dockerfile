# Build from monorepo root: docker build -f services/hydrator/Dockerfile .
FROM python:3.12-slim

WORKDIR /app/services/hydrator

COPY shared/schemas /app/shared/schemas
COPY shared/python /app/shared/python
COPY services/hydrator/requirements.txt /app/services/hydrator/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY services/hydrator/ /app/services/hydrator/

RUN mkdir -p /data/raw /data/hydrated /data/duckdb \
    && chmod +x hydrator_cli.py

ENV SPORT=all
ENV INPUT_DIR=/data/raw
ENV OUTPUT_DIR=/data/hydrated
ENV DUCKDB_PATH=/data/duckdb/haruspex.duckdb

ENTRYPOINT ["python", "hydrator_cli.py"]
CMD ["--mode", "both"]
