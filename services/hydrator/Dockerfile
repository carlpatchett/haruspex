# Build from monorepo root: docker build -f services/hydrator/Dockerfile .
FROM python:3.12-slim

WORKDIR /app/services/hydrator

COPY shared/schemas /app/shared/schemas
COPY shared/python /app/shared/python
COPY services/hydrator /app/services/hydrator

RUN pip install --no-cache-dir /app/shared/python /app/services/hydrator

RUN mkdir -p /data/raw /data/hydrated /data/duckdb \
    && chmod +x hydrator_cli.py

ENV SPORT=all
ENV INPUT_DIR=/data/raw
ENV OUTPUT_DIR=/data/hydrated
ENV DUCKDB_PATH=/data/duckdb/haruspex.duckdb

ENTRYPOINT ["haruspex-hydrate"]
CMD ["--mode", "both"]
