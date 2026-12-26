# Build from monorepo root: docker build -f services/trainer/Dockerfile .
FROM python:3.12-slim

WORKDIR /app/services/trainer

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY shared/schemas /app/shared/schemas
COPY shared/python /app/shared/python
COPY services/trainer /app/services/trainer

RUN pip install --no-cache-dir /app/shared/python /app/services/trainer

RUN mkdir -p /data/hydrated /data/duckdb /data/models /data/reports \
    && chmod +x trainer_cli.py backtest_cli.py

ENV SPORT=football
ENV DUCKDB_PATH=/data/duckdb/haruspex.duckdb
ENV MODEL_OUTPUT_DIR=/data/models
ENV MODEL_TYPE=all
ENV CV_STRATEGY=walk_forward
ENV ODDS_MODE=blended
ENV N_SPLITS=5
ENV SEED=42

ENTRYPOINT ["haruspex-train"]
CMD ["--model-type", "all"]
