# Build from monorepo root: docker build -f services/api/Dockerfile .
FROM python:3.12-slim

WORKDIR /app/services/api

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY shared/schemas /app/shared/schemas
COPY shared/python /app/shared/python
COPY services/hydrator /app/services/hydrator
COPY services/predictor /app/services/predictor
COPY services/api /app/services/api

RUN pip install --no-cache-dir \
    /app/shared/python \
    /app/services/hydrator \
    /app/services/predictor \
    /app/services/api

ENV DUCKDB_PATH=/data/duckdb/haruspex.duckdb
ENV MODELS_DIR=/data/models
ENV API_HOST=0.0.0.0
ENV API_PORT=8000

EXPOSE 8000

CMD ["uvicorn", "haruspex_api.app:app", "--host", "0.0.0.0", "--port", "8000"]
