# Build from monorepo root: docker build -f services/predictor/Dockerfile .
FROM python:3.12-slim

WORKDIR /app/services/predictor

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY shared/schemas /app/shared/schemas
COPY shared/python /app/shared/python
COPY services/predictor/requirements.txt /app/services/predictor/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY services/predictor/ /app/services/predictor/

RUN mkdir -p /data/raw /data/models /data/predictions \
    && chmod +x predictor_cli.py

ENV INPUT_DIR=/data/raw
ENV MODEL_PATH=/data/models/football_stacked.joblib
ENV OUTPUT_PATH=/data/predictions/predictions.json
ENV STATUS_FILTER=scheduled

ENTRYPOINT ["python", "predictor_cli.py"]
