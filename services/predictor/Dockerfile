# Build from monorepo root: docker build -f services/predictor/Dockerfile .
FROM python:3.10-slim

WORKDIR /app/services/predictor

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy shared package and requirements first for layer caching
COPY shared/python /app/shared/python
COPY services/predictor/requirements.txt /app/services/predictor/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

# Copy service code
COPY services/predictor/ /app/services/predictor/

RUN mkdir -p /data/raw /data/models /data/predictions \
    && chmod +x predictor_cli.py

ENV INPUT_DIR=/data/raw
ENV MODEL_PATH=/data/models/catboost_model.cbm
ENV OUTPUT_PATH=/data/predictions/predictions.json

ENTRYPOINT ["python", "predictor_cli.py"]
CMD ["--save"]
