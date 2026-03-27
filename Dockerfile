# Base image as specified in the assessment
FROM python:3.9-slim

LABEL description="MLOps batch job: OHLCV rolling-mean signal pipeline"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all required files into the image
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Run pipeline — all paths are inside the container, no mounts needed
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
