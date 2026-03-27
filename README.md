# MLOps Batch Job — OHLCV Signal Pipeline

A minimal, production-ready MLOps batch job that loads OHLCV market data,
computes a rolling-mean signal, and writes structured metrics.

---

## Project Structure

```
.
├── run.py          # Main pipeline script
├── config.yaml     # Runtime configuration
├── data.csv        # Input OHLCV dataset (10,000 rows)
├── requirements.txt
├── Dockerfile
├── metrics.json    # Sample output from a successful run
├── run.log         # Sample log from a successful run
└── README.md
```

---

## Local Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

---

## Docker Build & Run

```bash
# Build
docker build -t mlops-task .

# Run (no mounts needed — data.csv and config.yaml are bundled in the image)
docker run --rm mlops-task
```

The container prints the final metrics JSON to stdout and exits with code `0` on success, non-zero on failure.

---

## Configuration (`config.yaml`)

| Field     | Type   | Description                            |
|-----------|--------|----------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility  |
| `window`  | int    | Rolling-mean window size (rows)        |
| `version` | string | Pipeline version tag                   |

---

## Signal Logic

- Rolling mean computed over `close` using `window` from config
- First `window - 1` rows produce NaN and are **excluded** from signal computation
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- `signal_rate = mean(signal)` over valid (non-warmup) rows only
- `rows_processed` reports the total rows in the dataset

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.499,
  "latency_ms": 25,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Missing required column 'close'. Found: ['open', 'high', 'low']"
}
```

---

## Exit Codes

| Code | Meaning                        |
|------|--------------------------------|
| `0`  | Success                        |
| `1`  | Expected error (bad input/config) |
| `2`  | Unexpected error               |
