"""
MLOps batch job: OHLCV rolling-mean signal pipeline.

Usage:
    python run.py --input data.csv --config config.yaml                   --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in config: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping.")

    missing = {"seed", "window", "version"} - config.keys()
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError(f"'seed' must be an integer, got {type(config['seed']).__name__}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {config['window']!r}")
    if not isinstance(config["version"], str) or not config["version"].strip():
        raise ValueError(f"'version' must be a non-empty string, got {config['version']!r}")

    logger.info("Config loaded and validated â€” seed=%d, window=%d, version=%s",
                config["seed"], config["window"], config["version"])
    return config


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Invalid CSV format: {exc}") from exc

    if df.empty:
        raise ValueError("DataFrame is empty after loading")

    df.columns = [c.strip().lower() for c in df.columns]

    if "close" not in df.columns:
        raise ValueError(
            f"Missing required column 'close'. Found: {list(df.columns)}"
        )

    original_len = len(df)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    dropped = original_len - len(df)
    if dropped:
        logger.warning("Dropped %d row(s) with non-numeric 'close'.", dropped)

    if df.empty:
        raise ValueError("No valid numeric 'close' values remain after cleaning.")

    logger.info("Rows loaded â€” %d rows, %d columns.", len(df), len(df.columns))
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(df: pd.DataFrame, config: dict, logger: logging.Logger) -> tuple:
    """
    Rolling mean strategy:
      - min_periods=window so first (window-1) rows produce NaN.
      - NaN warmup rows are excluded from signal computation and signal_rate.
      - rows_processed reports the TOTAL rows in the dataset.
    """
    window = config["window"]

    logger.info("Computing rolling mean â€” window=%d, warmup rows excluded: %d.",
                window, window - 1)
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    logger.info("Generating binary signal â€” 1 if close > rolling_mean, else 0.")
    valid_mask = df["rolling_mean"].notna()
    df["signal"] = np.nan
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)

    valid_signals = df.loc[valid_mask, "signal"]
    signal_rate = round(float(valid_signals.mean()), 4)

    logger.info(
        "Signal generation complete â€” valid: %d, warmup NaN: %d, signal_rate: %.4f",
        valid_mask.sum(), (~valid_mask).sum(), signal_rate,
    )
    return df, signal_rate


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def build_success_metrics(config: dict, rows_processed: int,
                           signal_rate: float, latency_ms: int) -> dict:
    return {
        "version": config["version"],
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": latency_ms,
        "seed": config["seed"],
        "status": "success",
    }


def build_error_metrics(version: str, error_message: str) -> dict:
    return {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }


def write_metrics(metrics: dict, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    # Print final metrics to stdout (required by Docker spec)
    print(json.dumps(metrics, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch job: OHLCV rolling-mean signal pipeline."
    )
    parser.add_argument("--input",    required=True, help="Path to input data.csv")
    parser.add_argument("--config",   required=True, help="Path to config.yaml")
    parser.add_argument("--output",   required=True, help="Path for output metrics.json")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for detailed run log")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logging(args.log_file)

    version = "v1"  # fallback for error metrics before config is loaded
    start_time = time.perf_counter()

    logger.info("=" * 60)
    logger.info("Job start â€” %s", datetime.now(timezone.utc).isoformat())
    logger.info("Args: input=%s, config=%s, output=%s, log_file=%s",
                args.input, args.config, args.output, args.log_file)

    try:
        # 1. Load + validate config
        config = load_config(args.config, logger)
        version = config["version"]

        # 2. Set seed for reproducibility
        np.random.seed(config["seed"])
        logger.info("Random seed set to %d.", config["seed"])

        # 3. Load + validate dataset
        df = load_dataset(args.input, logger)

        # 4. Rolling mean + signal generation
        df, signal_rate = run_pipeline(df, config, logger)

        # 5. Compute final metrics
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        metrics = build_success_metrics(
            config=config,
            rows_processed=len(df),
            signal_rate=signal_rate,
            latency_ms=elapsed_ms,
        )
        logger.info("Metrics summary â€” rows_processed=%d, signal_rate=%.4f, latency_ms=%d",
                    metrics["rows_processed"], metrics["value"], metrics["latency_ms"])

        # 6. Write metrics.json + print to stdout
        write_metrics(metrics, args.output)
        logger.info("Metrics written to: %s", args.output)
        logger.info("Job end â€” status=success")
        logger.info("=" * 60)
        sys.exit(0)

    except (FileNotFoundError, ValueError) as exc:
        error_msg = str(exc)
        logger.error("Validation/IO error: %s", error_msg)
        metrics = build_error_metrics(version, error_msg)
        write_metrics(metrics, args.output)
        logger.info("Job end â€” status=error")
        logger.info("=" * 60)
        sys.exit(1)

    except Exception as exc:
        error_msg = f"Unexpected error: {exc}"
        logger.exception(error_msg)
        metrics = build_error_metrics(version, error_msg)
        write_metrics(metrics, args.output)
        logger.info("Job end â€” status=error")
        logger.info("=" * 60)
        sys.exit(2)


if __name__ == "__main__":
    main()