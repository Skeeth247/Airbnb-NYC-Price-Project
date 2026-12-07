"""Input loading and basic data diagnostics."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from .features import TARGET, build_model_frame


def read_listings(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Listings file not found: {path}")
    compression = "gzip" if path.suffix == ".gz" else "infer"
    return pd.read_csv(path, compression=compression, low_memory=False)


def prepare(path: str | Path, output_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    raw = read_listings(path)
    frame, summary = build_model_frame(raw)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cleaning_summary.json").write_text(json.dumps(summary, indent=2))
    values = frame[TARGET]
    diagnostics = {
        "target": TARGET,
        "unit": "USD per night",
        "n": int(values.size),
        "min": float(values.min()),
        "median": float(values.median()),
        "p90": float(values.quantile(.90)),
        "p95": float(values.quantile(.95)),
        "p99": float(values.quantile(.99)),
        "p99_5": float(values.quantile(.995)),
        "max": float(values.max()),
        "count_above_p99": int((values > values.quantile(.99)).sum()),
        "primary_extreme_price_rule": "retain all finite positive prices; no arbitrary cap",
    }
    (out / "price_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    return frame, summary
