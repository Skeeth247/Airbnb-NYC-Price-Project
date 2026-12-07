"""Run the first reproducible NYC price-modeling pipeline."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from .data import prepare
from .validation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listings", required=True, help="Path to Inside Airbnb listings CSV or CSV.GZ")
    parser.add_argument("--output-dir", default="outputs", help="Where summaries and fold metrics are written")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=439)
    args = parser.parse_args()

    out = Path(args.output_dir)
    frame, _ = prepare(args.listings, out)
    detail, summary = evaluate(frame, folds=args.folds, random_state=args.random_state)
    detail.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "model_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nWrote outputs to {out.resolve()}")

if __name__ == "__main__":
    main()
