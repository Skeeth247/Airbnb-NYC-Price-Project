"""Run the full reproducible NYC price-modeling pipeline."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .analysis import (
    census_comparison, census_method_comparison, error_breakdowns, error_by_price_quintile, missing_price_comparison,
    model_comparison_intervals, permutation_importance_by_fold, write_tables,
)
from . import database
from .data import prepare, read_listings
from .explore import correlation_study
from .features import NUMERIC_FEATURES
from .figures import make_figures
from .validation import evaluate, tune_random_forest

CENSUS_OUTPUTS = [
    "census_match_summary.json",
    "census_shift_sensitivity.csv",
    "census_verification_sample.csv",
    "fold_metrics_with_census.csv",
    "model_summary_with_census.csv",
    "census_comparison.csv",
    "census_comparison.png",
    "buffer_shift_stability.csv",
    "fold_metrics_with_buffer.csv",
    "model_summary_with_buffer.csv",
    "census_method_comparison.csv",
    "feature_importance_with_buffer.csv",
    "census_method_comparison.png",
]


def run_census(
    frame: pd.DataFrame, summary: pd.DataFrame, census_dir: Path, out: Path, folds: int, random_state: int,
    db=None,
) -> dict[str, pd.DataFrame]:
    """Listing-plus-census models on the same folds; raises if census data is unavailable.

    Returns the out-of-fold predictions of the single-tract and buffer runs,
    for the paired bootstrap comparisons.
    """
    from .census import (
        ACS_CACHE, BUFFER_FEATURES, CENSUS_FEATURES, TRACTS_CACHE, add_buffer_features, add_census_features,
        buffer_shift_stability, download_census, shift_sensitivity, verification_sample,
    )

    if not ((census_dir / ACS_CACHE).exists() and (census_dir / TRACTS_CACHE).exists()):
        download_census(census_dir)
    census_frame, match = add_census_features(frame, census_dir)
    if db is not None:
        # Store tracts, ACS values and each listing's tract, then read the
        # model's census features back through the SQL join. They must equal
        # the in-memory join exactly; the census models train on the SQL values.
        database.load_census(db, census_dir, census_frame)
        from_db = database.listing_census_features(db, len(census_frame))
        in_memory = census_frame[CENSUS_FEATURES].astype(float)
        if not np.allclose(from_db.to_numpy(), in_memory.to_numpy(), rtol=0, atol=0, equal_nan=True):
            raise ValueError("Census features from the database differ from the in-memory join.")
        census_frame[CENSUS_FEATURES] = from_db[CENSUS_FEATURES].to_numpy()
    # Correlation study with the census features (replaces the listing-only version).
    write_tables(correlation_study(census_frame, NUMERIC_FEATURES + CENSUS_FEATURES), out)

    # Verification: sensitivity to Inside Airbnb's ~150 m location shift, and
    # a random sample to check by hand against the Census Bureau geocoder.
    shift = shift_sensitivity(census_frame, census_dir, seed=random_state)
    shift.round(2).to_csv(out / "census_shift_sensitivity.csv", index=False)
    match["shift_test_repetitions"] = int(len(shift))
    match["shift_test_mean_pct_listings_changed_tract"] = round(float(shift["pct_listings_changed_tract"].mean()), 2)
    verification_sample(census_frame, seed=random_state).to_csv(out / "census_verification_sample.csv", index=False)

    (out / "census_match_summary.json").write_text(json.dumps(match, indent=2))
    print(
        f"\nCensus tracts matched for {match['match_rate_pct']}% of listings; "
        f"{match['pct_within_150m_of_tract_boundary']}% lie within 150 m of a tract boundary; "
        f"a random 150 m shift changes the tract for {match['shift_test_mean_pct_listings_changed_tract']}%"
    )

    detail_c, summary_c, predictions_c = evaluate(
        census_frame, folds=folds, random_state=random_state, extra_numeric_features=CENSUS_FEATURES
    )
    detail_c.to_csv(out / "fold_metrics_with_census.csv", index=False)
    summary_c.to_csv(out / "model_summary_with_census.csv", index=False)
    comparison = census_comparison(summary, summary_c)
    write_tables({"census_comparison": comparison}, out)
    shown = comparison[comparison["evaluation_scenario"] == "primary_all_prices"]
    print(shown[["model", "mean_mae_usd_listing_only", "mean_mae_usd_with_census", "mae_change_usd"]].round(2).to_string(index=False))

    # Buffer averaging: census values over the 150 m circle the listing could
    # really be in, instead of the single tract under the shifted point.
    buffer_frame = add_buffer_features(census_frame, census_dir)
    stability = buffer_shift_stability(buffer_frame, census_dir, seed=random_state)
    stability.round(2).to_csv(out / "buffer_shift_stability.csv", index=False)
    detail_b, summary_b, predictions_b = evaluate(
        buffer_frame, folds=folds, random_state=random_state, extra_numeric_features=BUFFER_FEATURES
    )
    detail_b.to_csv(out / "fold_metrics_with_buffer.csv", index=False)
    summary_b.to_csv(out / "model_summary_with_buffer.csv", index=False)
    _, importance_b = permutation_importance_by_fold(
        buffer_frame, folds=folds, random_state=random_state, extra_numeric_features=BUFFER_FEATURES
    )
    write_tables({"feature_importance_with_buffer": importance_b}, out)
    methods = census_method_comparison(summary, summary_c, summary_b)
    write_tables({"census_method_comparison": methods}, out)
    means = stability.drop(columns="repetition").mean()
    print(
        f"\nUnder a random 150 m shift, mean income change: single tract {means['single_tract_mean_abs_income_change_pct']:.1f}% "
        f"vs 150 m buffer {means['buffer_mean_abs_income_change_pct']:.1f}%"
    )
    shown = methods[methods["evaluation_scenario"] == "primary_all_prices"]
    print(shown[["model", "mae_usd_listing_only", "mae_usd_single_tract", "mae_usd_buffer"]].round(2).to_string(index=False))
    return {"single_tract": predictions_c, "buffer": predictions_b}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listings", required=True, help="Path to Inside Airbnb listings CSV or CSV.GZ")
    parser.add_argument("--output-dir", default="outputs", help="Where summaries, tables and figures are written")
    parser.add_argument("--census-dir", default="data/raw/census", help="ACS and TIGER files (downloaded if missing)")
    parser.add_argument("--skip-census", action="store_true", help="Run the listing-only analysis without census data")
    parser.add_argument("--tune", action="store_true", help="Also score a small random forest grid (adds a few minutes)")
    parser.add_argument("--database", help="SQLite file to build (default: <output-dir>/airbnb_nyc.db)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=439)
    args = parser.parse_args()

    out = Path(args.output_dir)
    frame, _ = prepare(args.listings, out)
    raw = read_listings(args.listings)
    db_path = Path(args.database) if args.database else out / "airbnb_nyc.db"
    db = database.create_database(db_path)
    database.load_listings(db, raw, frame)
    detail, summary, predictions = evaluate(frame, folds=args.folds, random_state=args.random_state)
    detail.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "model_summary.csv", index=False)
    print(summary.to_string(index=False))

    # Error breakdowns (primary all-prices run) and priced vs unpriced listings.
    write_tables(error_breakdowns(predictions), out)
    write_tables(error_by_price_quintile(predictions), out)
    write_tables(missing_price_comparison(raw), out)

    # Correlation study (EDA); the census step adds census features to it.
    write_tables(correlation_study(frame), out)

    # Feature importance: what the random forest relies on in held-out neighborhoods.
    importance_detail, importance = permutation_importance_by_fold(
        frame, folds=args.folds, random_state=args.random_state
    )
    write_tables({"feature_importance": importance, "feature_importance_by_fold": importance_detail}, out)
    print("\nRandom forest permutation importance (MAE increase in USD, held-out folds):")
    print(importance[["rank", "feature", "mean_mae_increase_usd", "sd_across_folds_usd"]].round(2).to_string(index=False))

    runs = {"listing_only": predictions}
    # Census results from an earlier run must not outlive a run that skips them.
    for name in CENSUS_OUTPUTS + [f"sql_{q}.csv" for q in database.CENSUS_QUERIES]:
        (out / name).unlink(missing_ok=True)
    if args.skip_census:
        print("\nCensus step skipped (--skip-census): listing-only results only.")
    else:
        try:
            runs.update(run_census(frame, summary, Path(args.census_dir), out, args.folds, args.random_state, db))
        except Exception as error:  # fallback plan: keep the listing-only results
            print(f"\nCensus step failed, continuing with listing-only results: {error}")

    # Database: store every held-out prediction, then run the SQL analysis queries.
    database.load_predictions(db, runs)
    sql_tables = database.run_queries(db, with_census="single_tract" in runs)
    write_tables(sql_tables, out)
    db.close()
    counts = sql_tables["sql_table_row_counts"]
    print(f"\nDatabase {db_path}: " + ", ".join(f"{t} {n:,}" for t, n in counts.itertuples(index=False)))

    # Uncertainty: are the differences between models and feature sets real?
    intervals = model_comparison_intervals(runs, seed=args.random_state)
    write_tables({"model_comparison_ci": intervals}, out)
    print("\nMAE difference A - B with 95% neighborhood-bootstrap CI (USD):")
    print(intervals[["run_a", "model_a", "run_b", "model_b", "difference_usd", "ci_low_usd", "ci_high_usd"]].round(2).to_string(index=False))

    (out / "rf_tuning.csv").unlink(missing_ok=True)
    if args.tune:
        tuning = tune_random_forest(frame, folds=args.folds, random_state=args.random_state)
        write_tables({"rf_tuning": tuning}, out)
        print("\nRandom forest settings on the same folds (all prices):")
        print(tuning.round(2).to_string(index=False))

    for path in make_figures(out):
        print(f"Figure: {path}")
    print(f"\nWrote outputs to {out.resolve()}")

if __name__ == "__main__":
    main()
