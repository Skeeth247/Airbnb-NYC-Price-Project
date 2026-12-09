"""Regression tests: the real snapshot must keep reproducing the interim report.

The cleaning test is fast. The full model run takes several minutes, so it
only runs when RUN_SLOW=1 is set, and only with scikit-learn 1.9.1 (other
versions assign neighborhoods to folds differently and give different numbers).
"""
import os

import pandas as pd
import pytest
import sklearn

from airbnb_price.analysis import missing_price_comparison
from airbnb_price.data import read_listings
from airbnb_price.features import build_model_frame

from conftest import REAL_LISTINGS

pytestmark = pytest.mark.skipif(not REAL_LISTINGS.exists(), reason="raw snapshot not present")

# Interim report, section 3 (mean MAE across 5 held-out-neighborhood folds, USD).
REPORT_MAE = {
    ("primary_all_prices", "random_forest"): 149.83,
    ("primary_all_prices", "hist_gradient_boosting"): 155.44,
    ("primary_all_prices", "neighborhood_median_fallback"): 196.22,
    ("primary_all_prices", "city_median_baseline"): 204.94,
    ("primary_all_prices", "linear_regression"): 292.73,
    ("sensitivity_train_p99_capped", "random_forest"): 121.58,
    ("sensitivity_train_p99_capped", "hist_gradient_boosting"): 122.64,
    ("sensitivity_train_p99_capped", "linear_regression"): 165.57,
    ("sensitivity_train_p99_capped", "neighborhood_median_fallback"): 173.40,
    ("sensitivity_train_p99_capped", "city_median_baseline"): 182.12,
}


# Mean RMSE across the same folds (model_summary.csv, scikit-learn 1.9.1).
# Only the median baselines and linear regression are pinned here: their MAE
# reproduces to the cent on every machine tried, while the tree models drift
# by a few cents across platforms. Tree-model RMSE still needs recording from
# the reference machine before it can be pinned.
REPORT_RMSE = {
    ("primary_all_prices", "neighborhood_median_fallback"): 535.56,
    ("primary_all_prices", "city_median_baseline"): 546.37,
    ("primary_all_prices", "linear_regression"): 526.41,
    ("sensitivity_train_p99_capped", "linear_regression"): 245.89,
    ("sensitivity_train_p99_capped", "neighborhood_median_fallback"): 304.66,
    ("sensitivity_train_p99_capped", "city_median_baseline"): 320.85,
}


@pytest.fixture(scope="module")
def raw():
    return read_listings(REAL_LISTINGS)


def test_cleaning_counts_match_report(raw):
    frame, summary = build_model_frame(raw)
    assert summary["rows_in_source"] == 29_918
    assert summary["duplicate_listing_ids_removed"] == 0
    assert len(frame) == 19_406
    assert frame["price_usd_per_night"].median() == pytest.approx(182.45, abs=0.01)
    assert frame["price_usd_per_night"].max() == pytest.approx(31_537.82, abs=0.01)


def test_missing_price_totals_match_report(raw):
    boroughs = missing_price_comparison(raw)["missing_price_by_borough"]
    assert boroughs["n_with_price"].sum() == 19_406
    assert boroughs["n_without_price"].sum() == 10_512  # 35.1% of 29,918


# Listing + census results, recorded on 2026-12-09 (scikit-learn 1.9.1, same folds).
CENSUS_MAE = {
    ("primary_all_prices", "random_forest"): 152.82,
    ("primary_all_prices", "hist_gradient_boosting"): 155.91,
    ("primary_all_prices", "linear_regression"): 187.25,
    ("sensitivity_train_p99_capped", "random_forest"): 122.99,
    ("sensitivity_train_p99_capped", "hist_gradient_boosting"): 120.50,
    ("sensitivity_train_p99_capped", "linear_regression"): 142.55,
}


# Listing + 150 m buffer-averaged census results (census_method_comparison.csv),
# recorded on 2026-12-09 with scikit-learn 1.9.1 on the same folds.
BUFFER_MAE = {
    ("primary_all_prices", "random_forest"): 152.38,
    ("primary_all_prices", "hist_gradient_boosting"): 153.28,
    ("primary_all_prices", "linear_regression"): 186.51,
    ("sensitivity_train_p99_capped", "random_forest"): 122.75,
    ("sensitivity_train_p99_capped", "hist_gradient_boosting"): 120.72,
    ("sensitivity_train_p99_capped", "linear_regression"): 140.65,
}


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="slow: set RUN_SLOW=1 to run")
@pytest.mark.skipif(sklearn.__version__ != "1.9.1", reason="report numbers were produced with scikit-learn 1.9.1")
def test_full_pipeline_end_to_end(tmp_path, monkeypatch):
    """Run the real command and check every saved result against the report."""
    import json
    import sys

    from airbnb_price import cli
    from conftest import PROJECT_ROOT

    out = tmp_path / "outputs"
    monkeypatch.setattr(sys, "argv", [
        "airbnb_price", "--listings", str(REAL_LISTINGS), "--output-dir", str(out),
        "--census-dir", str(PROJECT_ROOT / "data" / "raw" / "census"),
    ])
    cli.main()

    # 1. Listing-only results reproduce the interim report.
    summary = pd.read_csv(out / "model_summary.csv").set_index(["evaluation_scenario", "model"])
    for key, expected in REPORT_MAE.items():
        assert summary.loc[key, "mean_mae_usd"] == pytest.approx(expected, abs=0.01), key
    for key, expected in REPORT_RMSE.items():
        assert summary.loc[key, "mean_rmse_usd"] == pytest.approx(expected, abs=0.01), key

    # 2. Error breakdowns are consistent with the overall result (equal-sized folds).
    boroughs = pd.read_csv(out / "errors_by_borough.csv")
    rf = boroughs[boroughs["model"] == "random_forest"]
    assert rf["n_listings"].sum() == 19_406
    weighted = (rf["mae_usd"] * rf["n_listings"]).sum() / rf["n_listings"].sum()
    assert weighted == pytest.approx(149.83, abs=0.05)
    hoods = pd.read_csv(out / "errors_by_neighborhood.csv")
    assert hoods.groupby("model")["n_listings"].sum().eq(19_406).all()

    # 3. Census join and listing + census results.
    match = json.loads((out / "census_match_summary.json").read_text())
    assert match["match_rate_pct"] == 100.0
    assert match["unmatched"] == 0
    assert match["pct_within_150m_of_tract_boundary"] == pytest.approx(93.0, abs=0.1)
    assert match["shift_test_mean_pct_listings_changed_tract"] == pytest.approx(28.2, abs=0.1)
    assert len(pd.read_csv(out / "census_shift_sensitivity.csv")) == 20
    sample = pd.read_csv(out / "census_verification_sample.csv")
    assert len(sample) == 20 and sample["census_geocoder_link"].str.contains("geocoding.geo.census.gov").all()
    comparison = pd.read_csv(out / "census_comparison.csv").set_index(["evaluation_scenario", "model"])
    for key, expected in CENSUS_MAE.items():
        assert comparison.loc[key, "mean_mae_usd_with_census"] == pytest.approx(expected, abs=0.01), key
    baselines = comparison.index.get_level_values("model").isin(["city_median_baseline", "neighborhood_median_fallback"])
    assert (comparison.loc[baselines, "mae_change_usd"] == 0).all()

    # 4. Buffer-averaged census features: model results and location stability.
    methods = pd.read_csv(out / "census_method_comparison.csv").set_index(["evaluation_scenario", "model"])
    for key, expected in BUFFER_MAE.items():
        assert methods.loc[key, "mae_usd_buffer"] == pytest.approx(expected, abs=0.01), key
    method_baselines = methods.index.get_level_values("model").isin(["city_median_baseline", "neighborhood_median_fallback"])
    assert (methods.loc[method_baselines, "mae_buffer_change_vs_single_tract_usd"] == 0).all()
    stability = pd.read_csv(out / "buffer_shift_stability.csv")
    assert len(stability) == 20
    assert stability["single_tract_mean_abs_income_change_pct"].mean() == pytest.approx(10.6, abs=0.1)
    assert stability["buffer_mean_abs_income_change_pct"].mean() == pytest.approx(8.2, abs=0.1)

    # 5. Every report figure was produced.
    for name in ["errors_by_group", "errors_by_neighborhood", "missing_price_comparison", "census_comparison"]:
        assert (out / f"{name}.png").stat().st_size > 10_000, name
