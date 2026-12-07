"""Regression tests: the real snapshot must keep reproducing the interim report.

The cleaning test is fast. The full model run takes several minutes, so it
only runs when RUN_SLOW=1 is set, and only with scikit-learn 1.9.1 (other
versions assign neighborhoods to folds differently and give different numbers).
"""
import os

import pandas as pd
import pytest
import sklearn

from airbnb_price.analysis import error_breakdowns, missing_price_comparison
from airbnb_price.data import read_listings
from airbnb_price.features import build_model_frame
from airbnb_price.validation import evaluate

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


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="slow: set RUN_SLOW=1 to run")
@pytest.mark.skipif(sklearn.__version__ != "1.9.1", reason="report numbers were produced with scikit-learn 1.9.1")
def test_full_pipeline_reproduces_report_results(raw):
    frame, _ = build_model_frame(raw)
    _, summary, predictions = evaluate(frame, folds=5, random_state=439)

    results = summary.set_index(["evaluation_scenario", "model"])["mean_mae_usd"]
    for key, expected in REPORT_MAE.items():
        assert results[key] == pytest.approx(expected, abs=0.01), key

    # Breakdowns must be consistent with the overall result: with equal-sized
    # folds, the listing-weighted borough MAE equals the reported mean MAE.
    boroughs = error_breakdowns(predictions)["errors_by_borough"]
    rf = boroughs[boroughs["model"] == "random_forest"]
    weighted = (rf["mae_usd"] * rf["n_listings"]).sum() / rf["n_listings"].sum()
    assert weighted == pytest.approx(149.83, abs=0.05)
    assert rf["n_listings"].sum() == 19_406
