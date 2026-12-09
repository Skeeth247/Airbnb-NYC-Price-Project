"""Unit tests for the error breakdowns and the priced vs unpriced comparison."""
import numpy as np
import pandas as pd
import pytest

from airbnb_price.analysis import error_breakdowns, missing_price_comparison, write_tables


@pytest.fixture
def toy_predictions() -> pd.DataFrame:
    """Hand-made predictions: errors are easy to check by hand."""
    return pd.DataFrame(
        {
            "listing_row": [0, 1, 2, 3],
            "fold": [1, 1, 2, 2],
            "neighbourhood_group_cleansed": ["Manhattan", "Manhattan", "Queens", "Queens"],
            "neighbourhood_cleansed": ["SoHo", "SoHo", "Astoria", "Astoria"],
            "room_type": ["Entire home/apt", "Private room", "Private room", "Private room"],
            "model": ["random_forest"] * 4,
            "actual_usd": [300.0, 100.0, 80.0, 120.0],
            "predicted_usd": [200.0, 140.0, 100.0, 100.0],
        }
    ).assign(
        error_usd=lambda d: d["predicted_usd"] - d["actual_usd"],
        abs_error_usd=lambda d: (d["predicted_usd"] - d["actual_usd"]).abs(),
    )


def test_borough_errors_match_hand_calculation(toy_predictions):
    table = error_breakdowns(toy_predictions)["errors_by_borough"].set_index("neighbourhood_group_cleansed")
    # Manhattan errors: -100, +40 -> MAE 70, mean error -30, RMSE sqrt((10000+1600)/2).
    assert table.loc["Manhattan", "n_listings"] == 2
    assert table.loc["Manhattan", "mae_usd"] == pytest.approx(70.0)
    assert table.loc["Manhattan", "mean_error_usd"] == pytest.approx(-30.0)
    assert table.loc["Manhattan", "rmse_usd"] == pytest.approx(np.sqrt(5800.0))
    assert table.loc["Manhattan", "median_price_usd"] == pytest.approx(200.0)
    assert table.loc["Manhattan", "mae_pct_of_median_price"] == pytest.approx(35.0)
    # Queens errors: +20, -20 -> MAE 20, no bias.
    assert table.loc["Queens", "mae_usd"] == pytest.approx(20.0)
    assert table.loc["Queens", "mean_error_usd"] == pytest.approx(0.0)


def test_room_type_and_neighborhood_tables(toy_predictions):
    tables = error_breakdowns(toy_predictions)
    rooms = tables["errors_by_room_type"].set_index("room_type")
    assert rooms.loc["Private room", "n_listings"] == 3
    assert rooms.loc["Private room", "mae_usd"] == pytest.approx((40 + 20 + 20) / 3)
    hoods = tables["errors_by_neighborhood"].set_index("neighbourhood_cleansed")
    assert hoods.loc["SoHo", "heldout_fold"] == 1
    assert hoods.loc["Astoria", "heldout_fold"] == 2


def test_group_counts_add_up_to_all_listings(toy_predictions):
    for table in error_breakdowns(toy_predictions).values():
        assert table["n_listings"].sum() == len(toy_predictions)


def test_missing_price_counts_and_shares(tiny_raw):
    tables = missing_price_comparison(tiny_raw)
    boroughs = tables["missing_price_by_borough"].set_index("neighbourhood_group_cleansed")
    # After removing the duplicate ID: 5 listings, 3 priced (1, 2, 5) and 2 not (3 blank, 4 zero).
    assert boroughs["n_total"].sum() == 5
    assert boroughs["n_with_price"].sum() == 3
    assert boroughs["n_without_price"].sum() == 2
    assert boroughs.loc["Queens", "pct_without_price"] == pytest.approx(100.0)
    assert boroughs.loc["Brooklyn", "pct_without_price"] == pytest.approx(0.0)
    assert boroughs["pct_of_priced_listings"].sum() == pytest.approx(100.0)
    assert boroughs["pct_of_unpriced_listings"].sum() == pytest.approx(100.0)


def test_missing_price_numeric_comparison(tiny_raw):
    numeric = missing_price_comparison(tiny_raw)["missing_price_numeric"].set_index("variable")
    # Priced listings 1, 2, 5 accommodate 2, 4, 2; unpriced 3, 4 accommodate 1, 1.
    assert numeric.loc["accommodates", "with_price_mean"] == pytest.approx(8 / 3)
    assert numeric.loc["accommodates", "without_price_mean"] == pytest.approx(1.0)
    assert numeric.loc["availability_365", "kind"] == "activity_descriptive_only"
    assert numeric.loc["accommodates", "kind"] == "model_feature"


def test_write_tables_creates_csv_files(tmp_path, toy_predictions):
    write_tables(error_breakdowns(toy_predictions), tmp_path)
    for name in ["errors_by_borough", "errors_by_room_type", "errors_by_neighborhood"]:
        assert (tmp_path / f"{name}.csv").exists()


def test_census_comparison_changes_and_baselines():
    from airbnb_price.analysis import census_comparison

    def summary(rf, city):
        return pd.DataFrame(
            {
                "evaluation_scenario": ["primary_all_prices"] * 2,
                "model": ["random_forest", "city_median_baseline"],
                "mean_mae_usd": [rf, city],
                "sd_mae_usd": [1.0, 1.0],
                "mean_rmse_usd": [rf * 3, city * 3],
            }
        )

    table = census_comparison(summary(150.0, 200.0), summary(135.0, 200.0)).set_index("model")
    assert table.loc["random_forest", "mae_change_usd"] == pytest.approx(-15.0)
    assert table.loc["random_forest", "mae_change_pct"] == pytest.approx(-10.0)
    assert table.loc["random_forest", "rmse_change_usd"] == pytest.approx(-45.0)
    assert table.loc["city_median_baseline", "mae_change_usd"] == 0


def test_census_comparison_rejects_duplicate_rows():
    from airbnb_price.analysis import census_comparison

    row = {"evaluation_scenario": "primary_all_prices", "model": "random_forest", "mean_mae_usd": 1.0, "sd_mae_usd": 0.0, "mean_rmse_usd": 1.0}
    with pytest.raises(Exception):
        census_comparison(pd.DataFrame([row, row]), pd.DataFrame([row]))


def test_census_method_comparison_lines_up_three_runs():
    from airbnb_price.analysis import census_method_comparison

    def summary(rf, city):
        return pd.DataFrame(
            {
                "evaluation_scenario": ["primary_all_prices"] * 2,
                "model": ["random_forest", "city_median_baseline"],
                "mean_mae_usd": [rf, city],
                "mean_rmse_usd": [rf * 3, city * 3],
            }
        )

    table = census_method_comparison(summary(150.0, 200.0), summary(152.0, 200.0), summary(149.0, 200.0)).set_index("model")
    rf = table.loc["random_forest"]
    assert (rf["mae_usd_listing_only"], rf["mae_usd_single_tract"], rf["mae_usd_buffer"]) == (150.0, 152.0, 149.0)
    assert rf["mae_buffer_change_vs_single_tract_usd"] == pytest.approx(-3.0)
    assert rf["rmse_buffer_change_vs_single_tract_usd"] == pytest.approx(-9.0)
    assert table.loc["city_median_baseline", "mae_buffer_change_vs_single_tract_usd"] == 0


# ---------------------------------------------------------------------------
# Permutation feature importance
# ---------------------------------------------------------------------------

def test_permutation_importance_ranks_the_true_price_driver_first(synthetic_frame):
    from airbnb_price.analysis import permutation_importance_by_fold
    from airbnb_price.features import FEATURES

    detail, summary = permutation_importance_by_fold(synthetic_frame, folds=5, random_state=0, n_repeats=3)
    assert len(detail) == 5 * len(FEATURES)  # one row per fold and feature
    assert set(summary["feature"]) == set(FEATURES)
    assert summary["rank"].tolist() == list(range(1, len(FEATURES) + 1))
    # Synthetic price = 50 + 40 * accommodates (+100 in Manhattan): guest count
    # (or its near-copies beds/room type) must dominate, and noise columns
    # such as the amenity count must matter far less.
    top = summary.iloc[0]["feature"]
    assert top in {"accommodates", "beds", "bedrooms", "room_type"}
    by = summary.set_index("feature")["mean_mae_increase_usd"]
    assert by["amenities_count"] < 0.2 * by[top]


def test_permutation_importance_includes_extra_features(synthetic_frame):
    from airbnb_price.analysis import permutation_importance_by_fold

    frame = synthetic_frame.assign(z=np.random.default_rng(0).normal(size=len(synthetic_frame)))
    _, summary = permutation_importance_by_fold(frame, folds=5, random_state=0, extra_numeric_features=["z"], n_repeats=2)
    assert "z" in set(summary["feature"])


# ---------------------------------------------------------------------------
# Paired neighborhood bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_difference_matches_hand_calculation_and_is_paired():
    from airbnb_price.analysis import cluster_bootstrap_mae_difference

    a = np.array([10.0, 20.0, 30.0, 40.0])
    b = a + 5.0  # B is worse by exactly $5 on every listing
    result = cluster_bootstrap_mae_difference(a, b, ["x", "x", "y", "y"], n_boot=500, seed=0)
    assert result["mae_a_usd"] == pytest.approx(25.0)
    assert result["mae_b_usd"] == pytest.approx(30.0)
    assert result["difference_usd"] == pytest.approx(-5.0)
    # Pairing: a constant difference gives a zero-width interval.
    assert result["ci_low_usd"] == pytest.approx(-5.0)
    assert result["ci_high_usd"] == pytest.approx(-5.0)
    assert result["pct_resamples_a_better"] == 100.0
    assert result["n_neighborhoods"] == 2


def test_bootstrap_interval_covers_zero_when_models_are_noise_apart():
    from airbnb_price.analysis import cluster_bootstrap_mae_difference

    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(40), 25)
    a = rng.exponential(100, 1000)
    b = rng.exponential(100, 1000)
    result = cluster_bootstrap_mae_difference(a, b, clusters, n_boot=1000, seed=0)
    assert result["ci_low_usd"] < 0 < result["ci_high_usd"]


def test_model_comparison_intervals_skips_missing_runs(toy_predictions):
    from airbnb_price.analysis import model_comparison_intervals

    baseline = toy_predictions.assign(
        model="city_median_baseline", predicted_usd=150.0
    ).assign(abs_error_usd=lambda d: (d["predicted_usd"] - d["actual_usd"]).abs())
    runs = {"listing_only": pd.concat([toy_predictions, baseline], ignore_index=True)}
    table = model_comparison_intervals(runs, n_boot=200, seed=0)
    # Only the listing-only comparison whose models both exist is reported.
    assert len(table) == 1
    row = table.iloc[0]
    assert (row["model_a"], row["model_b"]) == ("random_forest", "city_median_baseline")
    # Hand check: RF abs errors 100, 40, 20, 20 -> 45; baseline 150, 50, 70, 30 -> 75.
    assert row["difference_usd"] == pytest.approx(-30.0)


# ---------------------------------------------------------------------------
# Bias check by price quintile
# ---------------------------------------------------------------------------

def test_quintile_bias_matches_hand_calculation():
    from airbnb_price.analysis import error_by_price_quintile

    actual = np.arange(1, 11, dtype=float) * 100  # $100 ... $1,000
    predicted = np.full(10, 550.0)  # a model that always predicts the mean
    preds = pd.DataFrame({"model": "flat", "actual_usd": actual, "predicted_usd": predicted})
    preds["error_usd"] = preds["predicted_usd"] - preds["actual_usd"]
    preds["abs_error_usd"] = preds["error_usd"].abs()

    table = error_by_price_quintile(preds)["errors_by_actual_price_quintile"].set_index("price_quintile")
    assert table["n_listings"].tolist() == [2] * 5
    # Cheapest fifth ($100, $200): overpriced by 450 and 350 -> +400 on average.
    assert table.loc[1, "mean_error_usd"] == pytest.approx(400.0)
    # Most expensive fifth ($900, $1,000): underpriced by 400 on average, every time.
    assert table.loc[5, "mean_error_usd"] == pytest.approx(-400.0)
    assert table.loc[5, "pct_underpredicted"] == 100.0
    assert table.loc[5, "bin_min_usd"] == 900.0 and table.loc[5, "bin_max_usd"] == 1000.0


def test_predicted_quintiles_show_a_calibrated_model_has_no_bias():
    from airbnb_price.analysis import error_by_price_quintile

    rng = np.random.default_rng(0)
    predicted = rng.uniform(50, 500, 2000)
    actual = predicted + rng.normal(0, 30, 2000)  # unbiased at every price level
    preds = pd.DataFrame({"model": "calibrated", "actual_usd": actual, "predicted_usd": predicted})
    preds["error_usd"] = preds["predicted_usd"] - preds["actual_usd"]
    preds["abs_error_usd"] = preds["error_usd"].abs()
    by_pred = error_by_price_quintile(preds)["errors_by_predicted_price_quintile"]
    assert (by_pred["mean_error_usd"].abs() < 5).all()
    # Binning by the actual price still shows the regression-to-the-mean pattern.
    by_actual = error_by_price_quintile(preds)["errors_by_actual_price_quintile"].set_index("price_quintile")
    assert by_actual.loc[5, "mean_error_usd"] < 0 < by_actual.loc[1, "mean_error_usd"]
