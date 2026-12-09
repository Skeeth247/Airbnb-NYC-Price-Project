"""Unit tests for the median baselines and neighborhood-grouped validation."""
import numpy as np
import pandas as pd
import pytest

from airbnb_price.models import median_predictions
from airbnb_price.validation import evaluate

MODELS = {
    "city_median_baseline",
    "neighborhood_median_fallback",
    "linear_regression",
    "random_forest",
    "hist_gradient_boosting",
}


def test_neighborhood_median_falls_back_to_borough_then_city():
    train = pd.DataFrame(
        {
            "hood": ["A", "A", "B", "C"],
            "boro": ["X", "X", "X", "Y"],
            "price": [100.0, 200.0, 400.0, 1000.0],
        }
    )
    test = pd.DataFrame({"hood": ["A", "Unseen", "Unseen"], "boro": ["X", "X", "Z"]})
    preds = median_predictions(train, test, "price", "hood", "boro")
    # Seen neighborhood A -> its median; unseen in borough X -> X median; unseen borough -> city median.
    assert preds["neighborhood_median_fallback"].tolist() == [150.0, 200.0, 300.0]
    assert preds["city_median_baseline"].tolist() == [300.0, 300.0, 300.0]


@pytest.fixture
def evaluated(synthetic_frame):
    return evaluate(synthetic_frame, folds=5, random_state=0)


def test_evaluate_returns_metrics_for_every_model_and_scenario(evaluated):
    detail, summary, _ = evaluated
    assert len(detail) == 5 * 2 * len(MODELS)  # folds x scenarios x models
    assert set(summary["model"]) == MODELS
    assert (summary["mean_mae_usd"] >= 0).all()


def test_every_neighborhood_is_held_out_in_exactly_one_fold(evaluated):
    _, _, predictions = evaluated
    folds_per_hood = predictions.groupby("neighbourhood_cleansed")["fold"].nunique()
    assert (folds_per_hood == 1).all()


def test_predictions_cover_each_listing_once_per_model(evaluated, synthetic_frame):
    _, _, predictions = evaluated
    assert len(predictions) == len(synthetic_frame) * len(MODELS)
    for _, rows in predictions.groupby("model"):
        assert sorted(rows["listing_row"]) == list(range(len(synthetic_frame)))
    # Actual prices line up with the input rows.
    lookup = synthetic_frame["price_usd_per_night"].to_numpy()
    assert np.allclose(predictions["actual_usd"], lookup[predictions["listing_row"]])


def test_prediction_errors_agree_with_fold_metrics(evaluated):
    detail, _, predictions = evaluated
    primary = detail[detail["evaluation_scenario"] == "primary_all_prices"]
    recomputed = predictions.groupby(["fold", "model"])["abs_error_usd"].mean()
    for _, row in primary.iterrows():
        assert recomputed[(row["fold"], row["model"])] == pytest.approx(row["mae_usd"])


def test_tree_model_beats_city_median_on_learnable_data(evaluated):
    _, summary, _ = evaluated
    primary = summary[summary["evaluation_scenario"] == "primary_all_prices"].set_index("model")
    assert primary.loc["random_forest", "mean_mae_usd"] < primary.loc["city_median_baseline", "mean_mae_usd"]


# ---------------------------------------------------------------------------
# Extra numeric features (used for census tract features)
# ---------------------------------------------------------------------------

def test_preprocessor_defaults_to_listing_features_and_accepts_extras():
    from airbnb_price.features import NUMERIC_FEATURES
    from airbnb_price.models import make_preprocessor

    default = dict((name, cols) for name, _, cols in make_preprocessor().transformers)
    assert default["numeric"] == NUMERIC_FEATURES
    extended = dict((name, cols) for name, _, cols in make_preprocessor(NUMERIC_FEATURES + ["z"]).transformers)
    assert extended["numeric"] == NUMERIC_FEATURES + ["z"]


@pytest.fixture
def frame_with_signal(synthetic_frame):
    """Add a hidden price driver ``z`` that the listing features cannot see."""
    rng = np.random.default_rng(1)
    frame = synthetic_frame.copy()
    frame["z"] = rng.normal(0, 1, len(frame))
    frame["price_usd_per_night"] = frame["price_usd_per_night"] + 80 * frame["z"]
    return frame


def test_extra_features_use_identical_folds(frame_with_signal):
    _, summary_a, pred_a = evaluate(frame_with_signal, folds=5, random_state=0)
    _, summary_b, pred_b = evaluate(frame_with_signal, folds=5, random_state=0, extra_numeric_features=["z"])
    folds_a = pred_a.drop_duplicates("listing_row").set_index("listing_row")["fold"].sort_index()
    folds_b = pred_b.drop_duplicates("listing_row").set_index("listing_row")["fold"].sort_index()
    assert folds_a.equals(folds_b)
    # Median baselines ignore features, so they must not change at all.
    baselines = summary_a["model"].isin(["city_median_baseline", "neighborhood_median_fallback"])
    merged = summary_a[baselines].merge(summary_b, on=["evaluation_scenario", "model"])
    assert np.allclose(merged["mean_mae_usd_x"], merged["mean_mae_usd_y"])


def test_informative_extra_feature_reduces_error(frame_with_signal):
    _, without, _ = evaluate(frame_with_signal, folds=5, random_state=0)
    _, with_z, _ = evaluate(frame_with_signal, folds=5, random_state=0, extra_numeric_features=["z"])
    key = ("primary_all_prices", "linear_regression")
    mae = lambda s: s.set_index(["evaluation_scenario", "model"]).loc[key, "mean_mae_usd"]
    assert mae(with_z) < 0.5 * mae(without)


def test_missing_extra_feature_column_is_an_error(synthetic_frame):
    with pytest.raises(ValueError, match="not_a_column"):
        evaluate(synthetic_frame, folds=5, random_state=0, extra_numeric_features=["not_a_column"])


def test_mape_matches_hand_calculation():
    from airbnb_price.validation import _add_metric_rows

    rows = []
    frame = pd.DataFrame({"neighbourhood_cleansed": ["A", "A"]})
    y_test = np.array([100.0, 200.0])
    # Errors of 10% and 50% -> MAPE 30%; MAE (10 + 100) / 2 = 55.
    _add_metric_rows(rows, frame, frame, frame, y_test, {"m": np.array([110.0, 100.0])}, 1,
                     frame["neighbourhood_cleansed"], np.array([0, 1]), "primary_all_prices")
    assert rows[0]["mape_pct"] == pytest.approx(30.0)
    assert rows[0]["mae_usd"] == pytest.approx(55.0)


def test_summary_reports_mape(evaluated):
    _, summary, _ = evaluated
    assert {"mean_mape_pct", "sd_mape_pct"} <= set(summary.columns)
    assert (summary["mean_mape_pct"] > 0).all()


def test_tuning_scores_each_setting_and_matches_the_main_run(synthetic_frame):
    from airbnb_price.validation import tune_random_forest

    grid = [{"min_samples_leaf": 3, "max_features": 0.8}, {"min_samples_leaf": 20, "max_features": 0.5}]
    table = tune_random_forest(synthetic_frame, folds=5, random_state=0, grid=grid)
    assert len(table) == 2 and table["is_default"].sum() == 1
    # The default setting reproduces the main run's random forest exactly (same folds, same model).
    _, summary, _ = evaluate(synthetic_frame, folds=5, random_state=0)
    main_rf = summary.set_index(["evaluation_scenario", "model"]).loc[("primary_all_prices", "random_forest"), "mean_mae_usd"]
    assert table.loc[table["is_default"], "mean_mae_usd"].item() == pytest.approx(main_rf)
