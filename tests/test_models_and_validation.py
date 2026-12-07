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
