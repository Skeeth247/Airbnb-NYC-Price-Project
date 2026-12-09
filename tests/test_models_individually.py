"""Unit tests for each model on its own and for the leakage-safe p99 cap."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from airbnb_price.features import FEATURES, NUMERIC_FEATURES, TARGET
from airbnb_price.models import median_predictions, model_factories
from airbnb_price.validation import evaluate

LEARNED_MODELS = ["linear_regression", "random_forest", "hist_gradient_boosting"]


def _split(frame, n_test=60):
    return frame.iloc[:-n_test], frame.iloc[-n_test:]


@pytest.mark.parametrize("name", LEARNED_MODELS)
def test_each_model_returns_finite_predictions_of_the_right_length(synthetic_frame, name):
    train, test = _split(synthetic_frame)
    model = model_factories(random_state=0)[name]()
    model.fit(train[FEATURES], train[TARGET])
    pred = model.predict(test[FEATURES])
    assert pred.shape == (len(test),)
    assert np.isfinite(pred).all()


def test_baselines_return_finite_predictions_of_the_right_length(synthetic_frame):
    train, test = _split(synthetic_frame)
    preds = median_predictions(train, test, TARGET, "neighbourhood_cleansed", "neighbourhood_group_cleansed")
    for pred in preds.values():
        assert pred.shape == (len(test),)
        assert np.isfinite(pred).all()


def test_linear_regression_recovers_a_known_linear_relationship(synthetic_frame):
    """Price = 20 + 30*accommodates + 15*bathrooms exactly: predictions must be exact."""
    rng = np.random.default_rng(3)
    frame = synthetic_frame.copy()
    frame["bathrooms"] = rng.integers(1, 4, len(frame)).astype(float)
    frame[TARGET] = 20 + 30 * frame["accommodates"] + 15 * frame["bathrooms"]
    train, test = _split(frame)
    model = model_factories(random_state=0)["linear_regression"]()
    model.fit(train[FEATURES], train[TARGET])
    assert np.allclose(model.predict(test[FEATURES]), test[TARGET], atol=1e-6)


def test_missing_numeric_values_are_imputed_not_dropped(synthetic_frame):
    # The real data has missing bedrooms, beds and bathrooms (no missing categoricals).
    frame = synthetic_frame.copy()
    frame.loc[::7, "bedrooms"] = np.nan
    frame.loc[::5, "beds"] = np.nan
    train, test = _split(frame)
    for name in LEARNED_MODELS:
        model = model_factories(random_state=0)[name]()
        model.fit(train[FEATURES], train[TARGET])
        assert np.isfinite(model.predict(test[FEATURES])).all(), name


def test_p99_cap_is_computed_from_training_folds_only(synthetic_frame):
    """A huge price in one neighborhood must not move the cap of the fold that holds it out."""
    frame = synthetic_frame.copy()
    frame.loc[frame["neighbourhood_cleansed"] == "Hood3", TARGET] = 1_000_000.0
    detail, _, _ = evaluate(frame, folds=5, random_state=0)
    caps = detail[detail["evaluation_scenario"] == "sensitivity_train_p99_capped"].groupby("fold")["cap_usd"].first()

    groups = frame["neighbourhood_cleansed"].fillna("__MISSING_NEIGHBORHOOD__")
    splits = GroupKFold(n_splits=5).split(frame, frame[TARGET], groups)
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        y_train = frame[TARGET].to_numpy()[train_idx]
        assert caps[fold] == pytest.approx(np.quantile(y_train, 0.99))
        if (frame.iloc[test_idx]["neighbourhood_cleansed"] == "Hood3").any():
            # Hood3 is held out: its million-dollar prices cannot raise this fold's cap.
            assert caps[fold] < 1_000


def test_capped_scenario_scores_on_the_capped_scale(synthetic_frame):
    frame = synthetic_frame.copy()
    frame.loc[frame.index[:5], TARGET] = 50_000.0
    detail, _, _ = evaluate(frame, folds=5, random_state=0)
    capped = detail[detail["evaluation_scenario"] == "sensitivity_train_p99_capped"]
    # Every capped-run error is bounded by the cap itself.
    assert (capped["mae_usd"] <= capped["cap_usd"]).all()
