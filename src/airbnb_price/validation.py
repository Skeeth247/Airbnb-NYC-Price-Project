"""Neighborhood-aware validation with an all-prices run and a price-cap sensitivity run."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

from .features import FEATURES, NUMERIC_FEATURES, TARGET
from .models import median_predictions, model_factories


def _add_metric_rows(
    rows: list[dict],
    frame: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    fold: int,
    groups: pd.Series,
    test_idx: np.ndarray,
    scenario: str,
    cap_usd: float | None = None,
    n_train_capped: int = 0,
    n_test_capped: int = 0,
) -> None:
    """Append model metrics for one fold and one evaluation scenario."""
    for model_name, y_pred in predictions.items():
        rows.append(
            {
                "fold": fold,
                "evaluation_scenario": scenario,
                "model": model_name,
                "n_train": len(train),
                "n_test": len(test),
                "heldout_neighborhoods": int(
                    groups.iloc[test_idx].nunique()
                ),
                "cap_usd": cap_usd,
                "n_train_capped": n_train_capped,
                "n_test_capped": n_test_capped,
                "mae_usd": float(mean_absolute_error(y_test, y_pred)),
                "rmse_usd": float(
                    np.sqrt(mean_squared_error(y_test, y_pred))
                ),
                # Error as a share of the actual price, so cheap and expensive
                # listings count equally. Prices are always positive here.
                "mape_pct": float(
                    100 * np.mean(np.abs(y_test - y_pred) / y_test)
                ),
            }
        )


# Listing descriptors kept beside out-of-fold predictions for error breakdowns.
PREDICTION_ID_COLUMNS = [
    "neighbourhood_group_cleansed",
    "neighbourhood_cleansed",
    "room_type",
]


def evaluate(
    frame: pd.DataFrame,
    folds: int = 5,
    random_state: int = 439,
    extra_numeric_features: list[str] | tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate models with geographic holdouts and train-fold price capping.

    ``extra_numeric_features`` adds columns (e.g. census tract features) to
    the learned models. Folds depend only on row order and neighborhoods, so
    runs with and without extras use identical train/test splits.

    Returns fold metrics, summary metrics, and one row per listing and model
    with its out-of-fold prediction from the primary all-prices run.
    """
    extra = list(extra_numeric_features)
    required = [
        *extra,
        TARGET,
        "neighbourhood_cleansed",
        "neighbourhood_group_cleansed",
    ]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required evaluation columns: {missing}")

    groups = frame["neighbourhood_cleansed"].fillna(
        "__MISSING_NEIGHBORHOOD__"
    )
    number_of_groups = groups.nunique()
    number_of_splits = min(folds, number_of_groups)

    if number_of_splits < 2:
        raise ValueError(
            "Need at least two distinct neighborhoods for grouped validation."
        )

    splitter = GroupKFold(n_splits=number_of_splits)
    rows: list[dict] = []
    prediction_parts: list[pd.DataFrame] = []
    model_features = FEATURES + extra
    factories = model_factories(random_state, NUMERIC_FEATURES + extra)

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(frame, frame[TARGET], groups),
        start=1,
    ):
        train = frame.iloc[train_idx]
        test = frame.iloc[test_idx]

        X_train = train[model_features]
        X_test = test[model_features]
        y_train = train[TARGET].to_numpy(dtype=float)
        y_test = test[TARGET].to_numpy(dtype=float)

        # Primary run: retain and evaluate every valid positive price.
        primary_predictions = median_predictions(
            train,
            test,
            TARGET,
            "neighbourhood_cleansed",
            "neighbourhood_group_cleansed",
        )

        for model_name, make_model in factories.items():
            model = make_model()
            model.fit(X_train, y_train)
            primary_predictions[model_name] = model.predict(X_test)

        _add_metric_rows(
            rows=rows,
            frame=frame,
            train=train,
            test=test,
            y_test=y_test,
            predictions=primary_predictions,
            fold=fold,
            groups=groups,
            test_idx=test_idx,
            scenario="primary_all_prices",
        )

        # Keep each held-out listing's primary prediction for error analysis.
        descriptors = test[PREDICTION_ID_COLUMNS].reset_index(drop=True)
        for model_name, y_pred in primary_predictions.items():
            part = descriptors.copy()
            part.insert(0, "listing_row", test_idx)
            part.insert(1, "fold", fold)
            part["model"] = model_name
            part["actual_usd"] = y_test
            part["predicted_usd"] = np.asarray(y_pred, dtype=float)
            prediction_parts.append(part)

        # Sensitivity run: calculate the 99th-percentile cap from training
        # prices only, then apply that same cap to training and test targets.
        cap_usd = float(np.quantile(y_train, 0.99))
        n_train_capped = int((y_train > cap_usd).sum())
        n_test_capped = int((y_test > cap_usd).sum())

        y_train_capped = np.minimum(y_train, cap_usd)
        y_test_capped = np.minimum(y_test, cap_usd)

        train_capped = train.copy()
        train_capped[TARGET] = y_train_capped

        sensitivity_predictions = median_predictions(
            train_capped,
            test,
            TARGET,
            "neighbourhood_cleansed",
            "neighbourhood_group_cleansed",
        )

        for model_name, make_model in factories.items():
            model = make_model()
            model.fit(X_train, y_train_capped)
            predictions = model.predict(X_test)

            # Predictions are scored on the same capped price scale.
            sensitivity_predictions[model_name] = np.clip(
                predictions,
                0,
                cap_usd,
            )

        _add_metric_rows(
            rows=rows,
            frame=frame,
            train=train,
            test=test,
            y_test=y_test_capped,
            predictions=sensitivity_predictions,
            fold=fold,
            groups=groups,
            test_idx=test_idx,
            scenario="sensitivity_train_p99_capped",
            cap_usd=cap_usd,
            n_train_capped=n_train_capped,
            n_test_capped=n_test_capped,
        )

    detail = pd.DataFrame(rows)

    summary = (
        detail.groupby(
            ["evaluation_scenario", "model"],
            as_index=False,
        )
        .agg(
            mean_mae_usd=("mae_usd", "mean"),
            sd_mae_usd=("mae_usd", "std"),
            mean_rmse_usd=("rmse_usd", "mean"),
            sd_rmse_usd=("rmse_usd", "std"),
            mean_mape_pct=("mape_pct", "mean"),
            sd_mape_pct=("mape_pct", "std"),
        )
        .sort_values(
            ["evaluation_scenario", "mean_mae_usd"]
        )
        .reset_index(drop=True)
    )

    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions["error_usd"] = (
        predictions["predicted_usd"] - predictions["actual_usd"]
    )
    predictions["abs_error_usd"] = predictions["error_usd"].abs()

    return detail, summary, predictions

# Small random forest grid. The first entry is the setting used everywhere else.
RF_GRID = [
    {"min_samples_leaf": 3, "max_features": 0.8},
    {"min_samples_leaf": 1, "max_features": 0.8},
    {"min_samples_leaf": 10, "max_features": 0.8},
    {"min_samples_leaf": 3, "max_features": 0.5},
    {"min_samples_leaf": 10, "max_features": 0.5},
]


def tune_random_forest(
    frame: pd.DataFrame,
    folds: int = 5,
    random_state: int = 439,
    grid: list[dict] = RF_GRID,
) -> pd.DataFrame:
    """Score each random forest setting on the same neighborhood folds (all prices).

    This is a check, not a selection step: picking the best row and reporting
    its score would reuse the test folds, so the reported MAE would be
    optimistic. If a setting clearly beats the default, the honest next step
    is nested cross-validation.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline

    from .models import make_preprocessor

    groups = frame["neighbourhood_cleansed"].fillna("__MISSING_NEIGHBORHOOD__")
    splitter = GroupKFold(n_splits=min(folds, groups.nunique()))
    splits = list(splitter.split(frame, frame[TARGET], groups))
    rows = []
    for setting_id, params in enumerate(grid):
        for fold, (train_idx, test_idx) in enumerate(splits, start=1):
            train, test = frame.iloc[train_idx], frame.iloc[test_idx]
            model = Pipeline([
                ("preprocess", make_preprocessor()),
                ("model", RandomForestRegressor(n_estimators=250, n_jobs=-1, random_state=random_state, **params)),
            ])
            model.fit(train[FEATURES], train[TARGET].to_numpy(dtype=float))
            pred = model.predict(test[FEATURES])
            y_test = test[TARGET].to_numpy(dtype=float)
            rows.append({
                "setting": setting_id, **params, "fold": fold,
                "mae_usd": float(mean_absolute_error(y_test, pred)),
                "rmse_usd": float(np.sqrt(mean_squared_error(y_test, pred))),
            })
    detail = pd.DataFrame(rows)
    keys = ["setting", *grid[0].keys()]
    summary = detail.groupby(keys, as_index=False).agg(
        mean_mae_usd=("mae_usd", "mean"), sd_mae_usd=("mae_usd", "std"), mean_rmse_usd=("rmse_usd", "mean"),
    )
    summary["is_default"] = summary["setting"] == 0
    return summary.sort_values("mean_mae_usd").reset_index(drop=True)
