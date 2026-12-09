"""Leakage-safe model pipelines and training-fold median baselines."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from .features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


def make_preprocessor(numeric_features: list[str] | None = None) -> ColumnTransformer:
    """Impute and encode inside each training fold.

    ``numeric_features`` defaults to the listing features; pass a longer list
    to add extra numeric columns (for example census tract features).
    """
    numeric_features = list(NUMERIC_FEATURES if numeric_features is None else numeric_features)
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, numeric_features),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def model_factories(random_state: int, numeric_features: list[str] | None = None) -> dict:
    return {
        "linear_regression": lambda: Pipeline([
            ("preprocess", make_preprocessor(numeric_features)), ("model", LinearRegression())
        ]),
        "random_forest": lambda: Pipeline([
            ("preprocess", make_preprocessor(numeric_features)),
            ("model", RandomForestRegressor(
                n_estimators=250, min_samples_leaf=3, max_features=0.8,
                n_jobs=-1, random_state=random_state,
            )),
        ]),
        "hist_gradient_boosting": lambda: Pipeline([
            ("preprocess", make_preprocessor(numeric_features)),
            ("model", HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.08, l2_regularization=1.0,
                random_state=random_state,
            )),
        ]),
    }


def median_predictions(train: pd.DataFrame, test: pd.DataFrame, target: str,
                       group_col: str, borough_col: str) -> dict[str, np.ndarray]:
    """Return city median and neighborhood→borough→city fallback predictions."""
    train_group = train[group_col].fillna("__MISSING_GROUP__").astype(str)
    test_group = test[group_col].fillna("__MISSING_GROUP__").astype(str)
    train_borough = train[borough_col].fillna("__MISSING_BOROUGH__").astype(str)
    test_borough = test[borough_col].fillna("__MISSING_BOROUGH__").astype(str)
    global_median = float(train[target].median())
    global_pred = np.full(len(test), global_median, dtype=float)
    neighborhood_medians = train.assign(_group=train_group).groupby("_group")[target].median()
    borough_medians = train.assign(_borough=train_borough).groupby("_borough")[target].median()
    pred = []
    for neighborhood, borough in zip(test_group, test_borough):
        value = neighborhood_medians.get(neighborhood, np.nan)
        if pd.isna(value):
            value = borough_medians.get(borough, np.nan)
        if pd.isna(value):
            value = global_median
        pred.append(float(value))
    return {"city_median_baseline": global_pred,
            "neighborhood_median_fallback": np.asarray(pred, dtype=float)}
