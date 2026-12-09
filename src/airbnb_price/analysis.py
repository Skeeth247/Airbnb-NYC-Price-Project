"""Model error breakdowns and a comparison of priced and unpriced listings."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES, NUMERIC_FEATURES, TARGET, _amenity_count, _parse_bathrooms, parse_price

BOROUGH = "neighbourhood_group_cleansed"
NEIGHBORHOOD = "neighbourhood_cleansed"
ROOM_TYPE = "room_type"

# Listing characteristics compared between priced and unpriced listings.
LISTING_NUMERIC = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "amenities_count",
]

# Activity fields are excluded from the models (leakage policy) but are useful
# here to describe which listings lack a price. Used only when present.
ACTIVITY_NUMERIC = [
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "reviews_per_month",
]


# ---------------------------------------------------------------------------
# Model error breakdowns
# ---------------------------------------------------------------------------

def _error_summary(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Summarize out-of-fold errors for each model within each group."""
    keys = [column for column in by]
    filled = predictions.copy()
    for column in keys:
        filled[column] = filled[column].astype("string").fillna("(missing)")

    table = (
        filled.groupby(keys + ["model"], as_index=False)
        .agg(
            n_listings=("actual_usd", "size"),
            median_price_usd=("actual_usd", "median"),
            mae_usd=("abs_error_usd", "mean"),
            median_abs_error_usd=("abs_error_usd", "median"),
            mean_error_usd=("error_usd", "mean"),
            rmse_usd=("error_usd", lambda e: float(np.sqrt(np.mean(e**2)))),
        )
    )
    # MAE relative to a typical price in the group, so groups with very
    # different price levels can be compared.
    table["mae_pct_of_median_price"] = (
        100 * table["mae_usd"] / table["median_price_usd"]
    )
    return table.sort_values(keys + ["mae_usd"]).reset_index(drop=True)


def error_breakdowns(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Break primary-run errors down by borough, room type and neighborhood.

    ``mean_error_usd`` is predicted minus actual: positive means the model
    overpredicts prices in that group on average, negative means it
    underpredicts.
    """
    by_neighborhood = _error_summary(predictions, [BOROUGH, NEIGHBORHOOD])
    held_out_fold = (
        predictions.groupby(NEIGHBORHOOD)["fold"].first().rename("heldout_fold")
    )
    by_neighborhood = by_neighborhood.merge(
        held_out_fold, left_on=NEIGHBORHOOD, right_index=True, how="left"
    )
    return {
        "errors_by_borough": _error_summary(predictions, [BOROUGH]),
        "errors_by_room_type": _error_summary(predictions, [ROOM_TYPE]),
        "errors_by_neighborhood": by_neighborhood,
    }


# ---------------------------------------------------------------------------
# Priced versus unpriced listings
# ---------------------------------------------------------------------------

def _price_status_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per unique listing with a valid-price flag and comparison fields."""
    df = raw.drop_duplicates(subset="id", keep="first").copy()
    price = parse_price(df["price"])
    df["has_valid_price"] = price.notna() & np.isfinite(price) & (price > 0)
    df["price_status"] = np.where(
        df["has_valid_price"], "with_price", "without_price"
    )

    for column in [BOROUGH, ROOM_TYPE]:
        if column not in df.columns:
            df[column] = pd.NA
        df[column] = (
            df[column].astype("string").replace({"": pd.NA}).fillna("(missing)")
        )

    for column in ["accommodates", "bedrooms", "beds"] + ACTIVITY_NUMERIC:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    df["bathrooms"] = _parse_bathrooms(df)
    if "amenities" in df.columns:
        df["amenities_count"] = df["amenities"].map(_amenity_count)
    else:
        df["amenities_count"] = np.nan
    return df


def _category_comparison(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Counts by category, the share of each category lacking a price, and
    each category's share of the priced and unpriced listings."""
    counts = pd.crosstab(df[column], df["price_status"])
    for status in ["with_price", "without_price"]:
        if status not in counts.columns:
            counts[status] = 0
    table = counts[["with_price", "without_price"]].rename(
        columns={
            "with_price": "n_with_price",
            "without_price": "n_without_price",
        }
    )
    table["n_total"] = table["n_with_price"] + table["n_without_price"]
    table["pct_without_price"] = 100 * table["n_without_price"] / table["n_total"]
    table["pct_of_priced_listings"] = (
        100 * table["n_with_price"] / table["n_with_price"].sum()
    )
    table["pct_of_unpriced_listings"] = (
        100 * table["n_without_price"] / table["n_without_price"].sum()
    )
    return (
        table.reset_index()
        .rename(columns={column: column})
        .sort_values("n_total", ascending=False)
        .reset_index(drop=True)
    )


def _numeric_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, median and missing share of numeric fields for each price status."""
    rows = []
    for column in LISTING_NUMERIC + ACTIVITY_NUMERIC:
        if column not in df.columns:
            continue
        row = {
            "variable": column,
            "kind": "model_feature" if column in LISTING_NUMERIC else "activity_descriptive_only",
        }
        for status in ["with_price", "without_price"]:
            values = df.loc[df["price_status"] == status, column]
            row[f"{status}_mean"] = float(values.mean())
            row[f"{status}_median"] = float(values.median())
            row[f"{status}_pct_missing"] = float(100 * values.isna().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def missing_price_comparison(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compare listings with and without a valid price."""
    df = _price_status_frame(raw)
    return {
        "missing_price_by_borough": _category_comparison(df, BOROUGH),
        "missing_price_by_room_type": _category_comparison(df, ROOM_TYPE),
        "missing_price_numeric": _numeric_comparison(df),
    }


# ---------------------------------------------------------------------------
# Listing-only versus listing-plus-census models
# ---------------------------------------------------------------------------

def census_comparison(listing_only: pd.DataFrame, with_census: pd.DataFrame) -> pd.DataFrame:
    """Side-by-side summary metrics from two runs on identical folds.

    Negative ``mae_change_usd`` means census features reduced the error. The
    median baselines ignore features, so their change is zero by design.
    """
    keys = ["evaluation_scenario", "model"]
    metrics = ["mean_mae_usd", "sd_mae_usd", "mean_rmse_usd"]
    table = listing_only[keys + metrics].merge(
        with_census[keys + metrics], on=keys, suffixes=("_listing_only", "_with_census"), validate="one_to_one"
    )
    for metric in ["mean_mae_usd", "mean_rmse_usd"]:
        before = table[f"{metric}_listing_only"]
        after = table[f"{metric}_with_census"]
        name = metric.replace("mean_", "").replace("_usd", "")
        table[f"{name}_change_usd"] = after - before
        table[f"{name}_change_pct"] = 100 * (after - before) / before
    return table.sort_values(keys).reset_index(drop=True)


def census_method_comparison(
    listing_only: pd.DataFrame, single_tract: pd.DataFrame, buffer: pd.DataFrame
) -> pd.DataFrame:
    """MAE and RMSE for three runs on identical folds: no census, single tract, 150 m buffer.

    Negative ``*_change_vs_single_tract_usd`` means the buffer version beat
    the single-tract version.
    """
    keys = ["evaluation_scenario", "model"]
    table = listing_only[keys].copy()
    for name, run in [("listing_only", listing_only), ("single_tract", single_tract), ("buffer", buffer)]:
        renamed = run[keys + ["mean_mae_usd", "mean_rmse_usd"]].rename(
            columns={"mean_mae_usd": f"mae_usd_{name}", "mean_rmse_usd": f"rmse_usd_{name}"}
        )
        table = table.merge(renamed, on=keys, how="left", validate="one_to_one")
    for metric in ["mae", "rmse"]:
        table[f"{metric}_buffer_change_vs_single_tract_usd"] = table[f"{metric}_usd_buffer"] - table[f"{metric}_usd_single_tract"]
    return table.sort_values(keys).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Bias check: signed error by price level
# ---------------------------------------------------------------------------

def _quintile_summary(predictions: pd.DataFrame, by: str) -> pd.DataFrame:
    parts = []
    for model, rows in predictions.groupby("model", sort=False):
        rows = rows.copy()
        rows["price_quintile"] = pd.qcut(rows[by].rank(method="first"), 5, labels=False) + 1
        table = rows.groupby("price_quintile", as_index=False).agg(
            n_listings=("actual_usd", "size"),
            bin_min_usd=(by, "min"),
            bin_max_usd=(by, "max"),
            mean_actual_usd=("actual_usd", "mean"),
            mean_predicted_usd=("predicted_usd", "mean"),
            mean_error_usd=("error_usd", "mean"),
            median_error_usd=("error_usd", "median"),
            mae_usd=("abs_error_usd", "mean"),
            pct_underpredicted=("error_usd", lambda e: float(100 * (e < 0).mean())),
        )
        table.insert(0, "model", model)
        parts.append(table)
    out = pd.concat(parts, ignore_index=True)
    out.insert(1, "binned_by", f"{by.replace('_usd', '')}_price")
    return out


def error_by_price_quintile(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Signed error (predicted minus actual) by price quintile, for every model.

    Two views, because they answer different questions:

    * ``errors_by_actual_price_quintile`` bins listings by their real price.
      Any imperfect model looks too low on the most expensive fifth and too
      high on the cheapest fifth here (regression to the mean), so compare
      models against the baselines rather than against zero.
    * ``errors_by_predicted_price_quintile`` bins by the model's own
      prediction (a calibration check): if the mean error in a bin is far
      from zero, the model's price level is systematically off for listings
      it calls cheap or expensive.

    Negative ``mean_error_usd`` means the model underprices that bin.
    """
    return {
        "errors_by_actual_price_quintile": _quintile_summary(predictions, "actual_usd"),
        "errors_by_predicted_price_quintile": _quintile_summary(predictions, "predicted_usd"),
    }


# ---------------------------------------------------------------------------
# Feature importance: which inputs the model relies on in unseen neighborhoods
# ---------------------------------------------------------------------------

def permutation_importance_by_fold(
    frame: pd.DataFrame,
    folds: int = 5,
    random_state: int = 439,
    extra_numeric_features: list[str] | tuple[str, ...] = (),
    model_name: str = "random_forest",
    n_repeats: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Permutation importance on each held-out fold of the grouped validation.

    The model is refit on each training fold (same folds and settings as
    ``validation.evaluate``). Each input column of the held-out fold is then
    shuffled ``n_repeats`` times and the increase in MAE (USD) is recorded:
    the more the error rises, the more the model relies on that input when
    pricing listings in neighborhoods it never saw.

    Caveats: correlated inputs share credit (shuffling latitude alone leaves
    longitude and borough in place), so importances understate a group of
    related features; and the neighborhood label of a held-out neighborhood is
    always unseen in training, so its importance is near zero by design.

    Returns per-fold rows and a summary sorted by mean MAE increase.
    """
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import GroupKFold

    from .models import model_factories

    extra = list(extra_numeric_features)
    features = FEATURES + extra
    groups = frame[NEIGHBORHOOD].fillna("__MISSING_NEIGHBORHOOD__")
    splitter = GroupKFold(n_splits=min(folds, groups.nunique()))
    make_model = model_factories(random_state, NUMERIC_FEATURES + extra)[model_name]

    rows = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(frame, frame[TARGET], groups), start=1):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        model = make_model()
        model.fit(train[features], train[TARGET].to_numpy(dtype=float))
        result = permutation_importance(
            model, test[features], test[TARGET].to_numpy(dtype=float),
            scoring="neg_mean_absolute_error", n_repeats=n_repeats, random_state=random_state,
        )
        for i, feature in enumerate(features):
            rows.append({
                "fold": fold,
                "model": model_name,
                "feature": feature,
                "mae_increase_usd": float(result.importances_mean[i]),
                "sd_over_repeats_usd": float(result.importances_std[i]),
            })
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["model", "feature"], as_index=False)
        .agg(
            mean_mae_increase_usd=("mae_increase_usd", "mean"),
            sd_across_folds_usd=("mae_increase_usd", "std"),
            min_fold_usd=("mae_increase_usd", "min"),
            max_fold_usd=("mae_increase_usd", "max"),
        )
        .sort_values("mean_mae_increase_usd", ascending=False)
        .reset_index(drop=True)
    )
    summary.insert(2, "rank", range(1, len(summary) + 1))
    return detail, summary


# ---------------------------------------------------------------------------
# Uncertainty: paired bootstrap confidence intervals on MAE differences
# ---------------------------------------------------------------------------

def cluster_bootstrap_mae_difference(
    abs_error_a: np.ndarray,
    abs_error_b: np.ndarray,
    clusters: pd.Series | np.ndarray,
    n_boot: int = 2000,
    seed: int = 439,
    level: float = 0.95,
) -> dict[str, float]:
    """Bootstrap CI for MAE(A) - MAE(B), paired on the same listings.

    Whole clusters (neighborhoods) are resampled with replacement, because the
    validation holds out whole neighborhoods and errors within a neighborhood
    are correlated; resampling single listings would make the interval too
    narrow. Both models are always scored on the same resampled listings.
    Negative differences mean A has the lower error.
    """
    abs_error_a = np.asarray(abs_error_a, dtype=float)
    abs_error_b = np.asarray(abs_error_b, dtype=float)
    if abs_error_a.shape != abs_error_b.shape:
        raise ValueError("Paired comparison needs one error per listing for both models.")
    codes, uniques = pd.factorize(pd.Series(clusters).astype("string").fillna("(missing)"))
    n_clusters = len(uniques)
    sum_a = np.bincount(codes, weights=abs_error_a, minlength=n_clusters)
    sum_b = np.bincount(codes, weights=abs_error_b, minlength=n_clusters)
    counts = np.bincount(codes, minlength=n_clusters).astype(float)

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=n_boot)
    diffs = (weights @ (sum_a - sum_b)) / (weights @ counts)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(diffs, [tail, 100 - tail])
    mae_a = sum_a.sum() / counts.sum()
    mae_b = sum_b.sum() / counts.sum()
    return {
        "mae_a_usd": float(mae_a),
        "mae_b_usd": float(mae_b),
        "difference_usd": float(mae_a - mae_b),
        "ci_low_usd": float(low),
        "ci_high_usd": float(high),
        "pct_resamples_a_better": float(100 * np.mean(diffs < 0)),
        "n_listings": int(counts.sum()),
        "n_neighborhoods": int(n_clusters),
        "n_boot": int(n_boot),
    }


# (run A, model A, run B, model B): "is A's error different from B's?"
DEFAULT_COMPARISONS = [
    ("listing_only", "random_forest", "listing_only", "city_median_baseline"),
    ("listing_only", "random_forest", "listing_only", "neighborhood_median_fallback"),
    ("listing_only", "random_forest", "listing_only", "hist_gradient_boosting"),
    ("listing_only", "random_forest", "listing_only", "linear_regression"),
    ("single_tract", "random_forest", "listing_only", "random_forest"),
    ("buffer", "random_forest", "listing_only", "random_forest"),
    ("buffer", "random_forest", "single_tract", "random_forest"),
    ("single_tract", "hist_gradient_boosting", "listing_only", "hist_gradient_boosting"),
    ("buffer", "hist_gradient_boosting", "listing_only", "hist_gradient_boosting"),
    ("buffer", "hist_gradient_boosting", "single_tract", "hist_gradient_boosting"),
    ("single_tract", "linear_regression", "listing_only", "linear_regression"),
    ("buffer", "linear_regression", "listing_only", "linear_regression"),
]


def model_comparison_intervals(
    runs: dict[str, pd.DataFrame],
    comparisons: list[tuple[str, str, str, str]] = DEFAULT_COMPARISONS,
    n_boot: int = 2000,
    seed: int = 439,
) -> pd.DataFrame:
    """Paired neighborhood-bootstrap CIs for MAE differences between runs/models.

    ``runs`` maps a run name (``listing_only``, ``single_tract``, ``buffer``)
    to its out-of-fold predictions from ``validation.evaluate``. Comparisons
    whose runs or models are missing are skipped. MAE here is pooled over all held-out
    listings, so it can differ by cents from the mean of the five fold MAEs.
    """
    rows = []
    for run_a, model_a, run_b, model_b in comparisons:
        if run_a not in runs or run_b not in runs:
            continue
        a = runs[run_a][runs[run_a]["model"] == model_a].set_index("listing_row").sort_index()
        b = runs[run_b][runs[run_b]["model"] == model_b].set_index("listing_row").sort_index()
        if a.empty or b.empty:
            continue
        if not a.index.equals(b.index):
            raise ValueError(f"Cannot pair {run_a}/{model_a} with {run_b}/{model_b}: listings differ.")
        result = cluster_bootstrap_mae_difference(
            a["abs_error_usd"].to_numpy(), b["abs_error_usd"].to_numpy(), a[NEIGHBORHOOD], n_boot=n_boot, seed=seed
        )
        excludes_zero = result["ci_low_usd"] > 0 or result["ci_high_usd"] < 0
        rows.append({
            "run_a": run_a, "model_a": model_a, "run_b": run_b, "model_b": model_b,
            **result,
            "ci_excludes_zero": bool(excludes_zero),
        })
    return pd.DataFrame(rows)


def write_tables(tables: dict[str, pd.DataFrame], output_dir: str | Path) -> None:
    """Write each table to ``<output_dir>/<name>.csv`` rounded to cents."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.round(2).to_csv(out / f"{name}.csv", index=False)
