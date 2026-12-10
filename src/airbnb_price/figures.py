"""Report figures built from the CSV tables in the output directory.

Every figure reads the saved tables, so the charts always match the numbers.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical slots (validated reference palette) plus neutral inks.
FOCUS = "#257de0"  # random forest / with census
CONTRAST = "#f47230"  # second series where two must be told apart
NEUTRAL = "#b3b3b3"  # baseline / reference series
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

MODEL_LABELS = {
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Gradient boosting",
    "linear_regression": "Linear regression",
    "neighborhood_median_fallback": "Neighborhood median",
    "city_median_baseline": "City median",
}


def _style(ax, xlabel: str) -> None:
    ax.set_xlabel(xlabel, color=MUTED)
    ax.tick_params(colors=TEXT, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _paired_bars(ax, labels, focus_values, ref_values, focus_label, ref_label, value_fmt="${:,.0f}", label_ref=False):
    """Horizontal bar pairs: focus series on top, reference series below."""
    y = range(len(labels))
    height = 0.38
    ax.barh([i - height / 2 for i in y], focus_values, height=height, color=FOCUS, label=focus_label)
    ax.barh([i + height / 2 for i in y], ref_values, height=height, color=NEUTRAL, label=ref_label)
    for i, value in zip(y, focus_values):
        ax.text(value, i - height / 2, " " + value_fmt.format(value), va="center", fontsize=8, color=TEXT)
    if label_ref:
        for i, value in zip(y, ref_values):
            ax.text(value, i + height / 2, " " + value_fmt.format(value), va="center", fontsize=8, color=MUTED)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()


def plot_errors_by_group(borough: pd.DataFrame, room_type: pd.DataFrame, path: str | Path) -> Path:
    """MAE by borough and by room type: random forest vs city-median baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, table, column, title in [
        (axes[0], borough, "neighbourhood_group_cleansed", "By borough"),
        (axes[1], room_type, "room_type", "By room type"),
    ]:
        wide = table.pivot(index=column, columns="model", values="mae_usd")
        counts = table.groupby(column)["n_listings"].first()
        wide = wide.sort_values("random_forest", ascending=False)
        labels = [f"{name}  (n={counts[name]:,})" for name in wide.index]
        _paired_bars(ax, labels, wide["random_forest"], wide["city_median_baseline"], "Random forest", "City-median baseline")
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        _style(ax, "Mean absolute error (USD per night)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle(
        "Held-out-neighborhood error is highest for Manhattan and hotel rooms",
        x=0.01, ha="left", fontsize=12, color=TEXT, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_neighborhood_errors(
    neighborhoods: pd.DataFrame, path: str | Path, n: int = 10, min_listings: int = 30
) -> Path:
    """Random forest MAE for the n worst and n best held-out neighborhoods."""
    rf = neighborhoods[(neighborhoods["model"] == "random_forest") & (neighborhoods["n_listings"] >= min_listings)]
    rf = rf.sort_values("mae_usd", ascending=False)
    worst, best = rf.head(n), rf.tail(n)
    picked = pd.concat([worst, best])
    labels = [
        f"{row.neighbourhood_cleansed} ({row.neighbourhood_group_cleansed}, n={row.n_listings})"
        for row in picked.itertuples()
    ]
    colors = [CONTRAST] * len(worst) + [FOCUS] * len(best)

    fig, ax = plt.subplots(figsize=(9, 0.32 * len(picked) + 1.4))
    ax.barh(range(len(picked)), picked["mae_usd"], color=colors, height=0.7)
    for i, value in enumerate(picked["mae_usd"]):
        ax.text(value, i, f" ${value:,.0f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(picked)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.axhline(len(worst) - 0.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(ax.get_xlim()[1], len(worst) / 2 - 0.5, f"{n} highest error", ha="right", va="center", fontsize=9, color=CONTRAST)
    ax.text(ax.get_xlim()[1], len(worst) + len(best) / 2 - 0.5, f"{n} lowest error", ha="right", va="center", fontsize=9, color=FOCUS)
    _style(ax, "Random forest mean absolute error (USD per night)")
    ax.set_title(
        f"Held-out neighborhoods with at least {min_listings} listings",
        loc="left", fontsize=12, color=TEXT, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_missing_price(borough: pd.DataFrame, numeric: pd.DataFrame, path: str | Path) -> Path:
    """Who lacks a price: share by borough, availability and amenities."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.4, 1, 1]})

    by = borough.sort_values("pct_without_price", ascending=True)
    axes[0].barh(by["neighbourhood_group_cleansed"], by["pct_without_price"], color=FOCUS, height=0.6)
    for i, value in enumerate(by["pct_without_price"]):
        axes[0].text(value, i, f" {value:.0f}%", va="center", fontsize=8, color=TEXT)
    axes[0].set_title("Listings without a price, by borough", loc="left", fontsize=10, color=TEXT)
    _style(axes[0], "Percent of listings")

    numeric = numeric.set_index("variable")
    for ax, variable, title, unit in [
        (axes[1], "availability_365", "Median days available per year", "Days"),
        (axes[2], "amenities_count", "Median amenities listed", "Amenities"),
    ]:
        if variable not in numeric.index:
            ax.set_visible(False)
            continue
        values = [numeric.loc[variable, "with_price_median"], numeric.loc[variable, "without_price_median"]]
        ax.barh(["With price", "Without price"], values, color=[FOCUS, NEUTRAL], height=0.6)
        for i, value in enumerate(values):
            ax.text(value, i, f" {value:,.0f}", va="center", fontsize=8, color=TEXT)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        _style(ax, unit)

    fig.suptitle(
        "Listings without a price look largely inactive",
        x=0.01, ha="left", fontsize=12, color=TEXT, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_census_comparison(comparison: pd.DataFrame, path: str | Path) -> Path:
    """MAE of each learned model with and without census tract features."""
    primary = comparison[
        (comparison["evaluation_scenario"] == "primary_all_prices")
        & comparison["model"].isin(["random_forest", "hist_gradient_boosting", "linear_regression"])
    ].sort_values("mean_mae_usd_listing_only")
    labels = [MODEL_LABELS[m] for m in primary["model"]]

    fig, ax = plt.subplots(figsize=(8, 3.2))
    _paired_bars(
        ax, labels, primary["mean_mae_usd_with_census"], primary["mean_mae_usd_listing_only"],
        "Listing + census features", "Listing features only", label_ref=True,
    )
    _style(ax, "Mean absolute error across the same 5 folds, all prices (USD per night)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=9)
    ax.set_title(
        "Census tract features help linear regression, not the tree models",
        loc="left", fontsize=12, color=TEXT, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, path)


FEATURE_LABELS = {
    "neighbourhood_group_cleansed": "Borough",
    "neighbourhood_cleansed": "Neighborhood",
    "room_type": "Room type",
    "property_type": "Property type",
    "accommodates": "Guests accommodated",
    "bedrooms": "Bedrooms",
    "beds": "Beds",
    "bathrooms": "Bathrooms",
    "amenities_count": "Amenity count",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "tract_median_income": "Tract median income",
    "tract_median_rent": "Tract median rent",
    "tract_population": "Tract population",
    "tract_pop_density_per_km2": "Tract population density",
    "buffer_median_income": "Median income (150 m buffer)",
    "buffer_median_rent": "Median rent (150 m buffer)",
    "buffer_population": "Population (150 m buffer)",
    "buffer_pop_density_per_km2": "Population density (150 m buffer)",
}


def plot_feature_importance(importance: pd.DataFrame, path: str | Path) -> Path:
    """Permutation importance (MAE increase when a feature is shuffled), with fold spread."""
    table = importance.sort_values("mean_mae_increase_usd", ascending=False)
    labels = [FEATURE_LABELS.get(f, f) for f in table["feature"]]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(table) + 1.3))
    y = range(len(table))
    ax.barh(list(y), table["mean_mae_increase_usd"], color=FOCUS, height=0.65)
    ax.errorbar(
        table["mean_mae_increase_usd"], list(y), xerr=table["sd_across_folds_usd"].fillna(0),
        fmt="none", ecolor=MUTED, elinewidth=1, capsize=2,
    )
    spread = table["sd_across_folds_usd"].fillna(0)
    for i, (value, sd) in enumerate(zip(table["mean_mae_increase_usd"], spread)):
        ax.text(max(value + sd, 0), i, f"  +${value:,.1f}", va="center", ha="left", fontsize=8, color=TEXT)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, linewidth=0.8)
    _style(ax, "Increase in held-out MAE when the feature is shuffled (USD per night)")
    ax.set_title(
        "What the random forest relies on in unseen neighborhoods",
        loc="left", fontsize=12, color=TEXT, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_correlation_heatmap(matrix: pd.DataFrame, path: str | Path) -> Path:
    """Spearman correlation heatmap; ``log_price`` is the first row and column."""
    import numpy as np

    table = matrix.set_index("variable")
    labels = ["Log price" if v == "log_price" else FEATURE_LABELS.get(v, v) for v in table.index]
    values = table.to_numpy(dtype=float)
    size = 0.55 * len(labels) + 2.5
    fig, ax = plt.subplots(figsize=(size + 1.2, size))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(values[i, j]) > 0.6 else TEXT)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Spearman rank correlation", color=MUTED)
    ax.set_title("Correlation of log price with listing and census features", loc="left",
                 fontsize=12, color=TEXT, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_census_methods(methods: pd.DataFrame, path: str | Path) -> Path:
    """MAE per learned model for three feature sets: listing only, single tract, 150 m buffer."""
    primary = methods[
        (methods["evaluation_scenario"] == "primary_all_prices")
        & methods["model"].isin(["random_forest", "hist_gradient_boosting", "linear_regression"])
    ].sort_values("mae_usd_listing_only")
    series = [
        ("mae_usd_listing_only", NEUTRAL, "Listing features only"),
        ("mae_usd_single_tract", CONTRAST, "+ census (single tract)"),
        ("mae_usd_buffer", FOCUS, "+ census (150 m buffer average)"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    height = 0.26
    y = list(range(len(primary)))
    for k, (column, color, label) in enumerate(series):
        offsets = [i + (k - 1) * height for i in y]
        ax.barh(offsets, primary[column], height=height, color=color, label=label)
        for i, value in zip(offsets, primary[column]):
            ax.text(value, i, f" ${value:,.2f}", va="center", fontsize=7.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_LABELS[m] for m in primary["model"]])
    ax.invert_yaxis()
    _style(ax, "Mean absolute error across the same 5 folds, all prices (USD per night)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8.5)
    ax.set_title(
        "Averaging census values over the 150 m privacy circle barely changes error",
        loc="left", fontsize=12, color=TEXT, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_bias_by_quintile(by_actual: pd.DataFrame, by_predicted: pd.DataFrame, path: str | Path) -> Path:
    """Mean signed error by price quintile: by real price and by predicted price."""
    models = [("random_forest", FOCUS, "Random forest"), ("neighborhood_median_fallback", NEUTRAL, "Neighborhood median")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=False)
    for ax, table, title, xlabel in [
        (axes[0], by_actual, "Binned by actual price", "Actual price quintile"),
        (axes[1], by_predicted, "Binned by predicted price (calibration)", "Predicted price quintile"),
    ]:
        width = 0.38
        for offset, (model, color, label) in zip([-width / 2, width / 2], models):
            rows = table[table["model"] == model].sort_values("price_quintile")
            ax.bar(rows["price_quintile"] + offset, rows["mean_error_usd"], width=width, color=color, label=label)
            if model == "random_forest":
                for q, value in zip(rows["price_quintile"], rows["mean_error_usd"]):
                    ax.text(q + offset, value, f"{value:+,.0f}", ha="center",
                            va="bottom" if value >= 0 else "top", fontsize=7, color=TEXT)
        rf = table[table["model"] == "random_forest"].sort_values("price_quintile")
        ax.set_xticks(list(rf["price_quintile"]))
        ax.set_xticklabels([f"Q{int(q)}\n${lo:,.0f}-{hi:,.0f}" for q, lo, hi in zip(rf["price_quintile"], rf["bin_min_usd"], rf["bin_max_usd"])], fontsize=7)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylabel("Mean predicted - actual (USD)", color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT, labelsize=8, length=0)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    fig.suptitle(
        "Top-quintile underpricing is mostly regression to the mean: binned by its own prediction, the forest is within $30",
        x=0.01, ha="left", fontsize=12, color=TEXT, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_predicted_vs_actual(predictions: pd.DataFrame, path: str | Path) -> Path:
    """Held-out random forest predictions against actual prices, log-log."""
    import numpy as np

    actual = predictions["actual_usd"].to_numpy(float)
    predicted = np.clip(predictions["predicted_usd"].to_numpy(float), 1, None)
    mae = float(np.mean(np.abs(predictions["predicted_usd"] - predictions["actual_usd"])))
    under = float(np.mean(predicted < actual)) * 100

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(actual, predicted, s=4, alpha=0.18, color=FOCUS, linewidths=0, rasterized=True)
    low, high = 10, max(actual.max(), predicted.max()) * 1.2
    ax.plot([low, high], [low, high], linestyle="--", color=TEXT, linewidth=1, label="Prediction = actual")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    ticks = [10, 30, 100, 300, 1000, 3000, 10000, 30000]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Actual asking price per night (log scale)", color=MUTED)
    ax.set_ylabel("Predicted price per night (log scale)", color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8, length=0)
    ax.text(0.03, 0.97, f"{len(actual):,} held-out listings\nMAE ${mae:,.2f} (pooled)\n{under:.0f}% predicted below actual",
            transform=ax.transAxes, va="top", fontsize=8, color=TEXT)
    ax.text(0.97, 0.06, "below the line: underpriced", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.08), frameon=False, fontsize=8)
    ax.set_title("Random forest in unseen neighborhoods: expensive listings fall below the line",
                 loc="left", fontsize=10, color=TEXT, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_figures(output_dir: str | Path) -> list[Path]:
    """Create every figure whose input tables exist in ``output_dir``."""
    out = Path(output_dir)

    def table(name: str) -> pd.DataFrame | None:
        path = out / f"{name}.csv"
        return pd.read_csv(path) if path.exists() else None

    made: list[Path] = []
    borough, room = table("errors_by_borough"), table("errors_by_room_type")
    if borough is not None and room is not None:
        made.append(plot_errors_by_group(borough, room, out / "errors_by_group.png"))
    neighborhoods = table("errors_by_neighborhood")
    if neighborhoods is not None:
        made.append(plot_neighborhood_errors(neighborhoods, out / "errors_by_neighborhood.png"))
    missing_borough, missing_numeric = table("missing_price_by_borough"), table("missing_price_numeric")
    if missing_borough is not None and missing_numeric is not None:
        made.append(plot_missing_price(missing_borough, missing_numeric, out / "missing_price_comparison.png"))
    comparison = table("census_comparison")
    if comparison is not None:
        made.append(plot_census_comparison(comparison, out / "census_comparison.png"))
    correlations = table("correlation_matrix")
    if correlations is not None:
        made.append(plot_correlation_heatmap(correlations, out / "correlation_heatmap.png"))
    methods = table("census_method_comparison")
    if methods is not None:
        made.append(plot_census_methods(methods, out / "census_method_comparison.png"))
    by_actual, by_predicted = table("errors_by_actual_price_quintile"), table("errors_by_predicted_price_quintile")
    if by_actual is not None and by_predicted is not None:
        made.append(plot_bias_by_quintile(by_actual, by_predicted, out / "bias_by_price_quintile.png"))
    importance = table("feature_importance")
    if importance is not None:
        made.append(plot_feature_importance(importance, out / "feature_importance.png"))
    rf_predictions = table("sql_random_forest_predictions")
    if rf_predictions is not None:
        made.append(plot_predicted_vs_actual(rf_predictions, out / "predicted_vs_actual.png"))
    return made
