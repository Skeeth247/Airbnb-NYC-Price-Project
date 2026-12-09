"""Create the project's first exploratory charts."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import read_listings
from .features import (
    NUMERIC_FEATURES,
    TARGET,
    _amenity_count,
    _parse_bathrooms,
    build_model_frame,
    parse_price,
)


def missing_share(series: pd.Series) -> float:
    """Return the share of blank values in a column."""
    text = series.astype("string").str.strip()
    blank = series.isna() | text.eq("").fillna(False)
    return float(blank.mean() * 100)


def correlation_study(frame: pd.DataFrame, columns: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Correlations of log price with the numeric listing (and census) features.

    Spearman rank correlation is the main measure: prices are heavily skewed
    and many relationships are monotone but not linear. Because ranks do not
    change under a log transform, Spearman with log price equals Spearman with
    price. Pearson correlation with log price is reported beside it. Each pair
    uses the rows where both values are present.

    Returns ``correlation_matrix`` (Spearman, every pair, ``log_price`` first)
    and ``correlation_with_log_price`` (one row per feature, sorted by |rho|).
    These are associations, not effects: room type and location are not in
    the table and drive many of these numbers.
    """
    columns = [c for c in (columns or NUMERIC_FEATURES) if c in frame.columns]
    data = frame[columns].apply(pd.to_numeric, errors="coerce")
    data.insert(0, "log_price", np.log(frame[TARGET].astype(float)))
    matrix = data.corr(method="spearman")
    rows = []
    for column in columns:
        pair = data[["log_price", column]].dropna()
        rows.append({
            "feature": column,
            "spearman_rho": float(pair.corr(method="spearman").iloc[0, 1]),
            "pearson_r_log_price": float(pair.corr(method="pearson").iloc[0, 1]),
            "n_listings": int(len(pair)),
            "pct_missing": float(100 * data[column].isna().mean()),
        })
    table = pd.DataFrame(rows)
    table = table.reindex(table["spearman_rho"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return {"correlation_matrix": matrix.rename_axis("variable").reset_index(), "correlation_with_log_price": table}


def create_charts(listings_path: str, output_dir: str) -> None:
    raw = read_listings(listings_path)
    frame, _ = build_model_frame(raw)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    prices = frame[TARGET]

    # 1. Price distribution. A log x-axis makes the long right tail visible.
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.logspace(np.log10(prices.min()), np.log10(prices.max()), 50)
    ax.hist(prices, bins=bins, color="#3973ac", edgecolor="white")
    ax.set_xscale("log")
    ax.set_title("NYC Airbnb Asking Prices per Night")
    ax.set_xlabel("Price per night (USD, log scale)")
    ax.set_ylabel("Number of listings")
    fig.tight_layout()
    fig.savefig(out / "price_distribution.png", dpi=160)
    plt.close(fig)

    # 2–3. Median prices by borough and room type.
    for column, title, filename, xlabel in [
        (
            "neighbourhood_group_cleansed",
            "Median Asking Price by Borough",
            "price_by_borough.png",
            "Borough",
        ),
        (
            "room_type",
            "Median Asking Price by Room Type",
            "price_by_room_type.png",
            "Room type",
        ),
    ]:
        stats = (
            frame.groupby(column, dropna=False)[TARGET]
            .agg(["median", "count"])
            .sort_values("median")
        )
        labels = [str(value) if pd.notna(value) else "Unknown"
                  for value in stats.index]

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(labels, stats["median"], color="#4c956c")
        ax.bar_label(
            bars,
            labels=[f"n={count:,}" for count in stats["count"]],
            padding=3,
            fontsize=9,
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Median price per night (USD)")
        ax.set_ylim(0, float(stats["median"].max()) * 1.2)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)

    # 4. Missingness across the target and model features, before price filtering.
    missing = {}

    price = parse_price(raw["price"])
    invalid_price = price.isna() | ~np.isfinite(price) | (price <= 0)
    missing["Price"] = float(invalid_price.mean() * 100)

    text_columns = {
        "Borough": "neighbourhood_group_cleansed",
        "Neighborhood": "neighbourhood_cleansed",
        "Room type": "room_type",
        "Property type": "property_type",
    }
    for label, column in text_columns.items():
        if column in raw:
            missing[label] = missing_share(raw[column])
        else:
            missing[label] = 100.0

    numeric_columns = {
        "Accommodates": "accommodates",
        "Bedrooms": "bedrooms",
        "Beds": "beds",
        "Latitude": "latitude",
        "Longitude": "longitude",
    }
    for label, column in numeric_columns.items():
        if column in raw:
            converted = pd.to_numeric(raw[column], errors="coerce")
            missing[label] = float(converted.isna().mean() * 100)
        else:
            missing[label] = 100.0

    missing["Bathrooms"] = float(_parse_bathrooms(raw).isna().mean() * 100)

    if "amenities" in raw:
        amenity_counts = raw["amenities"].map(_amenity_count)
        missing["Amenity count"] = float(amenity_counts.isna().mean() * 100)
    else:
        missing["Amenity count"] = 100.0

    missing_series = pd.Series(missing).sort_values()

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(missing_series.index, missing_series.values, color="#d17a22")
    ax.set_xlim(0, 100)
    ax.set_title("Missing or Invalid Values in the NYC Listings Snapshot")
    ax.set_xlabel("Listings with missing/invalid value (%)")
    fig.tight_layout()
    fig.savefig(out / "feature_missingness.png", dpi=160)
    plt.close(fig)

    print(f"Saved four charts to: {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listings", required=True)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    create_charts(args.listings, args.output_dir)


if __name__ == "__main__":
    main()