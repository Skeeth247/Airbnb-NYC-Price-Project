"""Target definition and leakage-safe, explicitly allowed predictors."""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd


TARGET = "price_usd_per_night"

CATEGORICAL_FEATURES = [
    "neighbourhood_group_cleansed",
    "neighbourhood_cleansed",
    "room_type",
    "property_type",
]

NUMERIC_FEATURES = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "amenities_count",
    "latitude",
    "longitude",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Intentionally excluded: price-derived values, identifiers, reviews, availability,
# host fields, booking/calendar outcomes, and free text with uncertain timing.


def parse_price(series: pd.Series) -> pd.Series:
    """Parse dollar-formatted listing prices into numeric USD values."""
    cleaned = (
        series.astype("string")
        .str.replace(r"[$,]", "", regex=True)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _amenity_count(value: object) -> float:
    """Count amenities stored as a list or comma-separated text."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return np.nan

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return float(len(parsed))
    except (ValueError, SyntaxError):
        pass

    # Fallback for JSON-like or comma-separated strings.
    return float(
        len([item for item in text.strip("{}").split(",") if item.strip()])
    )


def _parse_bathrooms(df: pd.DataFrame) -> pd.Series:
    """Use numeric bathrooms when present; otherwise parse bathrooms_text."""
    if "bathrooms" in df:
        numeric_bathrooms = pd.to_numeric(df["bathrooms"], errors="coerce")
    else:
        numeric_bathrooms = pd.Series(np.nan, index=df.index, dtype="float64")

    if "bathrooms_text" in df:
        text_bathrooms = pd.to_numeric(
            df["bathrooms_text"]
            .astype("string")
            .str.extract(r"^\s*(\d+(?:\.\d+)?)")[0],
            errors="coerce",
        )
        # Use bathrooms_text wherever the numeric field is missing.
        numeric_bathrooms = numeric_bathrooms.fillna(text_bathrooms)

    return numeric_bathrooms


def build_model_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Create one row per listing with the target and allowed model features."""
    df = raw.copy()

    if "id" not in df.columns:
        raise ValueError("Listings file must contain an 'id' column.")
    if "price" not in df.columns:
        raise ValueError("Listings file must contain the Inside Airbnb 'price' column.")

    rows_in_source = len(df)

    # Keep one row per listing.
    df = df.drop_duplicates(subset="id", keep="first")
    duplicates_removed = rows_in_source - len(df)

    # Parse prices and distinguish blank values from nonblank parse failures.
    raw_price = df["price"].astype("string").str.strip()
    blank_price = raw_price.isna() | raw_price.eq("").fillna(False)
    parsed_price = parse_price(df["price"])

    missing_price_values = int(blank_price.sum())
    unparseable_price_values = int((~blank_price & parsed_price.isna()).sum())
    missing_or_unparseable_prices = int(parsed_price.isna().sum())
    nonpositive_prices = int(
        (parsed_price.notna() & (parsed_price <= 0)).sum()
    )

    df[TARGET] = parsed_price
    valid_price = (
        df[TARGET].notna()
        & np.isfinite(df[TARGET])
        & (df[TARGET] > 0)
    )
    df = df.loc[valid_price].copy()

    # Prepare categorical fields.
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = df[col].astype("string").replace({"": pd.NA})

    # Prepare numeric listing fields.
    for col in ["accommodates", "bedrooms", "beds", "latitude", "longitude"]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Use the numeric bathroom field when available and fill its gaps from text.
    df["bathrooms"] = _parse_bathrooms(df)

    # Convert the amenities list into a numeric count.
    if "amenities" in df.columns:
        df["amenities_count"] = df["amenities"].map(_amenity_count)
    else:
        df["amenities_count"] = np.nan

    # Pass only the explicit allow-list to the models.
    frame = df[FEATURES + [TARGET]].reset_index(drop=True)

    summary = {
        "rows_in_source": int(rows_in_source),
        "duplicate_listing_ids_removed": int(duplicates_removed),
        "blank_price_values": missing_price_values,
        "unparseable_nonblank_price_values": unparseable_price_values,
        "missing_or_unparseable_prices_removed": missing_or_unparseable_prices,
        "nonpositive_prices_removed": nonpositive_prices,
        "rows_with_valid_positive_price": int(len(frame)),
        "features_used": int(len(FEATURES)),
    }

    return frame, summary