"""Unit tests for price parsing, feature building and the leakage allow-list."""
import numpy as np
import pandas as pd

from airbnb_price.features import (
    FEATURES,
    TARGET,
    _amenity_count,
    _parse_bathrooms,
    build_model_frame,
    parse_price,
)


def test_parse_price_handles_dollars_commas_and_blanks():
    parsed = parse_price(pd.Series(["$1,250.50", "$80.00", "", None, "abc"]))
    assert parsed.iloc[0] == 1250.50
    assert parsed.iloc[1] == 80.0
    assert parsed.iloc[2:].isna().all()


def test_amenity_count_list_and_missing():
    assert _amenity_count('["Wifi", "Kitchen", "TV"]') == 3
    assert _amenity_count("[]") == 0
    assert np.isnan(_amenity_count(np.nan))


def test_bathrooms_fall_back_to_text_when_numeric_missing():
    df = pd.DataFrame({"bathrooms": [np.nan, 2.0], "bathrooms_text": ["1.5 baths", "3 baths"]})
    result = _parse_bathrooms(df)
    assert result.tolist() == [1.5, 2.0]  # numeric value wins when present


def test_build_model_frame_cleaning_counts(tiny_raw):
    frame, summary = build_model_frame(tiny_raw)
    assert summary["rows_in_source"] == 6
    assert summary["duplicate_listing_ids_removed"] == 1
    assert summary["blank_price_values"] == 1
    assert summary["nonpositive_prices_removed"] == 1
    # IDs 1, 2 and 5 survive: 3 rows with valid positive prices.
    assert summary["rows_with_valid_positive_price"] == 3
    assert len(frame) == 3
    assert sorted(frame[TARGET].tolist()) == [80.0, 100.0, 1250.50]
    assert (frame[TARGET] > 0).all()


def test_build_model_frame_keeps_only_allowed_columns(tiny_raw):
    frame, _ = build_model_frame(tiny_raw)
    assert list(frame.columns) == FEATURES + [TARGET]
    for leaky in ["review_scores_rating", "host_id", "number_of_reviews", "availability_365", "id", "price"]:
        assert leaky not in frame.columns
    assert len(FEATURES) == 11
