"""Shared test data: a tiny synthetic listings file with known answers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_LISTINGS = PROJECT_ROOT / "data" / "raw" / "nyc_listings_2026-09-14.gz"


@pytest.fixture
def tiny_raw() -> pd.DataFrame:
    """Six rows in the Inside Airbnb format, including one duplicate ID,
    one blank price and one zero price."""
    return pd.DataFrame(
        {
            "id": [1, 2, 2, 3, 4, 5],
            "price": ["$100.00", "$1,250.50", "$1,250.50", "", "$0.00", "$80.00"],
            "neighbourhood_group_cleansed": ["Brooklyn", "Manhattan", "Manhattan", "Queens", "Bronx", "Brooklyn"],
            "neighbourhood_cleansed": ["Bushwick", "SoHo", "SoHo", "Astoria", "Fordham", "Bushwick"],
            "room_type": ["Private room", "Entire home/apt", "Entire home/apt", "Private room", "Shared room", "Private room"],
            "property_type": ["Room", "Loft", "Loft", "Room", "Room", "Room"],
            "accommodates": [2, 4, 4, 1, 1, 2],
            "bedrooms": [1, 2, 2, 1, np.nan, 1],
            "beds": [1, 2, 2, 1, 1, 1],
            "bathrooms": [np.nan, 2.0, 2.0, 1.0, 1.0, 1.0],
            "bathrooms_text": ["1.5 baths", "2 baths", "2 baths", "1 bath", "1 shared bath", "1 bath"],
            "amenities": ['["Wifi", "Kitchen"]', '["Wifi", "TV", "Heating"]', '["Wifi", "TV", "Heating"]', "[]", '["Wifi"]', '["Wifi", "Kitchen", "TV"]'],
            "latitude": [40.70, 40.72, 40.72, 40.76, 40.86, 40.70],
            "longitude": [-73.92, -74.00, -74.00, -73.92, -73.89, -73.92],
            "availability_365": [200, 300, 300, 0, 10, 250],
            "number_of_reviews": [10, 50, 50, 0, 1, 5],
            # Fields the models must never see (leakage policy).
            "review_scores_rating": [4.9, 4.7, 4.7, np.nan, 4.0, 5.0],
            "host_id": [11, 22, 22, 33, 44, 11],
        }
    )


@pytest.fixture
def synthetic_frame() -> pd.DataFrame:
    """A cleaned model frame big enough to run 5-fold grouped validation:
    10 neighborhoods in 2 boroughs, 30 listings each, price driven by size."""
    rng = np.random.default_rng(0)
    rows = []
    for n in range(10):
        borough = "Manhattan" if n < 5 else "Queens"
        for _ in range(30):
            accommodates = int(rng.integers(1, 7))
            room = "Entire home/apt" if accommodates > 2 else "Private room"
            price = 50 + 40 * accommodates + (100 if borough == "Manhattan" else 0)
            rows.append(
                {
                    "neighbourhood_group_cleansed": borough,
                    "neighbourhood_cleansed": f"Hood{n}",
                    "room_type": room,
                    "property_type": "Apartment",
                    "accommodates": accommodates,
                    "bedrooms": max(1, accommodates // 2),
                    "beds": accommodates,
                    "bathrooms": 1.0,
                    "amenities_count": float(rng.integers(5, 40)),
                    "latitude": 40.7 + n * 0.01,
                    "longitude": -73.9 - n * 0.01,
                    "price_usd_per_night": price + rng.normal(0, 10),
                }
            )
    frame = pd.DataFrame(rows)
    for column in ["neighbourhood_group_cleansed", "neighbourhood_cleansed", "room_type", "property_type"]:
        frame[column] = frame[column].astype("string")
    return frame


@pytest.fixture
def synthetic_raw(synthetic_frame) -> pd.DataFrame:
    """The synthetic frame in raw Inside Airbnb form, plus 20 unpriced listings."""
    raw = synthetic_frame.rename(columns={"price_usd_per_night": "price"}).copy()
    raw["price"] = raw["price"].map(lambda v: f"${v:,.2f}")
    raw["amenities"] = raw.pop("amenities_count").map(lambda n: str(["Wifi"] * int(n)))
    raw["availability_365"] = 200
    raw["number_of_reviews"] = 10
    unpriced = raw.head(20).copy()
    unpriced["price"] = ""
    unpriced["availability_365"] = 0
    raw = pd.concat([raw, unpriced], ignore_index=True)
    raw.insert(0, "id", range(1, len(raw) + 1))
    return raw


@pytest.fixture
def synthetic_listings_file(tmp_path, synthetic_raw) -> Path:
    path = tmp_path / "listings.csv.gz"
    synthetic_raw.to_csv(path, index=False, compression="gzip")
    return path
