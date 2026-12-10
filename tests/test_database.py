"""Tests for the SQLite database: schema, loading, census join and queries."""
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

from airbnb_price import cli, database
from airbnb_price.data import read_listings
from airbnb_price.features import build_model_frame
from conftest import REAL_LISTINGS


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["airbnb_price", *map(str, args)])
    cli.main()


def test_queries_file_has_every_named_query():
    names = set(database.read_queries())
    assert {"listing_census_features", "table_row_counts", "missing_price_by_borough", "errors_by_borough",
            "errors_by_room_type", "worst_neighborhoods_by_borough", "feature_set_comparison",
            "price_and_error_by_tract_income_quintile"} <= names


def test_load_listings_links_model_rows_and_enforces_foreign_keys(tmp_path, synthetic_raw):
    frame, _ = build_model_frame(synthetic_raw)
    db = database.create_database(tmp_path / "test.db")
    database.load_listings(db, synthetic_raw, frame)

    n_listings, n_priced, n_model_rows = db.execute(
        "SELECT COUNT(*), SUM(has_valid_price), COUNT(model_row) FROM listings"
    ).fetchone()
    assert (n_listings, n_priced, n_model_rows) == (320, 300, 300)
    assert db.execute("SELECT COUNT(*) FROM neighborhoods").fetchone()[0] == 10
    # model_row i holds the i-th row of the model frame.
    prices = [p for (p,) in db.execute("SELECT price_usd FROM listings WHERE model_row IS NOT NULL ORDER BY model_row")]
    np.testing.assert_allclose(prices, frame["price_usd_per_night"].to_numpy(float))

    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO listings (listing_id, neighborhood_id, room_type, has_valid_price) VALUES (999, 9999, 'x', 0)")
    with pytest.raises(sqlite3.IntegrityError):  # a price without the valid-price flag
        db.execute("INSERT INTO listings (listing_id, neighborhood_id, room_type, price_usd, has_valid_price) VALUES (998, 1, 'x', 50, 0)")


def test_load_listings_rejects_a_frame_that_does_not_line_up(tmp_path, synthetic_raw):
    frame, _ = build_model_frame(synthetic_raw)
    db = database.create_database(tmp_path / "test.db")
    with pytest.raises(ValueError, match="line up"):
        database.load_listings(db, synthetic_raw, frame.iloc[1:])


def test_pipeline_builds_database_and_sql_matches_pandas(tmp_path, monkeypatch, synthetic_listings_file):
    out = tmp_path / "out"
    run(monkeypatch, "--listings", synthetic_listings_file, "--output-dir", out, "--skip-census")

    assert (out / "airbnb_nyc.db").exists()
    counts = pd.read_csv(out / "sql_table_row_counts.csv").set_index("table_name")["n_rows"]
    assert counts["listings"] == 320
    assert counts["predictions"] == 300 * 5  # listing-only run, five models
    assert not (out / "sql_feature_set_comparison.csv").exists()  # needs census runs

    missing = pd.read_csv(out / "sql_missing_price_by_borough.csv")
    assert missing["n_without_price"].sum() == 20 and missing["n_with_price"].sum() == 300

    # The SQL error breakdown reproduces the pandas one.
    sql = pd.read_csv(out / "sql_errors_by_borough.csv").set_index(["borough", "model"])["mae_usd"]
    pandas = pd.read_csv(out / "errors_by_borough.csv").set_index(["neighbourhood_group_cleansed", "model"])["mae_usd"]
    pandas.index.names = ["borough", "model"]
    pd.testing.assert_series_equal(sql.sort_index(), pandas.round(2).sort_index(), check_names=False)

    worst = pd.read_csv(out / "sql_worst_neighborhoods_by_borough.csv")
    assert (worst["rank_in_borough"] <= 3).all() and (worst["n_listings"] >= 10).all()


def test_census_features_from_sql_equal_in_memory_join(tmp_path, synthetic_raw):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from airbnb_price.census import ACS_CACHE, CENSUS_FEATURES, TRACTS_CACHE, add_census_features

    # Two tracts covering the synthetic listings' coordinates, one in each borough.
    gpd.GeoDataFrame(
        {"GEOID": ["36061000100", "36081000200"], "COUNTYFP": ["061", "081"], "ALAND": [4_000_000, 0]},
        geometry=[box(-73.96, 40.69, -73.89, 40.75), box(-74.01, 40.74, -73.95, 40.80)],
        crs="EPSG:4326",
    ).to_file(tmp_path / TRACTS_CACHE, driver="GPKG")
    pd.DataFrame({
        "GEOID": ["36061000100", "36081000200"],
        "tract_median_income": [120000.0, np.nan],
        "tract_median_rent": [2500.0, 1800.0],
        "tract_population": [5000.0, 3000.0],
        "tract_median_income_topcoded": [False, False],
        "tract_median_rent_topcoded": [False, False],
    }).to_csv(tmp_path / ACS_CACHE, index=False)

    frame, _ = build_model_frame(synthetic_raw)
    census_frame, _ = add_census_features(frame, tmp_path)
    db = database.create_database(tmp_path / "test.db")
    database.load_listings(db, synthetic_raw, frame)
    database.load_census(db, tmp_path, census_frame)
    from_db = database.listing_census_features(db, len(frame))

    assert list(from_db.columns) == CENSUS_FEATURES
    np.testing.assert_array_equal(from_db.to_numpy(), census_frame[CENSUS_FEATURES].astype(float).to_numpy())
    # Zero land area gives NULL density in SQL, matching NaN in pandas.
    assert from_db["tract_pop_density_per_km2"].isna().any()


@pytest.mark.skipif(not REAL_LISTINGS.exists(), reason="raw snapshot not present")
def test_real_snapshot_counts(tmp_path):
    raw = read_listings(REAL_LISTINGS)
    frame, _ = build_model_frame(raw)
    db = database.create_database(tmp_path / "real.db")
    database.load_listings(db, raw, frame)
    assert db.execute("SELECT COUNT(*), SUM(has_valid_price), COUNT(model_row) FROM listings").fetchone() == (29918, 19406, 19406)
    assert db.execute("SELECT COUNT(*) FROM neighborhoods").fetchone()[0] == 223
    missing = database.query(db, "missing_price_by_borough")
    assert missing["n_without_price"].sum() == 10512
