"""SQLite database: the cleaned listings, census tracts and model predictions.

The pipeline rebuilds the database from the raw files on every run:

1. ``create_database``  - fresh file with the schema in ``sql/schema.sql``
2. ``load_listings``    - boroughs, neighborhoods and every unique listing
3. ``load_census``      - tracts, ACS values and each priced listing's tract
4. ``listing_census_features`` - the census model features, read back with a SQL join
5. ``load_predictions`` - out-of-fold predictions of every model and feature set
6. ``run_queries``      - the analysis queries in ``sql/queries.sql``
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import BOROUGH, NEIGHBORHOOD, ROOM_TYPE, _price_status_frame
from .features import TARGET, parse_price

SQL_DIR = Path(__file__).with_name("sql")
SCHEMA_FILE = SQL_DIR / "schema.sql"
QUERIES_FILE = SQL_DIR / "queries.sql"

# Queries that need census tables or census predictions to be meaningful.
CENSUS_QUERIES = {"feature_set_comparison", "price_and_error_by_tract_income_quintile"}
# Queries used inside the pipeline rather than written out as result tables.
INTERNAL_QUERIES = {"listing_census_features"}


def create_database(path: str | Path) -> sqlite3.Connection:
    """Create an empty database at ``path`` (replacing any old file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA_FILE.read_text())
    return connection


def _nullable(series: pd.Series) -> list:
    """Python values with pandas missing values turned into SQL NULL."""
    return [None if pd.isna(value) else value for value in series.astype(object)]


def load_listings(connection: sqlite3.Connection, raw: pd.DataFrame, frame: pd.DataFrame) -> None:
    """Insert boroughs, neighborhoods and every unique listing in the snapshot.

    ``frame`` is the model frame from ``features.build_model_frame``. Its rows
    are the priced listings in snapshot order, so the i-th priced listing gets
    ``model_row = i``; prices are checked to make sure the two line up.
    """
    listings = _price_status_frame(raw).reset_index(drop=True)
    listings[NEIGHBORHOOD] = (
        listings[NEIGHBORHOOD].astype("string").replace({"": pd.NA}).fillna("(missing)")
        if NEIGHBORHOOD in listings else "(missing)"
    )
    listings["price_usd"] = parse_price(listings["price"]).where(listings["has_valid_price"])

    priced = listings.index[listings["has_valid_price"]]
    if len(priced) != len(frame) or not np.allclose(
        listings.loc[priced, "price_usd"].to_numpy(float), frame[TARGET].to_numpy(float)
    ):
        raise ValueError("Priced listings do not line up with the model frame.")
    listings["model_row"] = pd.Series(pd.NA, index=listings.index, dtype="Int64")
    listings.loc[priced, "model_row"] = np.arange(len(frame))

    from .census import NYC_COUNTIES

    fips_by_borough = {name: fips for fips, name in NYC_COUNTIES.items()}
    boroughs = sorted(listings[BOROUGH].unique())
    connection.executemany(
        "INSERT INTO boroughs (name, county_fips) VALUES (?, ?)",
        [(name, fips_by_borough.get(name)) for name in boroughs],
    )
    # Boroughs with census tracts but no listings still need a row.
    connection.executemany(
        "INSERT OR IGNORE INTO boroughs (name, county_fips) VALUES (?, ?)",
        [(name, fips) for fips, name in NYC_COUNTIES.items()],
    )
    borough_id = dict(connection.execute("SELECT name, borough_id FROM boroughs"))

    pairs = listings[[NEIGHBORHOOD, BOROUGH]].drop_duplicates().sort_values([BOROUGH, NEIGHBORHOOD])
    connection.executemany(
        "INSERT INTO neighborhoods (name, borough_id) VALUES (?, ?)",
        [(name, borough_id[borough]) for name, borough in pairs.itertuples(index=False)],
    )
    neighborhood_id = {
        (name, borough): nid
        for nid, name, borough in connection.execute(
            "SELECT n.neighborhood_id, n.name, b.name FROM neighborhoods n JOIN boroughs b USING (borough_id)"
        )
    }

    def column(name: str) -> list:
        if name not in listings:
            return [None] * len(listings)
        return _nullable(pd.to_numeric(listings[name], errors="coerce"))

    rows = zip(
        pd.to_numeric(listings["id"]).astype("int64").tolist(),
        [neighborhood_id[key] for key in zip(listings[NEIGHBORHOOD], listings[BOROUGH])],
        listings[ROOM_TYPE].astype(str).tolist(),
        _nullable(listings["property_type"]) if "property_type" in listings else [None] * len(listings),
        column("accommodates"), column("bedrooms"), column("beds"), column("bathrooms"),
        column("amenities_count"), column("latitude"), column("longitude"),
        column("price_usd"),
        listings["has_valid_price"].astype(int).tolist(),
        column("availability_365"), column("number_of_reviews_ltm"),
        _nullable(listings["model_row"]),
    )
    connection.executemany(
        """INSERT INTO listings (
               listing_id, neighborhood_id, room_type, property_type, accommodates, bedrooms, beds,
               bathrooms, amenities_count, latitude, longitude, price_usd, has_valid_price,
               availability_365, number_of_reviews_ltm, model_row)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    connection.commit()


def load_census(connection: sqlite3.Connection, census_dir: str | Path, census_frame: pd.DataFrame) -> None:
    """Insert tracts and ACS values, and record each priced listing's tract.

    ``census_frame`` is the output of ``census.add_census_features`` (same rows
    and order as the model frame).
    """
    from .census import NYC_COUNTIES, load_acs, load_tracts

    tracts = load_tracts(census_dir)
    acs = load_acs(census_dir)
    borough_id = dict(connection.execute("SELECT county_fips, borough_id FROM boroughs"))
    connection.executemany(
        "INSERT INTO tracts (geoid, borough_id, land_km2) VALUES (?, ?, ?)",
        [
            (str(geoid), borough_id[county], float(aland) / 1e6)
            for geoid, county, aland in tracts[["GEOID", "COUNTYFP", "ALAND"]].itertuples(index=False)
            if county in NYC_COUNTIES
        ],
    )
    known = {geoid for (geoid,) in connection.execute("SELECT geoid FROM tracts")}
    acs = acs.assign(GEOID=acs["GEOID"].astype(str))
    acs = acs[acs["GEOID"].isin(known)]
    connection.executemany(
        """INSERT INTO tract_census (geoid, median_income, median_rent, population, income_topcoded, rent_topcoded)
           VALUES (?, ?, ?, ?, ?, ?)""",
        zip(
            acs["GEOID"].tolist(),
            _nullable(acs["tract_median_income"]),
            _nullable(acs["tract_median_rent"]),
            _nullable(acs["tract_population"]),
            acs["tract_median_income_topcoded"].astype(bool).astype(int).tolist(),
            acs["tract_median_rent_topcoded"].astype(bool).astype(int).tolist(),
        ),
    )
    connection.executemany(
        """UPDATE listings SET tract_geoid = ?, tract_match = ?, tract_boundary_distance_m = ?
           WHERE model_row = ?""",
        zip(
            [None if pd.isna(g) else str(g) for g in census_frame["tract_geoid"]],
            census_frame["tract_match"].astype(str).tolist(),
            _nullable(census_frame["tract_boundary_distance_m"]),
            range(len(census_frame)),
        ),
    )
    connection.commit()


def read_queries(path: str | Path = QUERIES_FILE) -> dict[str, str]:
    """Named queries from a SQL file: each starts with a ``-- name: x`` line."""
    parts = re.split(r"^-- name:\s*(\w+)\s*$", Path(path).read_text(), flags=re.MULTILINE)
    return {name: sql.strip() for name, sql in zip(parts[1::2], parts[2::2])}


def query(connection: sqlite3.Connection, name: str) -> pd.DataFrame:
    return pd.read_sql_query(read_queries()[name], connection)


def listing_census_features(connection: sqlite3.Connection, n_rows: int) -> pd.DataFrame:
    """The four tract features for each priced listing, in model-frame order."""
    features = query(connection, "listing_census_features")
    if features["model_row"].tolist() != list(range(n_rows)):
        raise ValueError("Census features from the database do not cover every model row.")
    return features.drop(columns="model_row").astype(float)


def load_predictions(connection: sqlite3.Connection, runs: dict[str, pd.DataFrame]) -> None:
    """Insert out-of-fold predictions; ``runs`` maps feature set to ``evaluate`` predictions."""
    listing_id = dict(connection.execute("SELECT model_row, listing_id FROM listings WHERE model_row IS NOT NULL"))
    for feature_set, predictions in runs.items():
        connection.executemany(
            """INSERT INTO predictions (feature_set, model, listing_id, fold, predicted_usd, actual_usd)
               VALUES (?, ?, ?, ?, ?, ?)""",
            zip(
                [feature_set] * len(predictions),
                predictions["model"].astype(str).tolist(),
                [listing_id[int(row)] for row in predictions["listing_row"]],
                predictions["fold"].astype(int).tolist(),
                predictions["predicted_usd"].astype(float).tolist(),
                predictions["actual_usd"].astype(float).tolist(),
            ),
        )
    connection.commit()


def run_queries(connection: sqlite3.Connection, with_census: bool = True) -> dict[str, pd.DataFrame]:
    """Run the analysis queries; returns tables named ``sql_<query name>``."""
    skip = INTERNAL_QUERIES | (set() if with_census else CENSUS_QUERIES)
    return {
        f"sql_{name}": pd.read_sql_query(sql, connection)
        for name, sql in read_queries().items()
        if name not in skip
    }
