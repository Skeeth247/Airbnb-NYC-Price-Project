-- SQLite schema for the NYC Airbnb price project.
-- Built from scratch on every pipeline run by airbnb_price.database.

PRAGMA foreign_keys = ON;

-- The five NYC boroughs, with the county FIPS code that links them to census tracts.
CREATE TABLE boroughs (
    borough_id   INTEGER PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    county_fips  TEXT UNIQUE
);

-- Inside Airbnb neighborhoods (the groups held out in cross-validation).
CREATE TABLE neighborhoods (
    neighborhood_id  INTEGER PRIMARY KEY,
    name             TEXT NOT NULL,
    borough_id       INTEGER NOT NULL REFERENCES boroughs (borough_id),
    UNIQUE (name, borough_id)
);

-- 2024 TIGER/Line census tracts in NYC.
CREATE TABLE tracts (
    geoid       TEXT PRIMARY KEY,
    borough_id  INTEGER NOT NULL REFERENCES boroughs (borough_id),
    land_km2    REAL NOT NULL CHECK (land_km2 >= 0)
);

-- ACS 2020-2024 5-year estimates, one row per tract. NULL = no estimate.
CREATE TABLE tract_census (
    geoid              TEXT PRIMARY KEY REFERENCES tracts (geoid),
    median_income      REAL,
    median_rent        REAL,
    population         REAL,
    income_topcoded    INTEGER NOT NULL CHECK (income_topcoded IN (0, 1)),
    rent_topcoded      INTEGER NOT NULL CHECK (rent_topcoded IN (0, 1))
);

-- Every unique listing in the snapshot, priced or not.
-- model_row is the listing's row in the model frame (NULL for unpriced listings);
-- the tract columns are filled for priced listings by the census step.
CREATE TABLE listings (
    listing_id                 INTEGER PRIMARY KEY,
    neighborhood_id            INTEGER NOT NULL REFERENCES neighborhoods (neighborhood_id),
    room_type                  TEXT NOT NULL,
    property_type              TEXT,
    accommodates               REAL,
    bedrooms                   REAL,
    beds                       REAL,
    bathrooms                  REAL,
    amenities_count            REAL,
    latitude                   REAL,
    longitude                  REAL,
    price_usd                  REAL CHECK (price_usd IS NULL OR price_usd > 0),
    has_valid_price            INTEGER NOT NULL CHECK (has_valid_price IN (0, 1)),
    availability_365           REAL,
    number_of_reviews_ltm      REAL,
    model_row                  INTEGER UNIQUE,
    tract_geoid                TEXT REFERENCES tracts (geoid),
    tract_match                TEXT CHECK (tract_match IN ('within', 'nearest', 'unmatched')),
    tract_boundary_distance_m  REAL,
    CHECK ((has_valid_price = 1) = (price_usd IS NOT NULL)),
    CHECK (model_row IS NULL OR has_valid_price = 1)
);

-- Out-of-fold predictions: one row per feature set, model and held-out listing.
CREATE TABLE predictions (
    feature_set    TEXT NOT NULL CHECK (feature_set IN ('listing_only', 'single_tract', 'buffer')),
    model          TEXT NOT NULL,
    listing_id     INTEGER NOT NULL REFERENCES listings (listing_id),
    fold           INTEGER NOT NULL CHECK (fold >= 1),
    predicted_usd  REAL NOT NULL,
    actual_usd     REAL NOT NULL CHECK (actual_usd > 0),
    PRIMARY KEY (feature_set, model, listing_id)
);

CREATE INDEX idx_neighborhoods_borough ON neighborhoods (borough_id);
CREATE INDEX idx_tracts_borough ON tracts (borough_id);
CREATE INDEX idx_listings_neighborhood ON listings (neighborhood_id);
CREATE INDEX idx_listings_tract ON listings (tract_geoid);
CREATE INDEX idx_predictions_listing ON predictions (listing_id);
