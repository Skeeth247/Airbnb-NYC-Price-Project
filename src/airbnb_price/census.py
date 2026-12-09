"""Census tract context: 2024 ACS 5-year estimates joined to listings by location.

Sources (U.S. Census Bureau, no API key needed):
  * ACS 5-year 2020-2024 table-based summary files, tables B19013 (median
    household income), B25064 (median gross rent) and B01003 (total population).
  * 2024 TIGER/Line census tract boundaries for New York State.

Each listing is placed in the tract that contains its coordinates. Inside
Airbnb shifts coordinates by up to ~150 m for privacy, so a listing that lands
just outside every tract (for example on a shoreline) is assigned the nearest
tract within ``MAX_NEAREST_METERS``; anything farther stays unmatched.

The census values describe areas, not hosts or guests, and they are
attached to listings only as context features.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ACS_YEAR = 2024
TIGER_YEAR = 2024
STATE_FIPS = "36"
# NYC's five counties, keyed by county FIPS code.
NYC_COUNTIES = {
    "005": "Bronx",
    "047": "Brooklyn",
    "061": "Manhattan",
    "081": "Queens",
    "085": "Staten Island",
}

ACS_BASE_URL = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/"
    f"{ACS_YEAR}/table-based-SF/data/5YRData"
)
TIGER_URL = (
    f"https://www2.census.gov/geo/tiger/TIGER{TIGER_YEAR}/TRACT/"
    f"tl_{TIGER_YEAR}_{STATE_FIPS}_tract.zip"
)

# ACS table -> (estimate column in the file, feature name in the model frame).
ACS_TABLES = {
    "b19013": ("B19013_E001", "tract_median_income"),
    "b25064": ("B25064_E001", "tract_median_rent"),
    "b01003": ("B01003_E001", "tract_population"),
}

CENSUS_FEATURES = [
    "tract_median_income",
    "tract_median_rent",
    "tract_population",
    "tract_pop_density_per_km2",
]

# ACS reports top-coded medians as these values ("250,000+" and "3,500+").
TOPCODES = {"tract_median_income": 250_001, "tract_median_rent": 3_501}

MAX_NEAREST_METERS = 200.0
# UTM zone 18N: metric coordinates for New York City.
METRIC_CRS = "EPSG:32618"

# Small NYC-only files built from the national downloads; these are committed.
ACS_CACHE = "nyc_tract_acs2024.csv"
TRACTS_CACHE = "nyc_tracts_2024.gpkg"


def _acs_filename(table: str) -> str:
    return f"acsdt5y{ACS_YEAR}-{table}.dat"


def download_census(census_dir: str | Path) -> None:
    """Download any missing ACS tables and the tract boundaries."""
    out = Path(census_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = {_acs_filename(t): f"{ACS_BASE_URL}/{_acs_filename(t)}" for t in ACS_TABLES}
    targets[Path(TIGER_URL).name] = TIGER_URL
    for name, url in targets.items():
        path = out / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)


def _is_nyc_tract(geoid: pd.Series) -> pd.Series:
    return geoid.str.len().eq(11) & geoid.str[:2].eq(STATE_FIPS) & geoid.str[2:5].isin(NYC_COUNTIES)


def read_acs_table(path: str | Path, estimate_column: str, name: str) -> pd.DataFrame:
    """Read one pipe-delimited ACS summary file and keep NYC census tracts.

    Negative values are Census Bureau annotation codes (for example
    -666666666 = estimate not available), so they become missing.
    """
    table = pd.read_csv(path, sep="|", dtype={"GEO_ID": "string"}, usecols=["GEO_ID", estimate_column])
    tracts = table[table["GEO_ID"].str.startswith("1400000US")].copy()
    tracts["GEOID"] = tracts["GEO_ID"].str.replace("1400000US", "", regex=False)
    tracts = tracts[_is_nyc_tract(tracts["GEOID"])]
    values = pd.to_numeric(tracts[estimate_column], errors="coerce")
    tracts[name] = values.where(values >= 0)
    return tracts[["GEOID", name]].reset_index(drop=True)


def load_acs(census_dir: str | Path) -> pd.DataFrame:
    """One row per NYC tract with income, rent, population and top-code flags."""
    census_dir = Path(census_dir)
    cache = census_dir / ACS_CACHE
    if cache.exists():
        return pd.read_csv(cache, dtype={"GEOID": "string"})

    acs = None
    for table, (column, name) in ACS_TABLES.items():
        part = read_acs_table(census_dir / _acs_filename(table), column, name)
        acs = part if acs is None else acs.merge(part, on="GEOID", how="outer")
    for name, code in TOPCODES.items():
        acs[f"{name}_topcoded"] = acs[name].eq(code)
    acs = acs.sort_values("GEOID").reset_index(drop=True)
    acs.to_csv(cache, index=False)
    return acs


def load_tracts(census_dir: str | Path):
    """NYC tract polygons (GEOID, land area) from TIGER/Line."""
    import geopandas as gpd

    census_dir = Path(census_dir)
    cache = census_dir / TRACTS_CACHE
    if cache.exists():
        return gpd.read_file(cache)

    tracts = gpd.read_file(census_dir / Path(TIGER_URL).name)
    tracts = tracts[tracts["COUNTYFP"].isin(NYC_COUNTIES)]
    tracts = tracts[["GEOID", "COUNTYFP", "ALAND", "geometry"]].reset_index(drop=True)
    tracts.to_file(cache, driver="GPKG")
    return tracts


def match_listings_to_tracts(
    latitude: pd.Series,
    longitude: pd.Series,
    tracts,
    max_nearest_meters: float = MAX_NEAREST_METERS,
) -> pd.DataFrame:
    """Return GEOID and match method for each listing, in the input order.

    ``tract_match`` is ``within`` (inside a tract), ``nearest`` (outside every
    tract but within ``max_nearest_meters`` of one), or ``unmatched``.
    """
    import geopandas as gpd

    points = gpd.GeoDataFrame(
        {"row": np.arange(len(latitude))},
        geometry=gpd.points_from_xy(np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)),
        crs="EPSG:4326",
    )
    valid = points.geometry.is_valid & ~points.geometry.is_empty & points.geometry.x.notna() & points.geometry.y.notna()
    result = pd.DataFrame({"GEOID": pd.Series(pd.NA, index=points.index, dtype="string"), "tract_match": "unmatched"})

    metric_points = points[valid].to_crs(METRIC_CRS)
    metric_tracts = tracts[["GEOID", "geometry"]].to_crs(METRIC_CRS)

    within = gpd.sjoin(metric_points, metric_tracts, how="left", predicate="within")
    # A point on a shared boundary can match two tracts; keep the first.
    within = within[~within.index.duplicated(keep="first")]
    inside = within["GEOID"].notna()
    result.loc[within.index[inside], "GEOID"] = within.loc[inside, "GEOID"].astype("string")
    result.loc[within.index[inside], "tract_match"] = "within"

    outside = metric_points.loc[within.index[~inside]]
    if len(outside):
        nearest = gpd.sjoin_nearest(outside, metric_tracts, how="left", max_distance=max_nearest_meters)
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        found = nearest["GEOID"].notna()
        result.loc[nearest.index[found], "GEOID"] = nearest.loc[found, "GEOID"].astype("string")
        result.loc[nearest.index[found], "tract_match"] = "nearest"

    return result.reset_index(drop=True)


def tract_context(acs: pd.DataFrame, tracts) -> pd.DataFrame:
    """ACS values plus land area and population density, one row per tract."""
    land_km2 = tracts["ALAND"].astype(float) / 1e6
    area = pd.DataFrame({"GEOID": tracts["GEOID"].astype("string"), "land_km2": land_km2})
    context = acs.assign(GEOID=acs["GEOID"].astype("string")).merge(area, on="GEOID", how="left")
    context["tract_pop_density_per_km2"] = (
        context["tract_population"] / context["land_km2"].where(context["land_km2"] > 0)
    )
    return context


def add_census_features(frame: pd.DataFrame, census_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """Attach tract features to each listing; rows and order are unchanged.

    Returns the augmented frame and a match summary for the report.
    """
    acs = load_acs(census_dir)
    tracts = load_tracts(census_dir)
    context = tract_context(acs, tracts)

    matches = match_listings_to_tracts(frame["latitude"], frame["longitude"], tracts)
    joined = matches.merge(context, on="GEOID", how="left")
    assert len(joined) == len(frame), "tract join must keep one row per listing"

    out = frame.reset_index(drop=True).copy()
    out["tract_geoid"] = joined["GEOID"].to_numpy()
    out["tract_match"] = joined["tract_match"].to_numpy()
    for column in CENSUS_FEATURES + [f"{n}_topcoded" for n in TOPCODES]:
        out[column] = joined[column].to_numpy()
    out["tract_boundary_distance_m"] = boundary_distances(
        out["latitude"], out["longitude"], out["tract_geoid"], tracts
    )

    n = len(out)
    counts = out["tract_match"].value_counts()
    summary = {
        "acs_vintage": f"ACS 5-year {ACS_YEAR - 4}-{ACS_YEAR}",
        "tiger_vintage": f"TIGER/Line {TIGER_YEAR}",
        "nyc_tracts": int(len(tracts)),
        "listings": int(n),
        "matched_within_tract": int(counts.get("within", 0)),
        "matched_nearest_tract": int(counts.get("nearest", 0)),
        "unmatched": int(counts.get("unmatched", 0)),
        "match_rate_pct": round(100 * (n - counts.get("unmatched", 0)) / n, 2) if n else 0.0,
        "distinct_tracts_with_listings": int(out["tract_geoid"].nunique()),
        "listings_missing_income": int(out["tract_median_income"].isna().sum()),
        "listings_missing_rent": int(out["tract_median_rent"].isna().sum()),
        "listings_income_topcoded": int(out["tract_median_income_topcoded"].eq(True).sum()),
        "listings_rent_topcoded": int(out["tract_median_rent_topcoded"].eq(True).sum()),
        "tracts_missing_income": int(acs["tract_median_income"].isna().sum()),
        "tracts_missing_rent": int(acs["tract_median_rent"].isna().sum()),
    }
    distance = out["tract_boundary_distance_m"]
    summary["median_distance_to_tract_boundary_m"] = round(float(distance.median()), 1)
    for meters in (50, 100, 150):
        summary[f"pct_within_{meters}m_of_tract_boundary"] = round(100 * float((distance < meters).mean()), 1)
    return out, summary


# ---------------------------------------------------------------------------
# Verifying the tract matches
# ---------------------------------------------------------------------------

def boundary_distances(latitude, longitude, geoids, tracts) -> np.ndarray:
    """Metres from each listing to the edge of its own assigned tract (NaN if unmatched)."""
    import geopandas as gpd

    points = gpd.GeoSeries(
        gpd.points_from_xy(np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)),
        crs="EPSG:4326",
    ).to_crs(METRIC_CRS)
    edges = tracts.to_crs(METRIC_CRS).set_index(tracts["GEOID"].astype("string")).geometry.boundary
    geoids = pd.Series(geoids, dtype="string").reset_index(drop=True)
    has_tract = geoids.notna().to_numpy()
    distances = np.full(len(geoids), np.nan)
    own_edges = gpd.GeoSeries(edges.reindex(geoids[has_tract]).to_numpy(), crs=METRIC_CRS)
    distances[has_tract] = points[has_tract].reset_index(drop=True).distance(own_edges).to_numpy()
    return distances


def shift_sensitivity(
    census_frame: pd.DataFrame,
    census_dir: str | Path,
    repetitions: int = 20,
    max_shift_m: float = 150.0,
    seed: int = 439,
) -> pd.DataFrame:
    """How much tract assignments depend on Inside Airbnb's location shift.

    Inside Airbnb moves each published point by up to ~150 m, so a listing's
    true location lies somewhere within that radius of the published one. Each
    repetition moves every listing to a random point in that disc (uniform by
    area), re-matches it, and records how often the tract changes and how much
    the tract's income and rent change. One row per repetition.
    """
    import geopandas as gpd

    tracts = load_tracts(census_dir)
    context = tract_context(load_acs(census_dir), tracts).set_index("GEOID")
    base = census_frame.reset_index(drop=True)
    base_income = base["tract_median_income"].to_numpy(dtype=float)
    base_rent = base["tract_median_rent"].to_numpy(dtype=float)
    points = gpd.GeoSeries(
        gpd.points_from_xy(base["longitude"].astype(float), base["latitude"].astype(float)), crs="EPSG:4326"
    ).to_crs(METRIC_CRS)

    rng = np.random.default_rng(seed)
    rows = []
    for repetition in range(1, repetitions + 1):
        moved = _random_shift(points, rng, max_shift_m)
        matched = match_listings_to_tracts(pd.Series(moved.y), pd.Series(moved.x), tracts)
        changed = (matched["GEOID"] != base["tract_geoid"]).fillna(True).to_numpy()
        income = context["tract_median_income"].reindex(matched["GEOID"]).to_numpy(dtype=float)
        rent = context["tract_median_rent"].reindex(matched["GEOID"]).to_numpy(dtype=float)
        income_change = np.abs(income - base_income)[changed]
        rent_change = np.abs(rent - base_rent)[changed]
        rows.append(
            {
                "repetition": repetition,
                "pct_listings_changed_tract": 100 * changed.mean(),
                "median_income_change_if_changed_usd": float(np.nanmedian(income_change)) if changed.any() else 0.0,
                "median_rent_change_if_changed_usd": float(np.nanmedian(rent_change)) if changed.any() else 0.0,
                "median_income_change_if_changed_pct": float(np.nanmedian(100 * income_change / base_income[changed])) if changed.any() else 0.0,
                "median_rent_change_if_changed_pct": float(np.nanmedian(100 * rent_change / base_rent[changed])) if changed.any() else 0.0,
                "pct_listings_unmatched_after_shift": 100 * float((matched["tract_match"] == "unmatched").mean()),
            }
        )
    return pd.DataFrame(rows)


def _random_shift(points, rng: np.random.Generator, max_shift_m: float):
    """Move each metric point to a random spot within ``max_shift_m`` (uniform by area); returns WGS84."""
    import geopandas as gpd

    radius = max_shift_m * np.sqrt(rng.uniform(0, 1, len(points)))
    angle = rng.uniform(0, 2 * np.pi, len(points))
    return gpd.GeoSeries(
        gpd.points_from_xy(points.x + radius * np.cos(angle), points.y + radius * np.sin(angle)), crs=METRIC_CRS
    ).to_crs("EPSG:4326")


# ---------------------------------------------------------------------------
# Buffer-averaged features: smoothing over the location shift
# ---------------------------------------------------------------------------

BUFFER_RADIUS_M = 150.0
BUFFER_FEATURES = [
    "buffer_median_income",
    "buffer_median_rent",
    "buffer_population",
    "buffer_pop_density_per_km2",
]


def buffer_averages(latitude, longitude, tracts, context: pd.DataFrame, radius_m: float = BUFFER_RADIUS_M) -> pd.DataFrame:
    """Census values for the circle of ``radius_m`` around each listing, in input order.

    Because Inside Airbnb moves each point by up to ~150 m, the listing could
    be anywhere in that circle. Instead of the single tract under the point,
    each tract overlapping the circle contributes in proportion to its share
    of the circle's area:

    * income, rent and density: overlap-area-weighted mean over tracts that
      have a value (tracts without an estimate are left out and the weights
      renormalised);
    * population: estimated residents inside the circle, assuming people are
      spread evenly within each tract (tract population x share of the tract
      that falls in the circle).

    Rows whose circle touches no tract get NaN.
    """
    import geopandas as gpd

    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    circles = gpd.GeoDataFrame(
        {"row": np.arange(len(lat))}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326"
    ).to_crs(METRIC_CRS)
    circles = circles[circles.geometry.is_valid & ~circles.geometry.is_empty]
    circles["geometry"] = circles.geometry.buffer(radius_m)

    shapes = tracts[["GEOID", "geometry"]].to_crs(METRIC_CRS)
    shapes = shapes.assign(GEOID=shapes["GEOID"].astype("string"), tract_area_m2=shapes.geometry.area)
    values = context.assign(GEOID=context["GEOID"].astype("string"))[
        ["GEOID", "tract_median_income", "tract_median_rent", "tract_population", "tract_pop_density_per_km2"]
    ]
    shapes = shapes.merge(values, on="GEOID", how="left")

    pieces = gpd.overlay(circles, shapes, how="intersection", keep_geom_type=True)
    pieces["overlap_m2"] = pieces.geometry.area
    pieces = pd.DataFrame(pieces.drop(columns="geometry"))

    out = pd.DataFrame(index=pd.RangeIndex(len(lat)), columns=BUFFER_FEATURES, dtype=float)
    for source, target in [
        ("tract_median_income", "buffer_median_income"),
        ("tract_median_rent", "buffer_median_rent"),
        ("tract_pop_density_per_km2", "buffer_pop_density_per_km2"),
    ]:
        known = pieces[pieces[source].notna()]
        weighted = (known[source] * known["overlap_m2"]).groupby(known["row"]).sum()
        weight = known.groupby("row")["overlap_m2"].sum()
        out.loc[weighted.index, target] = (weighted / weight).to_numpy()
    known = pieces[pieces["tract_population"].notna()]
    residents = (known["tract_population"] * known["overlap_m2"] / known["tract_area_m2"]).groupby(known["row"]).sum()
    out.loc[residents.index, "buffer_population"] = residents.to_numpy()
    return out


def add_buffer_features(census_frame: pd.DataFrame, census_dir: str | Path, radius_m: float = BUFFER_RADIUS_M) -> pd.DataFrame:
    """Return ``census_frame`` with the buffer-averaged columns added; rows and order unchanged."""
    tracts = load_tracts(census_dir)
    context = tract_context(load_acs(census_dir), tracts)
    out = census_frame.reset_index(drop=True).copy()
    buffered = buffer_averages(out["latitude"], out["longitude"], tracts, context, radius_m)
    for column in BUFFER_FEATURES:
        out[column] = buffered[column].to_numpy()
    return out


def buffer_shift_stability(
    buffer_frame: pd.DataFrame,
    census_dir: str | Path,
    repetitions: int = 20,
    max_shift_m: float = 150.0,
    radius_m: float = BUFFER_RADIUS_M,
    seed: int = 439,
) -> pd.DataFrame:
    """Do buffer averages move less than single-tract values when points are shifted?

    Each repetition shifts every listing within ``max_shift_m`` (as in
    ``shift_sensitivity``), recomputes both the single-tract value and the
    buffer average, and reports the mean absolute percent change in income
    and rent across all listings for each method. One row per repetition.
    """
    import geopandas as gpd

    tracts = load_tracts(census_dir)
    context = tract_context(load_acs(census_dir), tracts)
    by_geoid = context.set_index("GEOID")
    base = buffer_frame.reset_index(drop=True)
    points = gpd.GeoSeries(
        gpd.points_from_xy(base["longitude"].astype(float), base["latitude"].astype(float)), crs="EPSG:4326"
    ).to_crs(METRIC_CRS)

    def mean_abs_pct_change(before: np.ndarray, after: np.ndarray) -> float:
        valid = np.isfinite(before) & np.isfinite(after) & (before > 0)
        return float(np.mean(100 * np.abs(after[valid] - before[valid]) / before[valid]))

    rng = np.random.default_rng(seed)
    rows = []
    for repetition in range(1, repetitions + 1):
        moved = _random_shift(points, rng, max_shift_m)
        matched = match_listings_to_tracts(pd.Series(moved.y), pd.Series(moved.x), tracts)
        buffered = buffer_averages(moved.y, moved.x, tracts, context, radius_m)
        row = {"repetition": repetition}
        for measure in ["income", "rent"]:
            tract_before = base[f"tract_median_{measure}"].to_numpy(dtype=float)
            tract_after = by_geoid[f"tract_median_{measure}"].reindex(matched["GEOID"]).to_numpy(dtype=float)
            buffer_before = base[f"buffer_median_{measure}"].to_numpy(dtype=float)
            buffer_after = buffered[f"buffer_median_{measure}"].to_numpy(dtype=float)
            row[f"single_tract_mean_abs_{measure}_change_pct"] = mean_abs_pct_change(tract_before, tract_after)
            row[f"buffer_mean_abs_{measure}_change_pct"] = mean_abs_pct_change(buffer_before, buffer_after)
        rows.append(row)
    return pd.DataFrame(rows)


GEOCODER_URL = (
    "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
    "?x={lon}&y={lat}&benchmark=Public_AR_Current&vintage=Current_Current&layers=Census%20Tracts&format=html"
)
MAP_URL = "https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=18/{lat}/{lon}"


def verification_sample(census_frame: pd.DataFrame, n: int = 20, seed: int = 439) -> pd.DataFrame:
    """Random listings to check by hand against the Census Bureau's own geocoder.

    Open ``census_geocoder_link`` for each row: the page names the census tract
    at those coordinates. Its GEOID should equal ``assigned_tract_geoid``
    (state 36 + county + 6-digit tract). Record the result in ``verified``.
    """
    sample = census_frame.reset_index(drop=True).sample(n=min(n, len(census_frame)), random_state=seed)
    table = pd.DataFrame(
        {
            "listing_row": sample.index,
            "borough": sample["neighbourhood_group_cleansed"].to_numpy(),
            "neighborhood": sample["neighbourhood_cleansed"].to_numpy(),
            "latitude": sample["latitude"].round(6).to_numpy(),
            "longitude": sample["longitude"].round(6).to_numpy(),
            "assigned_tract_geoid": sample["tract_geoid"].to_numpy(),
            "tract_match": sample["tract_match"].to_numpy(),
            "distance_to_tract_boundary_m": sample["tract_boundary_distance_m"].round(1).to_numpy(),
        }
    )
    table["census_geocoder_link"] = [GEOCODER_URL.format(lat=a, lon=o) for a, o in zip(table["latitude"], table["longitude"])]
    table["map_link"] = [MAP_URL.format(lat=a, lon=o) for a, o in zip(table["latitude"], table["longitude"])]
    table["verified"] = ""  # fill in yes / no after checking
    return table.sort_values("listing_row").reset_index(drop=True)
