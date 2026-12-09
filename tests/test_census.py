"""Unit and regression tests for census tract integration."""
import numpy as np
import pandas as pd
import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402

from airbnb_price.census import (  # noqa: E402
    ACS_CACHE,
    CENSUS_FEATURES,
    TRACTS_CACHE,
    add_census_features,
    load_acs,
    match_listings_to_tracts,
    read_acs_table,
)
from conftest import PROJECT_ROOT  # noqa: E402

CENSUS_DIR = PROJECT_ROOT / "data" / "raw" / "census"


# ---------------------------------------------------------------------------
# Unit tests on hand-made files and squares
# ---------------------------------------------------------------------------

def _write_dat(path, column, rows):
    lines = [f"GEO_ID|{column}|{column.replace('_E', '_M')}"]
    lines += [f"{geo}|{value}|1" for geo, value in rows]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def acs_dir(tmp_path):
    """Tiny ACS files: national row, a county, 2 NYC tracts, an upstate tract, an NJ tract."""
    geos = ["0100000US", "0500000US36061", "1400000US36061000100", "1400000US36047000200",
            "1400000US36001000300", "1400000US34017000400"]
    _write_dat(tmp_path / "acsdt5y2024-b19013.dat", "B19013_E001",
               zip(geos, [80000, 99999, 250001, -666666666, 55000, 70000]))
    _write_dat(tmp_path / "acsdt5y2024-b25064.dat", "B25064_E001",
               zip(geos, [1500, 2000, 3501, 1800, 900, 1400]))
    _write_dat(tmp_path / "acsdt5y2024-b01003.dat", "B01003_E001",
               zip(geos, [3e8, 1.6e6, 4000, 2500, 3000, 5000]))
    return tmp_path


def test_read_acs_table_keeps_nyc_tracts_and_blanks_codes(acs_dir):
    table = read_acs_table(acs_dir / "acsdt5y2024-b19013.dat", "B19013_E001", "income")
    assert sorted(table["GEOID"]) == ["36047000200", "36061000100"]  # no upstate, NJ, county, nation
    values = table.set_index("GEOID")["income"]
    assert values["36061000100"] == 250001
    assert np.isnan(values["36047000200"])  # -666666666 = not available


def test_load_acs_merges_tables_flags_topcodes_and_caches(acs_dir):
    acs = load_acs(acs_dir).set_index("GEOID")
    assert list(acs.index) == ["36047000200", "36061000100"]
    assert acs.loc["36061000100", "tract_median_rent"] == 3501
    assert acs.loc["36061000100", "tract_population"] == 4000
    assert bool(acs.loc["36061000100", "tract_median_income_topcoded"])
    assert bool(acs.loc["36061000100", "tract_median_rent_topcoded"])
    assert not bool(acs.loc["36047000200", "tract_median_rent_topcoded"])
    # Second call reads the small NYC cache, even without the national files.
    assert (acs_dir / ACS_CACHE).exists()
    for f in acs_dir.glob("*.dat"):
        f.unlink()
    assert len(load_acs(acs_dir)) == 2


@pytest.fixture
def two_tracts():
    """Two adjacent ~1 km squares in lower Manhattan (WGS84)."""
    return gpd.GeoDataFrame(
        {"GEOID": ["36061000100", "36061000200"], "COUNTYFP": ["061", "061"], "ALAND": [2_000_000, 500_000]},
        geometry=[box(-74.01, 40.70, -74.00, 40.71), box(-74.00, 40.70, -73.99, 40.71)],
        crs="EPSG:4326",
    )


def test_match_within_nearest_and_unmatched_keep_input_order(two_tracts):
    lat = pd.Series([40.705, 40.705, 40.7106, 40.80, np.nan])
    lon = pd.Series([-73.995, -74.005, -74.005, -74.005, -74.0])
    #                in tract 2,  in tract 1, ~65 m north of tract 1, ~10 km away, no coordinates
    result = match_listings_to_tracts(lat, lon, two_tracts, max_nearest_meters=200)
    assert len(result) == 5
    assert result["GEOID"].tolist()[:3] == ["36061000200", "36061000100", "36061000100"]
    assert result["tract_match"].tolist() == ["within", "within", "nearest", "unmatched", "unmatched"]
    assert result["GEOID"].iloc[3:].isna().all()


def test_nearest_distance_limit_is_respected(two_tracts):
    result = match_listings_to_tracts(pd.Series([40.7106]), pd.Series([-74.005]), two_tracts, max_nearest_meters=10)
    assert result["tract_match"].iloc[0] == "unmatched"


def test_add_census_features_values_order_and_summary(tmp_path, two_tracts):
    pd.DataFrame(
        {
            "GEOID": ["36061000100", "36061000200"],
            "tract_median_income": [120000.0, np.nan],
            "tract_median_rent": [2500.0, 3501.0],
            "tract_population": [4000.0, 1000.0],
            "tract_median_income_topcoded": [False, False],
            "tract_median_rent_topcoded": [False, True],
        }
    ).to_csv(tmp_path / ACS_CACHE, index=False)
    two_tracts.to_file(tmp_path / TRACTS_CACHE, driver="GPKG")

    frame = pd.DataFrame({"latitude": [40.705, 40.705, 40.80], "longitude": [-73.995, -74.005, -74.005], "x": [1, 2, 3]})
    out, summary = add_census_features(frame, tmp_path)

    assert out["x"].tolist() == [1, 2, 3]  # rows and order unchanged
    assert out["tract_geoid"].tolist()[:2] == ["36061000200", "36061000100"]
    assert out.loc[1, "tract_median_income"] == 120000
    assert np.isnan(out.loc[0, "tract_median_income"])  # tract has no estimate
    assert out.loc[1, "tract_pop_density_per_km2"] == pytest.approx(4000 / 2.0)
    assert out.loc[0, "tract_pop_density_per_km2"] == pytest.approx(1000 / 0.5)
    assert out.loc[2, CENSUS_FEATURES].isna().all()  # unmatched listing
    assert summary["matched_within_tract"] == 2
    assert summary["unmatched"] == 1
    assert summary["match_rate_pct"] == pytest.approx(66.67)
    assert summary["listings_missing_income"] == 2
    assert summary["listings_rent_topcoded"] == 1


# ---------------------------------------------------------------------------
# Regression tests on the committed NYC census extracts and real listings
# ---------------------------------------------------------------------------

needs_census = pytest.mark.skipif(
    not (CENSUS_DIR / ACS_CACHE).exists() or not (CENSUS_DIR / TRACTS_CACHE).exists(),
    reason="NYC census extracts not present",
)


@needs_census
def test_real_acs_extract_counts():
    acs = load_acs(CENSUS_DIR)
    assert len(acs) == 2327
    assert acs["GEOID"].str[2:5].isin(["005", "047", "061", "081", "085"]).all()
    assert acs["tract_median_income"].isna().sum() == 128
    assert acs["tract_median_rent"].isna().sum() == 142
    assert acs["tract_median_rent_topcoded"].sum() == 94
    assert (acs[["tract_median_income", "tract_median_rent", "tract_population"]].dropna() >= 0).all().all()


@needs_census
def test_real_listings_match_tracts_in_their_own_borough():
    from airbnb_price.data import read_listings
    from airbnb_price.features import build_model_frame
    from conftest import REAL_LISTINGS

    if not REAL_LISTINGS.exists():
        pytest.skip("raw snapshot not present")
    frame, _ = build_model_frame(read_listings(REAL_LISTINGS))
    out, summary = add_census_features(frame, CENSUS_DIR)

    assert len(out) == 19_406
    assert summary["matched_within_tract"] == 19_404
    assert summary["matched_nearest_tract"] == 2
    assert summary["unmatched"] == 0
    assert summary["distinct_tracts_with_listings"] == 1_884
    county_to_borough = {"005": "Bronx", "047": "Brooklyn", "061": "Manhattan", "081": "Queens", "085": "Staten Island"}
    tract_borough = out["tract_geoid"].str[2:5].map(county_to_borough)
    assert (tract_borough == out["neighbourhood_group_cleansed"]).all()


# ---------------------------------------------------------------------------
# Verification: boundary distance, shift test, manual-check sample
# ---------------------------------------------------------------------------

def test_boundary_distance_is_distance_to_nearest_edge(two_tracts):
    from airbnb_price.census import boundary_distances

    # Centre of tract 1 (~0.84 km wide, ~1.11 km tall) and a point near its east edge.
    d = boundary_distances([40.705, 40.705, 40.705], [-74.005, -74.0001, -73.98], ["36061000100", "36061000100", None], two_tracts)
    assert 400 < d[0] < 450  # half the east-west width
    assert d[1] == pytest.approx(8.4, abs=1.0)  # 0.0001 degrees of longitude ~ 8.4 m
    assert np.isnan(d[2])


@pytest.fixture
def census_dir_two_tracts(tmp_path, two_tracts):
    pd.DataFrame(
        {
            "GEOID": ["36061000100", "36061000200"],
            "tract_median_income": [100000.0, 150000.0],
            "tract_median_rent": [2000.0, 2600.0],
            "tract_population": [4000.0, 1000.0],
            "tract_median_income_topcoded": [False, False],
            "tract_median_rent_topcoded": [False, False],
        }
    ).to_csv(tmp_path / ACS_CACHE, index=False)
    two_tracts.to_file(tmp_path / TRACTS_CACHE, driver="GPKG")
    return tmp_path


def test_shift_test_far_from_edges_never_changes_tract(census_dir_two_tracts):
    from airbnb_price.census import shift_sensitivity

    frame = pd.DataFrame({"latitude": [40.705], "longitude": [-74.005]})
    census_frame, _ = add_census_features(frame, census_dir_two_tracts)
    result = shift_sensitivity(census_frame, census_dir_two_tracts, repetitions=10, max_shift_m=150)
    assert len(result) == 10
    assert (result["pct_listings_changed_tract"] == 0).all()


def test_shift_test_near_shared_edge_changes_tract_and_values(census_dir_two_tracts):
    from airbnb_price.census import shift_sensitivity

    # 10 m west of the shared edge: about half of all 150 m shifts cross it.
    frame = pd.DataFrame({"latitude": [40.705] * 200, "longitude": [-74.00012] * 200})
    census_frame, _ = add_census_features(frame, census_dir_two_tracts)
    result = shift_sensitivity(census_frame, census_dir_two_tracts, repetitions=5, max_shift_m=150, seed=1)
    assert result["pct_listings_changed_tract"].between(30, 55).all()
    assert (result["median_income_change_if_changed_usd"] == 50000).all()
    assert np.allclose(result["median_rent_change_if_changed_pct"], 30.0)  # $600 of $2,000
    # Same seed, same answer.
    again = shift_sensitivity(census_frame, census_dir_two_tracts, repetitions=5, max_shift_m=150, seed=1)
    assert again.equals(result)


def test_verification_sample_has_links_and_is_reproducible(census_dir_two_tracts):
    from airbnb_price.census import verification_sample

    frame = pd.DataFrame(
        {
            "latitude": np.linspace(40.701, 40.709, 30),
            "longitude": np.linspace(-74.009, -73.991, 30),
            "neighbourhood_group_cleansed": "Manhattan",
            "neighbourhood_cleansed": "Test",
        }
    )
    census_frame, _ = add_census_features(frame, census_dir_two_tracts)
    sample = verification_sample(census_frame, n=8, seed=3)
    assert len(sample) == 8 and sample["listing_row"].is_unique
    assert sample.equals(verification_sample(census_frame, n=8, seed=3))
    row = sample.iloc[0]
    assert f"x={row.longitude}" in row.census_geocoder_link and f"y={row.latitude}" in row.census_geocoder_link
    assert "geocoding.geo.census.gov" in row.census_geocoder_link
    assert set(sample["assigned_tract_geoid"]) <= {"36061000100", "36061000200"}
    assert (sample["verified"] == "").all()


@needs_census
def test_real_boundary_and_shift_results():
    from airbnb_price.census import shift_sensitivity
    from airbnb_price.data import read_listings
    from airbnb_price.features import build_model_frame
    from conftest import REAL_LISTINGS

    if not REAL_LISTINGS.exists():
        pytest.skip("raw snapshot not present")
    frame, _ = build_model_frame(read_listings(REAL_LISTINGS))
    out, summary = add_census_features(frame, CENSUS_DIR)
    assert summary["median_distance_to_tract_boundary_m"] == pytest.approx(60.6, abs=0.1)
    assert summary["pct_within_150m_of_tract_boundary"] == pytest.approx(93.0, abs=0.1)

    shift = shift_sensitivity(out, CENSUS_DIR, repetitions=20, seed=439)
    assert shift["pct_listings_changed_tract"].mean() == pytest.approx(28.2, abs=0.1)
    assert shift["pct_listings_changed_tract"].between(27, 29.5).all()
    assert shift["median_income_change_if_changed_pct"].mean() == pytest.approx(24.3, abs=0.5)


# ---------------------------------------------------------------------------
# Buffer-averaged features (150 m circle around each listing)
# ---------------------------------------------------------------------------

def _context(income=(100000.0, 150000.0), rent=(2000.0, 2600.0), population=(4000.0, 1000.0)):
    return pd.DataFrame({
        "GEOID": ["36061000100", "36061000200"],
        "tract_median_income": list(income),
        "tract_median_rent": list(rent),
        "tract_population": list(population),
        "tract_pop_density_per_km2": [4000 / 2.0, 1000 / 0.5],
    })


def test_buffer_inside_one_tract_equals_that_tract(two_tracts):
    from airbnb_price.census import METRIC_CRS, buffer_averages

    # Centre of tract 1: the 150 m circle lies entirely inside it.
    out = buffer_averages([40.705], [-74.005], two_tracts, _context())
    assert out.loc[0, "buffer_median_income"] == pytest.approx(100000)
    assert out.loc[0, "buffer_median_rent"] == pytest.approx(2000)
    assert out.loc[0, "buffer_pop_density_per_km2"] == pytest.approx(2000)
    # Residents in the circle = tract population x circle's share of the tract's area.
    tract_area = two_tracts.to_crs(METRIC_CRS).geometry.area.iloc[0]
    circle_area = np.pi * 150**2
    assert out.loc[0, "buffer_population"] == pytest.approx(4000 * circle_area / tract_area, rel=0.01)


def test_buffer_on_shared_edge_averages_both_tracts(two_tracts):
    from airbnb_price.census import buffer_averages

    # On the boundary between the tracts: about half the circle in each.
    out = buffer_averages([40.705], [-74.00], two_tracts, _context())
    assert out.loc[0, "buffer_median_income"] == pytest.approx(125000, rel=0.01)
    assert out.loc[0, "buffer_median_rent"] == pytest.approx(2300, rel=0.01)


def test_buffer_skips_tracts_without_estimate_and_keeps_order(two_tracts):
    from airbnb_price.census import BUFFER_FEATURES, buffer_averages

    context = _context(income=(100000.0, np.nan))
    #                   on the edge,  far away,  centre of tract 2
    out = buffer_averages([40.705, 40.80, 40.705], [-74.00, -74.005, -73.995], two_tracts, context)
    assert len(out) == 3
    # Tract 2 has no income, so the edge listing uses tract 1 alone (weights renormalised).
    assert out.loc[0, "buffer_median_income"] == pytest.approx(100000)
    assert out.loc[0, "buffer_median_rent"] == pytest.approx(2300, rel=0.01)
    assert out.loc[1, BUFFER_FEATURES].isna().all()  # circle touches no tract
    assert np.isnan(out.loc[2, "buffer_median_income"])
    assert out.loc[2, "buffer_median_rent"] == pytest.approx(2600)


def test_add_buffer_features_keeps_rows(census_dir_two_tracts):
    from airbnb_price.census import BUFFER_FEATURES, add_buffer_features

    frame = pd.DataFrame({"latitude": [40.705, 40.705], "longitude": [-74.005, -74.00], "x": [1, 2]})
    out = add_buffer_features(frame, census_dir_two_tracts)
    assert out["x"].tolist() == [1, 2]
    assert set(BUFFER_FEATURES) <= set(out.columns)
    assert out.loc[0, "buffer_median_income"] == pytest.approx(100000)


def test_buffer_values_move_less_than_single_tract_under_shift(census_dir_two_tracts):
    from airbnb_price.census import add_buffer_features, add_census_features, buffer_shift_stability

    # One listing in the middle of tract 1, one right on the shared edge.
    frame = pd.DataFrame({"latitude": [40.705, 40.705], "longitude": [-74.005, -74.0002]})
    census_frame, _ = add_census_features(frame, census_dir_two_tracts)
    result = buffer_shift_stability(add_buffer_features(census_frame, census_dir_two_tracts),
                                    census_dir_two_tracts, repetitions=10, seed=1)
    assert len(result) == 10
    means = result.mean()
    # The edge listing flips tract about half the time (a 50% income jump);
    # its buffer average shifts gradually instead (about half as much here).
    assert means["single_tract_mean_abs_income_change_pct"] > 5
    assert means["buffer_mean_abs_income_change_pct"] < 0.75 * means["single_tract_mean_abs_income_change_pct"]
    assert means["buffer_mean_abs_rent_change_pct"] < 0.75 * means["single_tract_mean_abs_rent_change_pct"]
