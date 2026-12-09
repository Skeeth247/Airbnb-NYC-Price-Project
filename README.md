# What Drives Airbnb Nightly Prices in NYC?

**CS 439 Intro to Data Science course project** · Laksh Panchal and Saketh Boddu

This project asks a single question: **how well can a listing's own characteristics predict its advertised nightly price on Airbnb in New York City, including in neighborhoods the model has never seen?** It builds one reproducible pipeline that collects, cleans, and integrates Airbnb and U.S. Census data, trains and compares five models, and explains where and why the predictions fail.

It is a research prototype, not a pricing tool.

## Goal

Nightly prices in NYC vary enormously, from under $50 to over $30,000. Hosts, guests, and researchers all want to know how much of that variation is explained by the listing itself: its size, room type, amenities, and location. A model is only useful if it works on *new* areas, so every model here is tested on whole neighborhoods held out of training, not on random rows.

The project covers both data science and machine learning:

| Stage | What this project does | Code |
| --- | --- | --- |
| Collect | Inside Airbnb NYC snapshot (14 Sep 2026); U.S. Census ACS tract data and tract boundaries, downloaded automatically | `data.py`, `census.py` |
| Clean | Parse prices, remove duplicates and invalid prices, handle Census missing-value codes and top-coding | `features.py`, `census.py` |
| Integrate | Match every listing to its census tract by location (spatial join) | `census.py` |
| Transform | 11 leakage-safe listing features, plus 4 tract features | `features.py`, `census.py` |
| Explore | Price distribution, borough and room-type charts, missing-data analysis | `explore.py`, `analysis.py` |
| Model | 2 median baselines, linear regression, random forest, gradient boosting | `models.py` |
| Evaluate | 5-fold cross-validation holding out whole neighborhoods; error breakdowns; sensitivity checks | `validation.py`, `analysis.py` |
| Verify | 44 unit and regression tests that reproduce every reported number | `tests/` |

## Key results

Mean absolute error (MAE) across 5 folds of held-out neighborhoods, in US dollars per night:

| Model | Listing features | Listing + census features |
| --- | --- | --- |
| **Random forest** | **$149.83** | $152.82 |
| Gradient boosting | $155.44 | $155.91 |
| Neighborhood median (baseline) | $196.22 | — |
| City median (baseline) | $204.94 | — |
| Linear regression | $292.73 | $187.25 |

1. **Prediction works, within limits.** Random forest cuts error by about 27% versus guessing the city median, even in unseen neighborhoods. Errors stay large because prices are heavily skewed (median $182.45, maximum $31,537.82).
2. **Errors concentrate in expensive places.** Manhattan ($216 MAE), hotel rooms ($541), and neighborhoods like Tribeca ($835) are hardest; the model tends to underprice them.
3. **Census context adds little beyond coordinates.** It helps linear regression but not the tree models, which already learn location from latitude and longitude. Census values are also noisy at the listing level: Inside Airbnb shifts locations by up to ~150 m, enough to change the tract for about 28% of listings.
4. **The 35% of listings without a price look inactive** (median 0 days available per year versus 276), so results describe active, priced listings.

## How to run it

Requirements: **Python 3.10 or newer** (developed on 3.13) and Git. Everything else installs with pip. The data is included in the repository, so no downloads or API keys are needed.

### 1. Get the code

```bash
git clone https://github.com/Skeeth247/Airbnb-NYC-Price-Project.git
cd Airbnb-NYC-Price-Project
```

Use `git clone`. On macOS, a ZIP downloaded through a browser is quarantined, and its Python libraries may then refuse to load.

### 2. Create an environment and install

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins scikit-learn 1.9.1. Other versions split neighborhoods into folds differently and give slightly different numbers.

### 3. Run the full pipeline

```bash
python -m airbnb_price.cli --listings data/raw/nyc_listings_2026-09-14.gz
```

This takes about 2 minutes. It prints the model results and writes every table and figure to `outputs/`. Useful options:

| Option | Effect |
| --- | --- |
| `--skip-census` | Listing-only analysis, without the census step |
| `--output-dir DIR` | Write results somewhere other than `outputs/` |
| `--folds N`, `--random-state N` | Change the cross-validation setup (defaults: 5 and 439) |

If the census files cannot be loaded, the pipeline prints a warning and continues with the listing-only results.

### 4. Run the tests

```bash
python -m pytest                  # 43 tests, about 1 minute
RUN_SLOW=1 python -m pytest       # all 44, including the full end-to-end run (~3 minutes)
```

The slow test runs the whole pipeline on the real data and checks that every number in the results above is reproduced.

### 5. Optional: exploratory charts

```bash
python -m airbnb_price.explore --listings data/raw/nyc_listings_2026-09-14.gz --output-dir outputs
```

## Outputs

Everything in `outputs/` is regenerated on each run.

| File | Contents |
| --- | --- |
| `cleaning_summary.json`, `price_diagnostics.json` | Cleaning counts and price quantiles |
| `model_summary.csv`, `fold_metrics.csv` | Mean and per-fold MAE/RMSE, for all prices and for prices capped at the 99th percentile |
| `errors_by_borough.csv`, `errors_by_room_type.csv`, `errors_by_neighborhood.csv` | Prediction errors by group, from held-out predictions |
| `missing_price_by_borough.csv`, `missing_price_by_room_type.csv`, `missing_price_numeric.csv` | Listings with versus without a valid price |
| `census_match_summary.json` | Tract match rate, distance to tract boundaries, missing and top-coded census values |
| `census_shift_sensitivity.csv` | 20 runs moving each listing randomly up to 150 m: how often the tract changes, and by how much |
| `census_verification_sample.csv` | 20 random listings with links to the Census Bureau geocoder, for checking matches by hand |
| `model_summary_with_census.csv`, `fold_metrics_with_census.csv`, `census_comparison.csv` | Listing-only versus listing + census models on identical folds |
| `errors_by_group.png`, `errors_by_neighborhood.png`, `missing_price_comparison.png`, `census_comparison.png` | Figures for the report |

## Repository layout

```text
config/project.yaml              Snapshot and run settings
data/raw/                        Inside Airbnb snapshot and source notes
data/raw/census/                 NYC census extracts (the national downloads are not committed)
docs/                            Project plan, EDA findings, team workflow
outputs/                         Results (regenerated, not committed)
src/airbnb_price/
    cli.py                       Command line entry point: runs every step
    data.py                      Load the snapshot and write cleaning diagnostics
    features.py                  Target, price parsing, leakage-safe feature allow-list
    models.py                    Model pipelines and median baselines
    validation.py                Neighborhood-grouped cross-validation
    analysis.py                  Error breakdowns, missing-price and census comparisons
    census.py                    Census download, tract matching, verification
    figures.py                   Report figures
    explore.py                   Exploratory charts
tests/                           Unit tests and real-data regression tests
```

## Method details

**Target and data.** The target is `price_usd_per_night`, the advertised asking price parsed from Inside Airbnb's `price` field, not a booked or paid price. The unit of analysis is one unique listing in the 14 September 2026 NYC snapshot: 29,918 listings, of which 19,406 have a valid positive price.

**Leakage policy.** Models see only an explicit allow-list of 11 features (`features.py`): borough, neighborhood, room type, property type, accommodates, bedrooms, beds, bathrooms, amenity count, latitude, and longitude. Reviews, availability, booking outcomes, host fields, and identifiers are excluded, because they may encode information from after the price was set.

**Validation.** 5-fold `GroupKFold` with neighborhoods as groups, so every listing in a test neighborhood is unseen in training. All imputation and encoding is fit inside each training fold. Two baselines anchor the comparison: the training-fold city median, and a neighborhood → borough → city median fallback.

**Extreme prices.** The main run keeps every valid price. A sensitivity run caps prices at the 99th percentile of each *training* fold and applies the same cap to its test fold. It is reported alongside the main run, not instead of it.

**Census context.** Four area-level features: tract median household income (ACS table B19013), median gross rent (B25064), population (B01003), and population density. Each listing is placed in the tract containing its coordinates; the few just outside every tract (shorelines) take the nearest tract within 200 m. Census missing-value codes (such as -666666666) become missing values, and top-coded medians ($250,000+ income, $3,500+ rent) are flagged. The census run uses exactly the same folds as the listing-only run.

**Verifying the census match.** 100% of listings match a tract, and a random sample agrees with the Census Bureau's own geocoder. However, 93% of listings lie within 150 m of a tract boundary, and moving each listing randomly by up to 150 m changes its tract about 28% of the time. Census features are therefore approximate at the listing level.

## Limitations

- The target is an asking price, not what guests paid, from one snapshot in time.
- About 35% of listings have no price and are excluded. They are largely inactive, so results describe active, priced listings.
- Inside Airbnb shifts coordinates by up to ~150 m for privacy, which blurs neighborhood labels near edges and census tract assignments.
- Census values describe areas, not individual hosts or guests. The results are predictive associations, not causal effects.
- Staten Island (286 listings), hotel rooms (429), and shared rooms (155) are small groups; their results are less certain.

## Data sources

- Inside Airbnb, New York City detailed listings, snapshot of 14 September 2026: <https://insideairbnb.com/get-the-data/>
- U.S. Census Bureau, American Community Survey 5-year estimates 2020–2024, tables B19013, B25064, B01003: <https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData/>
- U.S. Census Bureau, TIGER/Line 2024 census tracts, New York: <https://www2.census.gov/geo/tiger/TIGER2024/TRACT/>

Download details are recorded in `data/raw/SOURCE_NOTES.md`.
