# What Drives Airbnb Nightly Prices in NYC?

**CS 439 Intro to Data Science course project** · Laksh Panchal and Saketh Boddu

This project asks a single question: **how well can a listing's own characteristics predict its advertised nightly price on Airbnb in New York City, including in neighborhoods the model has never seen?** It builds one reproducible pipeline that collects, cleans, and integrates Airbnb and U.S. Census data, trains and compares five models, and explains where and why the predictions fail.

It is a research prototype, not a pricing tool.

## Goal

Nightly prices in NYC vary enormously, from under $50 to over $30,000. Hosts, guests, and researchers all want to know how much of that variation is explained by the listing itself: its size, room type, amenities, and location. A model is only useful if it works on *new* areas, so every model here is tested on whole neighborhoods held out of training, not on random rows.

Results and discussion are in the project report. Running the pipeline reproduces every number and figure in it.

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

This takes about 5 minutes. It prints the model results, builds the SQLite database `outputs/airbnb_nyc.db`, and writes every table and figure to `outputs/`. Useful options:

| Option | Effect |
| --- | --- |
| `--skip-census` | Listing-only analysis, without the census step |
| `--output-dir DIR` | Write results somewhere other than `outputs/` |
| `--folds N`, `--random-state N` | Change the cross-validation setup (defaults: 5 and 439) |
| `--database PATH` | Where to build the SQLite database (default `outputs/airbnb_nyc.db`) |
| `--tune` | Also score 5 random forest settings on the same folds (`rf_tuning.csv`; adds a few minutes). A check, not model selection |

If the census files cannot be loaded, the pipeline prints a warning and continues with the listing-only results.

### 4. Run the tests

```bash
python -m pytest                  # 82 tests, about 2 minutes
RUN_SLOW=1 python -m pytest       # all 83, including the full end-to-end run (several minutes)
```

The slow test runs the whole pipeline on the real data and checks that every reported number is reproduced.

### 5. Use the database

The pipeline stores the cleaned listings, neighborhoods, census tracts and every held-out prediction in a SQLite database, `outputs/airbnb_nyc.db`, and runs its SQL queries against it. SQLite is built into Python: there is nothing extra to install, no server, and no username or password. The file is rebuilt on every run (step 3), so it is not committed.

To query it after a run:

```bash
python -c "import sqlite3, pandas as pd; print(pd.read_sql('SELECT * FROM boroughs', sqlite3.connect('outputs/airbnb_nyc.db')))"
```

Or, if the `sqlite3` command-line tool is installed: `sqlite3 outputs/airbnb_nyc.db "SELECT * FROM boroughs;"`

The schema, table relationships and every query are documented in [`docs/DATABASE.md`](docs/DATABASE.md). Table definitions are in `src/airbnb_price/sql/schema.sql` and the queries in `src/airbnb_price/sql/queries.sql`.

### 6. Optional: exploratory charts

```bash
python -m airbnb_price.explore --listings data/raw/nyc_listings_2026-09-14.gz --output-dir outputs
```

## Outputs

Everything in `outputs/` is regenerated on each run.

| File | Contents |
| --- | --- |
| `cleaning_summary.json`, `price_diagnostics.json` | Cleaning counts and price quantiles |
| `model_summary.csv`, `fold_metrics.csv` | Mean and per-fold MAE, RMSE and MAPE, for all prices and for prices capped at the 99th percentile |
| `errors_by_borough.csv`, `errors_by_room_type.csv`, `errors_by_neighborhood.csv` | Prediction errors by group, from held-out predictions |
| `missing_price_by_borough.csv`, `missing_price_by_room_type.csv`, `missing_price_numeric.csv` | Listings with versus without a valid price |
| `census_match_summary.json` | Tract match rate, distance to tract boundaries, missing and top-coded census values |
| `census_shift_sensitivity.csv` | 20 runs moving each listing randomly up to 150 m: how often the tract changes, and by how much |
| `census_verification_sample.csv` | 20 random listings with links to the Census Bureau geocoder, for checking matches by hand |
| `model_summary_with_census.csv`, `fold_metrics_with_census.csv`, `census_comparison.csv` | Listing-only versus listing + census models on identical folds |
| `model_summary_with_buffer.csv`, `fold_metrics_with_buffer.csv`, `census_method_comparison.csv` | Listing only vs single tract vs 150 m buffer census features, on identical folds |
| `buffer_shift_stability.csv` | 20 random 150 m shifts: how much single-tract and buffer census values change |
| `feature_importance.csv`, `feature_importance_by_fold.csv`, `feature_importance_with_buffer.csv` | Random forest permutation importance on held-out folds (MAE increase in USD when a feature is shuffled) |
| `model_comparison_ci.csv` | MAE differences between models and feature sets with 95% neighborhood-bootstrap confidence intervals |
| `errors_by_actual_price_quintile.csv`, `errors_by_predicted_price_quintile.csv` | Bias check: signed error by price quintile (actual price, and predicted price as a calibration check) |
| `correlation_matrix.csv`, `correlation_with_log_price.csv` | Spearman correlations of log price with listing and census features |
| `airbnb_nyc.db` | SQLite database: listings, neighborhoods, boroughs, census tracts and every held-out prediction (see `docs/DATABASE.md`) |
| `sql_*.csv` | Results of the SQL queries in `src/airbnb_price/sql/queries.sql`: error by borough and room type, worst neighborhoods per borough, census feature-set comparison, missing prices by borough, price and error by tract income quintile |
| `rf_tuning.csv` | Only with `--tune`: random forest settings scored on the same folds |
| `errors_by_group.png`, `errors_by_neighborhood.png`, `missing_price_comparison.png`, `census_comparison.png`, `census_method_comparison.png`, `feature_importance.png`, `bias_by_price_quintile.png`, `correlation_heatmap.png`, `predicted_vs_actual.png` | Figures for the report |

## Repository layout

```text
config/project.yaml              Snapshot and run settings
data/raw/                        Inside Airbnb snapshot and source notes
data/raw/census/                 NYC census extracts (the national downloads are not committed)
docs/                            Project plan, EDA findings, team workflow, decision log, database schema
outputs/                         Results (regenerated, not committed)
src/airbnb_price/
    cli.py                       Command line entry point: runs every step
    data.py                      Load the snapshot and write cleaning diagnostics
    features.py                  Target, price parsing, leakage-safe feature allow-list
    models.py                    Model pipelines and median baselines
    validation.py                Neighborhood-grouped cross-validation
    analysis.py                  Error breakdowns, missing-price and census comparisons
    census.py                    Census download, tract matching, verification
    database.py                  SQLite database: build, load, run queries
    sql/schema.sql               Database tables and constraints
    sql/queries.sql              Analysis queries
    figures.py                   Report figures
    explore.py                   Exploratory charts
tests/                           Unit tests and real-data regression tests
```

## Data sources

- Inside Airbnb, New York City detailed listings, snapshot of 14 September 2026: <https://insideairbnb.com/get-the-data/>
- U.S. Census Bureau, American Community Survey 5-year estimates 2020–2024, tables B19013, B25064, B01003: <https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData/>
- U.S. Census Bureau, TIGER/Line 2024 census tracts, New York: <https://www2.census.gov/geo/tiger/TIGER2024/TRACT/>

Download details are recorded in `data/raw/SOURCE_NOTES.md`.
