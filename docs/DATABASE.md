# Project database

The pipeline stores the cleaned data, the census tracts and every held-out model prediction in a SQLite database, then runs its analysis queries against it. SQLite ships with Python, so there is nothing to install, no server and no credentials.

- **Built by:** `python -m airbnb_price.cli --listings data/raw/nyc_listings_2026-09-14.gz` (part of the normal run)
- **File:** `outputs/airbnb_nyc.db` by default (`--database PATH` to change it). It is rebuilt from the raw files on every run and is not committed (about 45 MB).
- **Code:** `src/airbnb_price/database.py` (Python integration), `src/airbnb_price/sql/schema.sql` (tables), `src/airbnb_price/sql/queries.sql` (queries)
- **Tests:** `tests/test_database.py`

## Schema

```text
boroughs ──< neighborhoods ──< listings ──< predictions
   │                              │
   └────────< tracts ─────────────┘   (listings.tract_geoid → tracts.geoid)
                 │
                 └── tract_census      (one row per tract)

──<  one-to-many
```

| Table | Rows (real data) | Key | Contents |
| --- | ---: | --- | --- |
| `boroughs` | 5 | `borough_id` | Borough name and county FIPS code (links Inside Airbnb boroughs to census counties) |
| `neighborhoods` | 223 | `neighborhood_id` → `boroughs` | Inside Airbnb neighborhoods, the groups held out in cross-validation |
| `tracts` | 2,327 | `geoid` → `boroughs` | TIGER/Line 2024 NYC census tracts and land area |
| `tract_census` | 2,327 | `geoid` → `tracts` | ACS 2020–2024 median income, median rent, population, top-code flags |
| `listings` | 29,918 | `listing_id` → `neighborhoods`, `tracts` | Every unique listing: the 11 model features, parsed price (NULL if missing), activity fields, the listing's tract and match method, and `model_row` (its row in the model frame; NULL for unpriced listings) |
| `predictions` | 291,090 | (`feature_set`, `model`, `listing_id`) → `listings` | Out-of-fold prediction of each of the 5 models for each of the 19,406 priced listings, for 3 feature sets (listing only, + single tract, + 150 m buffer) |

Constraints: foreign keys are enforced; prices must be positive; a listing has a price exactly when `has_valid_price = 1`; only priced listings have a `model_row`; `tract_match` is `within`, `nearest` or `unmatched`. Foreign-key columns are indexed.

## How the analysis uses it

1. **Loading.** `load_listings` stores every listing in the snapshot and checks that the priced ones line up row for row with the model frame.
2. **Census features come from SQL.** After the spatial join assigns each listing a tract, `load_census` stores the tracts, ACS values and assignments. The census models are then trained on the features returned by the `listing_census_features` query (listings ⋈ tracts ⋈ tract_census, with density computed in SQL). The pipeline stops the census step if these differ in any way from the in-memory join.
3. **Results go back in.** All out-of-fold predictions are stored in `predictions`.
4. **Queries produce result tables** in `outputs/sql_<name>.csv`.

| Query | What it shows | SQL features |
| --- | --- | --- |
| `listing_census_features` | Census features used by the census models | 3-table LEFT JOIN, NULLIF |
| `table_row_counts` | Row count of every table | UNION ALL |
| `missing_price_by_borough` | Share of listings without a price, and their availability | JOIN, conditional aggregation |
| `errors_by_borough`, `errors_by_room_type` | Held-out MAE and mean signed error by group and model | 4-table JOIN, GROUP BY |
| `worst_neighborhoods_by_borough` | Three highest-error neighborhoods per borough (10+ listings) | CTE, HAVING, `RANK()` window |
| `feature_set_comparison` | MAE of each model with listing only, single-tract and buffer features | conditional aggregation (pivot) |
| `price_and_error_by_tract_income_quintile` | Price and random forest error by tract income quintile | CTE, `NTILE()` window, JOIN |
| `random_forest_predictions` | Held-out random forest predictions (source of the predicted-vs-actual figure) | 4-table JOIN |

MAE in these queries is pooled over all held-out listings, so it can differ by a few cents from the mean of the five fold MAEs in `model_summary.csv`. The tests check that the SQL error breakdown equals the pandas one and that the SQL census features equal the in-memory join exactly.

## Querying it yourself

```bash
sqlite3 outputs/airbnb_nyc.db "SELECT * FROM boroughs;"
```

or from Python:

```python
import sqlite3
from airbnb_price import database

con = sqlite3.connect("outputs/airbnb_nyc.db")
print(database.query(con, "worst_neighborhoods_by_borough"))
```
