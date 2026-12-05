# What Drives Airbnb Nightly Prices in NYC?

A reproducible starting point for the CS 439 group project. The first build establishes the target, a dated data snapshot, leakage-safe features, a median benchmark, and neighborhood-aware evaluation. It is a research prototype, not a pricing recommendation tool.

## Research question

How well can listing characteristics predict the advertised nightly price of a NYC Airbnb listing, and how much does performance change when the model is evaluated on neighborhoods it did not train on?

## Target and snapshot

- **Target:** `price_usd_per_night`, parsed from Inside Airbnb's `price` field; one listing's advertised nightly asking price in USD, as recorded in the selected snapshot.
- **Initial snapshot:** Inside Airbnb New York City detailed listings, **14 September 2026**. Snapshot date is the data collection date, not a stay date or a realized transaction price. Record the exact source URL and download date in `data/raw/SOURCE_NOTES.md` when downloading.
- **Unit of analysis:** one unique listing ID in that snapshot.
- **Primary population:** unique NYC listings with a valid, finite, positive asking price. No arbitrary upper-price cutoff is applied in the primary analysis.

## Extreme prices

The primary run retains every finite positive price so that high-priced listings are not silently removed. Before modeling, inspect and report price quantiles and the number/share above the 99th percentile. MAE and RMSE are reported in dollars; RMSE's greater sensitivity to very large errors is part of the interpretation. Any robustness run that caps or excludes prices must set its threshold from the training fold only, apply the same threshold rule to its held-out fold, and report both the full-sample and sensitivity results. Never choose a cutoff after looking at test errors.

## Leakage policy

Features are an explicit allow-list in `src/airbnb_price/features.py`. The initial model excludes:

- `price` and any transformed/derived version of the target;
- review counts, review scores, `last_review`, `first_review`, review text, or review recency, because timing relative to the listing snapshot cannot be guaranteed from this extract;
- calendar availability, booking outcomes, or other fields that could encode future conditions;
- identifiers and host-level fields that do not belong in the first predictive question.

The first feature set uses listing type/capacity, parsed bedroom/bathroom/bed counts, amenity count, borough/neighborhood labels, and approximate coordinates. ACS covariates are a separate planned extension and will be merged only using tract geography and an explicitly documented ACS vintage.

## Validation and benchmark

Use 5-fold `GroupKFold` with cleaned NYC neighborhoods as groups. Every listing from a held-out neighborhood stays out of that fold's training set. Compare:

1. **City median baseline:** median price in the training fold.
2. **Neighborhood median fallback baseline:** training neighborhood median; if the neighborhood is unseen, training borough median; if that is unavailable, training city median.
3. Multiple linear regression, random forest regression, and histogram gradient boosting regression.

Report mean and fold-level **MAE** and **RMSE** in USD. Because whole neighborhoods are held out, the neighborhood-median baseline will use borough/city fallback for those unseen neighborhoods; that limitation is intentional and mirrors the generalization question. No preprocessing, imputation, encoding, or target-derived threshold is fit using held-out rows.

## Repository layout

```text
config/project.yaml                 Snapshot and run settings
 data/raw/                           Put downloaded source files here (not committed)
 data/processed/                     Generated clean data (not committed)
 outputs/                            Fold metrics and diagnostics (not committed)
 src/airbnb_price/data.py            Load, validate, and clean one snapshot
 src/airbnb_price/features.py        Explicit target and leakage-safe feature allow-list
 src/airbnb_price/models.py          Pipelines and median baselines
 src/airbnb_price/validation.py      Neighborhood-grouped evaluation
 src/airbnb_price/cli.py             Command line entry point
 docs/TEAM_WORKFLOW.md               Roles, handoffs, and contribution log
 docs/PROJECT_PLAN.md                Expanded group scope and next steps
```

## Quick start

1. Create a virtual environment and install requirements:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
   pip install -r requirements.txt
   ```

2. Download the NYC `listings.csv.gz` detailed listing file for the 14 September 2026 snapshot from [Inside Airbnb — Get the Data](https://insideairbnb.com/get-the-data/). Save it as `data/raw/nyc_listings_2026-09-14.csv.gz`. The listing download links can change; do not substitute a different snapshot without updating the config and source notes.

3. Run the initial pipeline:

   ```bash
   python -m airbnb_price.cli --listings data/raw/nyc_listings_2026-09-14.csv.gz
   ```

   From the repository root, set the module path first if needed:

   ```bash
   PYTHONPATH=src python -m airbnb_price.cli --listings data/raw/nyc_listings_2026-09-14.csv.gz
   ```

   Outputs are written to `outputs/`: `cleaning_summary.json`, `price_diagnostics.json`, `fold_metrics.csv`, and `model_summary.csv`.

## Team workflow

See `docs/TEAM_WORKFLOW.md`. Use one branch per feature, review each other's preprocessing and interpretation, and record decisions in the contribution log. The group scope deliberately extends beyond a single-model proof of concept: three related evidence components (listing-price modeling, cross-neighborhood transfer, and neighborhood socioeconomic context), robustness checks, and an ethics/limitations review.

## Limitations

The target is an advertised asking price, not a booked or paid price. The snapshot is cross-sectional. Approximate coordinates and neighborhood labels may be imperfect. Predictive associations do not establish causal effects. Results will reflect the chosen snapshot, platform coverage, and NYC policy/data context.
