# Group scope and staged build

The proposal's original question stays central. The group submission expands the study across related evidence sources and evaluation dimensions rather than merely adding models.

## Components

1. **Snapshot price prediction (implemented starter):** one NYC listing snapshot; clean the advertised nightly USD target; compare three regressors with city and neighborhood/borough median baselines.
2. **Geographic transfer (implemented starter):** hold out complete neighborhoods in five-fold grouped validation. Add borough-level reporting after checking sample sizes.
3. **Neighborhood context (next):** spatially assign listings to Census tracts using coordinates and TIGER/Line boundaries; join a documented ACS 5-year vintage (median household income, median gross rent, and selected housing/population context). Record unmatched or ambiguous joins. Compare listing-only and listing-plus-ACS feature sets.
4. **Snapshot sensitivity (next):** compare two dated NYC listings snapshots if both are publicly available or otherwise obtainable. State that listing IDs and measured prices can change over time; do not interpret this as causal price movement.
5. **Robustness and critical review (next):** train-fold-only outlier sensitivity, MAE/RMSE by borough and room type where sample sizes permit, model ablation (location-only vs listing-only vs combined), and a short fairness/ethics discussion of geographic generalization and proxy variables.

## Evaluation standards

- Keep all final model comparisons in dollars and report fold-level plus mean/standard deviation MAE and RMSE.
- Use identical neighborhood folds across models and feature sets.
- Keep preprocessing and any robustness thresholds inside each training fold.
- Report coverage, missingness, tract match rate, and listing counts alongside performance.
- Interpret feature importance as predictive association, not a causal effect.

## Acceptance criteria for the first build

- Target and snapshot are fixed and described.
- Duplicate listing IDs and invalid/nonpositive prices are handled and counted.
- All positive prices are retained in the primary run; tail diagnostics are exported.
- Leakage-sensitive fields are blocked by a feature allow-list.
- Every scored test neighborhood is absent from its fold's training neighborhood groups.
- At least two median baselines and three regression approaches are reported using MAE/RMSE in USD.
