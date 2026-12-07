# NYC Airbnb Price Analysis: Initial Findings

## Data and target

This analysis uses Inside Airbnb’s New York City detailed listings snapshot dated September 14, 2026. The target is the listing’s advertised nightly asking price in USD, not the price actually paid for a booking.

Source: [Inside Airbnb — Get the Data](https://insideairbnb.com/get-the-data/)

The source contained 29,918 listings. There were no duplicate listing IDs. Of those listings, 10,512 had blank prices and zero had nonblank prices that could not be parsed. The modeling dataset therefore contains 19,406 listings with valid positive prices. About 35.1% of the source listings were excluded because the target price was blank.

## Exploratory findings

The median asking price was $182.45 per night. Prices are strongly right-skewed: the 90th percentile was $628.96, the 99th percentile was $2,000, and the maximum was $31,537.82. The price distribution chart uses a log scale so the high-price tail is visible.

![Price distribution](../outputs/price_distribution.png)

Manhattan had the highest median asking price by borough, followed by Brooklyn. Queens, the Bronx, and Staten Island had lower medians. Borough sample sizes vary, so the counts above the bars should be considered when interpreting these comparisons.

![Median price by borough](../outputs/price_by_borough.png)

Hotel rooms had the highest median asking price by room type, followed by entire homes or apartments, private rooms, and shared rooms. Hotel rooms had a smaller sample (429 listings), so that comparison should be interpreted cautiously.

![Median price by room type](../outputs/price_by_room_type.png)

Missing prices were the largest source of missingness, affecting about 35.1% of source listings. Beds were missing for a smaller share; most other plotted predictors had very little missingness.

![Feature missingness](../outputs/feature_missingness.png)

The borough and room-type charts show medians, not the full spread of prices within each group. They describe differences in typical asking prices; they do not show that borough or room type causes a particular price.

## Modeling and validation

Models were evaluated with five-fold `GroupKFold` validation, holding out whole neighborhoods in each fold. The neighborhood median baseline falls back to the training borough median, then the training city median, for neighborhoods not seen during training. Metrics are mean fold-level MAE and RMSE in USD; the values in parentheses are the standard deviations across folds.

### Primary results: all valid prices

| Model | Mean MAE (SD) | Mean RMSE (SD) |
|---|---:|---:|
| Random forest | $149.83 ($43.01) | $461.81 ($201.83) |
| Histogram gradient boosting | $155.44 ($45.66) | $461.01 ($204.42) |
| Neighborhood median fallback | $196.22 ($69.60) | $535.56 ($239.87) |
| City median baseline | $204.94 ($76.73) | $546.37 ($246.30) |
| Linear regression | $292.73 ($156.99) | $526.41 ($259.11) |

Random forest had the lowest mean MAE. Histogram gradient boosting had the lowest mean RMSE, by less than one dollar compared with random forest. Both tree-based models performed better than the median baselines on the mean metrics. The sizable RMSE values and variation across folds show that prediction errors differ across neighborhoods and that some errors are much larger than others.

### Sensitivity results: prices capped at the training-fold 99th percentile

For this sensitivity run, each fold’s cap was calculated from that fold’s training prices only. The same cap was applied to the training and held-out target values. The fold-specific caps and numbers of capped listings are recorded in `outputs/fold_metrics.csv`.

| Model | Mean MAE (SD) | Mean RMSE (SD) |
|---|---:|---:|
| Random forest | $121.58 ($26.12) | $216.73 ($38.31) |
| Histogram gradient boosting | $122.64 ($28.10) | $218.15 ($40.71) |
| Linear regression | $165.57 ($48.07) | $245.89 ($55.02) |
| Neighborhood median fallback | $173.40 ($52.34) | $304.66 ($76.06) |
| City median baseline | $182.12 ($59.63) | $320.85 ($85.76) |

The capped-target results are a sensitivity analysis, not a direct replacement for the primary results: capping changes the target being evaluated. The much lower RMSE in this run is consistent with the high-price tail strongly affecting squared error. Random forest had the lowest mean MAE and RMSE in this sensitivity run.

## Limitations and next steps

These are advertised prices from one snapshot, not completed booking prices or evidence of causal effects. The analysis excludes about 35.1% of source listings because they have no price, which may affect how representative the modeling sample is. The price distribution also has a long upper tail, and model performance varies by held-out neighborhood.

Next, add spread information (such as interquartile ranges or boxplots) to the borough and room-type comparisons. Then continue the broader project with the planned ACS neighborhood context, a second-snapshot comparison if available, and subgroup error analysis.