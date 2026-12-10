-- Queries the pipeline runs against the project database.
-- Each query starts with a "-- name:" line; airbnb_price.database reads them by name.
-- MAE here is pooled over all held-out listings, so it can differ by cents
-- from the mean of the five fold MAEs reported in model_summary.csv.

-- name: listing_census_features
-- Census features for every priced listing, in model-frame order.
-- The census models are trained on exactly these values.
SELECT l.model_row,
       c.median_income                          AS tract_median_income,
       c.median_rent                            AS tract_median_rent,
       c.population                             AS tract_population,
       c.population / NULLIF(t.land_km2, 0)     AS tract_pop_density_per_km2
FROM listings AS l
LEFT JOIN tracts AS t       ON t.geoid = l.tract_geoid
LEFT JOIN tract_census AS c ON c.geoid = l.tract_geoid
WHERE l.model_row IS NOT NULL
ORDER BY l.model_row;

-- name: table_row_counts
SELECT 'boroughs' AS table_name, COUNT(*) AS n_rows FROM boroughs
UNION ALL SELECT 'neighborhoods', COUNT(*) FROM neighborhoods
UNION ALL SELECT 'tracts', COUNT(*) FROM tracts
UNION ALL SELECT 'tract_census', COUNT(*) FROM tract_census
UNION ALL SELECT 'listings', COUNT(*) FROM listings
UNION ALL SELECT 'predictions', COUNT(*) FROM predictions;

-- name: missing_price_by_borough
-- Share of listings without a price, with the activity gap between the two groups.
SELECT b.name                                                     AS borough,
       COUNT(*)                                                   AS n_listings,
       SUM(l.has_valid_price)                                     AS n_with_price,
       SUM(1 - l.has_valid_price)                                 AS n_without_price,
       ROUND(100.0 * SUM(1 - l.has_valid_price) / COUNT(*), 1)    AS pct_without_price,
       ROUND(AVG(CASE WHEN l.has_valid_price = 1 THEN l.availability_365 END), 1) AS mean_availability_with_price,
       ROUND(AVG(CASE WHEN l.has_valid_price = 0 THEN l.availability_365 END), 1) AS mean_availability_without_price
FROM listings AS l
JOIN neighborhoods AS n ON n.neighborhood_id = l.neighborhood_id
JOIN boroughs AS b      ON b.borough_id = n.borough_id
GROUP BY b.name
ORDER BY pct_without_price DESC;

-- name: errors_by_borough
-- Held-out error of every model in each borough (listing features only).
SELECT b.name                                            AS borough,
       p.model,
       COUNT(*)                                          AS n_listings,
       ROUND(AVG(ABS(p.predicted_usd - p.actual_usd)), 2) AS mae_usd,
       ROUND(AVG(p.predicted_usd - p.actual_usd), 2)      AS mean_error_usd
FROM predictions AS p
JOIN listings AS l      ON l.listing_id = p.listing_id
JOIN neighborhoods AS n ON n.neighborhood_id = l.neighborhood_id
JOIN boroughs AS b      ON b.borough_id = n.borough_id
WHERE p.feature_set = 'listing_only'
GROUP BY b.name, p.model
ORDER BY b.name, mae_usd;

-- name: errors_by_room_type
SELECT l.room_type,
       p.model,
       COUNT(*)                                          AS n_listings,
       ROUND(AVG(ABS(p.predicted_usd - p.actual_usd)), 2) AS mae_usd,
       ROUND(AVG(p.predicted_usd - p.actual_usd), 2)      AS mean_error_usd
FROM predictions AS p
JOIN listings AS l ON l.listing_id = p.listing_id
WHERE p.feature_set = 'listing_only'
GROUP BY l.room_type, p.model
ORDER BY l.room_type, mae_usd;

-- name: worst_neighborhoods_by_borough
-- The three neighborhoods with the highest random forest error in each borough,
-- among neighborhoods with at least 10 listings.
WITH neighborhood_error AS (
    SELECT b.name                                         AS borough,
           n.name                                         AS neighborhood,
           COUNT(*)                                       AS n_listings,
           AVG(ABS(p.predicted_usd - p.actual_usd))       AS mae_usd,
           AVG(p.predicted_usd - p.actual_usd)            AS mean_error_usd
    FROM predictions AS p
    JOIN listings AS l      ON l.listing_id = p.listing_id
    JOIN neighborhoods AS n ON n.neighborhood_id = l.neighborhood_id
    JOIN boroughs AS b      ON b.borough_id = n.borough_id
    WHERE p.feature_set = 'listing_only' AND p.model = 'random_forest'
    GROUP BY n.neighborhood_id
    HAVING COUNT(*) >= 10
),
ranked AS (
    SELECT *, RANK() OVER (PARTITION BY borough ORDER BY mae_usd DESC) AS rank_in_borough
    FROM neighborhood_error
)
SELECT borough, rank_in_borough, neighborhood, n_listings,
       ROUND(mae_usd, 2) AS mae_usd, ROUND(mean_error_usd, 2) AS mean_error_usd
FROM ranked
WHERE rank_in_borough <= 3
ORDER BY borough, rank_in_borough;

-- name: feature_set_comparison
-- Pooled MAE of each model with listing features only, plus single-tract and
-- plus buffer census features, on the same held-out listings.
SELECT model,
       ROUND(AVG(CASE WHEN feature_set = 'listing_only' THEN ABS(predicted_usd - actual_usd) END), 2) AS mae_listing_only,
       ROUND(AVG(CASE WHEN feature_set = 'single_tract' THEN ABS(predicted_usd - actual_usd) END), 2) AS mae_single_tract,
       ROUND(AVG(CASE WHEN feature_set = 'buffer'       THEN ABS(predicted_usd - actual_usd) END), 2) AS mae_buffer,
       ROUND(AVG(CASE WHEN feature_set = 'single_tract' THEN ABS(predicted_usd - actual_usd) END)
           - AVG(CASE WHEN feature_set = 'listing_only' THEN ABS(predicted_usd - actual_usd) END), 2) AS change_single_tract,
       ROUND(AVG(CASE WHEN feature_set = 'buffer'       THEN ABS(predicted_usd - actual_usd) END)
           - AVG(CASE WHEN feature_set = 'listing_only' THEN ABS(predicted_usd - actual_usd) END), 2) AS change_buffer
FROM predictions
GROUP BY model
ORDER BY mae_listing_only;

-- name: price_and_error_by_tract_income_quintile
-- Tracts split into income quintiles; asking price and random forest error of
-- the priced listings in each quintile.
WITH tract_quintile AS (
    SELECT geoid, median_income,
           NTILE(5) OVER (ORDER BY median_income) AS income_quintile
    FROM tract_census
    WHERE median_income IS NOT NULL
)
SELECT q.income_quintile,
       ROUND(MIN(q.median_income), 0)                       AS min_tract_income,
       ROUND(MAX(q.median_income), 0)                       AS max_tract_income,
       COUNT(DISTINCT q.geoid)                              AS n_tracts_with_listings,
       COUNT(*)                                             AS n_listings,
       ROUND(AVG(l.price_usd), 2)                           AS mean_price_usd,
       ROUND(AVG(ABS(p.predicted_usd - p.actual_usd)), 2)   AS rf_mae_usd
FROM tract_quintile AS q
JOIN listings AS l    ON l.tract_geoid = q.geoid AND l.has_valid_price = 1
JOIN predictions AS p ON p.listing_id = l.listing_id
                     AND p.feature_set = 'listing_only' AND p.model = 'random_forest'
GROUP BY q.income_quintile
ORDER BY q.income_quintile;

-- name: random_forest_predictions
-- Every held-out random forest prediction (listing features only), for the
-- predicted-versus-actual figure.
SELECT p.listing_id, b.name AS borough, l.room_type, p.fold,
       p.actual_usd, p.predicted_usd
FROM predictions AS p
JOIN listings AS l      ON l.listing_id = p.listing_id
JOIN neighborhoods AS n ON n.neighborhood_id = l.neighborhood_id
JOIN boroughs AS b      ON b.borough_id = n.borough_id
WHERE p.feature_set = 'listing_only' AND p.model = 'random_forest'
ORDER BY p.listing_id;
