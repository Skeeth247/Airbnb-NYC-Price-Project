"""Unit tests for the report figures."""
import pandas as pd
import pytest

from airbnb_price.figures import (
    make_figures,
    plot_bias_by_quintile,
    plot_census_comparison,
    plot_census_methods,
    plot_errors_by_group,
    plot_feature_importance,
    plot_missing_price,
    plot_neighborhood_errors,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MODELS = ["random_forest", "city_median_baseline"]


def _is_png(path):
    return path.exists() and path.stat().st_size > 5_000 and path.read_bytes()[:8] == PNG_MAGIC


def _errors(column, groups):
    rows = []
    for i, group in enumerate(groups):
        for model in MODELS:
            rows.append({column: group, "model": model, "n_listings": 100 + i, "mae_usd": 50.0 + 10 * i + (20 if model != "random_forest" else 0)})
    return pd.DataFrame(rows)


@pytest.fixture
def tables(tmp_path):
    borough = _errors("neighbourhood_group_cleansed", ["Manhattan", "Queens"])
    room = _errors("room_type", ["Private room", "Hotel room"])
    hoods = pd.DataFrame(
        {
            "neighbourhood_group_cleansed": ["Manhattan"] * 6,
            "neighbourhood_cleansed": [f"Hood{i}" for i in range(6)],
            "model": ["random_forest"] * 6,
            "n_listings": [40, 50, 60, 70, 10, 80],
            "mae_usd": [300.0, 200.0, 100.0, 50.0, 999.0, 25.0],
        }
    )
    missing_borough = pd.DataFrame({"neighbourhood_group_cleansed": ["Manhattan", "Queens"], "pct_without_price": [36.0, 30.0]})
    missing_numeric = pd.DataFrame(
        {
            "variable": ["availability_365", "amenities_count"],
            "with_price_median": [276.0, 30.0],
            "without_price_median": [0.0, 22.0],
        }
    )
    comparison = pd.DataFrame(
        {
            "evaluation_scenario": ["primary_all_prices"] * 3,
            "model": ["random_forest", "hist_gradient_boosting", "linear_regression"],
            "mean_mae_usd_listing_only": [150.0, 155.0, 293.0],
            "mean_mae_usd_with_census": [153.0, 156.0, 187.0],
        }
    )
    return {
        "errors_by_borough": borough,
        "errors_by_room_type": room,
        "errors_by_neighborhood": hoods,
        "missing_price_by_borough": missing_borough,
        "missing_price_numeric": missing_numeric,
        "census_comparison": comparison,
    }


def test_each_plot_writes_a_png(tmp_path, tables):
    assert _is_png(plot_errors_by_group(tables["errors_by_borough"], tables["errors_by_room_type"], tmp_path / "a.png"))
    assert _is_png(plot_neighborhood_errors(tables["errors_by_neighborhood"], tmp_path / "b.png", n=2, min_listings=30))
    assert _is_png(plot_missing_price(tables["missing_price_by_borough"], tables["missing_price_numeric"], tmp_path / "c.png"))
    assert _is_png(plot_census_comparison(tables["census_comparison"], tmp_path / "d.png"))


def test_neighborhood_plot_skips_small_neighborhoods(tmp_path, tables, monkeypatch):
    captured = {}
    import matplotlib.axes

    original = matplotlib.axes.Axes.set_yticklabels

    def spy(self, labels, *args, **kwargs):
        captured["labels"] = list(labels)
        return original(self, labels, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "set_yticklabels", spy)
    plot_neighborhood_errors(tables["errors_by_neighborhood"], tmp_path / "b.png", n=2, min_listings=30)
    # Hood4 has the largest error but only 10 listings, so it is left out.
    assert not any(label.startswith("Hood4") for label in captured["labels"])
    assert captured["labels"][0].startswith("Hood0")  # worst eligible first
    assert captured["labels"][-1].startswith("Hood5")  # best eligible last


def test_make_figures_uses_whatever_tables_exist(tmp_path, tables):
    for name, table in tables.items():
        if name != "census_comparison":
            table.to_csv(tmp_path / f"{name}.csv", index=False)
    made = {p.name for p in make_figures(tmp_path)}
    assert made == {"errors_by_group.png", "errors_by_neighborhood.png", "missing_price_comparison.png"}

    tables["census_comparison"].to_csv(tmp_path / "census_comparison.csv", index=False)
    made = {p.name for p in make_figures(tmp_path)}
    assert "census_comparison.png" in made
    assert all(_is_png(tmp_path / name) for name in made)


def test_make_figures_with_no_tables_makes_nothing(tmp_path):
    assert make_figures(tmp_path) == []


def test_feature_importance_plot_writes_a_png(tmp_path):
    importance = pd.DataFrame(
        {
            "feature": ["accommodates", "latitude", "amenities_count", "neighbourhood_cleansed"],
            "mean_mae_increase_usd": [40.0, 12.5, 1.0, -0.2],
            "sd_across_folds_usd": [5.0, 3.0, 0.5, 0.1],
        }
    )
    assert _is_png(plot_feature_importance(importance, tmp_path / "fi.png"))


def test_bias_plot_writes_a_png(tmp_path):
    rows = []
    for model in ["random_forest", "neighborhood_median_fallback"]:
        for q in range(1, 6):
            rows.append({"model": model, "price_quintile": q, "bin_min_usd": 50.0 * q, "bin_max_usd": 50.0 * q + 49,
                         "mean_error_usd": 60.0 - 30 * q})
    table = pd.DataFrame(rows)
    assert _is_png(plot_bias_by_quintile(table, table, tmp_path / "bias.png"))


def test_census_methods_plot_writes_a_png(tmp_path):
    methods = pd.DataFrame(
        {
            "evaluation_scenario": ["primary_all_prices"] * 4,
            "model": ["random_forest", "hist_gradient_boosting", "linear_regression", "city_median_baseline"],
            "mae_usd_listing_only": [149.8, 155.4, 292.7, 204.9],
            "mae_usd_single_tract": [152.8, 155.9, 187.3, 204.9],
            "mae_usd_buffer": [152.4, 153.3, 186.5, 204.9],
        }
    )
    assert _is_png(plot_census_methods(methods, tmp_path / "methods.png"))


def test_make_figures_draws_census_methods_when_table_exists(tmp_path):
    methods = pd.DataFrame(
        {
            "evaluation_scenario": ["primary_all_prices"] * 3,
            "model": ["random_forest", "hist_gradient_boosting", "linear_regression"],
            "mae_usd_listing_only": [150.0, 155.0, 293.0],
            "mae_usd_single_tract": [153.0, 156.0, 187.0],
            "mae_usd_buffer": [152.0, 153.0, 186.0],
        }
    )
    methods.to_csv(tmp_path / "census_method_comparison.csv", index=False)
    made = {p.name for p in make_figures(tmp_path)}
    assert made == {"census_method_comparison.png"}


def test_predicted_vs_actual_is_drawn_from_the_sql_table(tmp_path):
    import numpy as np

    from airbnb_price.figures import plot_predicted_vs_actual

    rng = np.random.default_rng(0)
    actual = np.exp(rng.normal(5, 0.8, 500))
    predictions = pd.DataFrame({"actual_usd": actual, "predicted_usd": actual * np.exp(rng.normal(0, 0.3, 500))})
    predictions.loc[0, "predicted_usd"] = -20.0  # linear-style negative prediction must not break the log axes
    assert _is_png(plot_predicted_vs_actual(predictions, tmp_path / "pva.png"))
    predictions.to_csv(tmp_path / "sql_random_forest_predictions.csv", index=False)
    assert tmp_path / "predicted_vs_actual.png" in make_figures(tmp_path)
