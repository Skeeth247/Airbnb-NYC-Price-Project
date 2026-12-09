"""Unit tests for the correlation study."""
import numpy as np
import pandas as pd
import pytest

from airbnb_price.explore import correlation_study
from airbnb_price.figures import plot_correlation_heatmap


def _frame():
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 10, 500)
    return pd.DataFrame(
        {
            "price_usd_per_night": np.exp(1 + 0.3 * x),  # log price is exactly linear in x
            "x": x,
            "neg": -x,
            "noise": rng.normal(size=500),
            "gappy": np.where(np.arange(500) % 2 == 0, x, np.nan),
        }
    )


def test_correlations_match_known_relationships():
    result = correlation_study(_frame(), ["x", "neg", "noise", "gappy"])
    table = result["correlation_with_log_price"].set_index("feature")
    assert table.loc["x", "spearman_rho"] == pytest.approx(1.0)
    assert table.loc["x", "pearson_r_log_price"] == pytest.approx(1.0)
    assert table.loc["neg", "spearman_rho"] == pytest.approx(-1.0)
    assert abs(table.loc["noise", "spearman_rho"]) < 0.15
    # Missing values are dropped pairwise, not filled.
    assert table.loc["gappy", "n_listings"] == 250
    assert table.loc["gappy", "pct_missing"] == pytest.approx(50.0)
    # Sorted by absolute correlation; the noise column comes last.
    assert result["correlation_with_log_price"]["feature"].iloc[-1] == "noise"


def test_matrix_is_symmetric_with_log_price_first(tmp_path):
    matrix = correlation_study(_frame(), ["x", "noise"])["correlation_matrix"]
    assert matrix["variable"].tolist() == ["log_price", "x", "noise"]
    values = matrix.set_index("variable").to_numpy()
    assert np.allclose(values, values.T) and np.allclose(np.diag(values), 1.0)
    path = plot_correlation_heatmap(matrix, tmp_path / "heat.png")
    assert path.stat().st_size > 5_000


def test_unknown_columns_are_ignored():
    table = correlation_study(_frame(), ["x", "not_a_column"])["correlation_with_log_price"]
    assert table["feature"].tolist() == ["x"]
