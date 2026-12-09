"""End-to-end tests of the pipeline command on a small synthetic listings file."""
import sys

import pandas as pd
import pytest

from airbnb_price import cli

LISTING_ONLY_OUTPUTS = [
    "cleaning_summary.json", "price_diagnostics.json", "fold_metrics.csv", "model_summary.csv",
    "errors_by_borough.csv", "errors_by_room_type.csv", "errors_by_neighborhood.csv",
    "missing_price_by_borough.csv", "missing_price_by_room_type.csv", "missing_price_numeric.csv",
    "errors_by_group.png", "errors_by_neighborhood.png", "missing_price_comparison.png",
    "errors_by_actual_price_quintile.csv", "errors_by_predicted_price_quintile.csv", "bias_by_price_quintile.png",
    "feature_importance.csv", "feature_importance_by_fold.csv", "feature_importance.png",
    "correlation_matrix.csv", "correlation_with_log_price.csv", "correlation_heatmap.png",
    "model_comparison_ci.csv",
]


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["airbnb_price", *map(str, args)])
    cli.main()


def test_skip_census_writes_listing_outputs_and_removes_stale_census_files(tmp_path, monkeypatch, synthetic_listings_file):
    out = tmp_path / "out"
    out.mkdir()
    (out / "census_comparison.csv").write_text("stale")
    run(monkeypatch, "--listings", synthetic_listings_file, "--output-dir", out, "--skip-census")

    for name in LISTING_ONLY_OUTPUTS:
        assert (out / name).exists(), name
    for name in cli.CENSUS_OUTPUTS:
        assert not (out / name).exists(), name
    missing = pd.read_csv(out / "missing_price_by_borough.csv")
    assert missing["n_without_price"].sum() == 20
    assert missing["n_with_price"].sum() == 300


def test_census_failure_falls_back_to_listing_only(tmp_path, monkeypatch, synthetic_listings_file, capsys):
    import airbnb_price.census as census

    def offline(_):
        raise OSError("no network")

    monkeypatch.setattr(census, "download_census", offline)
    out = tmp_path / "out"
    run(monkeypatch, "--listings", synthetic_listings_file, "--output-dir", out, "--census-dir", tmp_path / "empty")

    assert "Census step failed" in capsys.readouterr().out
    assert (out / "model_summary.csv").exists()
    assert not (out / "census_comparison.csv").exists()


def test_skip_census_reports_only_listing_only_comparisons(tmp_path, monkeypatch, synthetic_listings_file):
    out = tmp_path / "out"
    run(monkeypatch, "--listings", synthetic_listings_file, "--output-dir", out, "--skip-census")
    intervals = pd.read_csv(out / "model_comparison_ci.csv")
    assert set(intervals["run_a"]) == {"listing_only"} and set(intervals["run_b"]) == {"listing_only"}
    assert len(intervals) == 4
    assert (intervals["ci_low_usd"] <= intervals["difference_usd"]).all()
    assert (intervals["difference_usd"] <= intervals["ci_high_usd"]).all()
