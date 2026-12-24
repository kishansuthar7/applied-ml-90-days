"""Targeted unit tests for the India EV forecasting experiments (26-37).

These tests import the existing experiment scripts without executing their
main() functions. File-writing functions are redirected to pytest's temporary
folders so running the suite does not overwrite the project's existing outputs.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "week-01-ml-foundations" / "experiments"


def _load_experiment(filename: str):
    """Load an experiment whose filename starts with a numeric prefix."""
    path = EXPERIMENTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Experiment script not found: {path}")

    module_name = f"_pytest_{path.stem}"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load experiment script: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def exp():
    """Load only modules needed by the focused unit tests."""
    names = [
        "26_eda_india_ev_sales.py",
        "27_distribution_histogram_fix.py",
        "28_temporal_change_outliers.py",
        "30_prepare_forecasting_datasets.py",
        "31_create_forecasting_splits.py",
        "32_arima_sarima_model_selection.py",
        "33_rolling_origin_validation.py",
        "35_final_test_evaluation.py",
        "37_forecast_uncertainty_audit.py",
    ]
    return {Path(name).stem: _load_experiment(name) for name in names}


def _monthly_dates(start: str, periods: int) -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=periods, freq="MS")


def test_all_india_ev_experiment_scripts_25_to_37_compile():
    scripts = sorted(
        path for path in EXPERIMENTS_DIR.glob("*.py")
        if path.name.split("_", 1)[0].isdigit()
        and 25 <= int(path.name.split("_", 1)[0]) <= 37
    )
    assert len(scripts) == 13, "Expected all 13 experiment scripts (25-37)."

    for path in scripts:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")


# ---------------------------------------------------------------------------
# EDA and data-quality preparation
# ---------------------------------------------------------------------------


def test_calendar_audit_keeps_missing_month_as_nan(exp, tmp_path, monkeypatch):
    module = exp["26_eda_india_ev_sales"]
    monkeypatch.setattr(module, "EDA_OUTPUT_DIR", tmp_path)

    source = pd.DataFrame(
        {
            "month_date": pd.to_datetime(["2020-01-01", "2020-03-01"]),
            "total_ev_sales": [100.0, 300.0],
        }
    )

    calendar, full_calendar = module.create_calendar_audit(source)

    assert len(calendar) == 3
    assert len(full_calendar) == 3
    assert pd.isna(calendar.loc[1, "total_ev_sales"])
    assert calendar.loc[0, "total_ev_sales"] == 100.0
    assert calendar.loc[2, "total_ev_sales"] == 300.0
    assert (tmp_path / "missing_months.csv").exists()
    assert (tmp_path / "calendar_monthly_sales.csv").exists()


def test_log_histogram_accounts_for_every_positive_observation(exp):
    module = exp["27_distribution_histogram_fix"]
    sales = np.array([10.0, 25.0, 100.0, 500.0, 2_000.0])

    log_sales, counts, edges, centers = module.calculate_log_histogram(sales)

    assert len(log_sales) == len(sales)
    assert int(counts.sum()) == len(sales)
    assert len(edges) == module.NUMBER_OF_BINS + 1
    assert len(centers) == module.NUMBER_OF_BINS
    np.testing.assert_allclose(log_sales, np.log10(sales))


def test_calendar_reindex_preserves_a_missing_observation_as_nan(exp):
    module = exp["28_temporal_change_outliers"]
    source = pd.DataFrame(
        {
            "month_date": pd.to_datetime(["2020-01-01", "2020-03-01"]),
            "total_ev_sales": [100.0, 300.0],
        }
    )

    calendar = module.create_calendar(source)

    assert len(calendar) == 3
    assert pd.isna(calendar.loc[1, "total_ev_sales"])
    assert calendar.loc[1, "month_date"] == pd.Timestamp("2020-02-01")


def test_rolling_mad_ignores_non_finite_values_and_enforces_minimum_history(exp):
    module = exp["28_temporal_change_outliers"]

    mad = module.calculate_rolling_mad(
        np.array([1, 2, 3, 4, 5, 6, 7, 8, np.nan], dtype=float)
    )
    assert mad == pytest.approx(2.0)

    insufficient = module.calculate_rolling_mad(
        np.array([1, 2, 3, 4, 5, 6, 7, np.nan], dtype=float)
    )
    assert np.isnan(insufficient)


def test_outlier_score_flags_a_large_change_against_prior_history(exp):
    module = exp["28_temporal_change_outliers"]
    monthly_changes = np.array(
        [0.01, 0.03, -0.02, 0.02, 0.00, 0.01, 0.04, -0.01,
         0.02, 0.00, 0.03, -0.02, 0.02, 0.01, 1.00],
        dtype=float,
    )
    log_sales = np.log(1_000.0) + np.r_[0.0, np.cumsum(monthly_changes)]
    dates = _monthly_dates("2020-01-01", len(log_sales))
    calendar = pd.DataFrame(
        {"month_date": dates, "total_ev_sales": np.exp(log_sales)}
    )

    scored = module.calculate_outlier_scores(calendar)
    latest = scored.iloc[-1]

    assert latest["is_latest_available_month"]
    assert latest["is_outlier_candidate"]
    assert latest["robust_change_score"] > module.ROBUST_Z_THRESHOLD


def test_model_variant_imputes_only_the_missing_month_in_model_input(
    exp, monkeypatch
):
    module = exp["30_prepare_forecasting_datasets"]
    start = pd.Timestamp("2020-01-01")
    missing = pd.Timestamp("2020-02-01")
    cutoff = pd.Timestamp("2020-03-01")

    monkeypatch.setattr(module, "EXPECTED_START", start)
    monkeypatch.setattr(module, "EXPECTED_MISSING_MONTH", missing)
    # pandas time interpolation weights by elapsed calendar days: Jan 1 to
    # Feb 1 is 31 of the 60 days between Jan 1 and Mar 1.
    expected_interpolation = float(100.0 * 4.0 ** (31.0 / 60.0))
    monkeypatch.setattr(module, "EXPECTED_MAY_INTERPOLATION", expected_interpolation)
    monkeypatch.setattr(module, "INTERPOLATION_TOLERANCE", 1e-8)

    source = pd.DataFrame(
        {
            "month_date": [start, cutoff],
            "total_ev_sales": [100.0, 400.0],
            "vehicle_categories": [2.0, 3.0],
        }
    )

    prepared, details = module.build_model_variant(
        source_df=source,
        cutoff=cutoff,
        variant_name="unit_test_primary",
        flag_august_endpoint=False,
    )

    imputed_row = prepared.loc[prepared["month_date"] == missing].iloc[0]
    assert len(prepared) == 3
    assert pd.isna(imputed_row["sales_observed"])
    assert imputed_row["sales_model_input"] == pytest.approx(expected_interpolation)
    assert bool(imputed_row["is_imputed"])
    assert not prepared["is_potentially_incomplete_endpoint"].any()
    assert prepared.loc[0, "sales_model_input"] == 100.0
    assert prepared.loc[2, "sales_model_input"] == 400.0
    assert details["imputed_months"] == 1
    assert details["observed_months"] == 2


# ---------------------------------------------------------------------------
# Chronological splits and baseline forecasts
# ---------------------------------------------------------------------------


def test_chronological_splits_are_disjoint_and_have_expected_boundaries(
    exp, tmp_path, monkeypatch
):
    module = exp["31_create_forecasting_splits"]
    monkeypatch.setattr(module, "TRAIN_END", pd.Timestamp("2021-12-01"))
    monkeypatch.setattr(module, "VALIDATION_START", pd.Timestamp("2022-01-01"))
    monkeypatch.setattr(module, "VALIDATION_END", pd.Timestamp("2022-12-01"))
    monkeypatch.setattr(module, "TEST_START", pd.Timestamp("2023-01-01"))
    monkeypatch.setattr(module, "TEST_END", pd.Timestamp("2023-02-01"))
    monkeypatch.setattr(
        module,
        "EXPECTED_COUNTS",
        {
            "train_calendar_months": 12,
            "train_observed_months": 12,
            "validation_months": 12,
            "test_months": 2,
            "train_validation_months": 24,
        },
    )
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)

    dates = _monthly_dates("2021-01-01", 26)
    data = pd.DataFrame(
        {
            "month_date": dates,
            "sales_observed": np.arange(100.0, 126.0),
            "sales_model_input": np.arange(100.0, 126.0),
            "is_imputed": False,
        }
    )

    train, validation, test, train_validation = module.create_splits(data)

    assert len(train) == 12
    assert len(validation) == 12
    assert len(test) == 2
    assert len(train_validation) == 24
    assert train["month_date"].max() < validation["month_date"].min()
    assert validation["month_date"].max() < test["month_date"].min()
    assert all((tmp_path / name).exists() for name in [
        "train.csv", "validation.csv", "test.csv",
        "train_plus_validation_for_test.csv",
    ])


def test_baseline_forecasts_use_training_values_not_future_actuals(exp):
    module = exp["31_create_forecasting_splits"]
    reference_dates = _monthly_dates("2022-01-01", 12)
    reference = pd.DataFrame(
        {
            "month_date": reference_dates,
            "sales_model_input": np.arange(1_000.0, 1_012.0),
        }
    )
    forecast = pd.DataFrame(
        {
            "month_date": _monthly_dates("2023-01-01", 2),
            "sales_observed": [9_000.0, 10_000.0],
        }
    )

    result = module.generate_baseline_forecasts(reference, forecast, "unit_test")

    assert result.loc[0, "naive_prediction"] == 1_011.0
    assert result.loc[1, "naive_prediction"] == 1_011.0
    assert result.loc[0, "seasonal_naive_prediction"] == 1_000.0
    assert result.loc[1, "seasonal_naive_prediction"] == 1_001.0
    assert result.loc[0, "actual_sales"] == 9_000.0


def test_split_metric_function_returns_expected_errors_and_rejects_bad_inputs(exp):
    module = exp["31_create_forecasting_splits"]
    actual = np.array([100.0, 200.0])
    predicted = np.array([90.0, 220.0])

    metrics = module.calculate_metrics(actual, predicted)

    assert metrics["mae"] == pytest.approx(15.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(250.0))
    assert metrics["mape_pct"] == pytest.approx(10.0)
    assert metrics["wape_pct"] == pytest.approx(10.0)
    assert metrics["smape_pct"] == pytest.approx(
        np.mean([20 / 190, 40 / 420]) * 100
    )

    with pytest.raises(ValueError, match="lengths differ"):
        module.calculate_metrics([100.0], [100.0, 110.0])
    with pytest.raises(ValueError, match="empty"):
        module.calculate_metrics([], [])
    with pytest.raises(ValueError, match="Zero actual"):
        module.calculate_metrics([0.0], [1.0])


# ---------------------------------------------------------------------------
# Independent metric implementations and rolling-origin helpers
# ---------------------------------------------------------------------------


def test_statistical_model_metric_functions_agree_on_same_input(exp):
    actual = np.array([100.0, 200.0, 150.0])
    predicted = np.array([90.0, 220.0, 150.0])

    modules = [
        exp["31_create_forecasting_splits"],
        exp["32_arima_sarima_model_selection"],
        exp["33_rolling_origin_validation"],
        exp["35_final_test_evaluation"],
    ]
    results = [module.calculate_metrics(actual, predicted) for module in modules]

    for key in ("mae", "rmse", "mape_pct", "wape_pct", "smape_pct"):
        values = [result[key] for result in results]
        assert max(values) - min(values) < 1e-10, f"Metric mismatch: {key}"


def test_rolling_origin_baseline_forecast_repeats_last_training_value(exp):
    module = exp["33_rolling_origin_validation"]
    training_dates = _monthly_dates("2022-01-01", 12)
    validation_dates = _monthly_dates("2023-01-01", 12)
    training = pd.DataFrame(
        {
            "month_date": training_dates,
            "sales_model_input": np.arange(500.0, 512.0),
        }
    )
    validation = pd.DataFrame(
        {
            "month_date": validation_dates,
            "sales_observed": np.arange(700.0, 712.0),
        }
    )

    result = module.forecast_baseline(
        training, validation, "fold_unit", "naive"
    )

    assert len(result) == 12
    assert result["predicted_sales"].eq(511.0).all()
    assert result["actual_sales"].iloc[0] == 700.0


def test_final_test_metrics_report_error_sign_convention(exp):
    module = exp["35_final_test_evaluation"]
    metrics = module.calculate_metrics(
        np.array([100.0, 200.0]),
        np.array([110.0, 180.0]),
    )

    # Error is actual minus prediction: negative means overprediction.
    assert metrics["mean_error_actual_minus_predicted"] == pytest.approx(5.0)
    assert metrics["mae"] == pytest.approx(15.0)


# ---------------------------------------------------------------------------
# Forecast uncertainty audit
# ---------------------------------------------------------------------------


def test_uncertainty_enrichment_classifies_error_direction_and_horizon(exp):
    module = exp["37_forecast_uncertainty_audit"]
    source = pd.DataFrame(
        {
            "model_name": ["demo"] * 4,
            "fold": ["fold_1"] * 4,
            "forecast_horizon": [1, 4, 7, 12],
            "actual_sales": [110.0, 90.0, 100.0, 120.0],
            "predicted_sales": [100.0, 100.0, 100.0, 100.0],
        }
    )

    result = module.enrich_forecasts(source)

    assert result["error_direction"].tolist() == [
        "underprediction", "overprediction", "exact", "underprediction"
    ]
    assert result["horizon_bucket"].tolist() == [
        "1-3 months", "4-6 months", "7-9 months", "10-12 months"
    ]
    assert result.loc[0, "forecast_error"] == 10.0
    assert result.loc[1, "forecast_error"] == -10.0


def test_uncertainty_metrics_calculate_signed_error_and_counts(exp):
    module = exp["37_forecast_uncertainty_audit"]
    source = pd.DataFrame(
        {
            "actual_sales": [110.0, 90.0, 100.0],
            "predicted_sales": [100.0, 100.0, 100.0],
            "absolute_error_pct_actual": [100 / 11, 100 / 9, 0.0],
        }
    )

    metrics = module.calculate_metrics(source)

    assert metrics["observations"] == 3
    assert metrics["underprediction_count"] == 1
    assert metrics["overprediction_count"] == 1
    assert metrics["mean_signed_error"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(20 / 3)


def test_horizon_metrics_write_expected_model_horizon_rows(
    exp, tmp_path, monkeypatch
):
    module = exp["37_forecast_uncertainty_audit"]
    monkeypatch.setattr(module, "EXPECTED_MODELS", ["demo"])
    monkeypatch.setattr(module, "EXPECTED_HORIZON", 3)
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)

    source = pd.DataFrame(
        {
            "model_name": ["demo"] * 3,
            "forecast_horizon": [1, 2, 3],
            "actual_sales": [100.0, 110.0, 120.0],
            "predicted_sales": [95.0, 105.0, 125.0],
            "absolute_error_pct_actual": [5.0, 5.0 / 110 * 100, 5.0 / 120 * 100],
        }
    )

    result = module.calculate_horizon_metrics(source)

    assert len(result) == 3
    assert result["forecast_horizon"].tolist() == [1, 2, 3]
    assert (tmp_path / "rolling_horizon_metrics.csv").exists()


def test_bucket_metrics_produce_four_descriptive_quantile_rows(
    exp, tmp_path, monkeypatch
):
    module = exp["37_forecast_uncertainty_audit"]
    monkeypatch.setattr(module, "EXPECTED_MODELS", ["demo"])
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)

    bucket_names = list(module.HORIZON_BUCKETS)
    rows = []
    for bucket_name in bucket_names:
        for index in range(15):
            actual = 100.0 + index
            predicted = actual - (index % 4)
            absolute_error = abs(actual - predicted)
            rows.append(
                {
                    "model_name": "demo",
                    "horizon_bucket": bucket_name,
                    "actual_sales": actual,
                    "predicted_sales": predicted,
                    "absolute_error_pct_actual": absolute_error / actual * 100,
                    "absolute_error_pct_forecast": absolute_error / predicted * 100,
                }
            )

    bucket_metrics, quantiles = module.calculate_bucket_metrics(pd.DataFrame(rows))

    assert len(bucket_metrics) == 4
    assert len(quantiles) == 4
    assert quantiles["observations"].eq(15).all()
    assert quantiles["interpretation"].str.contains("not a calibrated prediction interval").all()
    assert (tmp_path / "horizon_bucket_metrics.csv").exists()
    assert (tmp_path / "historical_error_quantiles.csv").exists()


def test_fold_metrics_require_and_summarize_twelve_month_fold(
    exp, tmp_path, monkeypatch
):
    module = exp["37_forecast_uncertainty_audit"]
    monkeypatch.setattr(module, "EXPECTED_MODELS", ["demo"])
    monkeypatch.setattr(module, "EXPECTED_FOLD_COUNT", 1)
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)

    dates = _monthly_dates("2022-01-01", 12)
    actual = np.arange(100.0, 112.0)
    predicted = actual - 2.0
    source = pd.DataFrame(
        {
            "fold": "fold_1",
            "fold_cutoff": pd.Timestamp("2021-12-01"),
            "month_date": dates,
            "model_name": "demo",
            "actual_sales": actual,
            "predicted_sales": predicted,
            "absolute_error_pct_actual": np.abs(actual - predicted) / actual * 100,
        }
    )

    result = module.calculate_fold_metrics(source)

    assert len(result) == 1
    assert result.loc[0, "observations"] == 12
    assert result.loc[0, "validation_year"] == 2022
    assert result.loc[0, "wape_pct"] > 0
    assert (tmp_path / "fold_level_error_metrics.csv").exists()


def test_overall_metrics_compare_each_model_to_naive_by_fold(
    exp, tmp_path, monkeypatch
):
    module = exp["37_forecast_uncertainty_audit"]
    monkeypatch.setattr(module, "EXPECTED_MODELS", ["naive", "demo"])
    monkeypatch.setattr(module, "EXPECTED_FOLD_COUNT", 2)
    monkeypatch.setattr(module, "BASELINE_MODEL", "naive")
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)

    rows = []
    for fold in ["fold_1", "fold_2"]:
        for model_name, predictions in [
            ("naive", [90.0, 190.0]),
            ("demo", [98.0, 198.0]),
        ]:
            for actual, predicted in zip([100.0, 200.0], predictions):
                absolute_error = abs(actual - predicted)
                rows.append(
                    {
                        "model_name": model_name,
                        "fold": fold,
                        "actual_sales": actual,
                        "predicted_sales": predicted,
                        "absolute_error_pct_actual": absolute_error / actual * 100,
                    }
                )

    forecasts = pd.DataFrame(rows)
    fold_metrics = pd.DataFrame(
        [
            {"fold": fold, "model_name": "naive", "wape_pct": 10.0}
            for fold in ["fold_1", "fold_2"]
        ]
        + [
            {"fold": fold, "model_name": "demo", "wape_pct": 2.0}
            for fold in ["fold_1", "fold_2"]
        ]
    )

    result = module.calculate_overall_metrics(forecasts, fold_metrics)
    demo = result.loc[result["model_name"] == "demo"].iloc[0]

    assert demo["folds_beating_naive"] == 2
    assert demo["folds_compared"] == 2
    assert demo["pooled_wape_improvement_vs_naive_pct"] > 0
    assert (tmp_path / "pooled_model_stability_metrics.csv").exists()
