
"""
INDIA EV MARKET INTELLIGENCE
Final Test Evaluation — SARIMA

Primary model:
    SARIMA(0,1,1)(1,0,0,12)

Pre-specified challenger:
    SARIMA(1,1,0)(1,0,0,12)

Fit period:
    January 2001 - December 2023

Final test:
    January 2024 - July 2024

Important:
    - Model parameters are fixed before test evaluation.
    - No test-based tuning or model switching.
    - Both models are refitted using train + validation.
    - Baseline forecasts are reused from the previous experiment.
    - Prediction intervals are exponentiated log-scale intervals.
    - Original source data is never modified.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

WEEK_ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
)

SPLIT_DIR = (
    BASE_DIR
    / "modeling"
    / "chronological-splits"
)

BASELINE_DIR = (
    BASE_DIR
    / "modeling"
    / "chronological-splits"
)

SELECTION_DIR = (
    BASE_DIR
    / "modeling"
    / "arima-sarima-selection"
)

OUTPUT_DIR = (
    BASE_DIR
    / "modeling"
    / "final-test-evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_VALIDATION_FILE = (
    SPLIT_DIR
    / "train_plus_validation_for_test.csv"
)

TEST_FILE = (
    SPLIT_DIR
    / "test.csv"
)

BASELINE_FORECASTS_FILE = (
    BASELINE_DIR
    / "baseline_forecasts.csv"
)

SELECTION_REPORT_FILE = (
    SELECTION_DIR
    / "model_selection_report.json"
)

MAX_ITERATIONS = 500

EXPECTED_FIT_MONTHS = 276
EXPECTED_TEST_MONTHS = 7

FIT_START = pd.Timestamp("2001-01-01")
FIT_END = pd.Timestamp("2023-12-01")

TEST_START = pd.Timestamp("2024-01-01")
TEST_END = pd.Timestamp("2024-07-01")


# ============================================================
# 2. PRE-SPECIFIED MODELS
# ============================================================

MODELS = [
    {
        "model_id": "S06",
        "model_name": "SARIMA(0,1,1)(1,0,0,12)",
        "role": "primary",
        "order": (0, 1, 1),
        "seasonal_order": (1, 0, 0, 12),
    },
    {
        "model_id": "S05",
        "model_name": "SARIMA(1,1,0)(1,0,0,12)",
        "role": "challenger",
        "order": (1, 1, 0),
        "seasonal_order": (1, 0, 0, 12),
    },
]


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_inputs():
    """Load refit data, test actuals and previously saved baselines."""

    print("\n[1/6] Loading final evaluation inputs...")

    required_files = [
        TRAIN_VALIDATION_FILE,
        TEST_FILE,
        BASELINE_FORECASTS_FILE,
        SELECTION_REPORT_FILE,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found:\n{file_path}"
            )

    fit_data = pd.read_csv(
        TRAIN_VALIDATION_FILE
    )

    test = pd.read_csv(
        TEST_FILE
    )

    baseline_forecasts = pd.read_csv(
        BASELINE_FORECASTS_FILE
    )

    with SELECTION_REPORT_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        selection_report = json.load(file)

    # Verify that S06 was selected before test evaluation.
    expected_primary = MODELS[0]["model_name"]

    if selection_report.get("selected_model") != expected_primary:
        raise ValueError(
            "Pre-specified primary model does not match "
            "the saved validation selection report."
        )

    for dataframe in [
        fit_data,
        test,
        baseline_forecasts,
    ]:
        dataframe["month_date"] = pd.to_datetime(
            dataframe["month_date"],
            errors="raise",
        )

    for column in [
        "sales_observed",
        "sales_model_input",
        "log_sales_model_input",
    ]:
        if column not in fit_data.columns:
            raise ValueError(
                f"Missing fit-data column: {column}"
            )

        fit_data[column] = pd.to_numeric(
            fit_data[column],
            errors="raise",
        )

    if not {
        "sales_observed",
        "sales_model_input",
        "is_imputed",
    }.issubset(test.columns):
        raise ValueError(
            "Test dataset is missing required columns."
        )

    fit_data = (
        fit_data.sort_values("month_date")
        .reset_index(drop=True)
    )

    test = (
        test.sort_values("month_date")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Refit data checks
    # --------------------------------------------------------

    if len(fit_data) != EXPECTED_FIT_MONTHS:
        raise ValueError(
            f"Expected {EXPECTED_FIT_MONTHS} fit months, "
            f"got {len(fit_data)}."
        )

    expected_fit_dates = pd.date_range(
        FIT_START,
        FIT_END,
        freq="MS",
    )

    if not pd.DatetimeIndex(
        fit_data["month_date"]
    ).equals(expected_fit_dates):
        raise ValueError(
            "Refit period is not a continuous monthly calendar."
        )

    if fit_data["month_date"].max() != FIT_END:
        raise ValueError("Unexpected refit cutoff.")

    if int(fit_data["is_imputed"].sum()) != 1:
        raise ValueError(
            "Expected one imputed value in refit dataset."
        )

    log_values = fit_data[
        "log_sales_model_input"
    ].to_numpy(dtype=float)

    if not np.isfinite(log_values).all():
        raise ValueError(
            "Invalid log-sales values in refit data."
        )

    if not np.allclose(
        np.exp(log_values),
        fit_data["sales_model_input"].to_numpy(dtype=float),
        rtol=1e-7,
        atol=1e-7,
    ):
        raise ValueError(
            "Log-sales reconstruction failed."
        )

    # --------------------------------------------------------
    # Test period checks
    # --------------------------------------------------------

    if len(test) != EXPECTED_TEST_MONTHS:
        raise ValueError(
            f"Expected 7 test months, got {len(test)}."
        )

    expected_test_dates = pd.date_range(
        TEST_START,
        TEST_END,
        freq="MS",
    )

    if not pd.DatetimeIndex(
        test["month_date"]
    ).equals(expected_test_dates):
        raise ValueError(
            "Test calendar is not continuous."
        )

    if test["sales_observed"].isna().any():
        raise ValueError(
            "Missing actual test observations."
        )

    if test["is_imputed"].astype(bool).any():
        raise ValueError(
            "Imputed test observations are not allowed."
        )

    actual_values = test[
        "sales_observed"
    ].to_numpy(dtype=float)

    if not np.isfinite(actual_values).all():
        raise ValueError("Invalid test actuals.")

    if (actual_values <= 0).any():
        raise ValueError("Test actuals must be positive.")

    # --------------------------------------------------------
    # Baseline checks
    # --------------------------------------------------------

        # --------------------------------------------------------
    # Baseline checks
    # --------------------------------------------------------

    baseline_test = baseline_forecasts.loc[
        baseline_forecasts["split"] == "test"
    ].copy()

    required_baseline_columns = {
        "month_date",
        "split",
        "actual_sales",
        "naive_prediction",
        "naive_reference_month",
        "seasonal_naive_prediction",
        "seasonal_naive_reference_month",
    }

    missing_baseline_columns = (
        required_baseline_columns.difference(
            baseline_test.columns
        )
    )

    if missing_baseline_columns:
        raise ValueError(
            "Baseline CSV is missing required columns: "
            f"{sorted(missing_baseline_columns)}"
        )

    # Both baseline forecasts are stored in the same row.
    if len(baseline_test) != 7:
        raise ValueError(
            f"Expected 7 saved test-baseline rows, "
            f"got {len(baseline_test)}."
        )

    if baseline_test["month_date"].nunique() != 7:
        raise ValueError(
            "Expected exactly seven unique baseline test dates."
        )

    baseline_test = (
        baseline_test.sort_values("month_date")
        .reset_index(drop=True)
    )

    expected_baseline_dates = pd.date_range(
        TEST_START,
        TEST_END,
        freq="MS",
    )

    if not pd.DatetimeIndex(
        baseline_test["month_date"]
    ).equals(expected_baseline_dates):
        raise ValueError(
            "Baseline test dates do not match the primary test period."
        )

    # Validate both baseline prediction columns.
    for column in [
        "naive_prediction",
        "seasonal_naive_prediction",
        "actual_sales",
    ]:
        baseline_test[column] = pd.to_numeric(
            baseline_test[column],
            errors="raise",
        )

        values = baseline_test[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid values in baseline column: {column}"
            )

        if (values <= 0).any():
            raise ValueError(
                f"Non-positive values in baseline column: {column}"
            )

    # Validate fixed-origin naive references.
    baseline_test["naive_reference_month"] = pd.to_datetime(
        baseline_test["naive_reference_month"],
        errors="raise",
    )

    baseline_test["seasonal_naive_reference_month"] = pd.to_datetime(
        baseline_test["seasonal_naive_reference_month"],
        errors="raise",
    )

    expected_naive_reference = pd.Timestamp(
        "2023-12-01"
    )

    if not baseline_test[
        "naive_reference_month"
    ].eq(expected_naive_reference).all():
        raise ValueError(
            "Naive baseline does not use the December 2023 "
            "fixed training endpoint."
        )

    expected_seasonal_references = (
        baseline_test["month_date"]
        - pd.DateOffset(months=12)
    )

    if not baseline_test[
        "seasonal_naive_reference_month"
    ].reset_index(drop=True).equals(
        expected_seasonal_references.reset_index(drop=True)
    ):
        raise ValueError(
            "Seasonal naive reference months are incorrect."
        )

    print(
        "Baseline test rows: "
        f"{len(baseline_test)}"
    )
    print(
        "Baseline prediction columns: "
        "naive and seasonal_naive verified."
    )

    # Confirm baseline actuals match test actuals.
    expected_actuals = (
        test.set_index("month_date")["sales_observed"]
    )

    for _, row in baseline_test.iterrows():
        actual = expected_actuals.loc[row["month_date"]]

        if not np.isclose(
            float(actual),
            float(row["actual_sales"]),
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(
                "Baseline actual does not match test dataset."
            )

    print(f"Refit months: {len(fit_data)}")
    print(f"Test months: {len(test)}")
    print("Primary model: S06")
    print("Challenger model: S05")
    print("Baseline forecasts: verified.")
    print("2024 test calendar: verified.")

    return fit_data, test, baseline_test


# ============================================================
# 4. FORECAST METRICS
# ============================================================

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    """Calculate error metrics on the original sales scale."""

    actual = np.asarray(
        actual,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted lengths differ."
        )

    if len(actual) == 0:
        raise ValueError(
            "Cannot evaluate an empty forecast."
        )

    if not np.isfinite(actual).all():
        raise ValueError("Non-finite actuals.")

    if not np.isfinite(predicted).all():
        raise ValueError("Non-finite predictions.")

    if (actual <= 0).any() or (predicted <= 0).any():
        raise ValueError(
            "Actual and predicted sales must be positive."
        )

    errors = actual - predicted

    mae = float(
        np.mean(np.abs(errors))
    )

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    mape = float(
        np.mean(np.abs(errors / actual)) * 100
    )

    wape = float(
        np.sum(np.abs(errors))
        / np.sum(actual)
        * 100
    )

    smape = float(
        np.mean(
            2 * np.abs(errors)
            / (
                np.abs(actual)
                + np.abs(predicted)
            )
        ) * 100
    )

    mean_error = float(
        np.mean(errors)
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "wape_pct": wape,
        "smape_pct": smape,
        "mean_error_actual_minus_predicted": mean_error,
    }


# ============================================================
# 5. FIT AND FORECAST ONE MODEL
# ============================================================

def fit_and_forecast(
    fit_data: pd.DataFrame,
    test: pd.DataFrame,
    candidate: dict,
) -> tuple[pd.DataFrame, dict]:
    """Refit a pre-specified model and generate seven test forecasts."""

    print(
        f"\nFitting {candidate['model_name']}..."
    )

    # Explicit monthly start frequency.
    fit_index = pd.date_range(
        start=FIT_START,
        periods=len(fit_data),
        freq="MS",
    )

    train_series = pd.Series(
        fit_data["log_sales_model_input"].to_numpy(dtype=float),
        index=fit_index,
        name="log_sales",
    )

    model = SARIMAX(
        train_series,
        order=candidate["order"],
        seasonal_order=candidate["seasonal_order"],
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        fitted = model.fit(
            disp=False,
            method="lbfgs",
            maxiter=MAX_ITERATIONS,
        )

    warning_messages = [
        (
            f"{warning.category.__name__}: "
            f"{warning.message}"
        )
        for warning in caught
    ]

    mle_retvals = getattr(
        fitted,
        "mle_retvals",
        {},
    )

    converged = bool(
        mle_retvals.get("converged", True)
    )

    if not converged:
        raise RuntimeError(
            f"{candidate['model_name']} failed to converge."
        )

    # --------------------------------------------------------
    # Fixed-origin seven-month forecast
    # --------------------------------------------------------

    forecast_result = fitted.get_forecast(
        steps=EXPECTED_TEST_MONTHS
    )

    forecast_summary = forecast_result.summary_frame(
        alpha=0.05
    )

    predicted_log = forecast_summary[
        "mean"
    ].to_numpy(dtype=float)

    lower_log = forecast_summary[
        "mean_ci_lower"
    ].to_numpy(dtype=float)

    upper_log = forecast_summary[
        "mean_ci_upper"
    ].to_numpy(dtype=float)

    for name, values in [
        ("predicted log", predicted_log),
        ("lower log interval", lower_log),
        ("upper log interval", upper_log),
    ]:
        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite {name} values."
            )

    # Exponentiate point forecasts and interval limits.
    predicted_sales = np.exp(predicted_log)
    lower_sales = np.exp(lower_log)
    upper_sales = np.exp(upper_log)

    if not (
        np.isfinite(predicted_sales).all()
        and np.isfinite(lower_sales).all()
        and np.isfinite(upper_sales).all()
    ):
        raise ValueError(
            "Non-finite sales forecasts or intervals."
        )

    if (predicted_sales <= 0).any():
        raise ValueError(
            "Non-positive predictions."
        )

    if (lower_sales > upper_sales).any():
        raise ValueError(
            "Invalid prediction interval bounds."
        )

    actual_sales = test[
        "sales_observed"
    ].to_numpy(dtype=float)

    if len(predicted_sales) != len(actual_sales):
        raise ValueError(
            "Forecast horizon does not match test length."
        )

    forecast_df = pd.DataFrame(
        {
            "model_id": candidate["model_id"],
            "model_name": candidate["model_name"],
            "role": candidate["role"],
            "month_date": test["month_date"],
            "actual_sales": actual_sales,
            "predicted_log_sales": predicted_log,
            "predicted_sales": predicted_sales,
            "prediction_lower_95": lower_sales,
            "prediction_upper_95": upper_sales,
            "forecast_error_actual_minus_predicted": (
                actual_sales - predicted_sales
            ),
            "actual_within_95_interval": (
                (actual_sales >= lower_sales)
                & (actual_sales <= upper_sales)
            ),
        }
    )

    metrics = calculate_metrics(
        actual_sales,
        predicted_sales,
    )

    # Prediction interval empirical coverage.
    coverage = float(
        forecast_df[
            "actual_within_95_interval"
        ].mean() * 100
    )

    metrics.update(
        {
            "model_id": candidate["model_id"],
            "model_name": candidate["model_name"],
            "role": candidate["role"],
            "observations": (len(test)),
            "converged": converged,
            "aic": float(fitted.aic),
            "bic": float(fitted.bic),
            "fit_warning_count": (len(warning_messages)),
            "fit_warnings": " | ".join(warning_messages),
            "prediction_interval_coverage_pct": coverage,
            "prediction_interval_expected_pct": 95.0,
            "back_transformation": (
                "exp(predicted_log_sales)"
            ),
        }
    )

    print(f"Converged: {converged}")
    print(f"AIC: {fitted.aic:.3f}")
    print(f"Test WAPE: {metrics['wape_pct']:.2f}%")
    print(f"Test RMSE: {metrics['rmse']:,.2f}")
    print(
        "Mean error (actual - predicted): "
        f"{metrics['mean_error_actual_minus_predicted']:,.2f}"
    )
    print(
        "Empirical 95% interval coverage: "
        f"{coverage:.2f}%"
    )

    if warning_messages:
        print("Fit warnings:")
        for message in warning_messages:
            print("  ", message)

    return forecast_df, metrics


# ============================================================
# 6. EVALUATE SAVED BASELINES
# ============================================================

def evaluate_baselines(
    baseline_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate test metrics using the previously saved baseline forecasts."""

    print("\nEvaluating saved baseline forecasts...")

    rows = []
    forecast_frames = []

    baseline_map = {
        "naive": "naive_prediction",
        "seasonal_naive": "seasonal_naive_prediction",
    }

    for model_name, prediction_column in baseline_map.items():

        selected = baseline_test[
            [
                "month_date",
                "actual_sales",
                prediction_column,
            ]
        ].copy()

        selected = (
            selected.sort_values("month_date")
            .reset_index(drop=True)
        )

        actual = selected[
            "actual_sales"
        ].to_numpy(dtype=float)

        predicted = selected[
            prediction_column
        ].to_numpy(dtype=float)

        metrics = calculate_metrics(
            actual,
            predicted,
        )

        rows.append(
            {
                "model_id": "BASELINE",
                "model_name": model_name,
                "role": "baseline",
                "observations": (len(selected)),
                **metrics,
                "converged": True,
                "aic": None,
                "bic": None,
                "fit_warning_count": 0,
                "fit_warnings": "",
                "prediction_interval_coverage_pct": None,
                "prediction_interval_expected_pct": None,
                "back_transformation": "original sales scale",
            }
        )

        frame = pd.DataFrame(
            {
                "model_id": "BASELINE",
                "model_name": model_name,
                "role": "baseline",
                "month_date": selected["month_date"],
                "actual_sales": actual,
                "predicted_sales": predicted,
                "prediction_lower_95": np.nan,
                "prediction_upper_95": np.nan,
                "forecast_error_actual_minus_predicted": (
                    actual - predicted
                ),
                "actual_within_95_interval": pd.NA,
            }
        )

        forecast_frames.append(frame)

    return (
        pd.DataFrame(rows),
        pd.concat(
            forecast_frames,
            ignore_index=True,
        ),
    )


# ============================================================
# 7. COMBINE RESULTS
# ============================================================

def build_comparison(
    model_metrics: list[dict],
    baseline_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Combine model results and baseline results."""

    model_df = pd.DataFrame(model_metrics)

    comparison = pd.concat(
        [
            baseline_metrics,
            model_df,
        ],
        ignore_index=True,
    )

    return comparison.sort_values(
        "wape_pct"
    ).reset_index(drop=True)


# ============================================================
# 8. SAVE REPORTS
# ============================================================

def save_reports(
    comparison: pd.DataFrame,
    model_forecasts: pd.DataFrame,
    baseline_forecasts: pd.DataFrame,
) -> None:
    """Save test predictions, metrics, JSON and Markdown reports."""

    print("\n[4/6] Saving final test reports...")

    all_forecasts = pd.concat(
        [
            model_forecasts,
            baseline_forecasts,
        ],
        ignore_index=True,
    ).sort_values(
        ["model_name", "month_date"]
    )

    all_forecasts.to_csv(
        OUTPUT_DIR / "final_test_forecasts.csv",
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    comparison.to_csv(
        OUTPUT_DIR / "final_test_metrics.csv",
        index=False,
        float_format="%.8f",
    )

    # Model-specific predictions with intervals.
    model_forecasts.to_csv(
        OUTPUT_DIR / "sarima_test_predictions_with_intervals.csv",
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    # Detailed monthly forecast errors.
    monthly_errors = all_forecasts[
        [
            "model_name",
            "role",
            "month_date",
            "actual_sales",
            "predicted_sales",
            "forecast_error_actual_minus_predicted",
        ]
    ].copy()

    monthly_errors.to_csv(
        OUTPUT_DIR / "final_test_monthly_errors.csv",
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    primary_result = comparison.loc[
        comparison["model_name"]
        == "SARIMA(0,1,1)(1,0,0,12)"
    ].iloc[0]

    challenger_result = comparison.loc[
        comparison["model_name"]
        == "SARIMA(1,1,0)(1,0,0,12)"
    ].iloc[0]

    report = {
        "experiment": "Final fixed-origin test evaluation",
        "fit_period": {
            "start": "2001-01",
            "end": "2023-12",
            "calendar_months": EXPECTED_FIT_MONTHS,
        },
        "test_period": {
            "start": "2024-01",
            "end": "2024-07",
            "observations": EXPECTED_TEST_MONTHS,
        },
        "pre_specified_primary_model": (
            "SARIMA(0,1,1)(1,0,0,12)"
        ),
        "pre_specified_challenger": (
            "SARIMA(1,1,0)(1,0,0,12)"
        ),
        "primary_model_test_results": {
            "wape_pct": float(primary_result["wape_pct"]),
            "rmse": float(primary_result["rmse"]),
            "mae": float(primary_result["mae"]),
            "mape_pct": float(primary_result["mape_pct"]),
            "smape_pct": float(primary_result["smape_pct"]),
            "mean_error": float(
                primary_result[
                    "mean_error_actual_minus_predicted"
                ]
            ),
        },
        "challenger_test_results": {
            "wape_pct": float(challenger_result["wape_pct"]),
            "rmse": float(challenger_result["rmse"]),
            "mae": float(challenger_result["mae"]),
            "mape_pct": float(challenger_result["mape_pct"]),
            "smape_pct": float(challenger_result["smape_pct"]),
            "mean_error": float(
                challenger_result[
                    "mean_error_actual_minus_predicted"
                ]
            ),
        },
        "test_selection_policy": (
            "S06 remains the pre-specified primary model based on "
            "2023 validation. S05 is reported as a pre-specified "
            "challenger. Test results are reported, not used for "
            "hyperparameter tuning or retrospective model switching."
        ),
        "prior_test_exposure": (
            "Baseline metrics on the 2024 test period were inspected "
            "earlier in this project. Therefore this is not a fully "
            "blind holdout."
        ),
        "prediction_intervals": {
            "nominal_level_pct": 95.0,
            "method": (
                "Statsmodels log-scale forecast interval, "
                "bounds exponentiated to sales scale."
            ),
            "coverage_interpretation": (
                "Empirical coverage across seven months is descriptive "
                "and too small to establish calibrated long-run coverage."
            ),
            "normality_caution": (
                "Training residual normality was rejected, so "
                "interval coverage assumptions require caution."
            ),
        },
        "baseline_and_model_comparison": [
            {
                "model_name": str(row["model_name"]),
                "role": str(row["role"]),
                "wape_pct": float(row["wape_pct"]),
                "rmse": float(row["rmse"]),
                "mae": float(row["mae"]),
            }
            for _, row in comparison.iterrows()
        ],
        "endpoint_policy": (
            "August 2024 excluded from primary test evaluation "
            "because data completeness is unconfirmed."
        ),
        "no_test_tuning": True,
        "no_original_data_modification": True,
    }

    with (
        OUTPUT_DIR / "final_test_evaluation_report.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    markdown = [
        "# India EV Market — Final Test Evaluation",
        "",
        "## Experiment design",
        "",
        "- Model fitting: January 2001–December 2023.",
        "- Test: January–July 2024.",
        "- Forecast strategy: fixed-origin, seven-month horizon.",
        "- Primary model: SARIMA(0,1,1)(1,0,0,12).",
        "- Challenger: SARIMA(1,1,0)(1,0,0,12).",
        "- No test-based tuning.",
        "",
        "## Final test metrics",
        "",
        comparison[
            [
                "model_name",
                "role",
                "mae",
                "rmse",
                "mape_pct",
                "wape_pct",
                "smape_pct",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        ),
        "",
        "## Important limitations",
        "",
        "- The seven-month test period is short.",
        "- Baseline metrics on this period were previously inspected.",
        "- The model forecasts are not updated using actual test observations.",
        "- August 2024 is excluded from the primary evaluation.",
        "- Prediction intervals are approximate after log transformation.",
        "- Residual non-normality limits confidence in normal-theory intervals.",
        "",
        "## Model-selection policy",
        "",
        ("S06 remains the pre-specified primary model because it won "
        "the 2023 validation comparison. S05 remains a pre-specified "
        "challenger because it performed best in pooled historical "
        "rolling-origin WAPE. Test metrics are reported without "
        "switching the selected model based on test performance."),
    ]

    (
        OUTPUT_DIR / "final_test_evaluation_report.md"
    ).write_text(
        "\n".join(markdown),
        encoding="utf-8",
    )

    print("Saved: final_test_forecasts.csv")
    print("Saved: final_test_metrics.csv")
    print("Saved: sarima_test_predictions_with_intervals.csv")
    print("Saved: final_test_monthly_errors.csv")
    print("Saved: final_test_evaluation_report.json")
    print("Saved: final_test_evaluation_report.md")


# ============================================================
# 9. INTERACTIVE FORECAST CHART
# ============================================================

def create_forecast_chart(
    model_forecasts: pd.DataFrame,
    baseline_forecasts: pd.DataFrame,
) -> None:
    """Plot actuals, fixed-origin forecasts and SARIMA intervals."""

    print("\n[5/6] Creating final test forecast chart...")

    actual = (
        model_forecasts[
            [
                "month_date",
                "actual_sales",
            ]
        ]
        .drop_duplicates()
        .sort_values("month_date")
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=actual["month_date"],
            y=actual["actual_sales"],
            mode="lines+markers",
            name="Actual EV sales",
            line={"width": 3},
            marker={"size": 8},
        )
    )

    # Primary and challenger.
    for model_name, group in model_forecasts.groupby(
        "model_name"
    ):
        group = group.sort_values("month_date")

        fig.add_trace(
            go.Scatter(
                x=group["month_date"],
                y=group["prediction_upper_95"],
                mode="lines",
                line={"width":0},
                showlegend=False,
                hoverinfo="skip",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=group["month_date"],
                y=group["prediction_lower_95"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(100,100,150,0.10)",
                name=f"{model_name} approximate 95% interval",
                hoverinfo="skip",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=group["month_date"],
                y=group["predicted_sales"],
                mode="lines+markers",
                name=model_name,
                line={"width": 2},
                marker={"size": 6},
            )
        )

    # Naive and seasonal-naive baselines.
    for model_name, group in baseline_forecasts.groupby(
        "model_name"
    ):
        group = group.sort_values("month_date")

        fig.add_trace(
            go.Scatter(
                x=group["month_date"],
                y=group["predicted_sales"],
                mode="lines",
                name=model_name,
                line={
                    "width": 1.8,
                    "dash": "dash",
                },
            )
        )

    fig.update_layout(
        title=(
            "India EV Sales — Final Test "
            "(January–July 2024)"
        ),
        xaxis_title="Month",
        yaxis_title="EV sales",
        template="plotly_white",
        hovermode="x unified",
        height=700,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
    )

    fig.write_html(
        str(OUTPUT_DIR / "final_test_forecast_comparison.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print("Created: final_test_forecast_comparison.html")


# ============================================================
# 10. MAIN
# ============================================================

def main() -> None:

    print("=" * 75)
    print("       INDIA EV MARKET — FINAL TEST EVALUATION")
    print("=" * 75)

    fit_data, test, baseline_test = load_inputs()

    print("\n[2/6] Refitting pre-specified SARIMA models...")

    model_forecast_frames = []
    model_metric_rows = []

    for candidate in MODELS:

        forecast_df, metrics = fit_and_forecast(
            fit_data,
            test,
            candidate,
        )

        model_forecast_frames.append(forecast_df)
        model_metric_rows.append(metrics)

    model_forecasts = pd.concat(
        model_forecast_frames,
        ignore_index=True,
    )

    print("\n[3/6] Evaluating saved baseline forecasts...")

    baseline_metrics, baseline_forecast_frames = (
        evaluate_baselines(baseline_test)
    )

    comparison = build_comparison(
        model_metric_rows,
        baseline_metrics,
    )

    print("\nFINAL TEST METRICS")
    print("-" * 100)

    print(
        comparison[
            [
                "model_name",
                "role",
                "observations",
                "mae",
                "rmse",
                "mape_pct",
                "wape_pct",
                "smape_pct",
                "mean_error_actual_minus_predicted",
            ]
        ].to_string(
            index=False,
            formatters={
                "mae": lambda value: f"{value:,.2f}",
                "rmse": lambda value: f"{value:,.2f}",
                "mape_pct": lambda value: f"{value:.2f}%",
                "wape_pct": lambda value: f"{value:.2f}%",
                "smape_pct": lambda value: f"{value:.2f}%",
                "mean_error_actual_minus_predicted": (
                    lambda value: f"{value:,.2f}"
                ),
            },
        )
    )

    save_reports(
        comparison,
        model_forecasts,
        baseline_forecast_frames,
    )

    create_forecast_chart(
        model_forecasts,
        baseline_forecast_frames,
    )

    print("\n[6/6] Final validation...")

    if len(model_forecasts) != 14:
        raise RuntimeError(
            "Expected 14 SARIMA test forecasts (7 per model)."
        )

    if len(baseline_forecast_frames) != 14:
        raise RuntimeError(
            "Expected 14 baseline test forecasts."
        )

    if model_forecasts["month_date"].nunique() != 7:
        raise RuntimeError(
            "Unexpected model forecast date coverage."
        )

    if not model_forecasts["month_date"].equals(
        baseline_forecast_frames["month_date"]
    ):
        raise RuntimeError(
            "Model and baseline forecast dates do not match."
        )

    print("Test observations: 7")
    print("SARIMA forecast rows: 14")
    print("Baseline forecast rows: 14")
    print("Both models fitted using data through December 2023.")
    print("No test-based parameter tuning performed.")
    print("August 2024 excluded from primary test.")
    print("Original source CSV modified: No")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("=" * 75)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
