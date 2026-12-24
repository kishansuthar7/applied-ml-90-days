
"""
INDIA EV MARKET INTELLIGENCE
ARIMA / SARIMA Model Selection

Training:
    January 2001 - December 2022 (264 calendar months)

Validation:
    January 2023 - December 2023 (12 months)

Models:
    - 6 ARIMA candidates
    - 6 SARIMA candidates
    - Naive baseline
    - Seasonal naive baseline

Target:
    Natural-log monthly sales.

Evaluation:
    Predictions are transformed back to original sales units.
    Model selection uses validation WAPE, with RMSE as tie-breaker.

Important:
    - No random shuffling.
    - No validation data used during model fitting.
    - Final test data is not used for candidate selection.
    - May 2011 is an explicitly flagged training input.
    - August 2024 is excluded from the primary experiment.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ============================================================
# 1. CONFIGURATION
# ============================================================

WEEK_ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "modeling"
    / "chronological-splits"
)

OUTPUT_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "modeling"
    / "arima-sarima-selection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = BASE_DIR / "train.csv"
VALIDATION_FILE = BASE_DIR / "validation.csv"
BASELINE_METRICS_FILE = BASE_DIR / "baseline_metrics.csv"
BASELINE_FORECASTS_FILE = BASE_DIR / "baseline_forecasts.csv"

MAX_ITERATIONS = 500

SELECTION_METRIC = "wape_pct"
SECONDARY_METRIC = "rmse"

TRAIN_START = pd.Timestamp("2001-01-01")
TRAIN_END = pd.Timestamp("2022-12-01")

VALIDATION_START = pd.Timestamp("2023-01-01")
VALIDATION_END = pd.Timestamp("2023-12-01")

EXPECTED_TRAIN_MONTHS = 264
EXPECTED_VALIDATION_MONTHS = 12


# ============================================================
# 2. DEFINE MODEL CANDIDATES
# ============================================================

MODEL_CANDIDATES = [
    # ---------------- ARIMA ----------------

    {
        "model_id": "A01",
        "model_name": "ARIMA(0,1,1)",
        "model_type": "ARIMA",
        "order": (0, 1, 1),
        "seasonal_order": (0, 0, 0, 0),
    },
    {
        "model_id": "A02",
        "model_name": "ARIMA(1,1,0)",
        "model_type": "ARIMA",
        "order": (1, 1, 0),
        "seasonal_order": (0, 0, 0, 0),
    },
    {
        "model_id": "A03",
        "model_name": "ARIMA(1,1,1)",
        "model_type": "ARIMA",
        "order": (1, 1, 1),
        "seasonal_order": (0, 0, 0, 0),
    },
    {
        "model_id": "A04",
        "model_name": "ARIMA(2,1,1)",
        "model_type": "ARIMA",
        "order": (2, 1, 1),
        "seasonal_order": (0, 0, 0, 0),
    },
    {
        "model_id": "A05",
        "model_name": "ARIMA(1,1,2)",
        "model_type": "ARIMA",
        "order": (1, 1, 2),
        "seasonal_order": (0, 0, 0, 0),
    },
    {
        "model_id": "A06",
        "model_name": "ARIMA(2,1,2)",
        "model_type": "ARIMA",
        "order": (2, 1, 2),
        "seasonal_order": (0, 0, 0, 0),
    },

    # ---------------- SARIMA ----------------

    {
        "model_id": "S01",
        "model_name": "SARIMA(1,1,1)(1,0,0,12)",
        "model_type": "SARIMA",
        "order": (1, 1, 1),
        "seasonal_order": (1, 0, 0, 12),
    },
    {
        "model_id": "S02",
        "model_name": "SARIMA(1,1,1)(0,1,1,12)",
        "model_type": "SARIMA",
        "order": (1, 1, 1),
        "seasonal_order": (0, 1, 1, 12),
    },
    {
        "model_id": "S03",
        "model_name": "SARIMA(1,1,1)(1,1,0,12)",
        "model_type": "SARIMA",
        "order": (1, 1, 1),
        "seasonal_order": (1, 1, 0, 12),
    },
    {
        "model_id": "S04",
        "model_name": "SARIMA(0,1,1)(0,1,1,12)",
        "model_type": "SARIMA",
        "order": (0, 1, 1),
        "seasonal_order": (0, 1, 1, 12),
    },
    {
        "model_id": "S05",
        "model_name": "SARIMA(1,1,0)(1,0,0,12)",
        "model_type": "SARIMA",
        "order": (1, 1, 0),
        "seasonal_order": (1, 0, 0, 12),
    },
    {
        "model_id": "S06",
        "model_name": "SARIMA(0,1,1)(1,0,0,12)",
        "model_type": "SARIMA",
        "order": (0, 1, 1),
        "seasonal_order": (1, 0, 0, 12),
    },
]


# ============================================================
# 3. LOAD AND VALIDATE TRAINING / VALIDATION DATA
# ============================================================

def load_experiment_data():
    """Load the predefined chronological training and validation data."""

    print("\n[1/7] Loading chronological datasets...")

    for file_path in [
        TRAIN_FILE,
        VALIDATION_FILE,
        BASELINE_METRICS_FILE,
        BASELINE_FORECASTS_FILE,
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required experiment file not found:\n{file_path}"
            )

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    for dataframe in [train, validation]:
        dataframe["month_date"] = pd.to_datetime(
            dataframe["month_date"],
            errors="raise",
        )

    required_columns = {
        "month_date",
        "sales_observed",
        "sales_model_input",
        "log_sales_model_input",
        "is_imputed",
    }

    for name, dataframe in [
        ("train", train),
        ("validation", validation),
    ]:
        missing = required_columns.difference(dataframe.columns)

        if missing:
            raise ValueError(
                f"{name} is missing columns: {sorted(missing)}"
            )

        if dataframe["month_date"].duplicated().any():
            raise ValueError(
                f"Duplicate dates in {name}."
            )

    train = train.sort_values("month_date").reset_index(drop=True)
    validation = validation.sort_values("month_date").reset_index(drop=True)

    # Exact period checks.
    if len(train) != EXPECTED_TRAIN_MONTHS:
        raise ValueError(
            f"Expected 264 train rows, found {len(train)}."
        )

    if len(validation) != EXPECTED_VALIDATION_MONTHS:
        raise ValueError(
            f"Expected 12 validation rows, found {len(validation)}."
        )

    if train["month_date"].min() != TRAIN_START:
        raise ValueError("Unexpected training start date.")

    if train["month_date"].max() != TRAIN_END:
        raise ValueError("Unexpected training end date.")

    if validation["month_date"].min() != VALIDATION_START:
        raise ValueError("Unexpected validation start date.")

    if validation["month_date"].max() != VALIDATION_END:
        raise ValueError("Unexpected validation end date.")

    # Continuous monthly calendar checks.
    expected_train_dates = pd.date_range(
        TRAIN_START,
        TRAIN_END,
        freq="MS",
    )

    expected_validation_dates = pd.date_range(
        VALIDATION_START,
        VALIDATION_END,
        freq="MS",
    )

    if not pd.DatetimeIndex(train["month_date"]).equals(
        expected_train_dates
    ):
        raise ValueError("Training calendar is not continuous.")

    if not pd.DatetimeIndex(validation["month_date"]).equals(
        expected_validation_dates
    ):
        raise ValueError("Validation calendar is not continuous.")

    # May 2011 must be the only imputed training month.
    if int(train["is_imputed"].sum()) != 1:
        raise ValueError("Unexpected number of imputed training months.")

    imputed_dates = train.loc[
        train["is_imputed"].astype(bool),
        "month_date",
    ]

    if not imputed_dates.eq(
        pd.Timestamp("2011-05-01")
    ).all():
        raise ValueError("Unexpected imputed training date.")

    if validation["is_imputed"].astype(bool).any():
        raise ValueError(
            "Validation contains an imputed observation."
        )

    for name, dataframe in [
        ("train", train),
        ("validation", validation),
    ]:
        values = dataframe[
            "log_sales_model_input"
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite log-sales values in {name}."
            )

        reconstructed = np.exp(values)

        actual_input = dataframe[
            "sales_model_input"
        ].to_numpy(dtype=float)

        if not np.allclose(
            reconstructed,
            actual_input,
            rtol=1e-7,
            atol=1e-7,
        ):
            raise ValueError(
                f"Log-sales consistency check failed for {name}."
            )

    # Validation observations must be real.
    actual_validation = validation[
        "sales_observed"
    ].to_numpy(dtype=float)

    if not np.isfinite(actual_validation).all():
        raise ValueError(
            "Invalid validation actuals."
        )

    if (actual_validation <= 0).any():
        raise ValueError(
            "Non-positive validation actuals."
        )

    print(f"Training observations: {len(train)}")
    print(f"Validation observations: {len(validation)}")
    print(
        "Imputed training observations:",
        int(train["is_imputed"].sum()),
    )
    print("Validation actual values: verified.")

    return train, validation


# ============================================================
# 4. CALCULATE FORECAST METRICS
# ============================================================

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    """Calculate errors on original sales scale."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted lengths differ.")

    if not np.isfinite(actual).all():
        raise ValueError("Non-finite actual values.")

    if not np.isfinite(predicted).all():
        raise ValueError("Non-finite predictions.")

    if (actual <= 0).any():
        raise ValueError("Actual values must be positive.")

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    mape = (
        np.mean(np.abs(errors / actual)) * 100
    )

    wape = (
        np.sum(np.abs(errors))
        / np.sum(np.abs(actual))
        * 100
    )

    smape = (
        np.mean(
            2 * np.abs(errors)
            / (np.abs(actual) + np.abs(predicted))
        )
        * 100
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape_pct": float(mape),
        "wape_pct": float(wape),
        "smape_pct": float(smape),
    }


# ============================================================
# 5. FIT ONE ARIMA / SARIMA CANDIDATE
# ============================================================

def fit_and_forecast_candidate(
    candidate: dict,
    train_series: pd.Series,
    validation: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Fit one candidate and produce a fixed-origin forecast."""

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

    fit_warnings = [
        f"{warning.category.__name__}: {warning.message}"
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

    # Forecast the entire validation horizon from the
    # training endpoint. No 2023 actual values are used
    # to update the model during this forecast.
    forecast_result = fitted.get_forecast(
        steps=len(validation)
    )

    predicted_log = np.asarray(
        forecast_result.predicted_mean,
        dtype=float,
    )

    if len(predicted_log) != len(validation):
        raise ValueError(
            "Forecast horizon does not match validation length."
        )

    if not np.isfinite(predicted_log).all():
        raise ValueError(
            "Non-finite log forecasts generated."
        )

    # Inverse transformation.
    predicted_sales = np.exp(predicted_log)

    if not np.isfinite(predicted_sales).all():
        raise ValueError(
            "Non-finite forecasts after inverse log transformation."
        )

    if (predicted_sales <= 0).any():
        raise ValueError(
            "Non-positive sales forecasts generated."
        )

    actual_sales = validation[
        "sales_observed"
    ].to_numpy(dtype=float)

    metrics = calculate_metrics(
        actual_sales,
        predicted_sales,
    )

    forecast_df = pd.DataFrame(
        {
            "model_id": candidate["model_id"],
            "model_name": candidate["model_name"],
            "model_type": candidate["model_type"],
            "month_date": validation["month_date"],
            "actual_sales": actual_sales,
            "predicted_log_sales": predicted_log,
            "predicted_sales": predicted_sales,
            "forecast_scale": "exp(predicted_log)",
        }
    )

    diagnostics = {
        "model_id": candidate["model_id"],
        "model_name": candidate["model_name"],
        "model_type": candidate["model_type"],
        "order": str(candidate["order"]),
        "seasonal_order": str(candidate["seasonal_order"]),
        "converged": converged,
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
        "iterations": (
            int(mle_retvals.get("iterations", 0))
            if mle_retvals.get("iterations") is not None
            else None
        ),
        "warning_count": len(fit_warnings),
        "warnings": " | ".join(fit_warnings),
        "fit_status": (
            "converged" if converged else "not_converged"
        ),
    }

    return {
        **candidate,
        **metrics,
        "converged": converged,
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
        "warning_count": len(fit_warnings),
        "warnings": " | ".join(fit_warnings),
    }, forecast_df, diagnostics


# ============================================================
# 6. LOAD PREVIOUS BASELINE RESULTS
# ============================================================

def load_validation_baselines() -> pd.DataFrame:
    """Load only validation baseline metrics."""

    print("\n[3/7] Loading validation baseline results...")

    baseline_metrics = pd.read_csv(
        BASELINE_METRICS_FILE
    )

    baseline_metrics = baseline_metrics.loc[
        baseline_metrics["split"] == "validation"
    ].copy()

    expected_models = {
        "naive",
        "seasonal_naive",
    }

    if set(baseline_metrics["model"]) != expected_models:
        raise ValueError(
            "Validation baseline file does not contain "
            "the expected two baseline models."
        )

    baseline_metrics["model_type"] = "BASELINE"
    baseline_metrics["model_id"] = "BASELINE"
    baseline_metrics["converged"] = True
    baseline_metrics["aic"] = np.nan
    baseline_metrics["bic"] = np.nan
    baseline_metrics["warning_count"] = 0
    baseline_metrics["fit_status"] = "baseline"

    baseline_metrics["eligible_for_selection"] = True

    return baseline_metrics[
        [
            "model_id",
            "model",
            "model_type",
            "observations",
            "mae",
            "rmse",
            "mape_pct",
            "wape_pct",
            "smape_pct",
            "converged",
            "aic",
            "bic",
            "warning_count",
            "fit_status",
            "eligible_for_selection",
        ]
    ].rename(
        columns={
            "model": "model_name",
        }
    )


# ============================================================
# 7. RUN ALL CANDIDATES
# ============================================================

def run_candidate_search(
    train_series: pd.Series,
    validation: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit all candidates and collect forecasts and diagnostics."""

    print("\n[4/7] Fitting ARIMA and SARIMA candidates...")

    metric_rows = []
    forecast_frames = []
    diagnostic_rows = []

    for index, candidate in enumerate(
        MODEL_CANDIDATES,
        start=1,
    ):

        print(
            f"\n[{index}/{len(MODEL_CANDIDATES)}] "
            f"Fitting {candidate['model_name']}..."
        )

        try:
            metrics, forecast_df, diagnostics = (
                fit_and_forecast_candidate(
                    candidate,
                    train_series,
                    validation,
                )
            )

            eligible = bool(metrics["converged"])

            metric_rows.append(
                {
                    **metrics,
                    "observations": len(validation),
                    "eligible_for_selection": eligible,
                    "fit_status": (
                        "converged" if eligible else "not_converged"
                    ),
                }
            )

            forecast_frames.append(forecast_df)
            diagnostic_rows.append(diagnostics)

            print(
                f"Validation WAPE: {metrics['wape_pct']:.2f}%"
            )
            print(
                f"Validation RMSE: {metrics['rmse']:,.2f}"
            )
            print(
                f"Converged: {metrics['converged']}"
            )

            if metrics["warning_count"] > 0:
                print(
                    f"Warnings: {metrics['warning_count']}"
                )

        except Exception as error:  # noqa: BLE001

            message = (
                f"{type(error).__name__}: {error}"
            )

            print(f"MODEL FAILED: {message}")

            diagnostic_rows.append(
                {
                    "model_id": candidate["model_id"],
                    "model_name": candidate["model_name"],
                    "model_type": candidate["model_type"],
                    "order": str(candidate["order"]),
                    "seasonal_order": str(
                        candidate["seasonal_order"]
                    ),
                    "converged": False,
                    "aic": np.nan,
                    "bic": np.nan,
                    "iterations": None,
                    "warning_count": 0,
                    "warnings": message,
                    "fit_status": "failed",
                }
            )

    if not metric_rows:
        raise RuntimeError(
            "No candidate model successfully produced validation metrics."
        )

    model_metrics = pd.DataFrame(metric_rows)

    model_forecasts = pd.concat(
        forecast_frames,
        ignore_index=True,
    ) if forecast_frames else pd.DataFrame()

    diagnostics = pd.DataFrame(diagnostic_rows)

    return model_metrics, model_forecasts, diagnostics


# ============================================================
# 8. COMPARE BASELINES AND STATISTICAL MODELS
# ============================================================

def create_model_comparison(
    baseline_metrics: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Combine validation baselines and converged candidates."""

    comparison_columns = [
        "model_id",
        "model_name",
        "model_type",
        "observations",
        "mae",
        "rmse",
        "mape_pct",
        "wape_pct",
        "smape_pct",
        "converged",
        "aic",
        "bic",
        "warning_count",
        "fit_status",
        "eligible_for_selection",
    ]

    candidate = candidate_metrics[
        comparison_columns
    ].copy()

    baseline = baseline_metrics[
        comparison_columns
    ].copy()

    comparison = pd.concat(
        [baseline, candidate],
        ignore_index=True,
    )

    comparison = comparison.sort_values(
        by=[
            "eligible_for_selection",
            SELECTION_METRIC,
            SECONDARY_METRIC,
        ],
        ascending=[
            False,
            True,
            True,
        ],
        na_position="last",
    ).reset_index(drop=True)

    return comparison


# ============================================================
# 9. SAVE REPORTS
# ============================================================

def save_reports(
    comparison: pd.DataFrame,
    forecasts: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> dict:
    """Save model results and select validation winner."""

    print("\n[5/7] Saving model comparison reports...")

    comparison.to_csv(
        OUTPUT_DIR / "validation_model_comparison.csv",
        index=False,
        float_format="%.8f",
    )

    forecasts.to_csv(
        OUTPUT_DIR / "validation_model_forecasts.csv",
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    diagnostics.to_csv(
        OUTPUT_DIR / "model_fit_diagnostics.csv",
        index=False,
    )

    eligible = comparison.loc[
        comparison["eligible_for_selection"].astype(bool)
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "No eligible model or baseline for selection."
        )

    eligible = eligible.sort_values(
        by=[
            SELECTION_METRIC,
            SECONDARY_METRIC,
        ],
        ascending=True,
    )

    best = eligible.iloc[0]

    report = {
        "experiment": "ARIMA and SARIMA fixed-origin model selection",
        "training_period": "2001-01 to 2022-12",
        "validation_period": "2023-01 to 2023-12",
        "training_observations": 264,
        "validation_observations": 12,
        "forecast_horizon": 12,
        "target": "Natural-log monthly sales",
        "back_transformation": (
            "exp(predicted_log_sales); uncorrected log forecast "
            "back-transformation"
        ),
        "selection_metric": SELECTION_METRIC,
        "secondary_metric": SECONDARY_METRIC,
        "selection_rule": (
            "Lowest validation WAPE among converged models and "
            "baselines; RMSE used as tie-breaker."
        ),
        "candidate_count": (len(MODEL_CANDIDATES)),
        "successful_candidate_count": int(len(comparison) - 2),
        "eligible_model_count": (len(eligible)),
        "selected_model": str(best["model_name"]),
        "selected_model_type": str(best["model_type"]),
        "selected_validation_wape_pct": float(best["wape_pct"]),
        "selected_validation_rmse": float(best["rmse"]),
        "selected_validation_mae": float(best["mae"]),
        "comparison_results": [
            {
                "model_name": str(row["model_name"]),
                "model_type": str(row["model_type"]),
                "wape_pct": float(row["wape_pct"]),
                "rmse": float(row["rmse"]),
                "mae": float(row["mae"]),
                "eligible": bool(row["eligible_for_selection"]),
            }
            for _, row in comparison.iterrows()
        ],
        "test_policy": (
            "Primary test period January-July 2024 is not used "
            "for candidate selection or tuning. Baseline metrics "
            "on that period were previously inspected, so it is "
            "not a fully blind holdout."
        ),
        "known_limitations": [
            "A single 12-month validation window may not represent all market regimes.",
            "The selected model is only a preliminary candidate until rolling-origin checks.",
            "Exponentiating log forecasts gives median-scale forecasts under a log-normal assumption, not a bias-corrected conditional mean.",
            "No exogenous economic variables are included.",
            "May 2011 is an imputed training input.",
            "August 2024 remains excluded from primary model selection.",
        ],
    }

    report_path = (
        OUTPUT_DIR / "model_selection_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    markdown = [
        "# India EV Forecasting — ARIMA/SARIMA Model Selection",
        "",
        "## Experiment design",
        "",
        "- Training: January 2001–December 2022.",
        "- Validation: January–December 2023.",
        "- Forecast horizon: 12 months, fixed origin.",
        "- Target: natural-log monthly sales.",
        "- Evaluation: original sales scale.",
        "",
        "## Validation comparison",
        "",
        comparison[
            [
                "model_name",
                "model_type",
                "mae",
                "rmse",
                "wape_pct",
                "smape_pct",
                "fit_status",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        ),
        "",
        "## Selected candidate",
        "",
        f"- Model: {best['model_name']}",
        f"- Validation WAPE: {best['wape_pct']:.3f}%",
        f"- Validation RMSE: {best['rmse']:.3f}",
        "",
        "## Model-selection rule",
        "",
        ("Models are ranked by validation WAPE, then RMSE. "
        "Only converged candidate models and the two baselines "
        "are eligible."),
        "",
        "## Holdout policy",
        "",
        ("The January–July 2024 test period is not used for model "
        "selection. Baseline test metrics were previously inspected, "
        "so the period is not a fully blind holdout."),
        "",
        "## Next steps",
        "",
        "1. Inspect residual diagnostics of the selected candidate.",
        "2. Run rolling-origin validation.",
        "3. Finalize the model using training plus validation.",
        "4. Evaluate the selected model on January–July 2024.",
    ]

    (
        OUTPUT_DIR / "model_selection_report.md"
    ).write_text(
        "\n".join(markdown),
        encoding="utf-8",
    )

    return report


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main() -> None:

    print("=" * 75)
    print("       INDIA EV MARKET — ARIMA / SARIMA MODEL SELECTION")
    print("=" * 75)

    train, validation = load_experiment_data()

    # Training target is already prepared in log space.
    train_series = pd.Series(
        train["log_sales_model_input"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(train["month_date"]),
        name="log_sales",
    )

    expected_index = pd.date_range(
        TRAIN_START,
        TRAIN_END,
        freq="MS",
    )

    if not train_series.index.equals(expected_index):
        raise ValueError(
            "Training series index is not a continuous monthly index."
        )

    baseline_metrics = load_validation_baselines()

    (
        candidate_metrics,
        candidate_forecasts,
        diagnostics,
    ) = run_candidate_search(
        train_series,
        validation,
    )

    # Include baseline forecasts in the forecast-level report.
    baseline_forecasts = pd.read_csv(
        BASELINE_FORECASTS_FILE
    )

    baseline_forecasts = baseline_forecasts.loc[
        baseline_forecasts["split"] == "validation"
    ].copy()

    baseline_naive = baseline_forecasts[
        [
            "month_date",
            "actual_sales",
            "naive_prediction",
        ]
    ].copy()

    baseline_naive["model_id"] = "BASELINE"
    baseline_naive["model_name"] = "naive"
    baseline_naive["model_type"] = "BASELINE"
    baseline_naive["predicted_sales"] = (
        baseline_naive["naive_prediction"]
    )
    baseline_naive["predicted_log_sales"] = np.log(
        baseline_naive["predicted_sales"]
    )
    baseline_naive["forecast_scale"] = "original_scale"

    baseline_seasonal = baseline_forecasts[
        [
            "month_date",
            "actual_sales",
            "seasonal_naive_prediction",
        ]
    ].copy()

    baseline_seasonal["model_id"] = "BASELINE"
    baseline_seasonal["model_name"] = "seasonal_naive"
    baseline_seasonal["model_type"] = "BASELINE"
    baseline_seasonal["predicted_sales"] = (
        baseline_seasonal["seasonal_naive_prediction"]
    )
    baseline_seasonal["predicted_log_sales"] = np.log(
        baseline_seasonal["predicted_sales"]
    )
    baseline_seasonal["forecast_scale"] = "original_scale"

    baseline_forecast_output = pd.concat(
        [
            baseline_naive[
                [
                    "model_id",
                    "model_name",
                    "model_type",
                    "month_date",
                    "actual_sales",
                    "predicted_log_sales",
                    "predicted_sales",
                    "forecast_scale",
                ]
            ],
            baseline_seasonal[
                [
                    "model_id",
                    "model_name",
                    "model_type",
                    "month_date",
                    "actual_sales",
                    "predicted_log_sales",
                    "predicted_sales",
                    "forecast_scale",
                ]
            ],
        ],
        ignore_index=True,
    )

    all_forecasts = pd.concat(
        [
            baseline_forecast_output,
            candidate_forecasts,
        ],
        ignore_index=True,
    )

    if not candidate_forecasts.empty and not np.isfinite(
        candidate_forecasts["predicted_sales"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid candidate forecasts.")

    comparison = create_model_comparison(
        baseline_metrics,
        candidate_metrics,
    )

    print("\n[6/7] VALIDATION MODEL COMPARISON")
    print("-" * 85)

    print(
        comparison[
            [
                "model_name",
                "model_type",
                "mae",
                "rmse",
                "wape_pct",
                "smape_pct",
                "fit_status",
            ]
        ].to_string(
            index=False,
            formatters={
                "mae": lambda value: f"{value:,.2f}",
                "rmse": lambda value: f"{value:,.2f}",
                "wape_pct": lambda value: f"{value:.2f}%",
                "smape_pct": lambda value: f"{value:.2f}%",
            },
        )
    )

    all_forecasts.to_csv(
        OUTPUT_DIR / "validation_model_forecasts.csv",
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    report = save_reports(
        comparison,
        all_forecasts,
        diagnostics,
    )

    print("\n[7/7] FINAL MODEL SELECTION")
    print("-" * 75)
    print(f"Selected model: {report['selected_model']}")
    print(
        f"Validation WAPE: "
        f"{report['selected_validation_wape_pct']:.2f}%"
    )
    print(
        f"Validation RMSE: "
        f"{report['selected_validation_rmse']:,.2f}"
    )

    print("\nImportant:")
    print("Selection uses validation results only.")
    print("2024 test observations were not used for candidate tuning.")
    print("No test predictions were generated by this experiment.")
    print("Non-converged models are excluded from selection.")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("=" * 75)
    print("ARIMA / SARIMA MODEL SELECTION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
