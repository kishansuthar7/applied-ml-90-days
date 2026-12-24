
"""
INDIA EV MARKET INTELLIGENCE
Rolling-Origin Validation of Forecasting Models

Historical validation folds:
    Fold 1: Train through Dec 2017 -> Forecast 2018
    Fold 2: Train through Dec 2018 -> Forecast 2019
    Fold 3: Train through Dec 2019 -> Forecast 2020
    Fold 4: Train through Dec 2020 -> Forecast 2021
    Fold 5: Train through Dec 2021 -> Forecast 2022

Models:
    - SARIMA(0,1,1)(1,0,0,12)
    - SARIMA(1,1,1)(1,0,0,12)
    - SARIMA(1,1,0)(1,0,0,12)
    - ARIMA(0,1,1)
    - Naive
    - Seasonal naive

Important:
    - Each fold uses only historical training data.
    - Every validation period contains 12 months.
    - Models are refitted at each fold.
    - Forecasts are fixed-origin, not recursively updated.
    - 2023 and 2024 are excluded from this experiment.
    - May 2011 remains flagged in the training data.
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
)

INPUT_FILE = (
    BASE_DIR
    / "prepared"
    / "primary_model_input_through_2024_07.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "modeling"
    / "rolling-origin-validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEASONAL_PERIOD = 12
FORECAST_HORIZON = 12
MAX_ITERATIONS = 500

EXPECTED_TOTAL_FOLDS = 5

# Expanding-window historical validation periods.
FOLD_CUTOFFS = [
    pd.Timestamp("2017-12-01"),
    pd.Timestamp("2018-12-01"),
    pd.Timestamp("2019-12-01"),
    pd.Timestamp("2020-12-01"),
    pd.Timestamp("2021-12-01"),
]


# ============================================================
# 2. MODEL CANDIDATES
# ============================================================

MODEL_CANDIDATES = [
    {
        "model_id": "S06",
        "model_name": "SARIMA(0,1,1)(1,0,0,12)",
        "model_type": "SARIMA",
        "order": (0, 1, 1),
        "seasonal_order": (1, 0, 0, 12),
    },
    {
        "model_id": "S01",
        "model_name": "SARIMA(1,1,1)(1,0,0,12)",
        "model_type": "SARIMA",
        "order": (1, 1, 1),
        "seasonal_order": (1, 0, 0, 12),
    },
    {
        "model_id": "S05",
        "model_name": "SARIMA(1,1,0)(1,0,0,12)",
        "model_type": "SARIMA",
        "order": (1, 1, 0),
        "seasonal_order": (1, 0, 0, 12),
    },
    {
        "model_id": "A01",
        "model_name": "ARIMA(0,1,1)",
        "model_type": "ARIMA",
        "order": (0, 1, 1),
        "seasonal_order": (0, 0, 0, 0),
    },
]

BASELINE_MODELS = [
    "naive",
    "seasonal_naive",
]

ALL_MODEL_NAMES = [
    candidate["model_name"]
    for candidate in MODEL_CANDIDATES
] + BASELINE_MODELS


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_data() -> pd.DataFrame:
    """Load the primary dataset with a monthly frequency index."""

    print("\n[1/6] Loading primary prepared dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "month_date",
        "sales_observed",
        "sales_model_input",
        "log_sales_model_input",
        "is_imputed",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df["month_date"] = pd.to_datetime(
        df["month_date"],
        errors="raise",
    )

    for column in [
        "sales_observed",
        "sales_model_input",
        "log_sales_model_input",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    df["is_imputed"] = (
        df["is_imputed"]
        .astype(str)
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
            }
        )
    )

    if df["is_imputed"].isna().any():
        raise ValueError("Invalid imputation flags.")

    df = (
        df.sort_values("month_date")
        .reset_index(drop=True)
    )

    expected_dates = pd.date_range(
        start="2001-01-01",
        end="2024-07-01",
        freq="MS",
    )

    if not pd.DatetimeIndex(
        df["month_date"]
    ).equals(expected_dates):
        raise ValueError(
            "Primary dataset calendar is not continuous."
        )

    if len(df) != 283:
        raise ValueError(
            f"Expected 283 rows, got {len(df)}."
        )

    if int(df["is_imputed"].sum()) != 1:
        raise ValueError(
            "Expected exactly one imputed observation."
        )

    if df["sales_model_input"].isna().any():
        raise ValueError(
            "Model input has missing observations."
        )

    if df["sales_observed"].isna().sum() != 1:
        raise ValueError(
            "Expected one missing original observation."
        )

    if not np.isfinite(
        df["sales_model_input"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid model input values.")

    if not np.isfinite(
        df["log_sales_model_input"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid log-sales input values.")

    print(f"Calendar observations: {len(df)}")
    print(
        "Actual observed months:",
        int(df["sales_observed"].notna().sum()),
    )
    print(
        "Imputed months:",
        int(df["is_imputed"].sum()),
    )

    return df


# ============================================================
# 4. METRICS
# ============================================================

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    """Calculate forecasting metrics on the original sales scale."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Invalid actual/prediction array lengths.")

    if not np.isfinite(actual).all():
        raise ValueError("Invalid actual values.")

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid forecast values.")

    if (actual <= 0).any() or (predicted <= 0).any():
        raise ValueError("Sales values and predictions must be positive.")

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
        / np.sum(np.abs(actual))
        * 100
    )

    smape = float(
        np.mean(
            2 * np.abs(errors)
            / (np.abs(actual) + np.abs(predicted))
        ) * 100
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "wape_pct": wape,
        "smape_pct": smape,
    }


# ============================================================
# 5. BUILD ONE EXPANDING-WINDOW FOLD
# ============================================================

def build_fold(
    df: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create one training period and the next 12-month horizon."""

    training = df.loc[
        df["month_date"] <= cutoff
    ].copy()

    validation_start = cutoff + pd.DateOffset(months=1)

    validation_end = (
        validation_start
        + pd.DateOffset(months=FORECAST_HORIZON - 1)
    )

    validation = df.loc[
        df["month_date"].between(
            validation_start,
            validation_end,
        )
    ].copy()

    if len(validation) != FORECAST_HORIZON:
        raise ValueError(
            f"Expected {FORECAST_HORIZON} validation months "
            f"after {cutoff:%Y-%m}."
        )

    if training["month_date"].max() != cutoff:
        raise ValueError("Incorrect training cutoff.")

    if training["is_imputed"].sum() != 1:
        raise ValueError(
            "Expected May 2011 imputation in every training fold."
        )

    if validation["sales_observed"].isna().any():
        raise ValueError(
            "Validation period contains missing actual sales."
        )

    if validation["is_imputed"].any():
        raise ValueError(
            "Validation period contains imputed observations."
        )

    if validation["month_date"].min() != validation_start:
        raise ValueError("Unexpected validation start date.")

    if validation["month_date"].max() != validation_end:
        raise ValueError("Unexpected validation end date.")

    return training, validation


# ============================================================
# 6. CREATE BASELINE PREDICTIONS
# ============================================================

def forecast_baseline(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    fold_name: str,
    model_name: str,
) -> pd.DataFrame:
    """Produce fixed-origin naive or seasonal-naive forecasts."""

    reference = (
        training.set_index("month_date")
        .sort_index()
    )

    last_date = reference.index.max()

    last_sales = float(
        reference.loc[
            last_date,
            "sales_model_input",
        ]
    )

    rows = []

    for _, row in validation.iterrows():

        date = row["month_date"]

        if model_name == "naive":

            prediction = last_sales
            reference_month = last_date

        elif model_name == "seasonal_naive":

            reference_month = (
                date - pd.DateOffset(months=12)
            )

            if reference_month not in reference.index:
                raise ValueError(
                    f"Missing seasonal reference for {date:%Y-%m}."
                )

            prediction = float(
                reference.loc[
                    reference_month,
                    "sales_model_input",
                ]
            )

        else:
            raise ValueError(
                f"Unknown baseline model: {model_name}"
            )

        rows.append(
            {
                "fold": fold_name,
                "fold_cutoff": last_date,
                "model_id": "BASELINE",
                "model_name": model_name,
                "model_type": "BASELINE",
                "month_date": date,
                "actual_sales": float(row["sales_observed"]),
                "predicted_sales": prediction,
                "reference_month": reference_month,
                "converged": True,
                "warning_count": 0,
                "fit_status": "baseline",
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 7. FIT ARIMA / SARIMA MODELS
# ============================================================

def forecast_statistical_model(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    candidate: dict,
    fold_name: str,
) -> tuple[pd.DataFrame, dict]:
    """Fit one statistical model and produce 12 forecasts."""

    # Explicit MS frequency avoids Statsmodels date-index warnings.
    training_index = pd.date_range(
        start=training["month_date"].min(),
        periods=len(training),
        freq="MS",
    )

    training_values = training[
        "log_sales_model_input"
    ].to_numpy(dtype=float)

    train_series = pd.Series(
        training_values,
        index=training_index,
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
            maxiter=500,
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
            f"{candidate['model_name']} did not converge."
        )

    forecast_result = fitted.get_forecast(
        steps=FORECAST_HORIZON
    )

    predicted_log = np.asarray(
        forecast_result.predicted_mean,
        dtype=float,
    )

    if len(predicted_log) != FORECAST_HORIZON:
        raise ValueError("Incorrect forecast horizon.")

    if not np.isfinite(predicted_log).all():
        raise ValueError("Non-finite model predictions.")

    predicted_sales = np.exp(predicted_log)

    if not np.isfinite(predicted_sales).all():
        raise ValueError("Non-finite sales-scale predictions.")

    if (predicted_sales <= 0).any():
        raise ValueError("Non-positive sales forecasts.")

    rows = []

    for index, (_, validation_row) in enumerate(
        validation.iterrows()
    ):

        rows.append(
            {
                "fold": fold_name,
                "fold_cutoff": training["month_date"].max(),
                "model_id": candidate["model_id"],
                "model_name": candidate["model_name"],
                "model_type": candidate["model_type"],
                "month_date": validation_row["month_date"],
                "actual_sales": float(
                    validation_row["sales_observed"]
                ),
                "predicted_sales": float(
                    predicted_sales[index]
                ),
                "predicted_log_sales": float(
                    predicted_log[index]
                ),
                "reference_month": pd.NaT,
                "converged": converged,
                "warning_count": len(warning_messages),
                "fit_status": "converged",
            }
        )

    diagnostic = {
        "fold": fold_name,
        "model_id": candidate["model_id"],
        "model_name": candidate["model_name"],
        "converged": converged,
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
        "iterations": (
            int(mle_retvals["iterations"])
            if mle_retvals.get("iterations") is not None
            else None
        ),
        "warning_count": len(warning_messages),
        "warnings": " | ".join(warning_messages),
        "fit_status": "converged",
    }

    return pd.DataFrame(rows), diagnostic


# ============================================================
# 8. CALCULATE FOLD AND AGGREGATE RESULTS
# ============================================================

def build_metrics_tables(
    forecasts: pd.DataFrame,
    folds_completed: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce fold-level and pooled metrics."""

    print("\n[5/6] Calculating rolling-origin metrics...")

    fold_rows = []

    for (fold, model_name), group in forecasts.groupby(
        ["fold", "model_name"]
    ):

        metrics = calculate_metrics(
            group["actual_sales"].to_numpy(dtype=float),
            group["predicted_sales"].to_numpy(dtype=float),
        )

        fold_rows.append(
            {
                "fold": fold,
                "model_name": model_name,
                "observations": (len(group)),
                **metrics,
            }
        )

    fold_metrics = pd.DataFrame(fold_rows)

    aggregate_rows = []

    for model_name in ALL_MODEL_NAMES:

        group = forecasts.loc[
            forecasts["model_name"] == model_name
        ]

        completed_folds = sorted(
            group["fold"].unique().tolist()
        )

        all_folds_complete = (
            len(completed_folds) == EXPECTED_TOTAL_FOLDS
            and len(group)
            == EXPECTED_TOTAL_FOLDS * FORECAST_HORIZON
        )

        if all_folds_complete:

            metrics = calculate_metrics(
                group["actual_sales"].to_numpy(dtype=float),
                group["predicted_sales"].to_numpy(dtype=float),
            )

            _available_fold_metrics = fold_metrics.loc[
                fold_metrics["model_name"] == model_name
            ]

            fold_wins = 0

            for fold_name, comparison in fold_metrics.groupby("fold"):
                best_wape = comparison["wape_pct"].min()

                own = comparison.loc[
                    comparison["model_name"] == model_name,
                    "wape_pct",
                ]

                if (
                    not own.empty
                    and np.isclose(
                        float(own.iloc[0]),
                        float(best_wape),
                        rtol=0,
                        atol=1e-10,
                    )
                ):
                    fold_wins += 1

            aggregate_rows.append(
                {
                    "model_name": model_name,
                    "folds_completed": (len(completed_folds)),
                    "total_forecasts": (len(group)),
                    "fold_wins": int(fold_wins),
                    "eligible": True,
                    **metrics,
                }
            )

        else:

            aggregate_rows.append(
                {
                    "model_name": model_name,
                    "folds_completed": (len(completed_folds)),
                    "total_forecasts": (len(group)),
                    "fold_wins": 0,
                    "eligible": False,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "mape_pct": np.nan,
                    "wape_pct": np.nan,
                    "smape_pct": np.nan,
                }
            )

    aggregate_metrics = pd.DataFrame(
        aggregate_rows
    )

    aggregate_metrics = aggregate_metrics.sort_values(
        by=[
            "eligible",
            "wape_pct",
            "rmse",
        ],
        ascending=[
            False,
            True,
            True,
        ],
        na_position="last",
    ).reset_index(drop=True)

    return fold_metrics, aggregate_metrics


# ============================================================
# 9. SAVE ALL RESULTS
# ============================================================

def save_reports(
    forecasts: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    aggregate_metrics: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> None:
    """Save forecast results, metrics and reproducibility metadata."""

    print("\n[6/6] Saving rolling-origin reports...")

    forecasts.to_csv(
        OUTPUT_DIR / "rolling_origin_forecasts.csv",
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    fold_metrics.to_csv(
        OUTPUT_DIR / "rolling_origin_fold_metrics.csv",
        index=False,
        float_format="%.8f",
    )

    aggregate_metrics.to_csv(
        OUTPUT_DIR / "rolling_origin_aggregate_metrics.csv",
        index=False,
        float_format="%.8f",
    )

    diagnostics.to_csv(
        OUTPUT_DIR / "rolling_origin_fit_diagnostics.csv",
        index=False,
    )

    report = {
        "experiment": "Expanding-window rolling-origin validation",
        "forecast_horizon_months": FORECAST_HORIZON,
        "fold_count": EXPECTED_TOTAL_FOLDS,
        "validation_periods": [
            {
                "training_end": cutoff.strftime("%Y-%m"),
                "validation_start": (
                    cutoff + pd.DateOffset(months=1)
                ).strftime("%Y-%m"),
                "validation_end": (
                    cutoff + pd.DateOffset(months=12)
                ).strftime("%Y-%m"),
            }
            for cutoff in FOLD_CUTOFFS
        ],
        "model_names": ALL_MODEL_NAMES,
        "aggregate_selection_rule": (
            "Pooled WAPE across all five folds, with RMSE as secondary metric."
        ),
        "metrics": [
            "MAE",
            "RMSE",
            "MAPE",
            "WAPE",
            "sMAPE",
        ],
        "test_policy": (
            "The 2023 validation and 2024 test periods are not included "
            "in this historical rolling-origin experiment."
        ),
        "important_limitations": [
            "These historical folds are a robustness audit, not an untouched final holdout.",
            "The 2023 model-selection result was already inspected separately.",
            "Fixed-origin forecasts are used within every annual fold.",
            "May 2011 is an imputed training input.",
            "Log forecasts are exponentiated without a variance-based bias correction.",
        ],
        "aggregate_results": [
            {
                "model_name": str(row["model_name"]),
                "folds_completed": int(row["folds_completed"]),
                "total_forecasts": int(row["total_forecasts"]),
                "eligible": bool(row["eligible"]),
                "mae": (
                    float(row["mae"])
                    if pd.notna(row["mae"])
                    else None
                ),
                "rmse": (
                    float(row["rmse"])
                    if pd.notna(row["rmse"])
                    else None
                ),
                "wape_pct": (
                    float(row["wape_pct"])
                    if pd.notna(row["wape_pct"])
                    else None
                ),
                "fold_wins": int(row["fold_wins"]),
            }
            for _, row in aggregate_metrics.iterrows()
        ],
    }

    with (
        OUTPUT_DIR / "rolling_origin_report.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    markdown = [
        "# India EV Market — Rolling-Origin Validation",
        "",
        "## Experiment design",
        "",
        "- Five expanding-window folds.",
        "- Twelve-month forecast horizon per fold.",
        "- Historical validation years: 2018–2022.",
        "- No observations from 2023 or 2024 are used.",
        "",
        "## Aggregate model comparison",
        "",
        aggregate_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        ),
        "",
        "## Fold-level comparison",
        "",
        fold_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        ),
        "",
        "## Important limitations",
        "",
        "- These are robustness checks, not a final independent holdout.",
        "- The 2023 validation experiment was already used for candidate selection.",
        "- The 2024 test period is not used here.",
        "- May 2011 remains an explicitly flagged imputed training input.",
        "- Statistical models use log-sales forecasts transformed back using exp().",
        "",
    ]

    (
        OUTPUT_DIR / "rolling_origin_report.md"
    ).write_text(
        "\n".join(markdown),
        encoding="utf-8",
    )


# ============================================================
# 10. MAIN
# ============================================================

def main() -> None:

    print("=" * 75)
    print("       INDIA EV MARKET — ROLLING-ORIGIN VALIDATION")
    print("=" * 75)

    df = load_data()

    forecast_frames = []
    diagnostic_rows = []

    print("\n[2/6] Running five expanding-window folds...")

    for fold_number, cutoff in enumerate(
        FOLD_CUTOFFS,
        start=1,
    ):

        fold_name = f"fold_{fold_number}"

        training, validation = build_fold(
            df,
            cutoff,
        )

        print("\n" + "-" * 70)
        print(
            f"{fold_name.upper()}: "
            f"TRAIN THROUGH {cutoff:%Y-%m}, "
            f"FORECAST {validation['month_date'].min():%Y} "
            f"TO {validation['month_date'].max():%Y}"
        )
        print("-" * 70)

        print(
            f"Training months: {len(training)} | "
            f"Validation months: {len(validation)}"
        )

        # Baseline forecasts.
        for model_name in BASELINE_MODELS:

            baseline = forecast_baseline(
                training,
                validation,
                fold_name,
                model_name,
            )

            forecast_frames.append(baseline)

            print(
                f"{model_name}: forecast generated."
            )

        # Statistical models.
        for candidate in MODEL_CANDIDATES:

            print(
                f"Fitting {candidate['model_name']}..."
            )

            try:
                forecasts, diagnostic = (
                    forecast_statistical_model(
                        training,
                        validation,
                        candidate,
                        fold_name,
                    )
                )

                forecast_frames.append(forecasts)
                diagnostic_rows.append(diagnostic)

                print(
                    f"Completed: {candidate['model_name']} "
                    f"(warnings: {diagnostic['warning_count']})"
                )

            except Exception as error:  # noqa: BLE001

                message = (
                    f"{type(error).__name__}: {error}"
                )

                print(
                    f"FAILED: {candidate['model_name']} — {message}"
                )

                diagnostic_rows.append(
                    {
                        "fold": fold_name,
                        "model_id": candidate["model_id"],
                        "model_name": candidate["model_name"],
                        "converged": False,
                        "aic": None,
                        "bic": None,
                        "iterations": None,
                        "warning_count": 0,
                        "warnings": message,
                        "fit_status": "failed",
                    }
                )

    if not forecast_frames:
        raise RuntimeError("No forecasts were generated.")

    forecasts = pd.concat(
        forecast_frames,
        ignore_index=True,
    )

    print("\n[3/6] Validating forecast coverage...")

    model_forecast_counts = forecasts.groupby(
        "model_name"
    ).size()

    for model_name, count in model_forecast_counts.items():
        print(f"{model_name}: {count} predictions")

    if (forecasts["actual_sales"] <= 0).any():
        raise ValueError("Non-positive actual sales found.")

    if not np.isfinite(
        forecasts["actual_sales"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid actual sales in forecast output.")

    if not np.isfinite(
        forecasts["predicted_sales"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid forecast values found.")

    fold_metrics, aggregate_metrics = build_metrics_tables(
        forecasts,
        {
            f"fold_{i}": True
            for i in range(1, EXPECTED_TOTAL_FOLDS + 1)
        },
    )

    print("\nAGGREGATE ROLLING-ORIGIN COMPARISON")
    print("-" * 90)

    print(
        aggregate_metrics.to_string(
            index=False,
            formatters={
                "mae": lambda value: (
                    f"{value:,.2f}" if pd.notna(value) else "NA"
                ),
                "rmse": lambda value: (
                    f"{value:,.2f}" if pd.notna(value) else "NA"
                ),
                "wape_pct": lambda value: (
                    f"{value:.2f}%" if pd.notna(value) else "NA"
                ),
                "mape_pct": lambda value: (
                    f"{value:.2f}%" if pd.notna(value) else "NA"
                ),
                "smape_pct": lambda value: (
                    f"{value:.2f}%" if pd.notna(value) else "NA"
                ),
            },
        )
    )

    print("\nFOLD-LEVEL WAPE")
    print("-" * 75)

    print(
        fold_metrics.pivot(
            index="model_name",
            columns="fold",
            values="wape_pct",
        ).to_string(
            float_format=lambda value: f"{value:.2f}%"
        )
    )

    # Check that baseline models have complete coverage.
    for baseline_name in BASELINE_MODELS:
        count = int(
            (forecasts["model_name"] == baseline_name).sum()
        )

        if count != 60:
            raise RuntimeError(
                f"{baseline_name} expected 60 predictions, got {count}."
            )

    # Save outputs.
    save_reports(
        forecasts,
        fold_metrics,
        aggregate_metrics,
        pd.DataFrame(diagnostic_rows),
    )

    print("\n" + "=" * 75)
    print("ROLLING-ORIGIN VALIDATION COMPLETED")
    print("=" * 75)

    print(f"Historical folds: {EXPECTED_TOTAL_FOLDS}")
    print(f"Forecast horizon: {FORECAST_HORIZON} months")
    print(f"Models evaluated: {len(ALL_MODEL_NAMES)}")

    print(
        "Total expected forecast rows: "
        f"{EXPECTED_TOTAL_FOLDS * FORECAST_HORIZON * len(ALL_MODEL_NAMES)}"
    )
    print(f"Actual forecast rows: {len(forecasts)}")

    print("2023 validation period used: No")
    print("2024 test period used: No")
    print("No random shuffling performed.")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("=" * 75)


if __name__ == "__main__":
    main()
