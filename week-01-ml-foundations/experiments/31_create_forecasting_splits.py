
"""
INDIA EV MARKET INTELLIGENCE
Chronological Train / Validation / Test Splits

Input:
    outputs/india-ev-forecasting/prepared/
    primary_model_input_through_2024_07.csv

Split strategy:
    Train      : Jan 2001 - Dec 2022
    Validation : Jan 2023 - Dec 2023
    Test       : Jan 2024 - Jul 2024

Baselines:
    1. Naive forecast
    2. Seasonal naive forecast (12-month lag)

Important:
    - Chronological ordering is preserved.
    - No random train/test split.
    - No validation or test observations are imputed.
    - May 2011 remains flagged as imputed in training.
    - August 2024 is not included in primary test.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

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
    / "chronological-splits"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

TRAIN_END = pd.Timestamp("2022-12-01")
VALIDATION_START = pd.Timestamp("2023-01-01")
VALIDATION_END = pd.Timestamp("2023-12-01")
TEST_START = pd.Timestamp("2024-01-01")
TEST_END = pd.Timestamp("2024-07-01")

EXPECTED_COUNTS = {
    "train_calendar_months": 264,
    "train_observed_months": 263,
    "validation_months": 12,
    "test_months": 7,
    "train_validation_months": 276,
}


# ============================================================
# 2. LOAD AND VALIDATE PREPARED DATA
# ============================================================

def load_prepared_data() -> pd.DataFrame:
    """Load the primary prepared dataset."""

    print("\n[1/6] Loading primary prepared dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "month_date",
        "sales_observed",
        "sales_model_input",
        "log_sales_model_input",
        "is_imputed",
        "dataset_variant",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {sorted(missing_columns)}"
        )

    df["month_date"] = pd.to_datetime(
        df["month_date"],
        errors="raise",
    )

    numeric_columns = [
        "sales_observed",
        "sales_model_input",
        "log_sales_model_input",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    df["is_imputed"] = (
        df["is_imputed"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    if df["is_imputed"].isna().any():
        raise ValueError("Invalid imputation flags detected.")

    if df["month_date"].duplicated().any():
        raise ValueError("Duplicate months detected.")

    if not df["month_date"].dt.is_month_start.all():
        raise ValueError("Invalid monthly date alignment.")

    if df["month_date"].isna().any():
        raise ValueError("Missing dates detected.")

    if df["sales_model_input"].isna().any():
        raise ValueError("Model input contains missing values.")

    if not np.isfinite(
        df["sales_model_input"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite model input values.")

    if (df["sales_model_input"] <= 0).any():
        raise ValueError("Non-positive model input values.")

    if int(df["is_imputed"].sum()) != 1:
        raise ValueError("Expected exactly one imputed month.")

    if len(df) != 283:
        raise ValueError(
            f"Expected 283 primary calendar rows, got {len(df)}."
        )

    df = (
        df.sort_values("month_date")
        .reset_index(drop=True)
    )

    expected_calendar = pd.date_range(
        start="2001-01-01",
        end="2024-07-01",
        freq="MS",
    )

    if not pd.DatetimeIndex(df["month_date"]).equals(
        expected_calendar
    ):
        raise ValueError(
            "Primary dataset is not a continuous monthly calendar."
        )

    print(f"Calendar observations: {len(df)}")
    print(f"Actual observations: {df['sales_observed'].notna().sum()}")
    print(f"Imputed observations: {df['is_imputed'].sum()}")
    print("Input validation passed.")

    return df


# ============================================================
# 3. CREATE CHRONOLOGICAL SPLITS
# ============================================================

def create_splits(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create train, validation, test and refit datasets."""

    print("\n[2/6] Creating chronological splits...")

    train = df.loc[
        df["month_date"] <= TRAIN_END
    ].copy()

    validation = df.loc[
        df["month_date"].between(
            VALIDATION_START,
            VALIDATION_END,
        )
    ].copy()

    test = df.loc[
        df["month_date"].between(
            TEST_START,
            TEST_END,
        )
    ].copy()

    train_validation = df.loc[
        df["month_date"] <= VALIDATION_END
    ].copy()

    # Exact split checks.
    actual_counts = {
        "train_calendar_months": len(train),
        "train_observed_months": int(
            train["sales_observed"].notna().sum()
        ),
        "validation_months": len(validation),
        "test_months": len(test),
        "train_validation_months": len(train_validation),
    }

    for name, expected in EXPECTED_COUNTS.items():
        actual = actual_counts[name]

        if actual != expected:
            raise ValueError(
                f"{name}: expected {expected}, got {actual}."
            )

    # Validation and test contain only real observed values.
    if validation["sales_observed"].isna().any():
        raise ValueError(
            "Validation period contains missing actual sales."
        )

    if test["sales_observed"].isna().any():
        raise ValueError(
            "Test period contains missing actual sales."
        )

    if validation["is_imputed"].any():
        raise ValueError(
            "Validation contains an imputed observation."
        )

    if test["is_imputed"].any():
        raise ValueError(
            "Test contains an imputed observation."
        )

    # Check there is no overlap.
    if train["month_date"].max() >= validation["month_date"].min():
        raise ValueError("Train and validation overlap.")

    if validation["month_date"].max() >= test["month_date"].min():
        raise ValueError("Validation and test overlap.")

    # Save splits.
    outputs = {
        "train.csv": train,
        "validation.csv": validation,
        "test.csv": test,
        "train_plus_validation_for_test.csv": train_validation,
    }

    for filename, data in outputs.items():
        data.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            date_format="%Y-%m-%d",
            float_format="%.8f",
        )

        print(f"Saved: {filename} ({len(data)} rows)")

    return train, validation, test, train_validation


# ============================================================
# 4. GENERATE BASELINE FORECASTS
# ============================================================

def generate_baseline_forecasts(
    reference_data: pd.DataFrame,
    forecast_data: pd.DataFrame,
    split_name: str,
) -> pd.DataFrame:
    """
    Generate two fixed-origin baselines.

    Naive:
        Repeats the last training observation.

    Seasonal naive:
        Uses the observation from the same month one year earlier.

    No validation/test actual values are used to generate predictions.
    """

    reference = (
        reference_data
        .set_index("month_date")
        .sort_index()
    )

    forecast_rows = []

    last_reference_date = reference.index.max()

    last_reference_sales = float(
        reference.loc[
            last_reference_date,
            "sales_model_input",
        ]
    )

    for _, row in forecast_data.iterrows():

        forecast_date = row["month_date"]

        # ----------------------------------------------------
        # Naive forecast
        # ----------------------------------------------------

        naive_prediction = last_reference_sales

        # ----------------------------------------------------
        # Seasonal naive forecast
        # ----------------------------------------------------

        seasonal_reference_date = (
            forecast_date - pd.DateOffset(months=12)
        )

        if seasonal_reference_date not in reference.index:
            raise ValueError(
                f"Seasonal reference missing for {forecast_date:%Y-%m}."
            )

        seasonal_prediction = float(
            reference.loc[
                seasonal_reference_date,
                "sales_model_input",
            ]
        )

        actual = float(row["sales_observed"])

        if not np.isfinite(actual):
            raise ValueError(
                f"Invalid actual sales for {forecast_date:%Y-%m}."
            )

        forecast_rows.append(
            {
                "split": split_name,
                "month_date": forecast_date,
                "actual_sales": actual,
                "naive_prediction": naive_prediction,
                "naive_reference_month": last_reference_date,
                "seasonal_naive_prediction": seasonal_prediction,
                "seasonal_naive_reference_month": (
                    seasonal_reference_date
                ),
            }
        )

    return pd.DataFrame(forecast_rows)


# ============================================================
# 5. CALCULATE FORECAST METRICS
# ============================================================

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    """Calculate common forecasting error metrics."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted lengths differ.")

    if len(actual) == 0:
        raise ValueError("Cannot calculate metrics on empty data.")

    if not np.isfinite(actual).all():
        raise ValueError("Invalid actual values.")

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid predictions.")

    if (actual == 0).any():
        raise ValueError(
            "Zero actual values prevent percentage metric calculation."
        )

    errors = actual - predicted

    mae = float(np.mean(np.abs(errors)))

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    mape = float(
        np.mean(
            np.abs(errors / actual)
        ) * 100
    )

    wape = float(
        np.sum(np.abs(errors))
        / np.sum(np.abs(actual))
        * 100
    )

    denominator = (
        np.abs(actual) + np.abs(predicted)
    )

    smape = float(
        np.mean(
            2 * np.abs(errors) / denominator
        ) * 100
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "wape_pct": wape,
        "smape_pct": smape,
    }


def evaluate_baselines(
    forecasts: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate each baseline separately on validation and test."""

    print("\n[4/6] Evaluating baseline forecasts...")

    rows = []

    for split_name in ["validation", "test"]:

        split_data = forecasts.loc[
            forecasts["split"] == split_name
        ]

        actual = split_data["actual_sales"].to_numpy(dtype=float)

        for model_name, prediction_column in [
            ("naive", "naive_prediction"),
            ("seasonal_naive", "seasonal_naive_prediction"),
        ]:

            predictions = (
                split_data[prediction_column]
                .to_numpy(dtype=float)
            )

            metrics = calculate_metrics(
                actual,
                predictions,
            )

            rows.append(
                {
                    "split": split_name,
                    "model": model_name,
                    "observations": (len(actual)),
                    **metrics,
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# 6. SAVE REPORTS AND MANIFEST
# ============================================================

def save_outputs(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    train_validation: pd.DataFrame,
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    """Save forecasts, metrics, split manifest and report."""

    print("\n[5/6] Saving baseline forecasts and reports...")

    forecasts.to_csv(
        OUTPUT_DIR / "baseline_forecasts.csv",
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    metrics.to_csv(
        OUTPUT_DIR / "baseline_metrics.csv",
        index=False,
        float_format="%.6f",
    )

    # Native Python values for JSON.
    split_manifest = {
        "project": "India EV Market Intelligence",
        "primary_dataset": str(INPUT_FILE),
        "split_method": "Chronological fixed-origin evaluation",
        "target_column": "sales_model_input",
        "actual_evaluation_column": "sales_observed",
        "train": {
            "start": train["month_date"].min().strftime("%Y-%m"),
            "end": train["month_date"].max().strftime("%Y-%m"),
            "calendar_months": (len(train)),
            "observed_months": int(
                train["sales_observed"].notna().sum()
            ),
            "imputed_months": int(
                train["is_imputed"].sum()
            ),
        },
        "validation": {
            "start": validation["month_date"].min().strftime("%Y-%m"),
            "end": validation["month_date"].max().strftime("%Y-%m"),
            "observations": (len(validation)),
            "imputed_months": int(
                validation["is_imputed"].sum()
            ),
        },
        "test": {
            "start": test["month_date"].min().strftime("%Y-%m"),
            "end": test["month_date"].max().strftime("%Y-%m"),
            "observations": (len(test)),
            "imputed_months": int(
                test["is_imputed"].sum()
            ),
        },
        "refit_for_final_test": {
            "start": train_validation["month_date"].min().strftime("%Y-%m"),
            "end": train_validation["month_date"].max().strftime("%Y-%m"),
            "calendar_months": (len(train_validation)),
        },
        "baselines": [
            "naive",
            "seasonal_naive",
        ],
        "evaluation_metrics": [
            "MAE",
            "RMSE",
            "MAPE",
            "WAPE",
            "sMAPE",
        ],
        "august_2024_policy": (
            "Excluded from the primary validation and test experiment. "
            "Retained in a separate sensitivity dataset."
        ),
        "may_2011_policy": (
            "Imputed only in model input. The original observed value "
            "remains missing and the row is flagged."
        ),
        "validation_checks": {
            "no_random_shuffling": True,
            "train_validation_test_are_disjoint": True,
            "validation_actuals_are_observed": True,
            "test_actuals_are_observed": True,
            "seasonal_naive_uses_prior_year": True,
            "test_predictions_do_not_use_test_actuals": True,
        },
    }

    with (
        OUTPUT_DIR / "split_manifest.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            split_manifest,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    report_lines = [
        "# India EV Forecasting — Chronological Split Design",
        "",
        "## Split definitions",
        "",
        (f"- Training: {split_manifest['train']['start']} to "
        f"{split_manifest['train']['end']}"),
        (f"- Validation: {split_manifest['validation']['start']} to "
        f"{split_manifest['validation']['end']}"),
        (f"- Test: {split_manifest['test']['start']} to "
        f"{split_manifest['test']['end']}"),
        "",
        "## Baseline results",
        "",
        metrics.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Baseline definitions",
        "",
        "- Naive: repeats the last training observation.",
        "- Seasonal naive: uses the value from 12 months earlier.",
        "",
        "## Evaluation rules",
        "",
        "- Chronological splitting only; no random shuffling.",
        "- The validation period is used for model selection.",
        "- The test period is reserved for final evaluation.",
        "- After model selection, refit using training plus validation.",
        "- August 2024 remains outside the primary experiment.",
        "- May 2011 remains identified as an imputed training input.",
        "- No outlier observations have been deleted.",
        "",
        "## Important",
        "",
        ("Do not select a forecasting model using final test performance. "
        "Use validation performance for model selection and report the "
        "final test performance only after the modelling choices are fixed."),
    ]

    (
        OUTPUT_DIR / "chronological_split_and_baseline_report.md"
    ).write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("Saved: baseline_forecasts.csv")
    print("Saved: baseline_metrics.csv")
    print("Saved: split_manifest.json")
    print("Saved: chronological_split_and_baseline_report.md")


# ============================================================
# 7. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print(" INDIA EV MARKET — CHRONOLOGICAL SPLITS AND BASELINES")
    print("=" * 70)

    df = load_prepared_data()

    train, validation, test, train_validation = create_splits(df)

    print("\n[3/6] Generating fixed-origin baseline forecasts...")

    validation_forecasts = generate_baseline_forecasts(
        reference_data=train,
        forecast_data=validation,
        split_name="validation",
    )

    test_forecasts = generate_baseline_forecasts(
        reference_data=train_validation,
        forecast_data=test,
        split_name="test",
    )

    forecasts = pd.concat(
        [
            validation_forecasts,
            test_forecasts,
        ],
        ignore_index=True,
    )

    expected_forecast_rows = len(validation) + len(test)

    if len(forecasts) != expected_forecast_rows:
      raise ValueError(
        f"Expected {expected_forecast_rows} forecast rows, "
        f"got {len(forecasts)}."
    )

    metrics = evaluate_baselines(forecasts)

    print("\nBASELINE METRICS")
    print("-" * 80)
    print(
        metrics.to_string(
            index=False,
            formatters={
                "mae": lambda value: f"{value:,.2f}",
                "rmse": lambda value: f"{value:,.2f}",
                "mape_pct": lambda value: f"{value:.2f}%",
                "wape_pct": lambda value: f"{value:.2f}%",
                "smape_pct": lambda value: f"{value:.2f}%",
            },
        )
    )

    save_outputs(
        train,
        validation,
        test,
        train_validation,
        forecasts,
        metrics,
    )

    print("\n[6/6] Final validation...")

    print("Training months:", len(train))
    print("Validation months:", len(validation))
    print("Test months:", len(test))
    print("Total baseline forecasts:", len(forecasts))

    print("Train imputed observations:", int(train["is_imputed"].sum()))
    print("Validation imputed observations:", int(validation["is_imputed"].sum()))
    print("Test imputed observations:", int(test["is_imputed"].sum()))

    print("\nAll chronological split validations passed.")
    print("No random shuffling performed.")
    print("No original observations deleted.")
    print("August 2024 excluded from primary test.")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("=" * 70)
    print("CHRONOLOGICAL SPLITS AND BASELINES COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
