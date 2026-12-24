
"""
INDIA EV MARKET INTELLIGENCE
Forecasting Dataset Preparation

Input:
    outputs/india-ev-forecasting/india_ev_monthly_sales.csv

Outputs:
    outputs/india-ev-forecasting/prepared/

Primary variant:
    January 2001 - July 2024

Sensitivity variant:
    January 2001 - August 2024

Data policies:
    - Original observations are preserved.
    - May 2011 remains missing in observed_sales.
    - May 2011 is interpolated in log space only for model input.
    - August 2024 is excluded from the primary variant.
    - August 2024 is retained and flagged in the sensitivity variant.
    - No historical outlier is automatically deleted.
    - 2001 and 2006 repeated profiles are retained.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

WEEK_ROOT = Path(__file__).resolve().parents[1]

BASE_OUTPUT_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
)

INPUT_FILE = (
    BASE_OUTPUT_DIR
    / "india_ev_monthly_sales.csv"
)

EDA_DIR = BASE_OUTPUT_DIR / "eda"

OUTPUT_DIR = BASE_OUTPUT_DIR / "prepared"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Expected source dataset properties.
EXPECTED_SOURCE_ROWS = 283
EXPECTED_SOURCE_TOTAL = 4_489_948
EXPECTED_CATEGORIES = 16

EXPECTED_START = pd.Timestamp("2001-01-01")
EXPECTED_END = pd.Timestamp("2024-08-01")
EXPECTED_MISSING_MONTH = pd.Timestamp("2011-05-01")

PRIMARY_CUTOFF = pd.Timestamp("2024-07-01")
SENSITIVITY_CUTOFF = pd.Timestamp("2024-08-01")

# Validation tolerance for the previously calculated
# May 2011 log-space interpolation.
EXPECTED_MAY_INTERPOLATION = 519.92
INTERPOLATION_TOLERANCE = 0.02


# ============================================================
# 2. FILE HASH
# ============================================================

def calculate_sha256(file_path: Path) -> str:
    """Calculate SHA-256 hash of a file."""

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 3. LOAD AND VALIDATE ORIGINAL DATA
# ============================================================

def load_source_data() -> tuple[pd.DataFrame, str]:
    """Load source CSV and validate all expected properties."""

    print("\n[1/7] Loading and validating original dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Source CSV not found:\n{INPUT_FILE}"
        )

    source_hash_before = calculate_sha256(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "month_date",
        "total_ev_sales",
        "vehicle_categories",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {sorted(missing_columns)}"
        )

    df = df[
        [
            "month_date",
            "total_ev_sales",
            "vehicle_categories",
        ]
    ].copy()

    df["month_date"] = pd.to_datetime(
        df["month_date"],
        errors="raise",
    )

    for column in [
        "total_ev_sales",
        "vehicle_categories",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {column}."
            )

        if not np.equal(
            values,
            np.floor(values),
        ).all():
            raise ValueError(
                f"Non-integer values found in {column}."
            )

        df[column] = df[column].astype("int64")

    df = (
        df.sort_values("month_date")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Structural checks
    # --------------------------------------------------------

    if len(df) != EXPECTED_SOURCE_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_SOURCE_ROWS} rows; "
            f"found {len(df)}."
        )

    if df["month_date"].duplicated().any():
        raise ValueError("Duplicate month dates detected.")

    if df["month_date"].isna().any():
        raise ValueError("Missing month dates detected.")

    if not df["month_date"].dt.is_month_start.all():
        raise ValueError(
            "All month dates must be the first day of each month."
        )

    if df["month_date"].min() != EXPECTED_START:
        raise ValueError("Unexpected first observation date.")

    if df["month_date"].max() != EXPECTED_END:
        raise ValueError("Unexpected last observation date.")

    if (df["total_ev_sales"] <= 0).any():
        raise ValueError(
            "Non-positive sales detected; log transformation "
            "would not be valid."
        )

    if (df["vehicle_categories"] <= 0).any():
        raise ValueError("Invalid vehicle category counts found.")

    if not df["vehicle_categories"].eq(
        EXPECTED_CATEGORIES
    ).all():
        raise ValueError(
            "Expected 16 categories per observed month."
        )

    actual_total = int(df["total_ev_sales"].sum())

    if actual_total != EXPECTED_SOURCE_TOTAL:
        raise ValueError(
            f"Expected source sales total "
            f"{EXPECTED_SOURCE_TOTAL:,}, found {actual_total:,}."
        )

    # --------------------------------------------------------
    # Calendar continuity check
    # --------------------------------------------------------

    full_calendar = pd.date_range(
        start=EXPECTED_START,
        end=EXPECTED_END,
        freq="MS",
    )

    missing_dates = full_calendar.difference(
        pd.DatetimeIndex(df["month_date"])
    )

    expected_missing_dates = pd.DatetimeIndex(
        [EXPECTED_MISSING_MONTH]
    )

    if not missing_dates.equals(expected_missing_dates):
        raise ValueError(
            "Unexpected missing dates detected: "
            f"{list(missing_dates)}"
        )

    print(f"Source observations: {len(df)}")
    print(f"Source total sales: {actual_total:,}")
    print(f"Missing month: {EXPECTED_MISSING_MONTH:%Y-%m}")
    print("All source validation checks passed.")

    return df, source_hash_before


# ============================================================
# 4. CREATE MODEL-READY DATASET VARIANT
# ============================================================

def build_model_variant(
    source_df: pd.DataFrame,
    cutoff: pd.Timestamp,
    variant_name: str,
    flag_august_endpoint: bool,
) -> tuple[pd.DataFrame, dict]:
    """
    Construct a complete monthly dataset.

    Actual observations remain unchanged.
    Only missing May 2011 gets a derived model-input value.
    """

    print(f"\nPreparing variant: {variant_name}")

    source_part = source_df.loc[
        source_df["month_date"] <= cutoff
    ].copy()

    calendar = pd.date_range(
        start=EXPECTED_START,
        end=cutoff,
        freq="MS",
    )

    indexed = source_part.set_index("month_date")

    observed_sales = (
        indexed["total_ev_sales"]
        .reindex(calendar)
        .astype(float)
    )

    observed_categories = (
        indexed["vehicle_categories"]
        .reindex(calendar)
        .astype(float)
    )

    observed_sales.index.name = "month_date"
    observed_categories.index.name = "month_date"

    # --------------------------------------------------------
    # Identify missing observations
    # --------------------------------------------------------

    imputed_mask = observed_sales.isna()

    missing_dates = observed_sales.index[
        imputed_mask
    ]

    if len(missing_dates) != 1:
        raise ValueError(
            f"{variant_name}: Expected one missing month, "
            f"found {len(missing_dates)}."
        )

    if missing_dates[0] != EXPECTED_MISSING_MONTH:
        raise ValueError(
            f"{variant_name}: Unexpected missing date."
        )

    # --------------------------------------------------------
    # Interpolate in natural-log sales space
    # --------------------------------------------------------

    observed_log_sales = np.log(observed_sales)

    interpolated_log_sales = (
        observed_log_sales.interpolate(
            method="time",
            limit=1,
            limit_area="inside",
        )
    )

    if interpolated_log_sales.isna().any():
        raise ValueError(
            f"{variant_name}: Interpolation left missing values."
        )

    # Preserve every original observed sales value exactly.
    # Only fill the missing row in the model-input series.
    model_sales_input = observed_sales.copy()

    model_sales_input.loc[imputed_mask] = np.exp(
        interpolated_log_sales.loc[imputed_mask]
    )

    model_log_sales_input = np.log(
        model_sales_input
    )

    if not np.isfinite(
        model_sales_input.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{variant_name}: Invalid model-input values."
        )

    if (model_sales_input <= 0).any():
        raise ValueError(
            f"{variant_name}: Non-positive model-input values."
        )

    # --------------------------------------------------------
    # Verify observed values remain unchanged
    # --------------------------------------------------------

    observed_mask = ~imputed_mask

    if not np.array_equal(
        observed_sales.loc[observed_mask].to_numpy(),
        model_sales_input.loc[observed_mask].to_numpy(),
    ):
        raise RuntimeError(
            f"{variant_name}: Original observed values changed."
        )

    imputed_sales_value = float(
        model_sales_input.loc[
            EXPECTED_MISSING_MONTH
        ]
    )

    if not np.isclose(
        imputed_sales_value,
        EXPECTED_MAY_INTERPOLATION,
        atol=INTERPOLATION_TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            "May 2011 interpolation does not match the "
            "previous STL preparation result. "
            f"New value: {imputed_sales_value:.4f}"
        )

    # --------------------------------------------------------
    # Separate flag for August endpoint
    # --------------------------------------------------------

    endpoint_flag = pd.Series(
        False,
        index=calendar,
        dtype=bool,
    )

    if flag_august_endpoint:
        if cutoff != SENSITIVITY_CUTOFF:
            raise ValueError(
                "Endpoint sensitivity variant must end in August 2024."
            )

        endpoint_flag.loc[SENSITIVITY_CUTOFF] = True

    # --------------------------------------------------------
    # Assemble model-ready output
    # --------------------------------------------------------

    prepared = pd.DataFrame(
        {
            "month_date": calendar,
            "calendar_year": calendar.year,
            "calendar_month": calendar.month,
            "calendar_quarter": calendar.quarter,
            "time_index": np.arange(len(calendar)),
            "sales_observed": observed_sales.to_numpy(),
            "vehicle_categories_observed": (
                observed_categories.to_numpy()
            ),
            "sales_model_input": model_sales_input.to_numpy(),
            "log_sales_model_input": (
                model_log_sales_input.to_numpy()
            ),
            "is_imputed": imputed_mask.to_numpy(dtype=bool),
            "is_potentially_incomplete_endpoint": (
                endpoint_flag.to_numpy(dtype=bool)
            ),
            "dataset_variant": variant_name,
        }
    )

    # --------------------------------------------------------
    # Variant validation
    # --------------------------------------------------------

    observed_count = int(
        prepared["sales_observed"].notna().sum()
    )

    imputed_count = int(
        prepared["is_imputed"].sum()
    )

    if prepared["sales_model_input"].isna().any():
        raise ValueError(
            f"{variant_name}: Model input contains nulls."
        )

    if observed_count + imputed_count != len(prepared):
        raise ValueError(
            f"{variant_name}: Observation counts do not reconcile."
        )

    if imputed_count != 1:
        raise ValueError(
            f"{variant_name}: Expected exactly one imputed row."
        )

    if prepared["is_potentially_incomplete_endpoint"].sum() != (
        1 if flag_august_endpoint else 0
    ):
        raise ValueError(
            f"{variant_name}: Endpoint flags do not reconcile."
        )

    observed_sales_total = int(
        prepared["sales_observed"].sum()
    )

    details = {
        "variant": variant_name,
        "start_month": calendar.min().strftime("%Y-%m"),
        "end_month": calendar.max().strftime("%Y-%m"),
        "calendar_months": (len(prepared)),
        "observed_months": observed_count,
        "imputed_months": imputed_count,
        "observed_sales_total": observed_sales_total,
        "model_input_sales_total": float(
            prepared["sales_model_input"].sum()
        ),
        "imputed_month": EXPECTED_MISSING_MONTH.strftime("%Y-%m"),
        "imputed_sales_value": imputed_sales_value,
        "potentially_incomplete_endpoint": (
            cutoff.strftime("%Y-%m")
            if flag_august_endpoint
            else None
        ),
    }

    print(f"Calendar months: {len(prepared)}")
    print(f"Actual observations: {observed_count}")
    print(f"Imputed observations: {imputed_count}")
    print(f"Observed sales total: {observed_sales_total:,}")
    print(f"May 2011 model-input value: {imputed_sales_value:.2f}")

    return prepared, details


# ============================================================
# 5. DATA QUALITY REGISTER
# ============================================================

def create_quality_register() -> pd.DataFrame:
    """Create a documented register of known data-quality issues."""

    rows = [
        {
            "issue_id": "DQ-01",
            "issue": "Missing calendar month",
            "period": "2011-05",
            "evidence": "283 observations across 284 calendar months.",
            "severity": "High",
            "decision": (
                "Retain missing in observed data; "
                "log-time interpolation only in model input."
            ),
            "status": "Handled with documented imputation",
        },
        {
            "issue_id": "DQ-02",
            "issue": "Repeated annual category profile",
            "period": "2001 vs 2006",
            "evidence": (
                "All 12 months and 16 category values match exactly."
            ),
            "severity": "Medium",
            "decision": (
                "Retain both years; investigate through "
                "sensitivity analysis."
            ),
            "status": "Flagged; source validity unresolved",
        },
        {
            "issue_id": "DQ-03",
            "issue": "Unusually low latest month",
            "period": "2024-08",
            "evidence": (
                "127,912 in July versus 9,371 in August; "
                "MoM change approximately -92.67%."
            ),
            "severity": "High",
            "decision": (
                "Exclude August from primary training cutoff; "
                "retain in sensitivity variant."
            ),
            "status": "Flagged; completeness unconfirmed",
        },
        {
            "issue_id": "DQ-04",
            "issue": "Temporal change outlier candidates",
            "period": "Multiple months",
            "evidence": (
                "18 candidates from trailing robust change screening."
            ),
            "severity": "Review",
            "decision": (
                "Retain observations; investigate individually."
            ),
            "status": "Statistical screening complete",
        },
        {
            "issue_id": "DQ-05",
            "issue": "STL residual candidates",
            "period": "Multiple months",
            "evidence": (
                "17 candidates from robust STL residual screening."
            ),
            "severity": "Review",
            "decision": (
                "Retain observations; no automatic deletion."
            ),
            "status": "Statistical screening complete",
        },
        {
            "issue_id": "DQ-06",
            "issue": "Changing historical sales scale",
            "period": "2001-2024",
            "evidence": (
                "Strong long-term growth and positive skewness "
                "in original sales distribution."
            ),
            "severity": "Modeling consideration",
            "decision": (
                "Evaluate log-scale models alongside original-scale "
                "models; compare out-of-sample performance."
            ),
            "status": "To be evaluated during modeling",
        },
        {
            "issue_id": "DQ-07",
            "issue": "Potentially time-varying seasonality",
            "period": "2001-2024",
            "evidence": (
                "STL seasonal component varies over time."
            ),
            "severity": "Modeling consideration",
            "decision": (
                "Test seasonal stability and model performance "
                "on validation windows."
            ),
            "status": "To be evaluated during modeling",
        },
    ]

    return pd.DataFrame(rows)


# ============================================================
# 6. CREATE VALIDATION REPORT AND MANIFEST
# ============================================================

def create_validation_report(
    source_df: pd.DataFrame,
    source_hash_before: str,
    primary: pd.DataFrame,
    sensitivity: pd.DataFrame,
    primary_details: dict,
    sensitivity_details: dict,
) -> dict:
    """Validate both variants and produce a JSON manifest."""

    print("\n[5/7] Validating prepared datasets...")

    source_hash_after = calculate_sha256(INPUT_FILE)

    checks = {
        "source_rows_equal_283": bool(
            len(source_df) == EXPECTED_SOURCE_ROWS
        ),
        "source_total_equal_4489948": bool(
            int(source_df["total_ev_sales"].sum())
            == EXPECTED_SOURCE_TOTAL
        ),
        "source_file_unchanged": bool(
            source_hash_before == source_hash_after
        ),
        "primary_ends_july_2024": bool(
            primary["month_date"].max() == PRIMARY_CUTOFF
        ),
        "sensitivity_ends_august_2024": bool(
            sensitivity["month_date"].max() == SENSITIVITY_CUTOFF
        ),
        "primary_has_283_calendar_months": bool(
            len(primary) == 283
        ),
        "primary_has_282_observed_months": bool(
            primary["sales_observed"].notna().sum() == 282
        ),
        "sensitivity_has_284_calendar_months": bool(
            len(sensitivity) == 284
        ),
        "sensitivity_has_283_observed_months": bool(
            sensitivity["sales_observed"].notna().sum() == 283
        ),
        "primary_has_one_imputed_month": bool(
            primary["is_imputed"].sum() == 1
        ),
        "sensitivity_has_one_imputed_month": bool(
            sensitivity["is_imputed"].sum() == 1
        ),
        "primary_has_no_endpoint_flag": bool(
            not primary[
                "is_potentially_incomplete_endpoint"
            ].any()
        ),
        "sensitivity_august_flagged": bool(
            sensitivity.loc[
                sensitivity["month_date"] == SENSITIVITY_CUTOFF,
                "is_potentially_incomplete_endpoint",
            ].iloc[0]
        ),
        "both_model_inputs_are_complete": bool(
            primary["sales_model_input"].notna().all()
            and sensitivity["sales_model_input"].notna().all()
        ),
        "original_observed_values_preserved": bool(
            np.array_equal(
                primary.loc[
                    primary["sales_observed"].notna(),
                    "sales_observed",
                ].to_numpy(),
                primary.loc[
                    primary["sales_observed"].notna(),
                    "sales_model_input",
                ].to_numpy(),
            )
            and np.array_equal(
                sensitivity.loc[
                    sensitivity["sales_observed"].notna(),
                    "sales_observed",
                ].to_numpy(),
                sensitivity.loc[
                    sensitivity["sales_observed"].notna(),
                    "sales_model_input",
                ].to_numpy(),
            )
        ),
    }

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    for name, passed in checks.items():
        print(
            f"{name}: {'PASSED' if passed else 'FAILED'}"
        )

    if failed_checks:
        raise RuntimeError(
            "Prepared dataset validation failed: "
            + ", ".join(failed_checks)
        )

    manifest = {
        "project": "India EV Market Intelligence",
        "preparation_script": (
            "30_prepare_forecasting_datasets.py"
        ),
        "source_file": str(INPUT_FILE),
        "source_sha256": source_hash_after,
        "source_observations": (len(source_df)),
        "source_total_sales": int(
            source_df["total_ev_sales"].sum()
        ),
        "source_period": {
            "start": EXPECTED_START.strftime("%Y-%m"),
            "end": EXPECTED_END.strftime("%Y-%m"),
        },
        "primary_variant": primary_details,
        "sensitivity_variant": sensitivity_details,
        "missing_value_policy": {
            "month": EXPECTED_MISSING_MONTH.strftime("%Y-%m"),
            "method": (
                "Time interpolation on natural-log sales "
                "using adjacent calendar dates"
            ),
            "original_observation": None,
            "model_input_value": float(
                primary_details["imputed_sales_value"]
            ),
            "imputation_is_flagged": True,
        },
        "historical_anomaly_policies": {
            "repeated_2001_2006_profile": (
                "Retained; flagged for sensitivity analysis."
            ),
            "august_2024": (
                "Excluded from primary variant; retained "
                "and flagged in sensitivity variant."
            ),
            "temporal_outliers": (
                "Retained; no automatic deletion."
            ),
            "stl_residual_candidates": (
                "Retained; no automatic deletion."
            ),
        },
        "validation_checks": checks,
        "all_validation_checks_passed": True,
    }

    manifest_path = (
        OUTPUT_DIR
        / "forecasting_dataset_manifest.json"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    return manifest


# ============================================================
# 7. WRITE HUMAN-READABLE REPORT
# ============================================================

def write_readiness_report(
    primary_details: dict,
    sensitivity_details: dict,
    manifest: dict,
) -> None:
    """Write a Markdown report documenting the preparation decisions."""

    checks = manifest["validation_checks"]

    check_lines = "\n".join(
        f"| {name} | {'PASS' if passed else 'FAIL'} |"
        for name, passed in checks.items()
    )

    report = f"""# India EV Market — Forecasting Dataset Preparation

## 1. Source dataset

- Source file: `india_ev_monthly_sales.csv`
- Observed period: {EXPECTED_START:%Y-%m} to {EXPECTED_END:%Y-%m}
- Original observations: {EXPECTED_SOURCE_ROWS}
- Total observed sales: {EXPECTED_SOURCE_TOTAL:,}
- Calendar frequency: Monthly

## 2. Primary dataset

- Period: {primary_details['start_month']} to {primary_details['end_month']}
- Calendar months: {primary_details['calendar_months']}
- Actual observations: {primary_details['observed_months']}
- Imputed months: {primary_details['imputed_months']}
- Observed sales total: {primary_details['observed_sales_total']:,}
- August 2024 excluded.

## 3. Sensitivity dataset

- Period: {sensitivity_details['start_month']} to {sensitivity_details['end_month']}
- Calendar months: {sensitivity_details['calendar_months']}
- Actual observations: {sensitivity_details['observed_months']}
- Imputed months: {sensitivity_details['imputed_months']}
- Observed sales total: {sensitivity_details['observed_sales_total']:,}
- August 2024 retained and flagged as a potentially incomplete endpoint.

## 4. Missing May 2011

May 2011 is absent in the source calendar.

For regular monthly model input, a derived estimate was created using
time interpolation on natural-log sales.

- Imputed model-input sales: {primary_details['imputed_sales_value']:.4f}
- Original observed-sales field remains null.
- The imputed row is explicitly marked `is_imputed = True`.
- The original source CSV was not changed.

This is an analytical preparation decision, not a claim that the
missing historical registration count is known.

## 5. Known data-quality findings

| Issue | Evidence | Treatment |
|---|---|---|
| Missing May 2011 | One missing calendar observation | Flag and interpolate only in model input |
| Repeated 2001/2006 profile | All 12 months and 16 category values identical | Retain and investigate sensitivity |
| August 2024 endpoint | 127,912 in July; 9,371 in August | Exclude from primary; retain sensitivity |
| Temporal outlier candidates | 18 statistical flags | Retain; no automatic deletion |
| STL residual candidates | 17 statistical flags | Retain; no automatic deletion |
| Non-stationary growth pattern | Strong long-run level changes | Compare original and log-scale models |
| Seasonal variability | STL seasonal effects vary over time | Test performance on validation windows |

## 6. Prepared file definitions

### Primary variant

`primary_model_input_through_2024_07.csv`

Recommended starting dataset for the first forecasting experiments.

### Sensitivity variant

`sensitivity_model_input_through_2024_08.csv`

Used to quantify the effect of retaining August 2024.

### Important columns

| Column | Meaning |
|---|---|
| `month_date` | First day of calendar month |
| `calendar_year` | Calendar year |
| `calendar_month` | Month number, 1–12 |
| `calendar_quarter` | Calendar quarter |
| `time_index` | Sequential calendar index |
| `sales_observed` | Original observed sales; missing value stays null |
| `vehicle_categories_observed` | Observed category count; missing stays null |
| `sales_model_input` | Complete monthly target series for modeling |
| `log_sales_model_input` | Natural log of model-input sales |
| `is_imputed` | True for an interpolated observation |
| `is_potentially_incomplete_endpoint` | True for August 2024 in sensitivity variant |
| `dataset_variant` | Name of prepared dataset |

## 7. Validation

| Check | Result |
|---|---|
{check_lines}

## 8. Modeling cautions

1. Do not treat imputed May 2011 as an actual observation.
2. Do not silently remove statistical outliers.
3. Compare primary and sensitivity variants separately.
4. Use chronological validation; never randomly shuffle time-series observations.
5. Fit scalers and transformations on training data only.
6. Compare against simple naive and seasonal-naive baselines.
7. Evaluate models on untouched chronological holdout periods.

## 9. Conclusion

The two prepared series are complete monthly analytical inputs.
They preserve a distinction between original observations and
derived values. They are ready for controlled forecasting experiments,
subject to chronological validation and documented sensitivity analysis.

The original extracted CSV was not modified.
"""

    report_path = OUTPUT_DIR / "forecasting_readiness_report.md"

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    print(f"Saved: {report_path.name}")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main() -> None:

    print("=" * 70)
    print("       INDIA EV MARKET — FORECASTING DATA PREPARATION")
    print("=" * 70)

    # 1. Source validation
    source_df, source_hash_before = load_source_data()

    # 2. Primary variant, ending July 2024
    print("\n[2/7] Building primary dataset...")

    primary, primary_details = build_model_variant(
        source_df=source_df,
        cutoff=PRIMARY_CUTOFF,
        variant_name="primary_through_2024_07",
        flag_august_endpoint=False,
    )

    # 3. Sensitivity variant, ending August 2024
    print("\n[3/7] Building endpoint sensitivity dataset...")

    sensitivity, sensitivity_details = build_model_variant(
        source_df=source_df,
        cutoff=SENSITIVITY_CUTOFF,
        variant_name="sensitivity_through_2024_08",
        flag_august_endpoint=True,
    )

    # 4. Save prepared datasets
    print("\n[4/7] Saving prepared datasets...")

    primary_path = (
        OUTPUT_DIR
        / "primary_model_input_through_2024_07.csv"
    )

    sensitivity_path = (
        OUTPUT_DIR
        / "sensitivity_model_input_through_2024_08.csv"
    )

    primary.to_csv(
        primary_path,
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    sensitivity.to_csv(
        sensitivity_path,
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    print(f"Saved: {primary_path.name}")
    print(f"Saved: {sensitivity_path.name}")

    # 5. Data-quality register
    print("\n[5/7] Creating data-quality register...")

    quality_register = create_quality_register()

    quality_register.to_csv(
        OUTPUT_DIR / "data_quality_register.csv",
        index=False,
    )

    print("Saved: data_quality_register.csv")

    # 6. Validation manifest
    print("\n[6/7] Running final validation...")

    manifest = create_validation_report(
        source_df=source_df,
        source_hash_before=source_hash_before,
        primary=primary,
        sensitivity=sensitivity,
        primary_details=primary_details,
        sensitivity_details=sensitivity_details,
    )

    # 7. Human-readable documentation
    print("\n[7/7] Writing readiness report...")

    write_readiness_report(
        primary_details=primary_details,
        sensitivity_details=sensitivity_details,
        manifest=manifest,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FORECASTING DATA PREPARATION COMPLETED")
    print("=" * 70)

    print("\nPRIMARY DATASET")
    print(
        f"Period: {primary_details['start_month']} "
        f"to {primary_details['end_month']}"
    )
    print(
        f"Calendar months: "
        f"{primary_details['calendar_months']}"
    )
    print(
        f"Actual observations: "
        f"{primary_details['observed_months']}"
    )
    print(
        f"Imputed observations: "
        f"{primary_details['imputed_months']}"
    )

    print("\nSENSITIVITY DATASET")
    print(
        f"Period: {sensitivity_details['start_month']} "
        f"to {sensitivity_details['end_month']}"
    )
    print(
        f"Calendar months: "
        f"{sensitivity_details['calendar_months']}"
    )
    print(
        f"Actual observations: "
        f"{sensitivity_details['observed_months']}"
    )
    print(
        f"Imputed observations: "
        f"{sensitivity_details['imputed_months']}"
    )

    print("\nAll validation checks passed.")
    print("Original extracted CSV modified: No")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("=" * 70)


if __name__ == "__main__":
    main()
