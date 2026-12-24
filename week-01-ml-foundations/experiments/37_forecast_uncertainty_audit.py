
"""
INDIA EV MARKET INTELLIGENCE
Forecast Uncertainty and Rolling-Origin Error Audit

Source:
    outputs/india-ev-forecasting/modeling/
    rolling-origin-validation/rolling_origin_forecasts.csv

Historical forecast folds:
    2018, 2019, 2020, 2021, 2022

Forecast horizon:
    1 to 12 months

Models:
    - SARIMA(0,1,1)(1,0,0,12)
    - SARIMA(1,1,1)(1,0,0,12)
    - SARIMA(1,1,0)(1,0,0,12)
    - ARIMA(0,1,1)
    - naive
    - seasonal_naive

Outputs:
    - Horizon-wise metrics
    - Horizon-bucket error distribution
    - Fold-level metrics
    - Pooled historical metrics
    - Error stability analysis
    - Descriptive historical error ranges
    - Interactive Plotly charts

Important:
    - No models are fitted.
    - No 2023 or 2024 observations are read.
    - No data is modified.
    - Historical error quantiles are descriptive only.
    - They are NOT guaranteed prediction intervals.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ============================================================
# 1. CONFIGURATION
# ============================================================

WEEK_ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "modeling"
)

INPUT_FILE = (
    BASE_DIR
    / "rolling-origin-validation"
    / "rolling_origin_forecasts.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "forecast-uncertainty-audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

EXPECTED_FOLDS = {
    "fold_1": pd.Timestamp("2017-12-01"),
    "fold_2": pd.Timestamp("2018-12-01"),
    "fold_3": pd.Timestamp("2019-12-01"),
    "fold_4": pd.Timestamp("2020-12-01"),
    "fold_5": pd.Timestamp("2021-12-01"),
}

EXPECTED_MODELS = [
    "SARIMA(0,1,1)(1,0,0,12)",
    "SARIMA(1,1,1)(1,0,0,12)",
    "SARIMA(1,1,0)(1,0,0,12)",
    "ARIMA(0,1,1)",
    "naive",
    "seasonal_naive",
]

EXPECTED_FOLD_COUNT = 5
EXPECTED_HORIZON = 12
EXPECTED_TOTAL_ROWS = 360

# Three forecast horizons per bucket.
HORIZON_BUCKETS = {
    "1-3 months": (1, 3),
    "4-6 months": (4, 6),
    "7-9 months": (7, 9),
    "10-12 months": (10, 12),
}

BASELINE_MODEL = "naive"


# ============================================================
# 2. LOAD AND VALIDATE HISTORICAL FORECASTS
# ============================================================

def load_forecasts() -> pd.DataFrame:
    """Load and strictly validate saved rolling-origin predictions."""

    print("\n[1/7] Loading historical rolling-origin forecasts...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Rolling-origin forecast file not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "fold",
        "fold_cutoff",
        "model_name",
        "model_type",
        "month_date",
        "actual_sales",
        "predicted_sales",
        "converged",
        "fit_status",
    }

    missing = required_columns.difference(df.columns)

    if missing:
        raise ValueError(
            f"Required columns missing: {sorted(missing)}"
        )

    df["month_date"] = pd.to_datetime(
        df["month_date"],
        errors="raise",
    )

    df["fold_cutoff"] = pd.to_datetime(
        df["fold_cutoff"],
        errors="raise",
    )

    for column in [
        "actual_sales",
        "predicted_sales",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    # --------------------------------------------------------
    # Exact shape and model checks
    # --------------------------------------------------------

    if len(df) != EXPECTED_TOTAL_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_ROWS} forecast rows, "
            f"found {len(df)}."
        )

    if set(df["fold"].unique()) != set(EXPECTED_FOLDS):
        raise ValueError(
            "Unexpected rolling-origin fold names."
        )

    if set(df["model_name"].unique()) != set(EXPECTED_MODELS):
        raise ValueError(
            "Unexpected model names in rolling-origin forecasts."
        )

    if df.duplicated(
        subset=["fold", "model_name", "month_date"]
    ).any():
        raise ValueError(
            "Duplicate fold/model/month prediction detected."
        )

    # --------------------------------------------------------
    # Numerical checks
    # --------------------------------------------------------

    for column in [
        "actual_sales",
        "predicted_sales",
    ]:
        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {column}."
            )

        if (values <= 0).any():
            raise ValueError(
                f"Non-positive values found in {column}."
            )

    # --------------------------------------------------------
    # Per-model forecast count
    # --------------------------------------------------------

    counts = (
        df.groupby("model_name")
        .size()
    )

    for model_name in EXPECTED_MODELS:

        if int(counts.loc[model_name]) != 60:
            raise ValueError(
                f"{model_name}: expected 60 forecasts, "
                f"found {counts.loc[model_name]}."
            )

    # --------------------------------------------------------
    # Per-fold date and cutoff validation
    # --------------------------------------------------------

    for fold_name, expected_cutoff in EXPECTED_FOLDS.items():

        fold_df = df.loc[
            df["fold"] == fold_name
        ].copy()

        if len(fold_df) != 72:
            raise ValueError(
                f"{fold_name}: expected 72 rows, "
                f"found {len(fold_df)}."
            )

        if not fold_df["fold_cutoff"].eq(
            expected_cutoff
        ).all():
            raise ValueError(
                f"{fold_name}: inconsistent training cutoff."
            )

        forecast_start = (
            expected_cutoff + pd.DateOffset(months=1)
        )

        forecast_end = (
            expected_cutoff + pd.DateOffset(months=12)
        )

        expected_dates = pd.date_range(
            forecast_start,
            forecast_end,
            freq="MS",
        )

        actual_dates = pd.DatetimeIndex(
            fold_df["month_date"].drop_duplicates().sort_values()
        )

        if not actual_dates.equals(expected_dates):
            raise ValueError(
                f"{fold_name}: incorrect 12-month forecast calendar."
            )

        for model_name in EXPECTED_MODELS:

            model_rows = fold_df.loc[
                fold_df["model_name"] == model_name
            ]

            if len(model_rows) != EXPECTED_HORIZON:
                raise ValueError(
                    f"{fold_name}/{model_name}: incorrect horizon length."
                )

    # --------------------------------------------------------
    # All models must have identical actual sales per date.
    # --------------------------------------------------------

    actual_comparison = (
        df.groupby(
            ["fold", "month_date"]
        )["actual_sales"]
        .agg(["min", "max"])
    )

    if not np.allclose(
        actual_comparison["min"].to_numpy(dtype=float),
        actual_comparison["max"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError(
            "Actual sales differ between models for the same fold/month."
        )

    # --------------------------------------------------------
    # Derive forecast horizon
    # --------------------------------------------------------

    month_difference = (
        (df["month_date"].dt.year - df["fold_cutoff"].dt.year) * 12
        + df["month_date"].dt.month
        - df["fold_cutoff"].dt.month
    )

    df["forecast_horizon"] = month_difference.astype(int)

    if not df["forecast_horizon"].between(
        1,
        EXPECTED_HORIZON,
    ).all():
        raise ValueError(
            "Forecast horizon is outside months 1–12."
        )

    expected_per_model_horizon = (
        df.groupby(
            ["model_name", "forecast_horizon"]
        ).size()
    )

    if not expected_per_model_horizon.eq(
        EXPECTED_FOLD_COUNT
    ).all():
        raise ValueError(
            "Each model/horizon must contain exactly five historical forecasts."
        )

    print(f"Total forecast rows: {len(df)}")
    print(f"Models: {df['model_name'].nunique()}")
    print(f"Historical folds: {df['fold'].nunique()}")
    print(f"Forecast horizon: {df['forecast_horizon'].max()} months")
    print("No 2023 or 2024 forecast rows are present.")
    print("Input validation passed.")

    return df


# ============================================================
# 3. DERIVE FORECAST ERRORS AND HORIZON BUCKETS
# ============================================================

def enrich_forecasts(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate signed, absolute and percentage forecast errors."""

    print("\n[2/7] Calculating forecast error variables...")

    result = df.copy()

    # Positive error = underprediction.
    # Negative error = overprediction.
    result["forecast_error"] = (
        result["actual_sales"]
        - result["predicted_sales"]
    )

    result["absolute_error"] = (
        result["forecast_error"].abs()
    )

    result["signed_error_pct_actual"] = (
        result["forecast_error"]
        / result["actual_sales"]
        * 100
    )

    result["absolute_error_pct_actual"] = (
        result["absolute_error"]
        / result["actual_sales"]
        * 100
    )

    # This denominator is useful for describing an empirical
    # error envelope around a point forecast.
    result["absolute_error_pct_forecast"] = (
        result["absolute_error"]
        / result["predicted_sales"]
        * 100
    )

    result["symmetric_error_pct"] = (
        2 * result["absolute_error"]
        / (
            result["actual_sales"]
            + result["predicted_sales"]
        )
        * 100
    )

    result["error_direction"] = np.select(
        [
            result["forecast_error"] > 0,
            result["forecast_error"] < 0,
        ],
        [
            "underprediction",
            "overprediction",
        ],
        default="exact",
    )

    # --------------------------------------------------------
    # Horizon buckets
    # --------------------------------------------------------

    result["horizon_bucket"] = pd.cut(
        result["forecast_horizon"],
        bins=[0, 3, 6, 9, 12],
        labels=list(HORIZON_BUCKETS.keys()),
        include_lowest=True,
    )

    if result["horizon_bucket"].isna().any():
        raise ValueError(
            "Some forecast horizons were not assigned to a bucket."
        )

    result["horizon_bucket"] = (
        result["horizon_bucket"]
        .astype(str)
    )

    # Preserve original chronological ordering.
    result = result.sort_values(
        [
            "model_name",
            "fold",
            "forecast_horizon",
        ]
    ).reset_index(drop=True)

    return result


# ============================================================
# 4. COMMON METRIC FUNCTION
# ============================================================

def calculate_metrics(
    group: pd.DataFrame,
) -> dict:
    """Calculate forecast accuracy and signed error diagnostics."""

    actual = group["actual_sales"].to_numpy(dtype=float)

    predicted = group["predicted_sales"].to_numpy(dtype=float)

    errors = actual - predicted

    absolute_errors = np.abs(errors)

    mae = float(
        np.mean(absolute_errors)
    )

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    mape = float(
        np.mean(absolute_errors / actual) * 100
    )

    wape = float(
        np.sum(absolute_errors)
        / np.sum(actual)
        * 100
    )

    smape = float(
        np.mean(
            2 * absolute_errors
            / (actual + predicted)
        ) * 100
    )

    return {
        "observations":(len(group)),
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "wape_pct": wape,
        "smape_pct": smape,
        "mean_signed_error": float(np.mean(errors)),
        "median_signed_error": float(np.median(errors)),
        "underprediction_count": int((errors > 0).sum()),
        "overprediction_count": int((errors < 0).sum()),
        "median_absolute_error": float(
            np.median(absolute_errors)
        ),
        "median_absolute_error_pct": float(
            np.median(
                group["absolute_error_pct_actual"]
            )
        ),
    }


# ============================================================
# 5. METRICS BY INDIVIDUAL FORECAST HORIZON
# ============================================================

def calculate_horizon_metrics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate metrics at each individual forecast horizon.

    Each model/horizon group contains only five observations.
    These metrics are descriptive and should not be treated as
    stable independent estimates.
    """

    print("\n[3/7] Calculating metrics by forecast horizon...")

    rows = []

    grouped = df.groupby(
        ["model_name", "forecast_horizon"],
        observed=True,
    )

    for (model_name, horizon), group in grouped:

        rows.append(
            {
                "model_name": model_name,
                "forecast_horizon": int(horizon),
                **calculate_metrics(group),
            }
        )

    result = pd.DataFrame(rows)

    expected_rows = len(EXPECTED_MODELS) * EXPECTED_HORIZON

    if len(result) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} horizon records, "
            f"found {len(result)}."
        )

    result.to_csv(
        OUTPUT_DIR / "rolling_horizon_metrics.csv",
        index=False,
        float_format="%.6f",
    )

    return result


# ============================================================
# 6. METRICS BY HORIZON BUCKET
# ============================================================

def calculate_bucket_metrics(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate error statistics within four horizon groups.

    Each model/bucket group contains 15 observations:
    three horizons across five historical folds.
    """

    print("\n[4/7] Calculating horizon-bucket error distributions...")

    rows = []
    quantile_rows = []

    for model_name in EXPECTED_MODELS:

        for bucket_name in HORIZON_BUCKETS:

            group = df.loc[
                (df["model_name"] == model_name)
                & (df["horizon_bucket"] == bucket_name)
            ].copy()

            if len(group) != 15:
                raise ValueError(
                    f"{model_name}/{bucket_name}: expected 15 observations, "
                    f"found {len(group)}."
                )

            metrics = calculate_metrics(group)

            rows.append(
                {
                    "model_name": model_name,
                    "horizon_bucket": bucket_name,
                    "horizon_start": HORIZON_BUCKETS[bucket_name][0],
                    "horizon_end": HORIZON_BUCKETS[bucket_name][1],
                    **metrics,
                }
            )

            # Descriptive absolute percentage-error quantiles.
            pct_errors = group[
                "absolute_error_pct_actual"
            ].to_numpy(dtype=float)

            forecast_pct_errors = group[
                "absolute_error_pct_forecast"
            ].to_numpy(dtype=float)

            quantile_rows.append(
                {
                    "model_name": model_name,
                    "horizon_bucket": bucket_name,
                    "observations": (len(group)),
                    "median_absolute_percentage_error": float(
                        np.quantile(pct_errors, 0.50)
                    ),
                    "q80_absolute_percentage_error": float(
                        np.quantile(pct_errors, 0.80)
                    ),
                    "q90_absolute_percentage_error": float(
                        np.quantile(pct_errors, 0.90)
                    ),
                    "q95_absolute_percentage_error": float(
                        np.quantile(pct_errors, 0.95)
                    ),
                    "q90_absolute_error_pct_of_forecast": float(
                        np.quantile(forecast_pct_errors, 0.90)
                    ),
                    "maximum_absolute_percentage_error": float(
                        np.max(pct_errors)
                    ),
                    "interpretation": (
                        "Descriptive historical quantile; "
                        "not a calibrated prediction interval."
                    ),
                }
            )

    bucket_metrics = pd.DataFrame(rows)
    quantiles = pd.DataFrame(quantile_rows)

    bucket_metrics.to_csv(
        OUTPUT_DIR / "horizon_bucket_metrics.csv",
        index=False,
        float_format="%.6f",
    )

    quantiles.to_csv(
        OUTPUT_DIR / "historical_error_quantiles.csv",
        index=False,
        float_format="%.6f",
    )

    return bucket_metrics, quantiles


# ============================================================
# 7. METRICS BY HISTORICAL FOLD
# ============================================================

def calculate_fold_metrics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate metrics separately for every model and historical year."""

    print("\n[5/7] Calculating fold-level metrics...")

    rows = []

    for (fold, model_name), group in df.groupby(
        ["fold", "model_name"],
        observed=True,
    ):

        if len(group) != 12:
            raise ValueError(
                f"{fold}/{model_name}: expected 12 observations."
            )

        cutoff = group["fold_cutoff"].iloc[0]

        validation_year = int(
            group["month_date"].dt.year.iloc[0]
        )

        rows.append(
            {
                "fold": fold,
                "training_cutoff": cutoff.strftime("%Y-%m"),
                "validation_year": validation_year,
                "model_name": model_name,
                **calculate_metrics(group),
            }
        )

    result = pd.DataFrame(rows)

    if len(result) != (
        EXPECTED_FOLD_COUNT * len(EXPECTED_MODELS)
    ):
        raise RuntimeError(
            "Fold metric count does not reconcile."
        )

    result.to_csv(
        OUTPUT_DIR / "fold_level_error_metrics.csv",
        index=False,
        float_format="%.6f",
    )

    return result


# ============================================================
# 8. POOLED MODEL AND STABILITY METRICS
# ============================================================

def calculate_overall_metrics(
    df: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare pooled accuracy with fold-level consistency.

    Pooled WAPE is weighted by total actual sales.
    Mean fold WAPE weights every historical year equally.
    """

    print("\nCalculating pooled and stability metrics...")

    rows = []

    for model_name in EXPECTED_MODELS:

        model_df = df.loc[
            df["model_name"] == model_name
        ]

        model_folds = fold_metrics.loc[
            fold_metrics["model_name"] == model_name
        ]

        pooled = calculate_metrics(model_df)

        fold_wape = model_folds["wape_pct"].to_numpy(dtype=float)

        naive_fold_wape = (
            fold_metrics.loc[
                fold_metrics["model_name"] == BASELINE_MODEL
            ]
            .set_index("fold")["wape_pct"]
        )

        own_fold_wape = (
            model_folds.set_index("fold")["wape_pct"]
        )

        wins_against_naive = int(
            (
                own_fold_wape < naive_fold_wape
            ).sum()
        )

        equal_to_naive = int(
            np.isclose(
                own_fold_wape.to_numpy(dtype=float),
                naive_fold_wape.to_numpy(dtype=float),
                rtol=0,
                atol=1e-10,
            ).sum()
        )

        rows.append(
            {
                "model_name": model_name,
                **pooled,
                "mean_fold_wape_pct": float(
                    np.mean(fold_wape)
                ),
                "std_fold_wape_pct": float(
                    np.std(fold_wape, ddof=1)
                ),
                "minimum_fold_wape_pct": float(
                    np.min(fold_wape)
                ),
                "maximum_fold_wape_pct": float(
                    np.max(fold_wape)
                ),
                "folds_beating_naive": wins_against_naive,
                "folds_equal_to_naive": equal_to_naive,
                "folds_compared": EXPECTED_FOLD_COUNT,
            }
        )

    result = pd.DataFrame(rows)

    naive_wape = float(
        result.loc[
            result["model_name"] == BASELINE_MODEL,
            "wape_pct",
        ].iloc[0]
    )

    result["pooled_wape_improvement_vs_naive_pct"] = (
        (naive_wape - result["wape_pct"])
        / naive_wape
        * 100
    )

    result = result.sort_values(
        "wape_pct"
    ).reset_index(drop=True)

    result.to_csv(
        OUTPUT_DIR / "pooled_model_stability_metrics.csv",
        index=False,
        float_format="%.6f",
    )

    return result


# ============================================================
# 9. CHART 1 — WAPE BY FORECAST HORIZON
# ============================================================

def create_horizon_wape_chart(
    horizon_metrics: pd.DataFrame,
) -> None:
    """Compare percentage forecast errors at horizons 1–12."""

    fig = go.Figure()

    for model_name in EXPECTED_MODELS:

        group = horizon_metrics.loc[
            horizon_metrics["model_name"] == model_name
        ].sort_values("forecast_horizon")

        fig.add_trace(
            go.Scatter(
                x=group["forecast_horizon"],
                y=group["wape_pct"],
                mode="lines+markers",
                name=model_name,
                hovertemplate=(
                    f"<b>{model_name}</b>"
                    "<br>Horizon: %{x} months"
                    "<br>WAPE: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Historical Forecast Error by Forecast Horizon",
        xaxis_title="Forecast horizon (months)",
        yaxis_title="WAPE (%)",
        template="plotly_white",
        hovermode="x unified",
        height=680,
        margin={"l": 85, "r": 35, "t": 90, "b": 145},
        legend={
            "orientation": "h",
            "x": 0,
            "y": -0.22,
            "yanchor": "top",
        },
    )

    fig.update_xaxes(
        tickmode="linear",
        dtick=1,
    )

    fig.write_html(
        str(OUTPUT_DIR / "01_wape_by_forecast_horizon.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )


# ============================================================
# 10. CHART 2 — ERROR QUANTILES BY HORIZON BUCKET
# ============================================================

def create_error_quantile_chart(
    quantiles: pd.DataFrame,
) -> None:
    """Plot descriptive 90th percentile absolute percentage errors."""

    fig = go.Figure()

    for model_name in EXPECTED_MODELS:

        group = quantiles.loc[
            quantiles["model_name"] == model_name
        ].copy()

        group["horizon_bucket"] = pd.Categorical(
            group["horizon_bucket"],
            categories=list(HORIZON_BUCKETS.keys()),
            ordered=True,
        )

        group = group.sort_values("horizon_bucket")

        fig.add_trace(
            go.Scatter(
                x=group["horizon_bucket"],
                y=group["q90_absolute_percentage_error"],
                mode="lines+markers",
                name=model_name,
                hovertemplate=(
                    f"<b>{model_name}</b>"
                    "<br>Horizon: %{x}"
                    "<br>Historical q90 APE: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=(
            "Historical 90th Percentile Absolute Percentage Error "
            "by Forecast Horizon"
        ),
        xaxis_title="Forecast horizon bucket",
        yaxis_title="90th percentile absolute percentage error (%)",
        template="plotly_white",
        hovermode="x unified",
        height=680,
        margin={"l": 85, "r": 35, "t": 110, "b": 160},
        legend={
            "orientation": "h",
            "x": 0,
            "y": -0.25,
            "yanchor": "top",
        },
    )

    fig.write_html(
        str(OUTPUT_DIR / "02_historical_error_quantiles.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )


# ============================================================
# 11. CHART 3 — FOLD WAPE HEATMAP
# ============================================================

def create_fold_heatmap(
    fold_metrics: pd.DataFrame,
) -> None:
    """Visualize model performance across historical years."""

    pivot = fold_metrics.pivot(
        index="model_name",
        columns="fold",
        values="wape_pct",
    )

    pivot = pivot.reindex(
        EXPECTED_MODELS
    )

    pivot = pivot.reindex(
        columns=list(EXPECTED_FOLDS.keys())
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.to_numpy(dtype=float),
            x=[
                str(EXPECTED_FOLDS[name].year + 1)
                for name in pivot.columns
            ],
            y=pivot.index.tolist(),
            colorbar={
                "title": "WAPE (%)"
            },
            hovertemplate=(
                "Model: %{y}"
                "<br>Validation year: %{x}"
                "<br>WAPE: %{z:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Forecast Model Stability Across Historical Validation Years",
        xaxis_title="Validation year",
        yaxis_title="Model",
        template="plotly_white",
        height=650,
        margin={"l": 280, "r": 60, "t": 95, "b": 75},
    )

    fig.write_html(
        str(OUTPUT_DIR / "03_fold_wape_heatmap.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )


# ============================================================
# 12. CHART 4 — HORIZON ERROR GROWTH
# ============================================================

def create_error_growth_chart(
    quantiles: pd.DataFrame,
) -> None:
    """Compare historical median and q90 absolute percentage errors."""

    fig = go.Figure()

    for model_name in [
        "SARIMA(0,1,1)(1,0,0,12)",
        "SARIMA(1,1,0)(1,0,0,12)",
        "naive",
    ]:

        group = quantiles.loc[
            quantiles["model_name"] == model_name
        ].copy()

        group["horizon_bucket"] = pd.Categorical(
            group["horizon_bucket"],
            categories=list(HORIZON_BUCKETS.keys()),
            ordered=True,
        )

        group = group.sort_values("horizon_bucket")

        fig.add_trace(
            go.Scatter(
                x=group["horizon_bucket"],
                y=group["median_absolute_percentage_error"],
                mode="lines+markers",
                name=f"{model_name} — Median APE",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=group["horizon_bucket"],
                y=group["q90_absolute_percentage_error"],
                mode="lines+markers",
                line={"dash": "dash"},
                name=f"{model_name} — Historical q90 APE",
            )
        )

    fig.update_layout(
        title="Historical Forecast Error Growth Across Horizon Groups",
        xaxis_title="Forecast horizon bucket",
        yaxis_title="Absolute percentage error (%)",
        template="plotly_white",
        hovermode="x unified",
        height=700,
        margin={"l": 85, "r": 35, "t": 100, "b": 190},
        legend={
            "orientation": "h",
            "x": 0,
            "y": -0.30,
            "yanchor": "top",
        },
    )

    fig.write_html(
        str(OUTPUT_DIR / "04_horizon_error_growth.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )


# ============================================================
# 13. CREATE INTERPRETABLE MARKDOWN REPORT
# ============================================================

def write_report(
    overall: pd.DataFrame,
    horizon_metrics: pd.DataFrame,
    bucket_metrics: pd.DataFrame,
    quantiles: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> None:
    """Create a human-readable audit report."""

    naive_wape = float(
        overall.loc[
            overall["model_name"] == BASELINE_MODEL,
            "wape_pct",
        ].iloc[0]
    )

    s06 = overall.loc[
        overall["model_name"] == "SARIMA(0,1,1)(1,0,0,12)"
    ].iloc[0]

    s05 = overall.loc[
        overall["model_name"] == "SARIMA(1,1,0)(1,0,0,12)"
    ].iloc[0]

    best_pooled = overall.iloc[0]

    s06_short = quantiles.loc[
        (quantiles["model_name"] == s06["model_name"])
        & (quantiles["horizon_bucket"] == "1-3 months"),
        "q90_absolute_percentage_error",
    ].iloc[0]

    s06_long = quantiles.loc[
        (quantiles["model_name"] == s06["model_name"])
        & (quantiles["horizon_bucket"] == "10-12 months"),
        "q90_absolute_percentage_error",
    ].iloc[0]

    _fold_years = {
        name: EXPECTED_FOLDS[name].year + 1
        for name in EXPECTED_FOLDS
    }

    fold_metrics_display = fold_metrics[
        [
            "validation_year",
            "model_name",
            "observations",
            "wape_pct",
            "rmse",
            "mean_signed_error",
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )

    horizon_display = horizon_metrics[
        [
            "model_name",
            "forecast_horizon",
            "observations",
            "wape_pct",
            "mae",
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )

    quantile_display = quantiles[
        [
            "model_name",
            "horizon_bucket",
            "observations",
            "median_absolute_percentage_error",
            "q90_absolute_percentage_error",
            "maximum_absolute_percentage_error",
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )

    bucket_display = bucket_metrics[
        [
            "model_name",
            "horizon_bucket",
            "observations",
            "wape_pct",
            "rmse",
            "mean_signed_error",
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )

    report = f"""# India EV Market — Forecast Uncertainty Audit

## 1. Objective

This audit evaluates historical forecast errors by forecast horizon,
forecast horizon group and historical validation year.

It uses only the previously saved rolling-origin predictions.

No forecasting models are refitted.

## 2. Historical data

- Historical validation years: 2018–2022.
- Expanding-window folds: 5.
- Forecast horizon: 12 months per fold.
- Models evaluated: 6.
- Forecast rows: 360.
- Forecast observations per model: 60.
- 2023 and 2024 observations were not used.

## 3. Pooled model performance

{overall.to_string(index=False, float_format=lambda value: f"{value:.3f}")}

## 4. Fold-level performance

{fold_metrics_display}

## 5. Error by individual forecast horizon

Each model/horizon group contains five observations only. These
results are descriptive and can be sensitive to individual years.

{horizon_display}

## 6. Error by horizon bucket

Each model/bucket group contains 15 observations.

{bucket_display}

## 7. Historical error quantiles

{quantile_display}

The q80, q90 and q95 values describe the observed historical
absolute percentage-error distribution. They are not formal
prediction intervals and do not guarantee future coverage.

## 8. Primary model observations

S06 pooled historical WAPE: {s06['wape_pct']:.3f}%.

S05 pooled historical WAPE: {s05['wape_pct']:.3f}%.

Naive pooled historical WAPE: {naive_wape:.3f}%.

Best pooled model by WAPE: {best_pooled['model_name']}.

For S06:
- Historical q90 absolute percentage error, horizons 1–3:
  {s06_short:.3f}%.
- Historical q90 absolute percentage error, horizons 10–12:
  {s06_long:.3f}%.

These values must be interpreted with caution because horizon
bucket samples contain only 15 observations and historical market
conditions vary across years.

## 9. Methodological cautions

1. Forecast errors are not independent across months.
2. Only five observations exist at each individual horizon.
3. Horizon buckets contain 15 observations per model.
4. The 2020–2021 market regime may influence historical error ranges.
5. Pooled WAPE gives more weight to high-sales periods.
6. Mean fold WAPE gives each historical year equal weight.
7. Error quantiles are retrospective descriptions, not calibrated
   prediction intervals.
8. Historical rolling-origin folds are not a fully independent
   external test.
9. No 2023 or 2024 test observations were accessed by this audit.

## 10. Interpretation of signed error

Forecast error is defined as:

Actual sales - Predicted sales.

- Positive: underprediction.
- Negative: overprediction.

## 11. Decision

The audit provides evidence about how forecast accuracy changes
with horizon and historical market regime. It does not establish
guaranteed future prediction interval coverage.

The final model choice must consider validation performance,
rolling-origin stability, residual diagnostics and the separately
reported 2024 test results.

No automatic model switch or forecast adjustment is performed.

## 12. Reproducibility

Source:
`rolling-origin-validation/rolling_origin_forecasts.csv`

Experiment:
`37_forecast_uncertainty_audit.py`

Original forecasts and source data are not modified.
"""

    report_path = (
        OUTPUT_DIR / "forecast_uncertainty_audit_report.md"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )


# ============================================================
# 14. SAVE JSON SUMMARY
# ============================================================

def save_json_summary(
    overall: pd.DataFrame,
    bucket_metrics: pd.DataFrame,
    quantiles: pd.DataFrame,
) -> None:
    """Save native JSON values with non-finite values handled."""

    def safe_float(value):
        if pd.isna(value):
            return None
        return float(value)

    summary = {
        "experiment": "Forecast uncertainty and rolling-origin error audit",
        "historical_years": [2018, 2019, 2020, 2021, 2022],
        "fold_count": EXPECTED_FOLD_COUNT,
        "forecast_horizon_months": EXPECTED_HORIZON,
        "models": EXPECTED_MODELS,
        "total_forecast_rows": EXPECTED_TOTAL_ROWS,
        "horizon_buckets": {
            name: {
                "start_month": int(bounds[0]),
                "end_month": int(bounds[1]),
                "observations_per_model": 15,
            }
            for name, bounds in HORIZON_BUCKETS.items()
        },
        "interpretation": (
            "Historical error quantiles are descriptive only, "
            "not calibrated prediction intervals."
        ),
        "no_models_refitted": True,
        "no_2023_or_2024_data_accessed": True,
        "overall_model_metrics": [
            {
                "model_name": str(row["model_name"]),
                "wape_pct": safe_float(row["wape_pct"]),
                "rmse": safe_float(row["rmse"]),
                "mean_fold_wape_pct": safe_float(
                    row["mean_fold_wape_pct"]
                ),
                "std_fold_wape_pct": safe_float(
                    row["std_fold_wape_pct"]
                ),
                "folds_beating_naive": int(
                    row["folds_beating_naive"]
                ),
            }
            for _, row in overall.iterrows()
        ],
        "horizon_bucket_metrics": [
            {
                "model_name": str(row["model_name"]),
                "horizon_bucket": str(row["horizon_bucket"]),
                "wape_pct": safe_float(row["wape_pct"]),
                "rmse": safe_float(row["rmse"]),
                "mean_signed_error": safe_float(
                    row["mean_signed_error"]
                ),
            }
            for _, row in bucket_metrics.iterrows()
        ],
        "historical_error_quantiles": [
            {
                "model_name": str(row["model_name"]),
                "horizon_bucket": str(row["horizon_bucket"]),
                "q90_absolute_percentage_error": safe_float(
                    row["q90_absolute_percentage_error"]
                ),
                "q95_absolute_percentage_error": safe_float(
                    row["q95_absolute_percentage_error"]
                ),
            }
            for _, row in quantiles.iterrows()
        ],
        "methodological_limitations": [
            "Only five forecasts are available per individual horizon.",
            "Each horizon bucket contains 15 observations.",
            "Historical time-series forecast errors are dependent.",
            "Market regime changes may affect empirical error quantiles.",
            "Descriptive quantiles do not guarantee prediction interval coverage.",
        ],
    }

    with (
        OUTPUT_DIR / "forecast_uncertainty_audit.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


# ============================================================
# 15. FINAL CONSOLE SUMMARY
# ============================================================

def print_summary(
    overall: pd.DataFrame,
    bucket_metrics: pd.DataFrame,
    quantiles: pd.DataFrame,
) -> None:
    """Print key results for user review."""

    print("\n[7/7] FINAL UNCERTAINTY AUDIT SUMMARY")
    print("-" * 90)

    print("\nPOOLED MODEL PERFORMANCE")

    print(
        overall[
            [
                "model_name",
                "wape_pct",
                "rmse",
                "mean_fold_wape_pct",
                "std_fold_wape_pct",
                "folds_beating_naive",
            ]
        ].to_string(
            index=False,
            formatters={
                "wape_pct": lambda value: f"{value:.2f}%",
                "rmse": lambda value: f"{value:,.2f}",
                "mean_fold_wape_pct": lambda value: f"{value:.2f}%",
                "std_fold_wape_pct": lambda value: f"{value:.2f}%",
            },
        )
    )

    print("\nHORIZON BUCKET SUMMARY")

    for model_name in [
        "SARIMA(0,1,1)(1,0,0,12)",
        "SARIMA(1,1,0)(1,0,0,12)",
        "naive",
    ]:

        group = bucket_metrics.loc[
            bucket_metrics["model_name"] == model_name
        ]

        print(f"\n{model_name}")

        print(
            group[
                [
                    "horizon_bucket",
                    "observations",
                    "wape_pct",
                    "median_absolute_error_pct",
                    "mean_signed_error",
                ]
            ].to_string(
                index=False,
                formatters={
                    "wape_pct": lambda value: f"{value:.2f}%",
                    "median_absolute_error_pct": (
                        lambda value: f"{value:.2f}%"
                    ),
                    "mean_signed_error": (
                        lambda value: f"{value:,.2f}"
                    ),
                },
            )
        )

    print("\nIMPORTANT INTERPRETATION")

    print(
        "Historical q90/q95 error quantiles are descriptive only."
    )

    print(
        "They are NOT guaranteed 90% or 95% prediction intervals."
    )

    print(
        "No 2023 or 2024 data was accessed."
    )

    print(
        "No models were retrained."
    )


# ============================================================
# 16. MAIN
# ============================================================

def main() -> None:

    print("=" * 75)
    print("       INDIA EV MARKET — FORECAST UNCERTAINTY AUDIT")
    print("=" * 75)

    # 1. Load and validate.
    df = load_forecasts()

    # 2. Calculate error variables.
    enriched = enrich_forecasts(df)

    # 3. Horizon-wise metrics.
    horizon_metrics = calculate_horizon_metrics(
        enriched
    )

    # 4. Horizon-bucket metrics and quantiles.
    bucket_metrics, quantiles = calculate_bucket_metrics(
        enriched
    )

    # 5. Fold-level metrics.
    fold_metrics = calculate_fold_metrics(
        enriched
    )

    # 6. Pooled and stability metrics.
    overall = calculate_overall_metrics(
        enriched,
        fold_metrics,
    )

    # Save enriched data.
    enriched.to_csv(
        OUTPUT_DIR / "rolling_forecasts_with_errors.csv",
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    # 7. Interactive charts.
    print("\n[6/7] Creating uncertainty audit charts...")

    create_horizon_wape_chart(
        horizon_metrics
    )

    create_error_quantile_chart(
        quantiles
    )

    create_fold_heatmap(
        fold_metrics
    )

    create_error_growth_chart(
        quantiles
    )

    print("Created: 01_wape_by_forecast_horizon.html")
    print("Created: 02_historical_error_quantiles.html")
    print("Created: 03_fold_wape_heatmap.html")
    print("Created: 04_horizon_error_growth.html")

    # Reports.
    write_report(
        overall,
        horizon_metrics,
        bucket_metrics,
        quantiles,
        fold_metrics,
    )

    save_json_summary(
        overall,
        bucket_metrics,
        quantiles,
    )

    # Final checks.
    print_summary(
        overall,
        bucket_metrics,
        quantiles,
    )

    expected_horizon_rows = (
        len(EXPECTED_MODELS)
        * EXPECTED_HORIZON
    )

    expected_bucket_rows = (
        len(EXPECTED_MODELS)
        * len(HORIZON_BUCKETS)
    )

    if len(horizon_metrics) != expected_horizon_rows:
        raise RuntimeError(
            "Horizon metrics row count does not reconcile."
        )

    if len(bucket_metrics) != expected_bucket_rows:
        raise RuntimeError(
            "Horizon bucket row count does not reconcile."
        )

    if len(quantiles) != expected_bucket_rows:
        raise RuntimeError(
            "Error quantile row count does not reconcile."
        )

    if len(fold_metrics) != (
        EXPECTED_FOLD_COUNT
        * len(EXPECTED_MODELS)
    ):
        raise RuntimeError(
            "Fold metrics row count does not reconcile."
        )

    print("\n" + "=" * 75)
    print("FORECAST UNCERTAINTY AUDIT COMPLETED")
    print("=" * 75)

    print(f"Historical forecasts: {len(enriched)}")
    print(f"Models evaluated: {len(EXPECTED_MODELS)}")
    print(f"Historical folds: {EXPECTED_FOLD_COUNT}")
    print(f"Forecast horizons: {EXPECTED_HORIZON}")
    print(f"Horizon metric rows: {len(horizon_metrics)}")
    print(f"Horizon bucket rows: {len(bucket_metrics)}")
    print(f"Fold metric rows: {len(fold_metrics)}")

    print("Models retrained: No")
    print("2023 data accessed: No")
    print("2024 data accessed: No")
    print("Original data modified: No")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("=" * 75)


if __name__ == "__main__":
    main()
