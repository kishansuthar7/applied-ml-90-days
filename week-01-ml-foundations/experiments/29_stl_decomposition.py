
"""
INDIA EV MARKET INTELLIGENCE
STL (Seasonal-Trend decomposition using Loess)

Input:
    outputs/india-ev-forecasting/india_ev_monthly_sales.csv

Method:
    - Natural log transformation.
    - May 2011 interpolated in log space for STL only.
    - Period = 12 months.
    - Robust STL estimation.
    - Full-series decomposition.
    - Endpoint sensitivity analysis excluding August 2024.

Important:
    - Original CSV is never modified.
    - Imputed observations are explicitly identified.
    - STL residual candidates are statistical flags, not confirmed errors.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import STL

# ============================================================
# 1. CONFIGURATION
# ============================================================

WEEK_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "india_ev_monthly_sales.csv"
)

OUTPUT_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "eda"
    / "stl-decomposition"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


EXPECTED_OBSERVATIONS = 283
EXPECTED_TOTAL_SALES = 4_489_948

EXPECTED_MISSING_MONTH = pd.Timestamp("2011-05-01")

SEASONAL_PERIOD = 12
SEASONAL_SMOOTHING = 13

RESIDUAL_Z_THRESHOLD = 3.5

MAD_NORMALIZATION = 0.67448975
IQR_NORMALIZATION = 1.3489795

ENDPOINT_CUTOFF = pd.Timestamp("2024-07-01")


# ============================================================
# 2. LOAD ORIGINAL DATA
# ============================================================

def load_data() -> pd.DataFrame:
    """Load and validate the original monthly EV sales dataset."""

    print("\n[1/7] Loading original EV sales data...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "month_date",
        "total_ev_sales",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = df[
        ["month_date", "total_ev_sales"]
    ].copy()

    df["month_date"] = pd.to_datetime(
        df["month_date"],
        errors="raise",
    )

    df["total_ev_sales"] = pd.to_numeric(
        df["total_ev_sales"],
        errors="raise",
    )

    sales = df["total_ev_sales"].to_numpy(dtype=float)

    if len(df) != EXPECTED_OBSERVATIONS:
        raise ValueError(
            f"Expected {EXPECTED_OBSERVATIONS} observations, "
            f"received {len(df)}."
        )

    if not np.isfinite(sales).all():
        raise ValueError("Non-finite sales values found.")

    if (sales <= 0).any():
        raise ValueError(
            "STL log decomposition requires positive sales."
        )

    if not np.equal(sales, np.floor(sales)).all():
        raise ValueError("Non-integer sales values found.")

    if df["month_date"].isna().any():
        raise ValueError("Missing dates found.")

    if df["month_date"].duplicated().any():
        raise ValueError("Duplicate monthly observations found.")

    if not df["month_date"].dt.is_month_start.all():
        raise ValueError(
            "Some dates are not month-start dates."
        )

    df["total_ev_sales"] = df["total_ev_sales"].astype("int64")

    df = (
        df.sort_values("month_date")
        .reset_index(drop=True)
    )

    actual_total = int(df["total_ev_sales"].sum())

    if actual_total != EXPECTED_TOTAL_SALES:
        raise ValueError(
            f"Sales total mismatch: {actual_total:,}"
        )

    print(f"Observations: {len(df)}")
    print(f"Total sales: {actual_total:,}")
    print("Original dataset validation passed.")

    return df


# ============================================================
# 3. CREATE CONTINUOUS MONTHLY SERIES
# ============================================================

def prepare_monthly_series(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Create three separate series:

    observed_sales:
        Actual observed sales, with May 2011 as NaN.

    observed_log_sales:
        Natural logarithm of observed sales.

    stl_input:
        Log-sales series with May 2011 interpolated.

    Interpolation is performed only in the derived STL input.
    """

    print("\n[2/7] Preparing continuous monthly series...")

    observed_sales = (
        df.set_index("month_date")["total_ev_sales"]
        .sort_index()
    )

    calendar_index = pd.date_range(
        start=observed_sales.index.min(),
        end=observed_sales.index.max(),
        freq="MS",
    )

    observed_sales = observed_sales.reindex(calendar_index)
    observed_sales.index.name = "month_date"

    missing_dates = observed_sales.index[
        observed_sales.isna()
    ]

    expected_missing_dates = pd.DatetimeIndex(
        [EXPECTED_MISSING_MONTH]
    )

    if not missing_dates.equals(expected_missing_dates):
        raise ValueError(
            "Unexpected calendar gaps found. "
            f"Actual missing dates: {list(missing_dates)}"
        )

    observed_log_sales = np.log(observed_sales)

    # Interpolate the missing observation in log space.
    # This creates a geometric interpolation on the sales scale.
    stl_input = observed_log_sales.interpolate(
        method="time",
        limit=1,
        limit_area="inside",
    )

    if stl_input.isna().any():
        raise ValueError(
            "STL input still contains missing observations."
        )

    if len(stl_input) < 2 * SEASONAL_PERIOD:
        raise ValueError(
            "Insufficient observations for seasonal decomposition."
        )

    if not np.isfinite(stl_input.to_numpy()).all():
        raise ValueError(
            "Non-finite values found in STL input."
        )

    imputed_sales = float(
        np.exp(
            stl_input.loc[EXPECTED_MISSING_MONTH]
        )
    )

    print(f"Calendar months: {len(calendar_index)}")
    print(f"Missing months: {len(missing_dates)}")
    print(
        f"Imputed month: "
        f"{EXPECTED_MISSING_MONTH:%Y-%m}"
    )
    print(f"Log-space interpolated sales: {imputed_sales:.2f}")

    return observed_sales, observed_log_sales, stl_input


# ============================================================
# 4. RUN ROBUST STL DECOMPOSITION
# ============================================================

def fit_stl(
    log_series: pd.Series,
):
    """
    Fit robust STL on log-transformed monthly sales.

    period=12:
        Annual seasonality in monthly observations.

    seasonal=13:
        Odd seasonal smoothing window.

    robust=True:
        Reduces the influence of extreme observations.
    """

    if log_series.isna().any():
        raise ValueError(
            "Cannot run STL with missing input values."
        )

    model = STL(
        log_series,
        period=SEASONAL_PERIOD,
        seasonal=SEASONAL_SMOOTHING,
        robust=True,
    )

    return model.fit()


# ============================================================
# 5. CALCULATE ROBUST RESIDUAL SCORES
# ============================================================

def calculate_residual_scores(
    residuals: np.ndarray,
) -> tuple[np.ndarray, float, str]:
    """
    Calculate global robust residual scores.

    Primary:
        Median Absolute Deviation (MAD).

    Fallback:
        Interquartile Range (IQR).

    These scores are exploratory screening statistics.
    """

    residuals = np.asarray(
        residuals,
        dtype=float,
    )

    if not np.isfinite(residuals).all():
        raise ValueError(
            "Non-finite STL residuals found."
        )

    median = float(np.median(residuals))

    mad = float(
        np.median(
            np.abs(residuals - median)
        )
    )

    if mad > 0:
        scale = mad / MAD_NORMALIZATION
        method = "MAD"

    else:
        q1, q3 = np.quantile(
            residuals,
            [0.25, 0.75],
        )

        iqr = float(q3 - q1)

        if iqr <= 0:
            return (
                np.full(len(residuals), np.nan),
                median,
                "unavailable",
            )

        scale = iqr / IQR_NORMALIZATION
        method = "IQR fallback"

    scores = (
        residuals - median
    ) / scale

    return scores, median, method


# ============================================================
# 6. BUILD DECOMPOSITION OUTPUT DATAFRAME
# ============================================================

def build_decomposition_frame(
    observed_sales: pd.Series,
    observed_log_sales: pd.Series,
    stl_input: pd.Series,
    stl_result,
) -> pd.DataFrame:
    """Combine original values and STL components."""

    trend = np.asarray(
        stl_result.trend,
        dtype=float,
    )

    seasonal = np.asarray(
        stl_result.seasonal,
        dtype=float,
    )

    residual = np.asarray(
        stl_result.resid,
        dtype=float,
    )

    weights = np.asarray(
        stl_result.weights,
        dtype=float,
    )

    residual_scores, _residual_median, _score_method = (
        calculate_residual_scores(residual)
    )

    seasonal_effect_pct = (
        np.expm1(seasonal) * 100
    )

    trend_sales = np.exp(trend)

    trend_seasonal_sales = np.exp(
        trend + seasonal
    )

    imputed_mask = observed_sales.isna().to_numpy()

    residual_candidate_mask = (
        np.isfinite(residual_scores)
        & (np.abs(residual_scores) >= RESIDUAL_Z_THRESHOLD)
    )

    result = pd.DataFrame(
        {
            "month_date": observed_sales.index,
            "observed_sales": observed_sales.to_numpy(
                dtype=float
            ),
            "observed_log_sales": observed_log_sales.to_numpy(
                dtype=float
            ),
            "stl_input_sales": np.exp(
                stl_input.to_numpy(dtype=float)
            ),
            "stl_input_log_sales": stl_input.to_numpy(
                dtype=float
            ),
            "is_imputed": imputed_mask,
            "trend_log": trend,
            "trend_sales": trend_sales,
            "seasonal_log": seasonal,
            "seasonal_effect_pct": seasonal_effect_pct,
            "residual_log": residual,
            "residual_robust_weight": weights,
            "residual_robust_score": residual_scores,
            "is_residual_outlier_candidate": (
                residual_candidate_mask
            ),
            "trend_seasonal_sales": trend_seasonal_sales,
        }
    )

    result["is_imputed"] = result["is_imputed"].astype(bool)

    result["is_residual_outlier_candidate"] = (
        result["is_residual_outlier_candidate"]
        .astype(bool)
    )

    return result


# ============================================================
# 7. SAVE DECOMPOSITION CSV
# ============================================================

def save_decomposition(
    result: pd.DataFrame,
    filename: str,
) -> None:
    """Save one complete decomposition as CSV."""

    output_path = OUTPUT_DIR / filename

    result.to_csv(
        output_path,
        index=False,
        date_format="%Y-%m-%d",
    )

    print(f"Saved: {filename}")


# ============================================================
# 8. SEASONALITY SUMMARY
# ============================================================

def create_seasonality_summary(
    decomposition: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize STL seasonal effects by calendar month.

    Percentage effect:
        (exp(seasonal_component) - 1) * 100
    """

    print("\n[4/7] Creating seasonal component summary...")

    data = decomposition.copy()

    data["calendar_month"] = (
        data["month_date"].dt.month
    )

    summary = (
        data.groupby("calendar_month", as_index=False)
        .agg(
            observations=("seasonal_log", "count"),
            mean_seasonal_log=("seasonal_log", "mean"),
            median_seasonal_log=("seasonal_log", "median"),
            mean_seasonal_effect_pct=(
                "seasonal_effect_pct",
                "mean",
            ),
            std_seasonal_effect_pct=(
                "seasonal_effect_pct",
                "std",
            ),
        )
    )

    month_names = {
        1: "January",
        2: "February",
        3: "March",
        4: "April",
        5: "May",
        6: "June",
        7: "July",
        8: "August",
        9: "September",
        10: "October",
        11: "November",
        12: "December",
    }

    summary["month_name"] = (
        summary["calendar_month"].map(month_names)
    )

    summary = summary[
        [
            "calendar_month",
            "month_name",
            "observations",
            "mean_seasonal_log",
            "median_seasonal_log",
            "mean_seasonal_effect_pct",
            "std_seasonal_effect_pct",
        ]
    ]

    summary = summary.round(5)

    summary.to_csv(
        OUTPUT_DIR / "stl_seasonality_by_calendar_month.csv",
        index=False,
    )

    print(summary.to_string(index=False))

    return summary


# ============================================================
# 9. ENDPOINT SENSITIVITY ANALYSIS
# ============================================================

def create_endpoint_sensitivity(
    full_decomposition: pd.DataFrame,
    cutoff_decomposition: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare estimated STL trend and seasonality when August 2024
    is included versus excluded.

    Compare only the 24 months ending July 2024.
    """

    print("\n[5/7] Comparing endpoint sensitivity...")

    full_part = full_decomposition[
        [
            "month_date",
            "trend_log",
            "seasonal_log",
        ]
    ].rename(
        columns={
            "trend_log": "full_trend_log",
            "seasonal_log": "full_seasonal_log",
        }
    )

    cutoff_part = cutoff_decomposition[
        [
            "month_date",
            "trend_log",
            "seasonal_log",
        ]
    ].rename(
        columns={
            "trend_log": "cutoff_trend_log",
            "seasonal_log": "cutoff_seasonal_log",
        }
    )

    comparison = full_part.merge(
        cutoff_part,
        on="month_date",
        how="inner",
        validate="one_to_one",
    )

    comparison = comparison.loc[
        comparison["month_date"] >= (
            ENDPOINT_CUTOFF - pd.DateOffset(months=23)
        )
    ].copy()

    comparison["trend_difference_log"] = (
        comparison["full_trend_log"]
        - comparison["cutoff_trend_log"]
    )

    comparison["seasonal_difference_log"] = (
        comparison["full_seasonal_log"]
        - comparison["cutoff_seasonal_log"]
    )

    comparison["trend_difference_pct"] = (
        np.expm1(
            comparison["trend_difference_log"]
        ) * 100
    )

    comparison["seasonal_difference_pct"] = (
        np.expm1(
            comparison["seasonal_difference_log"]
        ) * 100
    )

    comparison.to_csv(
        OUTPUT_DIR / "endpoint_sensitivity_recent_24_months.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    print(f"Compared months: {len(comparison)}")
    print(
        "Mean absolute trend difference (log): "
        f"{comparison['trend_difference_log'].abs().mean():.5f}"
    )
    print(
        "Maximum absolute trend difference (log): "
        f"{comparison['trend_difference_log'].abs().max():.5f}"
    )

    return comparison


# ============================================================
# 10. SAVE RESIDUAL OUTLIER CANDIDATES
# ============================================================

def save_residual_candidates(
    decomposition: pd.DataFrame,
) -> pd.DataFrame:
    """Save statistically unusual STL residual observations."""

    candidates = decomposition.loc[
        decomposition["is_residual_outlier_candidate"]
    ].copy()

    candidates.to_csv(
        OUTPUT_DIR / "stl_residual_outlier_candidates.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    return candidates


# ============================================================
# 11. CREATE INTERACTIVE STL DECOMPOSITION CHART
# ============================================================

def create_decomposition_chart(
    decomposition: pd.DataFrame,
) -> None:
    """Create an interactive four-panel STL chart."""

    print("\n[6/7] Creating STL visualizations...")

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        subplot_titles=[
            "Observed Log Sales and Imputed Observation",
            "Trend Component (Log Sales)",
            "Seasonal Component (Percentage Effect)",
            "Residual Component (Log Scale)",
        ],
    )

    dates = decomposition["month_date"]

    # --------------------------------------------------------
    # Panel 1: Observed log sales
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=decomposition["observed_log_sales"],
            mode="lines",
            name="Observed log sales",
            connectgaps=False,
            line={"width": 1.5},
            hovertemplate=(
                "Month: %{x|%Y-%m}"
                "<br>Log sales: %{y:.4f}"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    imputed_rows = decomposition.loc[
        decomposition["is_imputed"]
    ]

    fig.add_trace(
        go.Scatter(
            x=imputed_rows["month_date"],
            y=imputed_rows["stl_input_log_sales"],
            mode="markers",
            name="Interpolated May 2011",
            marker={
                "symbol": "diamond",
                "size": 11,
                "color": "red",
            },
            hovertemplate=(
                "Imputed month: %{x|%Y-%m}"
                "<br>STL input log sales: %{y:.4f}"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    # --------------------------------------------------------
    # Panel 2: Trend
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=decomposition["trend_log"],
            mode="lines",
            name="Trend",
            line={"width": 2},
            hovertemplate=(
                "Month: %{x|%Y-%m}"
                "<br>Trend: %{y:.4f}"
                "<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )

    # --------------------------------------------------------
    # Panel 3: Seasonal component in percentage effect
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=decomposition["seasonal_effect_pct"],
            mode="lines",
            name="Seasonal percentage effect",
            line={"width": 1.8},
            hovertemplate=(
                "Month: %{x|%Y-%m}"
                "<br>Seasonal effect: %{y:.2f}%"
                "<extra></extra>"
            ),
        ),
        row=3,
        col=1,
    )

    # --------------------------------------------------------
    # Panel 4: Residual component
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=decomposition["residual_log"],
            mode="lines",
            name="Residual",
            line={"width": 1.5},
            hovertemplate=(
                "Month: %{x|%Y-%m}"
                "<br>Residual: %{y:.4f}"
                "<extra></extra>"
            ),
        ),
        row=4,
        col=1,
    )

    residual_candidates = decomposition.loc[
        decomposition["is_residual_outlier_candidate"]
    ]

    fig.add_trace(
        go.Scatter(
            x=residual_candidates["month_date"],
            y=residual_candidates["residual_log"],
            mode="markers",
            name="Residual candidates",
            marker={
                "symbol": "x",
                "size": 10,
                "color": "red",
            },
            hovertemplate=(
                "Month: %{x|%Y-%m}"
                "<br>Residual: %{y:.4f}"
                "<extra></extra>"
            ),
        ),
        row=4,
        col=1,
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_width=1,
        row=3,
        col=1,
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_width=1,
        row=4,
        col=1,
    )

    fig.update_yaxes(
        title_text="ln(sales)",
        row=1,
        col=1,
    )

    fig.update_yaxes(
        title_text="Trend",
        row=2,
        col=1,
    )

    fig.update_yaxes(
        title_text="Effect (%)",
        row=3,
        col=1,
    )

    fig.update_yaxes(
        title_text="Residual",
        row=4,
        col=1,
    )

    fig.update_xaxes(
        title_text="Month",
        row=4,
        col=1,
    )

    fig.update_layout(
        title=(
            "India EV Sales — Robust STL Decomposition "
            "(Log Scale)"
        ),
        height=1100,
        template="plotly_white",
        hovermode="x unified",
        font={
            "family": "Arial",
            "size": 12,
        },
        margin={
            "l": 85,
            "r": 35,
            "t": 110,
            "b": 75,
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )

    fig.write_html(
        str(OUTPUT_DIR / "01_stl_full_decomposition.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print("Created: 01_stl_full_decomposition.html")


# ============================================================
# 12. CREATE ENDPOINT SENSITIVITY CHART
# ============================================================

def create_sensitivity_chart(
    comparison: pd.DataFrame,
) -> None:
    """Compare the last 24 months of two trend estimates."""

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=comparison["month_date"],
            y=comparison["full_trend_log"],
            mode="lines",
            name="Full series through August 2024",
            line={"width": 2},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=comparison["month_date"],
            y=comparison["cutoff_trend_log"],
            mode="lines",
            name="Series ending July 2024",
            line={
                "width": 2,
                "dash": "dash",
            },
        )
    )

    fig.update_layout(
        title="STL Trend Sensitivity to August 2024 Endpoint",
        xaxis_title="Month",
        yaxis_title="Trend component (log sales)",
        template="plotly_white",
        hovermode="x unified",
        height=600,
    )

    fig.write_html(
        str(OUTPUT_DIR / "02_endpoint_sensitivity_trend.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print("Created: 02_endpoint_sensitivity_trend.html")


# ============================================================
# 13. CREATE SEASONALITY CHART
# ============================================================

def create_seasonality_chart(
    summary: pd.DataFrame,
) -> None:
    """Plot the average STL seasonal effect by calendar month."""

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=summary["month_name"],
            y=summary["mean_seasonal_effect_pct"],
            name="Average seasonal effect",
            hovertemplate=(
                "Month: %{x}"
                "<br>Average effect: %{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_width=1,
    )

    fig.update_layout(
        title="Average STL Seasonal Effect by Calendar Month",
        xaxis_title="Calendar month",
        yaxis_title="Average seasonal effect (%)",
        template="plotly_white",
        height=600,
    )

    fig.write_html(
        str(OUTPUT_DIR / "03_stl_seasonal_effect_by_month.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print("Created: 03_stl_seasonal_effect_by_month.html")


# ============================================================
# 14. SAVE JSON REPORT
# ============================================================

def save_summary_report(
    full_decomposition: pd.DataFrame,
    cutoff_decomposition: pd.DataFrame,
    seasonal_summary: pd.DataFrame,
    sensitivity: pd.DataFrame,
    residual_candidates: pd.DataFrame,
    imputed_value: float,
) -> None:
    """Save a JSON report using native Python data types."""

    residual_scores = full_decomposition[
        "residual_robust_score"
    ].dropna()

    report = {
        "method": "Robust STL on natural-log monthly EV sales",
        "period": int(SEASONAL_PERIOD),
        "seasonal_smoothing": int(SEASONAL_SMOOTHING),
        "robust_mode": True,
        "original_observations": int(
            full_decomposition["observed_sales"].notna().sum()
        ),
        "calendar_months": (len(full_decomposition)),
        "missing_month": EXPECTED_MISSING_MONTH.strftime("%Y-%m"),
        "imputation_method": (
            "Time interpolation in natural-log sales space"
        ),
        "imputed_sales_value": float(imputed_value),
        "full_series_period": {
            "start": (
                full_decomposition["month_date"].min().strftime("%Y-%m")
            ),
            "end": (
                full_decomposition["month_date"].max().strftime("%Y-%m")
            ),
        },
        "cutoff_sensitivity_period": {
            "start": (
                cutoff_decomposition["month_date"].min().strftime("%Y-%m")
            ),
            "end": (
                cutoff_decomposition["month_date"].max().strftime("%Y-%m")
            ),
        },
        "stl_residual_screening": {
            "method": "Global robust MAD score with IQR fallback",
            "threshold_absolute_score": float(
                RESIDUAL_Z_THRESHOLD
            ),
            "scored_observations": (
                len(residual_scores)
            ),
            "candidate_count": (
                len(residual_candidates)
            ),
            "candidate_months": [
                date.strftime("%Y-%m")
                for date in residual_candidates["month_date"]
            ],
        },
        "endpoint_sensitivity": {
            "months_compared": (len(sensitivity)),
            "mean_absolute_trend_difference_log": float(
                sensitivity["trend_difference_log"]
                .abs()
                .mean()
            ),
            "maximum_absolute_trend_difference_log": float(
                sensitivity["trend_difference_log"]
                .abs()
                .max()
            ),
        },
        "methodological_notes": [
            "STL is performed on log-transformed sales.",
            "Seasonal period is 12 monthly observations.",
            "May 2011 is imputed only for decomposition.",
            "Original extracted CSV is not modified.",
            "Full-series STL is retrospective and not a forecast.",
            "STL endpoint estimates can be sensitive to the last observations.",
            "Residual flags are exploratory and are not confirmed data errors.",
            "The July cutoff analysis excludes August 2024.",
            "No automatic outlier deletion is performed.",
        ],
    }

    report_path = OUTPUT_DIR / "stl_decomposition_report.json"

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

    print(f"Saved: {report_path.name}")


# ============================================================
# 15. PRINT RESULTS
# ============================================================

def print_final_results(
    full_decomposition: pd.DataFrame,
    seasonal_summary: pd.DataFrame,
    residual_candidates: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    """Print decomposition summary and candidate observations."""

    print("\n[7/7] Final STL results...")

    print("\nSEASONALITY SUMMARY")
    print("-" * 65)

    print(
        seasonal_summary[
            [
                "month_name",
                "mean_seasonal_effect_pct",
            ]
        ].to_string(index=False)
    )

    print("\nSTL RESIDUAL OUTLIER CANDIDATES")
    print("-" * 65)

    if residual_candidates.empty:
        print("No residual candidates crossed the threshold.")

    else:
        display_columns = [
            "month_date",
            "observed_sales",
            "residual_log",
            "residual_robust_score",
            "residual_robust_weight",
        ]

        print(
            residual_candidates[display_columns].to_string(
                index=False,
                formatters={
                    "month_date": lambda value: value.strftime("%Y-%m"),
                    "observed_sales": lambda value: (
                        f"{value:,.0f}"
                        if pd.notna(value)
                        else "IMPUTED"
                    ),
                    "residual_log": lambda value: f"{value:.4f}",
                    "residual_robust_score": lambda value: f"{value:.2f}",
                    "residual_robust_weight": lambda value: f"{value:.4f}",
                },
            )
        )

    latest = full_decomposition.iloc[-1]

    print("\nENDPOINT REVIEW")
    print("-" * 65)

    print(
        f"Latest month: "
        f"{latest['month_date']:%Y-%m}"
    )
    print(
        f"Latest observed sales: "
        f"{latest['observed_sales']:,.0f}"
    )
    print(
        f"Latest STL residual: "
        f"{latest['residual_log']:.4f}"
    )
    print(
        "Last 24-month trend comparison completed: "
        f"{len(sensitivity)} observations"
    )

    print("\n" + "=" * 65)
    print("STL DECOMPOSITION COMPLETED")
    print("=" * 65)

    print("Original observations: 283")
    print(f"Calendar observations: {len(full_decomposition)}")
    print(f"Residual candidates: {len(residual_candidates)}")
    print("Original CSV modified: No")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 65)


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main() -> None:

    print("=" * 65)
    print("       INDIA EV MARKET — ROBUST STL DECOMPOSITION")
    print("=" * 65)

    df = load_data()

    (
        observed_sales,
        observed_log_sales,
        stl_input,
    ) = prepare_monthly_series(df)

    # --------------------------------------------------------
    # Full decomposition through August 2024
    # --------------------------------------------------------

    print("\n[3/7] Fitting full-series robust STL...")

    full_stl = fit_stl(stl_input)

    full_decomposition = build_decomposition_frame(
        observed_sales,
        observed_log_sales,
        stl_input,
        full_stl,
    )

    save_decomposition(
        full_decomposition,
        "stl_decomposition_full.csv",
    )

    # --------------------------------------------------------
    # Endpoint sensitivity: exclude August 2024
    # --------------------------------------------------------

    print("\nFitting endpoint sensitivity STL...")

    observed_sales_cutoff = observed_sales.loc[
        :ENDPOINT_CUTOFF
    ]

    observed_log_cutoff = observed_log_sales.loc[
        :ENDPOINT_CUTOFF
    ]

    stl_input_cutoff = stl_input.loc[
        :ENDPOINT_CUTOFF
    ]

    if stl_input_cutoff.index.max() != ENDPOINT_CUTOFF:
        raise ValueError(
            "July 2024 endpoint not found in sensitivity series."
        )

    cutoff_stl = fit_stl(stl_input_cutoff)

    cutoff_decomposition = build_decomposition_frame(
        observed_sales_cutoff,
        observed_log_cutoff,
        stl_input_cutoff,
        cutoff_stl,
    )

    save_decomposition(
        cutoff_decomposition,
        "stl_decomposition_through_2024_07.csv",
    )

    # --------------------------------------------------------
    # Seasonal component summary
    # --------------------------------------------------------

    seasonal_summary = create_seasonality_summary(
        full_decomposition
    )

    # --------------------------------------------------------
    # Endpoint sensitivity comparison
    # --------------------------------------------------------

    sensitivity = create_endpoint_sensitivity(
        full_decomposition,
        cutoff_decomposition,
    )

    # --------------------------------------------------------
    # Residual candidate report
    # --------------------------------------------------------

    residual_candidates = save_residual_candidates(
        full_decomposition
    )

    # Imputed value is read from the derived STL input.
    imputed_value = float(
        np.exp(
            stl_input.loc[EXPECTED_MISSING_MONTH]
        )
    )

    # --------------------------------------------------------
    # Charts
    # --------------------------------------------------------

    create_decomposition_chart(
        full_decomposition
    )

    create_sensitivity_chart(
        sensitivity
    )

    create_seasonality_chart(
        seasonal_summary
    )

    # --------------------------------------------------------
    # JSON report
    # --------------------------------------------------------

    save_summary_report(
        full_decomposition,
        cutoff_decomposition,
        seasonal_summary,
        sensitivity,
        residual_candidates,
        imputed_value,
    )

    print_final_results(
        full_decomposition,
        seasonal_summary,
        residual_candidates,
        sensitivity,
    )


if __name__ == "__main__":
    main()
