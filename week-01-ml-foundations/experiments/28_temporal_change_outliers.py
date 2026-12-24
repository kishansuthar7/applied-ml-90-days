
"""
India EV Market Intelligence
Temporal Outlier Detection

Method:
    - Natural-log monthly sales changes.
    - Trailing 12-calendar-month historical baseline.
    - Minimum 8 valid historical changes.
    - Robust Z-score using MAD.
    - IQR fallback if MAD is zero.

Important:
    - Original CSV is never modified.
    - Missing May 2011 remains missing.
    - Current month is excluded from its historical baseline.
    - Outlier candidates are not automatically treated as data errors.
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
    / "temporal-outliers"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_MONTHS = 12
MIN_HISTORY = 8
ROBUST_Z_THRESHOLD = 3.5

EXPECTED_OBSERVATIONS = 283
EXPECTED_TOTAL_SALES = 4_489_948

MAD_NORMALIZATION = 0.67448975
IQR_NORMALIZATION = 1.3489795


# ============================================================
# 2. LOAD AND VALIDATE SOURCE DATA
# ============================================================

def load_data() -> pd.DataFrame:
    """Load and validate the original monthly sales dataset."""

    print("\n[1/6] Loading source data...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input CSV not found:\n{INPUT_FILE}"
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

    df = df[["month_date", "total_ev_sales"]].copy()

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
        raise ValueError("Non-finite sales values detected.")

    if (sales <= 0).any():
        raise ValueError(
            "Sales must be positive for log transformation."
        )

    if not np.equal(sales, np.floor(sales)).all():
        raise ValueError("Non-integer sales values detected.")

    if df["month_date"].isna().any():
        raise ValueError("Missing dates detected.")

    if df["month_date"].duplicated().any():
        raise ValueError("Duplicate monthly dates detected.")

    if not df["month_date"].dt.is_month_start.all():
        raise ValueError("Some dates are not month-start dates.")

    df["total_ev_sales"] = df["total_ev_sales"].astype("int64")

    df = df.sort_values("month_date").reset_index(drop=True)

    actual_total = int(df["total_ev_sales"].sum())

    if actual_total != EXPECTED_TOTAL_SALES:
        raise ValueError(
            f"Sales total mismatch: {actual_total:,}"
        )

    print(f"Observations: {len(df)}")
    print(f"Total sales: {actual_total:,}")
    print("Source validation passed.")

    return df


# ============================================================
# 3. CREATE CONTINUOUS MONTHLY CALENDAR
# ============================================================

def create_calendar(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Create a continuous monthly index without inventing sales."""

    print("\n[2/6] Creating complete monthly calendar...")

    calendar_index = pd.date_range(
        start=df["month_date"].min(),
        end=df["month_date"].max(),
        freq="MS",
    )

    calendar_df = (
        df.set_index("month_date")
        .reindex(calendar_index)
    )

    calendar_df.index.name = "month_date"
    calendar_df = calendar_df.reset_index()

    missing_dates = calendar_df.loc[
        calendar_df["total_ev_sales"].isna(),
        "month_date",
    ]

    print(f"Calendar months: {len(calendar_df)}")
    print(f"Missing months: {len(missing_dates)}")

    for date in missing_dates:
        print(f"  Missing: {date:%Y-%m}")

    return calendar_df


# ============================================================
# 4. ROBUST HISTORICAL BASELINE
# ============================================================

def calculate_rolling_mad(values: np.ndarray) -> float:
    """Calculate median absolute deviation, ignoring NaNs."""

    valid_values = values[np.isfinite(values)]

    if len(valid_values) < MIN_HISTORY:
        return np.nan

    median = np.median(valid_values)

    mad = np.median(
        np.abs(valid_values - median)
    )

    return float(mad)


def calculate_outlier_scores(
    calendar_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Detect unusual monthly changes against previous observations.

    The current observation is never included in its own
    historical reference window.
    """

    print("\n[3/6] Calculating historical robust scores...")

    result = calendar_df.copy()

    # Natural logarithm of monthly sales.
    result["log_sales"] = np.log(
        result["total_ev_sales"]
    )

    # Difference of natural logarithms.
    # This is a continuously compounded monthly change.
    result["log_change"] = result["log_sales"].diff()

    # Convert log change into conventional percentage change.
    result["mom_growth_pct"] = (
        np.expm1(result["log_change"]) * 100
    )

    # Only previous 12 calendar months are used.
    historical_changes = (
        result["log_change"].shift(1)
    )

    rolling_median = (
        historical_changes
        .rolling(
            window=WINDOW_MONTHS,
            min_periods=MIN_HISTORY,
        )
        .median()
    )

    rolling_mad = (
        historical_changes
        .rolling(
            window=WINDOW_MONTHS,
            min_periods=MIN_HISTORY,
        )
        .apply(
            calculate_rolling_mad,
            raw=True,
        )
    )

    rolling_q1 = (
        historical_changes
        .rolling(
            window=WINDOW_MONTHS,
            min_periods=MIN_HISTORY,
        )
        .quantile(0.25)
    )

    rolling_q3 = (
        historical_changes
        .rolling(
            window=WINDOW_MONTHS,
            min_periods=MIN_HISTORY,
        )
        .quantile(0.75)
    )

    # Primary scale estimate: normalized MAD.
    mad_scale = rolling_mad / MAD_NORMALIZATION

    # Fallback scale estimate: normalized IQR.
    iqr_scale = (
        (rolling_q3 - rolling_q1)
        / IQR_NORMALIZATION
    )

    # Use IQR only when MAD-based scale is unavailable or zero.
    robust_scale = mad_scale.where(
        mad_scale > 0,
        iqr_scale,
    )

    robust_scale = robust_scale.where(
        np.isfinite(robust_scale)
        & (robust_scale > 0)
    )

    result["historical_median_log_change"] = rolling_median
    result["historical_mad"] = rolling_mad
    result["historical_robust_scale"] = robust_scale

    result["robust_change_score"] = (
        result["log_change"] - rolling_median
    ) / robust_scale

    result["absolute_log_change"] = (
        result["log_change"].abs()
    )

    # Statistical screening flag.
    result["is_outlier_candidate"] = (
        result["robust_change_score"]
        .abs()
        .ge(ROBUST_Z_THRESHOLD)
        .fillna(False)
        .astype(bool)
    )

    # Separate classification for missing observations.
    result["is_missing_observation"] = (
        result["total_ev_sales"].isna()
    )

    # Latest observation is separately marked for review.
    latest_date = calendar_df.loc[
        calendar_df["total_ev_sales"].notna(),
        "month_date",
    ].max()

    result["is_latest_available_month"] = (
        result["month_date"] == latest_date
    )

    result["outlier_direction"] = np.select(
        [
            result["robust_change_score"]
            >= ROBUST_Z_THRESHOLD,

            result["robust_change_score"]
            <= -ROBUST_Z_THRESHOLD,

            result["is_missing_observation"],
        ],
        [
            "unusually_large_increase",
            "unusually_large_decrease",
            "missing_observation",
        ],
        default="normal_or_not_scored",
    )

    return result


# ============================================================
# 5. SAVE REPORTS AND VALIDATE RESULTS
# ============================================================

def save_reports(
    result: pd.DataFrame,
) -> None:
    """Save complete results, candidates, and JSON summary."""

    print("\n[4/6] Saving outlier reports...")

    result.to_csv(
        OUTPUT_DIR / "temporal_change_outliers.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    candidates = result.loc[
        result["is_outlier_candidate"]
    ].copy()

    candidates.to_csv(
        OUTPUT_DIR / "temporal_outlier_candidates.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    missing = result.loc[
        result["is_missing_observation"],
        ["month_date", "is_missing_observation"],
    ]

    missing.to_csv(
        OUTPUT_DIR / "missing_calendar_observations.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    # Largest observed monthly changes, regardless of score.
    largest_changes = (
        result.dropna(subset=["log_change"])
        .nlargest(10, "absolute_log_change")
    )

    def row_to_record(row: pd.Series) -> dict:
        return {
            "month": row["month_date"].strftime("%Y-%m"),
            "sales": int(row["total_ev_sales"]),
            "mom_growth_pct": float(row["mom_growth_pct"]),
            "robust_change_score": (
                float(row["robust_change_score"])
                if pd.notna(row["robust_change_score"])
                else None
            ),
            "is_outlier_candidate": bool(
                row["is_outlier_candidate"]
            ),
        }

    candidate_records = [
        row_to_record(row)
        for _, row in candidates.iterrows()
    ]

    largest_records = [
        row_to_record(row)
        for _, row in largest_changes.iterrows()
    ]

    valid_scores = result["robust_change_score"].dropna()

    latest_rows = result.loc[
        result["is_latest_available_month"]
    ]

    latest_month = latest_rows.iloc[0]

    report = {
        "method": "Trailing 12-calendar-month robust change score",
        "window_months": WINDOW_MONTHS,
        "minimum_history": MIN_HISTORY,
        "threshold_absolute_score": ROBUST_Z_THRESHOLD,
        "score_type": "Natural-log monthly change",
        "observations_in_source": int(
            result["total_ev_sales"].notna().sum()
        ),
        "calendar_months": (len(result)),
        "missing_calendar_months": [
            date.strftime("%Y-%m")
            for date in result.loc[
                result["is_missing_observation"],
                "month_date",
            ]
        ],
        "scored_observations": (len(valid_scores)),
        "outlier_candidate_count": (len(candidates)),
        "candidate_dates": [
            row["month"]
            for row in candidate_records
        ],
        "candidate_records": candidate_records,
        "largest_absolute_change_events": largest_records,
        "latest_month_review": {
            "month": latest_month["month_date"].strftime("%Y-%m"),
            "sales": int(latest_month["total_ev_sales"]),
            "mom_growth_pct": (
                float(latest_month["mom_growth_pct"])
                if pd.notna(latest_month["mom_growth_pct"])
                else None
            ),
            "robust_change_score": (
                float(latest_month["robust_change_score"])
                if pd.notna(latest_month["robust_change_score"])
                else None
            ),
            "separate_endpoint_review_required": True,
        },
        "methodological_limitations": [
            "This is a retrospective screening heuristic, not a formal probability test.",
            "Historical baseline uses previous 12 calendar months only.",
            "The method does not explicitly remove annual seasonality.",
            "Changes in market growth regime can generate candidate flags.",
            "A candidate is not automatically a data error.",
            "The latest observation is an endpoint and needs separate source review.",
            "Missing months are not imputed.",
        ],
        "original_csv_modified": False,
    }

    summary_path = OUTPUT_DIR / "temporal_outlier_report.json"

    with summary_path.open(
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

    print(f"Complete monthly report: {OUTPUT_DIR}")
    print(f"Outlier candidates: {len(candidates)}")
    print(f"Scored observations: {len(valid_scores)}")
    print(f"Latest observation: {latest_month['month_date']:%Y-%m}")
    print("Original CSV modified: No")


# ============================================================
# 6. INTERACTIVE VISUALIZATIONS
# ============================================================

def create_charts(
    result: pd.DataFrame,
) -> None:
    """Create two interactive temporal outlier charts."""

    print("\n[5/6] Creating interactive charts...")

    # --------------------------------------------------------
    # Chart 1: Monthly growth and flagged changes
    # --------------------------------------------------------

    valid_changes = result.dropna(
        subset=["mom_growth_pct"]
    )

    candidates = result.loc[
        result["is_outlier_candidate"]
    ]

    fig_growth = go.Figure()

    fig_growth.add_trace(
        go.Scatter(
            x=valid_changes["month_date"],
            y=valid_changes["mom_growth_pct"],
            mode="lines",
            name="Monthly percentage change",
            line={"width": 1.5},
            connectgaps=False,
            hovertemplate=(
                "Month: %{x|%Y-%m}"
                "<br>Monthly growth: %{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig_growth.add_trace(
        go.Scatter(
            x=candidates["month_date"],
            y=candidates["mom_growth_pct"],
            mode="markers",
            name="Outlier candidates",
            marker={
                "symbol": "x",
                "size": 11,
                "color": "red",
            },
            customdata=candidates[
                ["robust_change_score", "total_ev_sales"]
            ].to_numpy(),
            hovertemplate=(
                "Month: %{x|%Y-%m}"
                "<br>Monthly growth: %{y:.2f}%"
                "<br>Robust score: %{customdata[0]:.2f}"
                "<br>Sales: %{customdata[1]:,.0f}"
                "<extra></extra>"
            ),
        )
    )

    fig_growth.add_hline(
        y=0,
        line_dash="dash",
        line_width=1,
    )

    fig_growth.update_layout(
        title="Temporal Outlier Screening — Monthly Sales Changes",
        xaxis_title="Month",
        yaxis_title="Month-over-month growth (%)",
        hovermode="x unified",
        template="plotly_white",
        height=650,
    )

    fig_growth.write_html(
        str(OUTPUT_DIR / "01_temporal_growth_outliers.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    # --------------------------------------------------------
    # Chart 2: Sales trend with candidate markers
    # --------------------------------------------------------

    observed = result.dropna(
        subset=["total_ev_sales"]
    )

    fig_sales = go.Figure()

    fig_sales.add_trace(
        go.Scatter(
            x=observed["month_date"],
            y=observed["total_ev_sales"],
            mode="lines",
            name="Monthly EV sales",
            line={"width": 1.8},
        )
    )

    fig_sales.add_trace(
        go.Scatter(
            x=candidates["month_date"],
            y=candidates["total_ev_sales"],
            mode="markers",
            name="Change outlier candidates",
            marker={
                "color": "red",
                "size": 10,
                "symbol": "x",
            },
            customdata=candidates[
                ["robust_change_score", "mom_growth_pct"]
            ].to_numpy(),
            hovertemplate=(
                "Month: %{x|%Y-%m}"
                "<br>Sales: %{y:,.0f}"
                "<br>Robust score: %{customdata[0]:.2f}"
                "<br>Monthly growth: %{customdata[1]:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig_sales.update_layout(
        title="Monthly EV Sales — Temporal Outlier Candidates",
        xaxis_title="Month",
        yaxis_title="Monthly EV sales",
        yaxis_type="log",
        hovermode="closest",
        template="plotly_white",
        height=650,
    )

    fig_sales.write_html(
        str(OUTPUT_DIR / "02_sales_outlier_candidates.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print("Created: 01_temporal_growth_outliers.html")
    print("Created: 02_sales_outlier_candidates.html")


# ============================================================
# 7. PRINT FINAL RESULTS
# ============================================================

def print_results(
    result: pd.DataFrame,
) -> None:
    """Print outlier candidates and final validation."""

    print("\n[6/6] Final results...")

    candidates = result.loc[
        result["is_outlier_candidate"]
    ].copy()

    print("\nOUTLIER CANDIDATES")
    print("-" * 75)

    if candidates.empty:
        print("No observations crossed the configured threshold.")
    else:
        display_columns = [
            "month_date",
            "total_ev_sales",
            "mom_growth_pct",
            "historical_median_log_change",
            "robust_change_score",
            "outlier_direction",
        ]

        print(
            candidates[display_columns].to_string(
                index=False,
                formatters={
                    "month_date": lambda value: value.strftime("%Y-%m"),
                    "mom_growth_pct": lambda value: f"{value:.2f}%",
                    "historical_median_log_change": (
                        lambda value: f"{value:.4f}"
                    ),
                    "robust_change_score": (
                        lambda value: f"{value:.2f}"
                    ),
                },
            )
        )

    latest = result.loc[
        result["is_latest_available_month"]
    ].iloc[0]

    print("\nLATEST OBSERVATION REVIEW")
    print("-" * 75)

    print(f"Month: {latest['month_date']:%Y-%m}")
    print(f"Sales: {latest['total_ev_sales']:,.0f}")

    if pd.notna(latest["mom_growth_pct"]):
        print(
            f"Month-over-month change: "
            f"{latest['mom_growth_pct']:.2f}%"
        )

    if pd.notna(latest["robust_change_score"]):
        print(
            f"Robust change score: "
            f"{latest['robust_change_score']:.2f}"
        )
    else:
        print("Robust score: Not available")

    print("\nImportant:")
    print(
        "A flagged observation requires investigation; "
        "it is not automatically incorrect."
    )

    print("\n" + "=" * 65)
    print("TEMPORAL OUTLIER ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"Calendar observations: {len(result)}")
    print(f"Outlier candidates: {len(candidates)}")
    print(f"Missing observations: {int(result['is_missing_observation'].sum())}")
    print("Original CSV modified: No")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 65)


# ============================================================
# 8. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("       INDIA EV MARKET — TEMPORAL OUTLIER ANALYSIS")
    print("=" * 65)

    df = load_data()

    calendar_df = create_calendar(df)

    result = calculate_outlier_scores(calendar_df)

    save_reports(result)

    create_charts(result)

    print_results(result)


if __name__ == "__main__":
    main()
