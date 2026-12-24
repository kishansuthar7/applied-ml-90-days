
"""
India EV Market Intelligence
Exploratory Data Analysis (EDA)

Input:
    outputs/india-ev-forecasting/india_ev_monthly_sales.csv

Outputs:
    outputs/india-ev-forecasting/eda/

Data handling rules:
    1. Original input CSV is never modified.
    2. Missing calendar months remain NaN, never replaced with zero.
    3. August 2024 is retained as the last available observation.
    4. All JSON values are converted to native Python types.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

WEEK_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "india_ev_monthly_sales.csv"
)

EDA_OUTPUT_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "eda"
)

EDA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPECTED DATASET VALUES
# ============================================================

EXPECTED_OBSERVATIONS = 283
EXPECTED_TOTAL_SALES = 4_489_948
EXPECTED_CATEGORIES_PER_MONTH = 16


# ============================================================
# 3. LOAD AND VALIDATE ORIGINAL DATA
# ============================================================

def load_data() -> pd.DataFrame:
    """Load the extracted CSV and validate its structure."""

    print("\n[1/7] Loading and validating source data...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input CSV not found:\n{INPUT_FILE}\n\n"
            "Run the PostgreSQL extraction script first."
        )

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

    numeric_columns = [
        "total_ev_sales",
        "vehicle_categories",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {column}."
            )

        if not np.equal(values, np.floor(values)).all():
            raise ValueError(
                f"Non-integer values found in {column}."
            )

        df[column] = df[column].astype("int64")

    df = df.sort_values("month_date").reset_index(drop=True)

    if df["month_date"].isna().any():
        raise ValueError("Missing dates found in month_date.")

    if df["month_date"].duplicated().any():
        raise ValueError("Duplicate monthly observations found.")

    if not df["month_date"].dt.is_month_start.all():
        raise ValueError(
            "Some dates are not the first day of their months."
        )

    if (df["total_ev_sales"] < 0).any():
        raise ValueError("Negative sales values found.")

    if (df["vehicle_categories"] <= 0).any():
        raise ValueError("Invalid vehicle category counts found.")

    print("Dataset loaded successfully.")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    print("\nFirst five observations:")
    print(df.head().to_string(index=False))

    print("\nLast five observations:")
    print(df.tail().to_string(index=False))

    return df


# ============================================================
# 4. MONTHLY CALENDAR COMPLETENESS AUDIT
# ============================================================

def create_calendar_audit(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """
    Create a complete monthly calendar.

    Missing observations remain NaN.
    They are never interpreted as zero sales.
    """

    print("\n[2/7] Auditing monthly calendar...")

    full_calendar = pd.date_range(
        start=df["month_date"].min(),
        end=df["month_date"].max(),
        freq="MS",
    )

    observed_dates = pd.DatetimeIndex(df["month_date"])

    missing_dates = full_calendar.difference(observed_dates)

    calendar_df = (
        df.set_index("month_date")
        .reindex(full_calendar)
    )

    calendar_df.index.name = "month_date"
    calendar_df = calendar_df.reset_index()

    missing_months_df = pd.DataFrame(
        {"missing_month": missing_dates}
    )

    missing_months_df.to_csv(
        EDA_OUTPUT_DIR / "missing_months.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    calendar_df.to_csv(
        EDA_OUTPUT_DIR / "calendar_monthly_sales.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    print(f"Observed months: {len(df)}")
    print(f"Calendar months: {len(full_calendar)}")
    print(f"Missing months: {len(missing_dates)}")

    if len(missing_dates) > 0:
        print("\nMissing calendar observations:")

        for date in missing_dates:
            print(f"  {date:%Y-%m}")

    return calendar_df, full_calendar


# ============================================================
# 5. DATA PROFILE AND VALIDATION REPORT
# ============================================================

def create_data_profile(
    df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    full_calendar: pd.DatetimeIndex,
) -> dict:
    """Generate a JSON profile using JSON-compatible values."""

    print("\n[3/7] Creating data profile...")

    missing_months = calendar_df.loc[
        calendar_df["total_ev_sales"].isna(),
        "month_date",
    ]

    # IMPORTANT:
    # bool() converts NumPy/Pandas boolean values
    # into native Python bool values.
    # Python's json module can serialize native bool.

    checks = {
        "expected_283_observations": bool(
            len(df) == EXPECTED_OBSERVATIONS
        ),
        "expected_total_sales": bool(
            int(df["total_ev_sales"].sum())
            == EXPECTED_TOTAL_SALES
        ),
        "no_duplicate_months": bool(
            df["month_date"].is_unique
        ),
        "all_months_have_16_categories": bool(
            df["vehicle_categories"]
            .eq(EXPECTED_CATEGORIES_PER_MONTH)
            .all()
        ),
        "one_missing_calendar_month": bool(
            len(missing_months) == 1
        ),
        "original_data_has_no_null_values": bool(
            not df.isnull().any().any()
        ),
    }

    profile = {
        "source_file": str(INPUT_FILE),
        "observations": (len(df)),
        "calendar_months": (len(full_calendar)),
        "missing_calendar_months": [
            date.strftime("%Y-%m")
            for date in missing_months
        ],
        "first_month": (
            df["month_date"].min().strftime("%Y-%m-%d")
        ),
        "last_month": (
            df["month_date"].max().strftime("%Y-%m-%d")
        ),
        "total_ev_sales": int(
            df["total_ev_sales"].sum()
        ),
        "average_monthly_sales": float(
            round(df["total_ev_sales"].mean(), 2)
        ),
        "minimum_monthly_sales": int(
            df["total_ev_sales"].min()
        ),
        "maximum_monthly_sales": int(
            df["total_ev_sales"].max()
        ),
        "duplicate_months": int(
            df["month_date"].duplicated().sum()
        ),
        "null_values_in_original_data": {
            str(column): int(value)
            for column, value in df.isnull().sum().items()
        },
        "checks": checks,
    }

    report_path = EDA_OUTPUT_DIR / "data_profile.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            profile,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nDATA PROFILE")
    print("-" * 55)

    for key, value in profile.items():
        if key != "checks":
            print(f"{key}: {value}")

    print("\nVALIDATION CHECKS")
    print("-" * 55)

    for name, passed in checks.items():
        status = "PASSED" if passed else "FAILED"
        print(f"{name}: {status}")

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failed_checks:
        print("\nWARNING: Some expected data checks failed.")
        for name in failed_checks:
            print(f"  - {name}")

    return profile


# ============================================================
# 6. ANNUAL SALES SUMMARY
# ============================================================

def create_annual_summary(
    df: pd.DataFrame,
    full_calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Calculate annual sales and monthly data coverage."""

    print("\n[4/7] Calculating annual sales summary...")

    annual = (
        df.assign(year=df["month_date"].dt.year)
        .groupby("year", as_index=False)
        .agg(
            total_ev_sales=("total_ev_sales", "sum"),
            months_available=("month_date", "nunique"),
            first_month=("month_date", "min"),
            last_month=("month_date", "max"),
        )
    )

    first_month = full_calendar.min()
    last_month = full_calendar.max()

    def expected_months_in_window(year: int) -> int:
        year_start = pd.Timestamp(
            year=int(year),
            month=1,
            day=1,
        )

        year_end = pd.Timestamp(
            year=int(year),
            month=12,
            day=1,
        )

        start = max(year_start, first_month)
        end = min(year_end, last_month)

        if start > end:
            return 0

        return len(
            pd.date_range(
                start=start,
                end=end,
                freq="MS",
            )
        )

    annual["months_in_observation_window"] = (
        annual["year"].apply(expected_months_in_window)
    )

    annual["coverage_pct"] = (
        annual["months_available"]
        / annual["months_in_observation_window"]
        * 100
    ).round(2)

    annual["complete_calendar_year"] = (
        (annual["months_in_observation_window"] == 12)
        & (annual["months_available"] == 12)
    )

    annual.to_csv(
        EDA_OUTPUT_DIR / "annual_sales_summary.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    print(annual.to_string(index=False))

    return annual


# ============================================================
# 7. CALENDAR-MONTH SEASONALITY SUMMARY
# ============================================================

def create_seasonality_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize sales by calendar month.

    Raw monthly values are affected by the long-term trend.
    This summary alone does not prove seasonality.
    """

    print("\n[5/7] Calculating calendar-month summary...")

    data = df.copy()

    data["calendar_month"] = data["month_date"].dt.month
    data["month_name"] = data["month_date"].dt.strftime("%B")

    summary = (
        data.groupby(
            ["calendar_month", "month_name"],
            as_index=False,
        )
        .agg(
            observations=("total_ev_sales", "count"),
            mean_sales=("total_ev_sales", "mean"),
            median_sales=("total_ev_sales", "median"),
            std_sales=("total_ev_sales", "std"),
        )
        .sort_values("calendar_month")
    )

    summary[
        ["mean_sales", "median_sales", "std_sales"]
    ] = summary[
        ["mean_sales", "median_sales", "std_sales"]
    ].round(2)

    summary.to_csv(
        EDA_OUTPUT_DIR / "monthly_seasonality_summary.csv",
        index=False,
    )

    print(summary.to_string(index=False))

    return summary


# ============================================================
# 8. SAVE INTERACTIVE PLOTLY CHARTS
# ============================================================

def save_figure(
    fig: go.Figure,
    filename: str,
) -> None:
    """Save a Plotly chart as an interactive HTML file."""

    fig.update_layout(
        template="plotly_white",
        font={
            "family": "Arial",
            "size": 12,
        },
        margin={
            "l": 70,
            "r": 35,
            "t": 90,
            "b": 70,
        },
    )

    output_path = EDA_OUTPUT_DIR / filename

    fig.write_html(
        str(output_path),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print(f"Created: {filename}")


def create_charts(
    df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    annual: pd.DataFrame,
) -> None:
    """Generate seven interactive exploratory charts."""

    print("\n[6/7] Generating interactive charts...")

    # --------------------------------------------------------
    # Chart 1: Monthly sales trend - linear scale
    # --------------------------------------------------------

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=calendar_df["month_date"],
            y=calendar_df["total_ev_sales"],
            mode="lines",
            name="Monthly EV sales",
            connectgaps=False,
            line={"width":2},
        )
    )

    fig.update_layout(
        title="India EV Monthly Sales Trend (2001–2024)",
        xaxis_title="Month",
        yaxis_title="EV sales",
        hovermode="x unified",
    )

    save_figure(
        fig,
        "01_monthly_sales_trend.html",
    )

    # --------------------------------------------------------
    # Chart 2: Monthly sales trend - logarithmic scale
    # --------------------------------------------------------

    fig_log = go.Figure()

    fig_log.add_trace(
        go.Scatter(
            x=calendar_df["month_date"],
            y=calendar_df["total_ev_sales"],
            mode="lines",
            name="Monthly EV sales",
            connectgaps=False,
            line={"width": 2},
        )
    )

    fig_log.update_layout(
        title="India EV Monthly Sales Trend — Log Scale",
        xaxis_title="Month",
        yaxis_title="EV sales (logarithmic scale)",
        yaxis_type="log",
        hovermode="x unified",
    )

    save_figure(
        fig_log,
        "02_monthly_sales_log_scale.html",
    )

    # --------------------------------------------------------
    # Chart 3: Annual EV sales
    # --------------------------------------------------------

    fig_annual = px.bar(
        annual,
        x="year",
        y="total_ev_sales",
        hover_data=[
            "months_available",
            "months_in_observation_window",
            "coverage_pct",
            "complete_calendar_year",
        ],
        title=(
            "Annual EV Sales — Check Monthly Coverage "
            "Before Comparing"
        ),
        labels={
            "year": "Year",
            "total_ev_sales": "Total EV sales",
            "months_available": "Observed months",
            "coverage_pct": "Coverage (%)",
        },
    )

    fig_annual.update_layout(
        xaxis={"dtick": 1},
        hovermode="x unified",
    )

    save_figure(
        fig_annual,
        "03_annual_ev_sales.html",
    )

    # --------------------------------------------------------
    # Chart 4: Sales distribution by calendar month
    # --------------------------------------------------------

    month_order = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]

    seasonality_data = df.copy()

    seasonality_data["month_name"] = (
        seasonality_data["month_date"].dt.strftime("%B")
    )

    fig_seasonality = px.box(
        seasonality_data,
        x="month_name",
        y="total_ev_sales",
        category_orders={
            "month_name": month_order
        },
        points="outliers",
        title=(
            "Monthly EV Sales Distribution by Calendar Month "
            "(Raw Values — Trend Not Removed)"
        ),
        labels={
            "month_name": "Calendar month",
            "total_ev_sales": "EV sales",
        },
    )

    save_figure(
        fig_seasonality,
        "04_calendar_month_distribution.html",
    )

    # --------------------------------------------------------
    # Chart 5: 12-month rolling average
    # --------------------------------------------------------

    rolling_df = calendar_df.copy()

    rolling_df["rolling_12m_mean"] = (
        rolling_df["total_ev_sales"]
        .rolling(
            window=12,
            min_periods=12,
        )
        .mean()
    )

    fig_rolling = px.line(
        rolling_df,
        x="month_date",
        y="rolling_12m_mean",
        title="12-Month Rolling Average of EV Sales",
        labels={
            "month_date": "Month",
            "rolling_12m_mean": "12-month average sales",
        },
    )

    save_figure(
        fig_rolling,
        "05_rolling_12_month_mean.html",
    )

    # --------------------------------------------------------
    # Chart 6: Month-over-month percentage change
    # --------------------------------------------------------

    growth_df = calendar_df[
        ["month_date", "total_ev_sales"]
    ].copy()

    growth_df["mom_growth_pct"] = (
        growth_df["total_ev_sales"]
        .pct_change(fill_method=None)
        * 100
    )

    growth_df.to_csv(
        EDA_OUTPUT_DIR / "monthly_growth_rates.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    fig_growth = px.line(
        growth_df,
        x="month_date",
        y="mom_growth_pct",
        title="Month-over-Month EV Sales Growth (%)",
        labels={
            "month_date": "Month",
            "mom_growth_pct": "Growth (%)",
        },
    )

    fig_growth.add_hline(
        y=0,
        line_dash="dash",
        line_width=1,
    )

    save_figure(
        fig_growth,
        "06_month_over_month_growth.html",
    )

    # --------------------------------------------------------
    # Chart 7: Sales distribution - logarithmic x-axis
    # --------------------------------------------------------

    fig_distribution = px.histogram(
        df,
        x="total_ev_sales",
        nbins=35,
        log_x=True,
        title=(
            "Distribution of Monthly EV Sales "
            "(Logarithmic X-axis)"
        ),
        labels={
            "total_ev_sales": "Monthly EV sales (log scale)",
            "count": "Number of months",
        },
    )

    save_figure(
        fig_distribution,
        "07_monthly_sales_distribution.html",
    )


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

def print_final_summary(
    df: pd.DataFrame,
    profile: dict,
) -> None:
    """Display final EDA status and output location."""

    print("\n[7/7] EDA completed.")

    print("\n" + "=" * 65)
    print("             INDIA EV MARKET — EDA SUMMARY")
    print("=" * 65)

    print(f"Observations           : {len(df)}")
    print(
        f"Total EV sales         : "
        f"{int(df['total_ev_sales'].sum()):,}"
    )
    print(
        f"Missing calendar month : "
        f"{profile['missing_calendar_months']}"
    )
    print(f"First month            : {profile['first_month']}")
    print(f"Last month             : {profile['last_month']}")

    print("\nGenerated output directory:")
    print(EDA_OUTPUT_DIR)

    print("\nOriginal input CSV was not modified.")
    print("Missing calendar months were not converted to zero.")

    print("\nNext step: interpret charts and investigate anomalies.")

    print("=" * 65)


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main() -> None:

    print("=" * 65)
    print("         INDIA EV MARKET — EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    df = load_data()

    calendar_df, full_calendar = create_calendar_audit(df)

    profile = create_data_profile(
        df,
        calendar_df,
        full_calendar,
    )

    annual = create_annual_summary(
        df,
        full_calendar,
    )

    create_seasonality_summary(df)

    create_charts(
        df,
        calendar_df,
        annual,
    )

    print_final_summary(
        df,
        profile,
    )


if __name__ == "__main__":
    main()
