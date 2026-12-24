
"""
India EV Market — Monthly Sales Distribution

Fixes the empty Plotly histogram by:
1. Transforming sales values using log10.
2. Calculating histogram bins explicitly with NumPy.
3. Rendering precomputed bin counts with Plotly.

Original CSV is never modified.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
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

OUTPUT_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "eda"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHART_FILE = OUTPUT_DIR / "07_monthly_sales_distribution.html"
BINS_FILE = OUTPUT_DIR / "distribution_bin_counts.csv"
SUMMARY_FILE = OUTPUT_DIR / "distribution_summary.json"

NUMBER_OF_BINS = 30


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

def load_sales_data() -> np.ndarray:
    """Load and validate the original monthly sales observations."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if "total_ev_sales" not in df.columns:
        raise ValueError(
            "Required column 'total_ev_sales' not found."
        )

    sales = pd.to_numeric(
        df["total_ev_sales"],
        errors="raise",
    ).to_numpy(dtype=float)

    if len(sales) == 0:
        raise ValueError("The dataset is empty.")

    if not np.isfinite(sales).all():
        raise ValueError("Non-finite sales values detected.")

    if (sales <= 0).any():
        raise ValueError(
            "Logarithmic transformation requires positive sales."
        )

    print(f"Loaded observations: {len(sales)}")
    print(f"Minimum sales: {sales.min():,.0f}")
    print(f"Maximum sales: {sales.max():,.0f}")

    return sales


# ============================================================
# 3. CALCULATE HISTOGRAM IN LOG10 SPACE
# ============================================================

def calculate_log_histogram(
    sales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate equally spaced bins in log10 sales space.

    The resulting x coordinates are log10 values.
    Tick labels will display sales in original units.
    """

    log_sales = np.log10(sales)

    counts, edges = np.histogram(
        log_sales,
        bins=NUMBER_OF_BINS,
    )

    centers = (edges[:-1] + edges[1:]) / 2
    _widths = np.diff(edges)

    if int(counts.sum()) != len(sales):
        raise RuntimeError(
            "Histogram validation failed: bin counts "
            "do not equal the observation count."
        )

    return log_sales, counts, edges, centers


# ============================================================
# 4. SAVE BIN COUNTS FOR AUDITABILITY
# ============================================================

def save_bin_counts(
    counts: np.ndarray,
    edges: np.ndarray,
) -> None:
    """Save the exact histogram bin boundaries and counts."""

    bins_df = pd.DataFrame(
        {
            "bin_start_sales": np.power(10, edges[:-1]),
            "bin_end_sales": np.power(10, edges[1:]),
            "log10_bin_start": edges[:-1],
            "log10_bin_end": edges[1:],
            "observation_count": counts,
        }
    )

    bins_df.to_csv(
        BINS_FILE,
        index=False,
    )

    print(f"Bin counts saved: {BINS_FILE}")


# ============================================================
# 5. CREATE CORRECTED PLOTLY HISTOGRAM
# ============================================================

def create_histogram(
    sales: np.ndarray,
    counts: np.ndarray,
    edges: np.ndarray,
) -> None:
    """Render the precomputed histogram using Plotly."""

    log_centers = (edges[:-1] + edges[1:]) / 2
    bin_widths = np.diff(edges)

    custom_data = np.column_stack(
        [
            np.power(10, edges[:-1]),
            np.power(10, edges[1:]),
        ]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=log_centers,
            y=counts,
            width=bin_widths,
            customdata=custom_data,
            name="Monthly observations",
            hovertemplate=(
                "Sales range: "
                "%{customdata[0]:,.0f} – "
                "%{customdata[1]:,.0f}"
                "<br>Number of months: %{y}"
                "<extra></extra>"
            ),
        )
    )

    # Display original sales units on a log10-transformed axis.
    tick_values = np.arange(
        np.ceil(edges[0]),
        np.floor(edges[-1]) + 1,
    )

    tick_text = [
        f"{10 ** int(power):,}"
        for power in tick_values
    ]

    fig.update_layout(
        title=(
            "Distribution of Monthly EV Sales "
            "(Equal-Width Bins in Log10 Sales Space)"
        ),
        xaxis_title=(
            "Monthly EV sales "
            "(logarithmic scale; labels in original sales units)"
        ),
        yaxis_title="Number of months",
        template="plotly_white",
        bargap=0.02,
        hovermode="closest",
        height=650,
        margin={
            "l": 75,
            "r": 35,
            "t": 95,
            "b": 95,
        },
        font={
            "family": "Arial",
            "size": 13,
        },
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=tick_values,
        ticktext=tick_text,
        range=[
            edges[0] - 0.05,
            edges[-1] + 0.05,
        ],
    )

    fig.write_html(
        str(CHART_FILE),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print(f"Corrected histogram saved: {CHART_FILE}")


# ============================================================
# 6. DISTRIBUTION SUMMARY
# ============================================================

def save_distribution_summary(
    sales: np.ndarray,
    log_sales: np.ndarray,
    counts: np.ndarray,
) -> None:
    """Save descriptive statistics for the original and log data."""

    sales_series = pd.Series(sales)
    log_series = pd.Series(log_sales)

    summary = {
        "observation_count": (len(sales)),
        "original_sales": {
            "minimum": float(sales_series.min()),
            "q1": float(sales_series.quantile(0.25)),
            "median": float(sales_series.median()),
            "mean": float(sales_series.mean()),
            "q3": float(sales_series.quantile(0.75)),
            "maximum": float(sales_series.max()),
            "skewness": float(sales_series.skew()),
        },
        "log10_sales": {
            "minimum": float(log_series.min()),
            "mean": float(log_series.mean()),
            "median": float(log_series.median()),
            "maximum": float(log_series.max()),
            "skewness": float(log_series.skew()),
        },
        "histogram": {
            "number_of_bins": (len(counts)),
            "total_bin_observations": int(counts.sum()),
            "maximum_bin_count": int(counts.max()),
        },
        "interpretation_note": (
            "This describes the overall distribution. "
            "Because the data has a long-term time trend, "
            "this histogram alone does not identify temporal "
            "anomalies or prove seasonality."
        ),
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"Distribution summary saved: {SUMMARY_FILE}")

    print("\nDISTRIBUTION SUMMARY")
    print("-" * 55)

    print(f"Observations: {len(sales)}")
    print(f"Original mean: {sales_series.mean():,.2f}")
    print(f"Original median: {sales_series.median():,.2f}")
    print(f"Original skewness: {sales_series.skew():.4f}")
    print(f"Log10 skewness: {log_series.skew():.4f}")
    print(f"Histogram observations: {counts.sum()}")


# ============================================================
# 7. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("     INDIA EV MARKET — DISTRIBUTION HISTOGRAM FIX")
    print("=" * 65)

    sales = load_sales_data()

    log_sales, counts, edges, _centers = (
        calculate_log_histogram(sales)
    )

    save_bin_counts(
        counts,
        edges,
    )

    create_histogram(
        sales,
        counts,
        edges,
    )

    save_distribution_summary(
        sales,
        log_sales,
        counts,
    )

    print("\n" + "=" * 65)
    print("DISTRIBUTION ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"Original observations retained: {len(sales)}")
    print(f"Total observations in bins: {counts.sum()}")
    print("Original CSV modified: No")
    print("=" * 65)


if __name__ == "__main__":
    main()
