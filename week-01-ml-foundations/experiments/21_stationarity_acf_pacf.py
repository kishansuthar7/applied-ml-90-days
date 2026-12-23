
"""
DAY 13 - LESSON 25

Stationarity, ADF Test, ACF and PACF

Dataset:
Previously generated synthetic monthly EV sales.

Concepts:
1. Stationarity
2. Augmented Dickey-Fuller Test
3. First Differencing
4. Seasonal Differencing
5. Rolling Mean and Standard Deviation
6. ACF
7. PACF
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

# ============================================================
# STEP 1: PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "week-01-ml-foundations"
    / "outputs"
    / "time-series-fundamentals"
    / "monthly_ev_sales_timeseries.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "week-01-ml-foundations"
    / "outputs"
    / "stationarity-acf-pacf"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# STEP 2: LOAD EXISTING DATASET
# ============================================================

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Run Lesson 24 first to generate the CSV."
    )

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"],
    index_col="date"
)

sales = df["sales"].astype(float)

print("\n========== DATASET INFORMATION ==========")

print(f"Dataset Shape: {df.shape}")

print(f"Start Date: {sales.index.min()}")

print(f"End Date: {sales.index.max()}")

print(f"Observations: {len(sales)}")


# ============================================================
# STEP 3: CREATE DIFFERENCED SERIES
# ============================================================

first_difference = sales.diff().dropna()

seasonal_difference = sales.diff(12).dropna()

combined_difference = (
    sales.diff()
    .diff(12)
    .dropna()
)

print("\n========== DIFFERENCING INFORMATION ==========")

print(f"Original Series: {len(sales)}")

print(f"First Difference: {len(first_difference)}")

print(f"Seasonal Difference: {len(seasonal_difference)}")

print(f"Combined Difference: {len(combined_difference)}")


# ============================================================
# STEP 4: ADF TEST FUNCTION
# ============================================================

def run_adf_test(
    series,
    series_name,
    regression="c"
):

    series = series.dropna()

    result = adfuller(
        series,
        regression=regression,
        autolag="AIC"
    )

    adf_statistic = result[0]

    p_value = result[1]

    used_lags = result[2]

    observations = result[3]

    critical_values = result[4]

    print(f"\n========== ADF TEST: {series_name} ==========")

    print(f"ADF Statistic: {adf_statistic:.6f}")

    print(f"P-value: {p_value:.8f}")

    print(f"Used Lags: {used_lags}")

    print(f"Observations: {observations}")

    print("\nCritical Values:")

    for level, value in critical_values.items():

        print(f"{level}: {value:.6f}")

    if p_value < 0.05:

        print(
            "\nConclusion: Reject the unit-root null "
            "at the 5% significance level."
        )

    else:

        print(
            "\nConclusion: Fail to reject the unit-root null "
            "at the 5% significance level."
        )

    return {
        "Series": series_name,
        "ADF Statistic": adf_statistic,
        "P-value": p_value,
        "Used Lags": used_lags,
        "Observations": observations,
        "Conclusion": (
            "Reject H0"
            if p_value < 0.05
            else "Fail to reject H0"
        )
    }


# ============================================================
# STEP 5: RUN ADF TESTS
# ============================================================

adf_results = []

# Original series has a known upward deterministic trend.
adf_results.append(
    run_adf_test(
        sales,
        "Original Sales",
        regression="ct"
    )
)

# Differenced series are tested with a constant.
adf_results.append(
    run_adf_test(
        first_difference,
        "First Difference",
        regression="c"
    )
)

adf_results.append(
    run_adf_test(
        seasonal_difference,
        "Seasonal Difference (Lag 12)",
        regression="c"
    )
)

adf_results.append(
    run_adf_test(
        combined_difference,
        "First + Seasonal Difference",
        regression="c"
    )
)


# ============================================================
# STEP 6: SAVE ADF RESULTS
# ============================================================

adf_df = pd.DataFrame(
    adf_results
)

adf_output_path = (
    OUTPUT_DIR / "adf_test_results.csv"
)

adf_df.to_csv(
    adf_output_path,
    index=False
)

print("\n========== ADF RESULTS SUMMARY ==========")

print(
    adf_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# STEP 7: ROLLING STATISTICS
# ============================================================

window = 12

rolling_mean = sales.rolling(
    window=window
).mean()

rolling_std = sales.rolling(
    window=window
).std()


# ============================================================
# STEP 8: PLOT ROLLING MEAN AND STANDARD DEVIATION
# ============================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(12, 8),
    sharex=True
)

axes[0].plot(
    sales.index,
    sales,
    label="Original Sales",
    alpha=0.6
)

axes[0].plot(
    rolling_mean.index,
    rolling_mean,
    label="12-Month Rolling Mean",
    linewidth=2
)

axes[0].set_title(
    "Rolling Mean and Original Sales"
)

axes[0].set_ylabel("Sales")

axes[0].legend()

axes[0].grid(True)


axes[1].plot(
    rolling_std.index,
    rolling_std,
    label="12-Month Rolling Standard Deviation"
)

axes[1].set_title(
    "Rolling Standard Deviation"
)

axes[1].set_xlabel("Date")

axes[1].set_ylabel("Standard Deviation")

axes[1].legend()

axes[1].grid(True)


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rolling_statistics.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 9: ACF AND PACF OF FIRST DIFFERENCED SERIES
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 9)
)

plot_acf(
    sales,
    lags=24,
    ax=axes[0, 0]
)

axes[0, 0].set_title(
    "ACF - Original Sales"
)

plot_pacf(
    sales,
    lags=24,
    method="ywm",
    ax=axes[0, 1]
)

axes[0, 1].set_title(
    "PACF - Original Sales"
)

plot_acf(
    first_difference,
    lags=24,
    ax=axes[1, 0]
)

axes[1, 0].set_title(
    "ACF - First Difference"
)

plot_pacf(
    first_difference,
    lags=24,
    method="ywm",
    ax=axes[1, 1]
)

axes[1, 1].set_title(
    "PACF - First Difference"
)

fig.suptitle(
    "Autocorrelation Analysis",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "acf_pacf_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 10: SEASONAL DIFFERENCING VISUALIZATION
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    seasonal_difference.index,
    seasonal_difference,
    label="12-Month Seasonal Difference"
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title(
    "Seasonal Differencing (Lag 12)"
)

plt.xlabel("Date")

plt.ylabel("Change in Sales")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "seasonal_differencing.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 11: SAVE DIFFERENCED DATA
# ============================================================

analysis_df = pd.DataFrame({

    "original_sales": sales,

    "first_difference": sales.diff(),

    "seasonal_difference": sales.diff(12),

    "combined_difference": (
        sales.diff().diff(12)
    )

})

analysis_df.to_csv(
    OUTPUT_DIR / "stationarity_analysis.csv"
)


# ============================================================
# STEP 12: FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print(f"Original Observations: {len(sales)}")

print(f"First Differencing Order: 1")

print(f"Seasonal Differencing Lag: 12")

print(f"ADF Tests Completed: {len(adf_results)}")

print("\n========== GENERATED FILES ==========")

for path in OUTPUT_DIR.iterdir():

    if path.is_file():

        print(path)

print("\nSTATIONARITY AND ACF/PACF ANALYSIS COMPLETED!")
