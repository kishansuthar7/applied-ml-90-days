
"""
DAY 13 - LESSON 24

Time Series Analysis Fundamentals

Topics:
1. Time Series Dataset
2. Trend
3. Seasonality
4. Noise
5. Moving Average
6. First Differencing
7. Chronological Train-Test Split
8. Monthly Seasonal Analysis

Dataset:
Synthetic monthly EV sales (2019-2024)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================
# STEP 1: PROJECT CONFIGURATION
# ============================================================

RANDOM_STATE = 42

rng = np.random.default_rng(RANDOM_STATE)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "week-01-ml-foundations"
    / "outputs"
    / "time-series-fundamentals"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# STEP 2: GENERATE MONTHLY DATES
# ============================================================

dates = pd.date_range(
    start="2019-01-01",
    periods=72,
    freq="MS"
)

print("\n========== TIME SERIES INFORMATION ==========")

print(f"Start Date: {dates.min()}")

print(f"End Date: {dates.max()}")

print(f"Total Observations: {len(dates)}")


# ============================================================
# STEP 3: GENERATE TREND
# ============================================================

time_index = np.arange(
    len(dates)
)

trend = 500 + (15 * time_index)


# ============================================================
# STEP 4: GENERATE SEASONALITY
# ============================================================

seasonal_amplitude = 90

seasonality = (
    seasonal_amplitude
    * np.sin(
        2 * np.pi * time_index / 12
    )
)


# ============================================================
# STEP 5: GENERATE RANDOM NOISE
# ============================================================

noise = rng.normal(
    loc=0,
    scale=25,
    size=len(dates)
)


# ============================================================
# STEP 6: COMBINE ALL COMPONENTS
# ============================================================

sales = trend + seasonality + noise

sales = np.maximum(
    np.round(sales).astype(int),
    0
)


# ============================================================
# STEP 7: CREATE DATAFRAME
# ============================================================

df = pd.DataFrame({

    "date": dates,

    "sales": sales,

    "trend": trend,

    "seasonality": seasonality,

    "noise": noise

})

df = df.set_index("date")


print("\n========== DATASET PREVIEW ==========")

print(df.head(12))


# ============================================================
# STEP 8: BASIC STATISTICS
# ============================================================

print("\n========== DESCRIPTIVE STATISTICS ==========")

print(df["sales"].describe())


# ============================================================
# STEP 9: MOVING AVERAGES
# ============================================================

df["MA_3"] = (
    df["sales"]
    .rolling(window=3)
    .mean()
)

df["MA_12"] = (
    df["sales"]
    .rolling(window=12)
    .mean()
)


# ============================================================
# STEP 10: FIRST DIFFERENCING
# ============================================================

df["sales_difference"] = (
    df["sales"]
    .diff()
)

print("\n========== MOVING AVERAGE ==========")

print(
    df[
        ["sales", "MA_3", "MA_12"]
    ].head(15)
)


# ============================================================
# STEP 11: CHRONOLOGICAL TRAIN-TEST SPLIT
# ============================================================

split_index = int(
    len(df) * 0.80
)

train = df.iloc[:split_index]

test = df.iloc[split_index:]

print("\n========== CHRONOLOGICAL SPLIT ==========")

print(f"Train Observations: {len(train)}")

print(f"Test Observations: {len(test)}")

print(f"Train Start: {train.index.min()}")

print(f"Train End: {train.index.max()}")

print(f"Test Start: {test.index.min()}")

print(f"Test End: {test.index.max()}")


# ============================================================
# STEP 12: MONTHLY SEASONAL PATTERN
# ============================================================

monthly_average = (
    df["sales"]
    .groupby(df.index.month)
    .mean()
)

print("\n========== MONTHLY SEASONAL PATTERN ==========")

print(monthly_average.round(2))


# ============================================================
# STEP 13: VISUALIZE ORIGINAL SERIES AND MOVING AVERAGE
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    df.index,
    df["sales"],
    label="Original Sales",
    alpha=0.65
)

plt.plot(
    df.index,
    df["MA_3"],
    label="3-Month Moving Average"
)

plt.plot(
    df.index,
    df["MA_12"],
    label="12-Month Moving Average",
    linewidth=2
)

plt.title("Monthly EV Sales and Moving Averages")

plt.xlabel("Date")

plt.ylabel("EV Sales")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "moving_average_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 14: VISUALIZE TIME SERIES COMPONENTS
# ============================================================

fig, axes = plt.subplots(
    4,
    1,
    figsize=(12, 10),
    sharex=True
)

axes[0].plot(
    df.index,
    df["sales"]
)

axes[0].set_title("Observed Sales")

axes[1].plot(
    df.index,
    df["trend"]
)

axes[1].set_title("Trend Component")

axes[2].plot(
    df.index,
    df["seasonality"]
)

axes[2].set_title("Seasonality Component")

axes[3].plot(
    df.index,
    df["noise"]
)

axes[3].set_title("Noise Component")

for ax in axes:

    ax.grid(True)

    ax.set_ylabel("Value")

axes[3].set_xlabel("Date")

fig.suptitle(
    "Time Series Components",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "time_series_components.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 15: VISUALIZE MONTHLY SEASONALITY
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    monthly_average.index,
    monthly_average.values,
    marker="o"
)

plt.title("Average EV Sales by Calendar Month")

plt.xlabel("Month Number")

plt.ylabel("Average Sales")

plt.xticks(
    range(1, 13)
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_seasonal_pattern.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 16: VISUALIZE FIRST DIFFERENCING
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    df.index,
    df["sales_difference"],
    label="First Difference"
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("First Differencing of Monthly EV Sales")

plt.xlabel("Date")

plt.ylabel("Change in Sales")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "first_difference.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 17: SAVE DATASET
# ============================================================

output_csv = (
    OUTPUT_DIR / "monthly_ev_sales_timeseries.csv"
)

df.to_csv(
    output_csv
)


# ============================================================
# STEP 18: FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print(f"Total Observations: {len(df)}")

print(f"Train Samples: {len(train)}")

print(f"Test Samples: {len(test)}")

print(
    f"Average Monthly Sales: "
    f"{df['sales'].mean():.2f}"
)

print(
    f"Maximum Monthly Sales: "
    f"{df['sales'].max()}"
)

print(
    f"Minimum Monthly Sales: "
    f"{df['sales'].min()}"
)

print("\n========== GENERATED FILES ==========")

for file_path in OUTPUT_DIR.iterdir():

    if file_path.is_file():

        print(file_path)

print("\nTIME SERIES FUNDAMENTALS COMPLETED SUCCESSFULLY!")
