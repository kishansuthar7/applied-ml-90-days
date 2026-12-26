"""
Week 03 - Data Processing and SQL
Lesson 04: Missing Values and Imputation

Demonstrates missing-value detection, deletion, numerical and
categorical imputation, group-wise imputation, and time-series filling.

All examples use synthetic EV registration data.
The original DataFrame is never modified.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def create_sample_data() -> pd.DataFrame:
    """Create a synthetic EV dataset with intentional missing values."""

    data = {
        "month": [
            "2024-01-01", "2024-01-01", "2024-01-01",
            "2024-02-01", "2024-02-01", "2024-02-01",
            "2024-03-01", "2024-03-01", "2024-03-01",
            "2024-04-01", "2024-04-01", "2024-04-01",
        ],
        "vehicle_class": [
            "TWO WHEELER", "THREE WHEELER", "FOUR WHEELER",
            "TWO WHEELER", "THREE WHEELER", "FOUR WHEELER",
            "TWO WHEELER", "THREE WHEELER", "FOUR WHEELER",
            "TWO WHEELER", "THREE WHEELER", "FOUR WHEELER",
        ],
        "registrations": [
            120, 40, 25,
            140, np.nan, 32,
            155, 48, np.nan,
            170, 55, 38,
        ],
        "manufacturer": [
            "Maker A", "Maker B", "Maker C",
            "Maker A", None, "Maker C",
            "Maker A", "Maker B", "Maker C",
            "Maker A", "Maker B", None,
        ],
    }

    frame = pd.DataFrame(data)

    frame["month"] = pd.to_datetime(
        frame["month"],
        format="%Y-%m-%d",
        errors="raise",
    )

    return frame


def demonstrate_missing_detection(frame: pd.DataFrame) -> None:
    """Detect and quantify missing values."""

    print("\n" + "=" * 72)
    print("1. MISSING VALUE DETECTION")
    print("=" * 72)

    print("\nOriginal dataset:")
    print(frame.to_string(index=False))

    print("\nMissing value locations:")
    print(frame.isna().to_string())

    missing_counts = frame.isna().sum()

    missing_percentage = (
        frame.isna().mean() * 100
    ).round(2)

    report = pd.DataFrame({
        "missing_count": missing_counts,
        "missing_percentage": missing_percentage,
    })

    print("\nMissing value report:")
    print(report.to_string())

    print("\nTotal missing cells:")
    print(int(frame.isna().sum().sum()))

    assert int(frame["registrations"].isna().sum()) == 2
    assert int(frame["manufacturer"].isna().sum()) == 2
    assert int(frame.isna().sum().sum()) == 4


def demonstrate_dropna(frame: pd.DataFrame) -> None:
    """Demonstrate different row and column deletion options."""

    print("\n" + "=" * 72)
    print("2. DELETING MISSING VALUES WITH DROPNA")
    print("=" * 72)

    print("\nOriginal row count:")
    print(len(frame))

    complete_rows = frame.dropna()

    print("\nRows remaining after dropna():")
    print(len(complete_rows))

    registrations_available = frame.dropna(
        subset=["registrations"]
    )

    print("\nRows remaining after dropping missing registrations:")
    print(len(registrations_available))

    columns_with_data = frame.dropna(axis=1)

    print("\nColumns remaining after dropna(axis=1):")
    print(columns_with_data.columns.tolist())

    print("\nNote: dropna() creates a result; original data remains unchanged.")

    assert len(complete_rows) == 9
    assert len(registrations_available) == 10
    assert "month" in columns_with_data.columns
    assert "registrations" not in columns_with_data.columns


def demonstrate_numeric_imputation(frame: pd.DataFrame) -> None:
    """Compare mean, median and group-wise median imputation."""

    print("\n" + "=" * 72)
    print("3. NUMERICAL IMPUTATION")
    print("=" * 72)

    registrations = frame["registrations"]

    mean_value = registrations.mean()
    median_value = registrations.median()

    print(f"\nGlobal mean: {mean_value:.2f}")
    print(f"Global median: {median_value:.2f}")

    mean_imputed = registrations.fillna(mean_value)

    print("\nMean-imputed registrations:")
    print(mean_imputed.to_string(index=False))

    median_imputed = registrations.fillna(median_value)

    print("\nMedian-imputed registrations:")
    print(median_imputed.to_string(index=False))

    group_medians = frame.groupby(
        "vehicle_class"
    )["registrations"].transform("median")

    group_imputed = registrations.fillna(group_medians)

    print("\nGroup-wise median values:")
    print(
        frame[["vehicle_class"]]
        .assign(group_median=group_medians)
        .to_string(index=False)
    )

    print("\nGroup-wise median-imputed registrations:")
    print(group_imputed.to_string(index=False))

    assert np.isclose(mean_value, 82.3)
    assert np.isclose(median_value, 51.5)

    # Missing THREE WHEELER registration -> group median 48.
    assert np.isclose(group_imputed.iloc[4], 48.0)

    # Missing FOUR WHEELER registration -> group median 32.
    assert np.isclose(group_imputed.iloc[8], 32.0)

    assert group_imputed.isna().sum() == 0


def demonstrate_missing_indicators(frame: pd.DataFrame) -> None:
    """Preserve information about which values were originally missing."""

    print("\n" + "=" * 72)
    print("4. MISSING VALUE INDICATORS")
    print("=" * 72)

    result = frame.copy()

    result["registrations_was_missing"] = (
        result["registrations"].isna()
    )

    result["manufacturer_was_missing"] = (
        result["manufacturer"].isna()
    )

    print("\nDataset with missing-value indicators:")
    print(result.to_string(index=False))

    print("\nRegistration missing indicators:")
    print(result["registrations_was_missing"].value_counts())

    print("\nManufacturer missing indicators:")
    print(result["manufacturer_was_missing"].value_counts())

    assert result["registrations_was_missing"].sum() == 2
    assert result["manufacturer_was_missing"].sum() == 2


def demonstrate_categorical_imputation(
    frame: pd.DataFrame,
) -> None:
    """Demonstrate constant and mode-based categorical imputation."""

    print("\n" + "=" * 72)
    print("5. CATEGORICAL IMPUTATION")
    print("=" * 72)

    manufacturers = frame["manufacturer"]

    print("\nOriginal manufacturer frequencies:")
    print(manufacturers.value_counts(dropna=False))

    constant_imputed = manufacturers.fillna("UNKNOWN")

    print("\nConstant-imputed manufacturers:")
    print(constant_imputed.to_string(index=False))

    mode_value = manufacturers.mode(dropna=True).iloc[0]

    mode_imputed = manufacturers.fillna(mode_value)

    print(f"\nManufacturer mode: {mode_value}")

    print("\nMode-imputed manufacturers:")
    print(mode_imputed.to_string(index=False))

    assert mode_value == "Maker A"
    assert constant_imputed.isna().sum() == 0
    assert constant_imputed.iloc[4] == "UNKNOWN"
    assert constant_imputed.iloc[11] == "UNKNOWN"

    assert mode_imputed.isna().sum() == 0
    assert mode_imputed.iloc[4] == "Maker A"


def demonstrate_time_series_imputation() -> None:
    """Demonstrate forward fill, backward fill and interpolation."""

    print("\n" + "=" * 72)
    print("6. TIME-SERIES MISSING VALUE HANDLING")
    print("=" * 72)

    dates = pd.date_range(
        start="2024-01-01",
        periods=6,
        freq="MS",
    )

    sales = pd.Series(
        [100.0, np.nan, np.nan, 160.0, np.nan, 200.0],
        index=dates,
        name="registrations",
    )

    print("\nOriginal time series:")
    print(sales)

    forward_filled = sales.ffill()

    print("\nForward fill (ffill):")
    print(forward_filled)

    backward_filled = sales.bfill()

    print("\nBackward fill (bfill):")
    print(backward_filled)

    interpolated = sales.interpolate(
        method="time",
        limit_area="inside",
    )

    print("\nTime-based interpolation:")
    print(interpolated)

    assert np.allclose(
        forward_filled.to_numpy(),
        [100, 100, 100, 160, 160, 200],
    )

    assert np.allclose(
        backward_filled.to_numpy(),
        [100, 160, 160, 160, 200, 200],
    )

    expected_time_interpolation = np.array([
        100.0,
        100.0 + 60.0 * (31.0 / 91.0),
        100.0 + 60.0 * (60.0 / 91.0),
        160.0,
        160.0 + 40.0 * (30.0 / 61.0),
        200.0,
    ])

    assert np.allclose(
        interpolated.to_numpy(),
        expected_time_interpolation,
    )

    # Confirm that interpolation does not automatically fill edge gaps.
    edge_series = pd.Series(
        [np.nan, 100.0, np.nan, 140.0, np.nan],
        index=pd.date_range(
            "2024-01-01",
            periods=5,
            freq="MS",
        ),
    )

    edge_interpolated = edge_series.interpolate(
        method="time",
        limit_area="inside",
    )

    assert pd.isna(edge_interpolated.iloc[0])
    assert pd.isna(edge_interpolated.iloc[4])
    expected_edge_interpolation = 100.0 + 40.0 * (29.0 / 60.0)

    assert np.isclose(
        edge_interpolated.iloc[2],
        expected_edge_interpolation,
    )

    print("\nLeading and trailing missing values remain missing.")
    print("Time-series interpolation checks passed.")


def validate_original_data(
    frame: pd.DataFrame,
    original_snapshot: pd.DataFrame,
) -> None:
    """Ensure all demonstrations preserved the original source data."""

    print("\n" + "=" * 72)
    print("7. ORIGINAL DATA INTEGRITY")
    print("=" * 72)

    pd.testing.assert_frame_equal(
        frame,
        original_snapshot,
    )

    print("Original row count: 12")
    print("Original registration missing values: 2")
    print("Original manufacturer missing values: 2")
    print("Original data modified: No")
    print("Original data integrity: PASSED")


def demonstrate_strategy_selection() -> None:
    """Explain how to choose a missing-value strategy."""

    print("\n" + "=" * 72)
    print("8. IMPUTATION STRATEGY SELECTION")
    print("=" * 72)

    print("Mean: Useful for relatively symmetric numerical distributions.")
    print("Median: More robust to extreme numerical values.")
    print("Group median: Useful when meaningful groups have different distributions.")
    print("Mode: Can be useful for categorical values when justified.")
    print("UNKNOWN: Preserves the fact that a category was not recorded.")
    print("Forward fill: Carries the last observed value forward.")
    print("Backward fill: Uses the next observed value.")
    print("Interpolation: Estimates internal gaps using neighbouring observations.")
    print("Dropna: Use only when dropping incomplete records is defensible.")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 04: MISSING VALUES AND IMPUTATION")
    print("=" * 72)

    frame = create_sample_data()

    original_snapshot = frame.copy(deep=True)

    demonstrate_missing_detection(frame)
    demonstrate_dropna(frame)
    demonstrate_numeric_imputation(frame)
    demonstrate_missing_indicators(frame)
    demonstrate_categorical_imputation(frame)
    demonstrate_time_series_imputation()
    demonstrate_strategy_selection()

    validate_original_data(
        frame,
        original_snapshot,
    )

    print("\n" + "=" * 72)
    print("ALL MISSING VALUE AND IMPUTATION CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
