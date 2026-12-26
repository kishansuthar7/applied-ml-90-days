"""
Week 03 - Data Processing and SQL
Lesson 03: Data Inspection and Data Quality Profiling

Uses a synthetic EV registration dataset containing intentional
quality issues. This lesson profiles data without modifying it.
"""

from __future__ import annotations

import pandas as pd


ALLOWED_VEHICLE_CLASSES = {
    "TWO WHEELER",
    "THREE WHEELER",
    "FOUR WHEELER",
}

BUSINESS_KEY = ["month", "vehicle_class"]


def create_sample_data() -> pd.DataFrame:
    """Create a synthetic dataset containing known quality issues."""

    data = {
        "month": [
            "2024-01-01",
            "2024-01-01",
            "2024-01-01",
            "2024-02-01",
            "2024-02-01",
            "2024-02-01",
            "2024-03-01",
            "2024-03-01",
            "2024-03-01",
            "2024-04-01",
            "2024-04-01",
            "2024-04-01",
            "2024-01-01",
        ],
        "vehicle_class": [
            "TWO WHEELER",
            "THREE WHEELER",
            "FOUR WHEELER",
            "TWO WHEELER",
            "THREE WHEELER",
            "FOUR WHEELER",
            "TWO WHEELER",
            "THREE WHEELER",
            "FOUR WHEELER",
            "TWO WHEELER",
            "THREE WHEELER",
            "OTHER VEHICLE",
            "TWO WHEELER",
        ],
        "registrations": [
            120,
            40,
            25,
            140,
            48,
            32,
            155,
            None,
            -5,
            170,
            55,
            18,
            120,
        ],
        "manufacturer": [
            "Maker A",
            "Maker B",
            "Maker C",
            "Maker A",
            "Maker B",
            "Maker C",
            "Maker A",
            "Maker B",
            "Maker C",
            "Maker A",
            None,
            "Maker D",
            "Maker A",
        ],
    }

    return pd.DataFrame(data)


def inspect_structure(frame: pd.DataFrame) -> None:
    """Inspect the dimensions, columns, types and memory usage."""

    print("\n" + "=" * 72)
    print("1. DATASET STRUCTURE")
    print("=" * 72)

    print("\nFirst five records:")
    print(frame.head().to_string(index=False))

    print("\nLast five records:")
    print(frame.tail().to_string(index=False))

    print("\nDataset shape (rows, columns):")
    print(frame.shape)

    print("\nColumn names:")
    print(frame.columns.tolist())

    print("\nData types:")
    print(frame.dtypes)

    print("\nDataFrame information:")
    frame.info(memory_usage="deep")

    memory_bytes = frame.memory_usage(deep=True).sum()

    print("\nMemory usage:")
    print(f"{memory_bytes:,} bytes")
    print(f"{memory_bytes / 1024:.2f} KB")


def profile_missing_values(frame: pd.DataFrame) -> pd.Series:
    """Calculate missing-value counts and percentages."""

    print("\n" + "=" * 72)
    print("2. MISSING VALUE PROFILING")
    print("=" * 72)

    missing_counts = frame.isna().sum()

    missing_profile = pd.DataFrame({
        "missing_count": missing_counts,
        "missing_percentage": (
            missing_counts / len(frame) * 100
        ).round(2),
    })

    print("\nMissing values by column:")
    print(missing_profile.to_string())

    print("\nTotal missing cells:")
    print(int(missing_counts.sum()))

    return missing_counts


def profile_duplicates(frame: pd.DataFrame) -> tuple[int, int, int]:
    """Distinguish exact duplicates from duplicate business keys."""

    print("\n" + "=" * 72)
    print("3. DUPLICATE RECORD PROFILING")
    print("=" * 72)

    exact_duplicates = int(frame.duplicated().sum())

    print("\nExact duplicate rows:")
    print(exact_duplicates)

    duplicate_key_mask = frame.duplicated(
        subset=BUSINESS_KEY,
        keep=False,
    )

    duplicate_key_rows = int(duplicate_key_mask.sum())

    extra_duplicate_keys = int(
        frame.duplicated(subset=BUSINESS_KEY).sum()
    )

    print("\nBusiness key:")
    print(BUSINESS_KEY)

    print("\nRows involved in duplicate business keys:")
    print(duplicate_key_rows)

    print("\nExtra duplicate business-key occurrences:")
    print(extra_duplicate_keys)

    if duplicate_key_rows:
        print("\nRecords sharing a business key:")
        print(
            frame.loc[duplicate_key_mask]
            .sort_values(BUSINESS_KEY)
            .to_string(index=False)
        )

    return (
        exact_duplicates,
        duplicate_key_rows,
        extra_duplicate_keys,
    )


def profile_numeric_columns(frame: pd.DataFrame) -> None:
    """Inspect numeric distributions and descriptive statistics."""

    print("\n" + "=" * 72)
    print("4. NUMERICAL DATA PROFILING")
    print("=" * 72)

    numeric_columns = frame.select_dtypes(
        include="number"
    ).columns.tolist()

    print("\nNumeric columns:")
    print(numeric_columns)

    print("\nDescriptive statistics:")
    print(frame[numeric_columns].describe().to_string())

    registrations = frame["registrations"]

    print("\nAdditional registration statistics:")
    print(f"Count: {registrations.count()}")
    print(f"Sum: {registrations.sum()}")
    print(f"Mean: {registrations.mean():.2f}")
    print(f"Median: {registrations.median():.2f}")
    print(f"Minimum: {registrations.min()}")
    print(f"Maximum: {registrations.max()}")


def profile_categorical_columns(frame: pd.DataFrame) -> None:
    """Inspect categories, unique values and frequencies."""

    print("\n" + "=" * 72)
    print("5. CATEGORICAL DATA PROFILING")
    print("=" * 72)

    categorical_columns = [
        "vehicle_class",
        "manufacturer",
    ]

    for column in categorical_columns:

        print(f"\nColumn: {column}")

        print("Unique non-missing values:")
        print(frame[column].nunique())

        print("Value frequencies:")
        print(
            frame[column]
            .value_counts(dropna=False)
            .to_string()
        )


def profile_dates(frame: pd.DataFrame) -> int:
    """Inspect dates without modifying the source column."""

    print("\n" + "=" * 72)
    print("6. DATE PROFILING")
    print("=" * 72)

    parsed_month = pd.to_datetime(
        frame["month"],
        format="%Y-%m-%d",
        errors="coerce",
    )

    invalid_dates = int(parsed_month.isna().sum())

    print("\nOriginal month dtype:")
    print(frame["month"].dtype)

    print("\nParsed date range:")
    print(f"Minimum: {parsed_month.min()}")
    print(f"Maximum: {parsed_month.max()}")

    print("\nInvalid dates:")
    print(invalid_dates)

    print("\nUnique calendar months:")
    print(parsed_month.nunique())

    return invalid_dates


def detect_business_rule_violations(
    frame: pd.DataFrame,
) -> tuple[int, int]:
    """Detect negative registrations and unexpected categories."""

    print("\n" + "=" * 72)
    print("7. BUSINESS RULE VALIDATION")
    print("=" * 72)

    negative_mask = frame["registrations"] < 0
    negative_count = int(negative_mask.sum())

    print("\nNegative registration records:")
    print(negative_count)

    if negative_count:
        print(
            frame.loc[
                negative_mask
            ].to_string(index=False)
        )

    unexpected_mask = ~frame["vehicle_class"].isin(
        ALLOWED_VEHICLE_CLASSES
    )

    unexpected_count = int(unexpected_mask.sum())

    print("\nUnexpected vehicle categories:")
    print(unexpected_count)

    if unexpected_count:
        print(
            frame.loc[
                unexpected_mask
            ].to_string(index=False)
        )

    return negative_count, unexpected_count


def validate_profile(
    frame: pd.DataFrame,
    missing_counts: pd.Series,
    duplicate_results: tuple[int, int, int],
    invalid_dates: int,
    business_violations: tuple[int, int],
    original_snapshot: pd.DataFrame,
) -> None:
    """Verify the expected findings without cleaning the dataset."""

    print("\n" + "=" * 72)
    print("8. PROFILE VALIDATION")
    print("=" * 72)

    exact_duplicates, duplicate_key_rows, extra_duplicate_keys = (
        duplicate_results
    )

    negative_count, unexpected_count = business_violations

    assert frame.shape == (13, 4)

    assert int(missing_counts.sum()) == 2
    assert int(missing_counts["registrations"]) == 1
    assert int(missing_counts["manufacturer"]) == 1

    assert exact_duplicates == 1
    assert duplicate_key_rows == 2
    assert extra_duplicate_keys == 1

    assert invalid_dates == 0

    assert negative_count == 1
    assert unexpected_count == 1

    assert frame["registrations"].sum() == 918
    assert frame["registrations"].count() == 12

    # Profiling must not modify or remove any original records.
    pd.testing.assert_frame_equal(
        frame,
        original_snapshot,
    )

    print("Dataset dimensions: passed")
    print("Missing registration count: 1")
    print("Missing manufacturer count: 1")
    print("Exact duplicate count: 1")
    print("Duplicate business-key rows: 2")
    print("Invalid date count: 0")
    print("Negative registration count: 1")
    print("Unexpected vehicle category count: 1")
    print("Original dataset integrity: preserved")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 03: DATA INSPECTION AND QUALITY PROFILING")
    print("=" * 72)

    frame = create_sample_data()

    # Take a snapshot to verify that inspection does not modify the data.
    original_snapshot = frame.copy(deep=True)

    inspect_structure(frame)

    missing_counts = profile_missing_values(frame)

    duplicate_results = profile_duplicates(frame)

    profile_numeric_columns(frame)

    profile_categorical_columns(frame)

    invalid_dates = profile_dates(frame)

    business_violations = detect_business_rule_violations(
        frame
    )

    validate_profile(
        frame,
        missing_counts,
        duplicate_results,
        invalid_dates,
        business_violations,
        original_snapshot,
    )

    print("\n" + "=" * 72)
    print("ALL DATA INSPECTION AND QUALITY PROFILING CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
