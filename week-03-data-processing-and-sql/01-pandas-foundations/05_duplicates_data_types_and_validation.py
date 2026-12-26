"""
Week 03 - Data Processing and SQL
Lesson 05: Duplicates, Data Types and Data Validation

Demonstrates duplicate detection, duplicate handling strategies,
data type conversion, string normalization, and business validation.

Uses synthetic EV registration data.
The original raw dataset is never modified.
"""

from __future__ import annotations

import pandas as pd


BUSINESS_KEY = ["month", "vehicle_class"]

ALLOWED_VEHICLE_CLASSES = {
    "TWO WHEELER",
    "THREE WHEELER",
    "FOUR WHEELER",
}


def create_raw_data() -> pd.DataFrame:
    """Create a raw dataset containing intentional data-quality issues."""

    data = {
        "month": [
            "2024-01-01",
            "2024-01-01",
            "2024-02-01",
            "2024-02-01",
            "not-a-date",
            "2024-03-01",
            "2024-03-01",
            "2024-01-01",
            "2024-01-01",
            "2024-04-01",
        ],
        "vehicle_class": [
            "TWO WHEELER",
            " three wheeler ",
            "TWO WHEELER",
            "THREE WHEELER",
            "FOUR WHEELER",
            "FOUR WHEELER",
            "OTHER VEHICLE",
            "TWO WHEELER",
            "TWO WHEELER",
            "FOUR WHEELER",
        ],
        "registrations": [
            "120",
            "40",
            "140",
            "not_available",
            "25",
            "-5",
            "18",
            "120",
            "125",
            "170",
        ],
        "manufacturer": [
            "Maker A",
            " Maker B ",
            "Maker A",
            "Maker B",
            "Maker C",
            "",
            "Maker D",
            "Maker A",
            "Maker X",
            "Maker C",
        ],
    }

    return pd.DataFrame(data)


def demonstrate_raw_data_inspection(
    frame: pd.DataFrame,
) -> None:
    """Inspect the original raw dataset and its inferred types."""

    print("\n" + "=" * 72)
    print("1. RAW DATA INSPECTION")
    print("=" * 72)

    print("\nOriginal raw records:")
    print(frame.to_string(index=True))

    print("\nOriginal data types:")
    print(frame.dtypes)

    print("\nOriginal shape:")
    print(frame.shape)

    print("\nNotice:")
    print("- Dates are stored as strings.")
    print("- Registration counts are stored as strings.")
    print("- Some strings contain unwanted whitespace.")
    print("- Some records contain conflicting or duplicated information.")


def demonstrate_exact_duplicates(
    frame: pd.DataFrame,
) -> int:
    """Identify exact duplicate records."""

    print("\n" + "=" * 72)
    print("2. EXACT DUPLICATE DETECTION")
    print("=" * 72)

    duplicate_mask = frame.duplicated(keep=False)

    print("\nDuplicate mask:")
    print(duplicate_mask.to_string())

    exact_duplicate_count = int(
        frame.duplicated().sum()
    )

    print("\nExtra exact duplicate occurrences:")
    print(exact_duplicate_count)

    print("\nAll rows involved in exact duplicates:")
    print(
        frame.loc[duplicate_mask]
        .to_string(index=False)
    )

    assert exact_duplicate_count == 1
    assert int(duplicate_mask.sum()) == 2

    return exact_duplicate_count


def demonstrate_business_key_duplicates(
    normalized: pd.DataFrame,
) -> int:
    """Identify records sharing a business key."""

    print("\n" + "=" * 72)
    print("3. BUSINESS KEY DUPLICATE DETECTION")
    print("=" * 72)

    duplicate_mask = normalized.duplicated(
        subset=BUSINESS_KEY,
        keep=False,
    )

    print("\nBusiness key:")
    print(BUSINESS_KEY)

    print("\nRows involved in duplicate business keys:")
    print(int(duplicate_mask.sum()))

    print("\nDuplicate business-key records:")
    print(
        normalized.loc[duplicate_mask]
        .sort_values(BUSINESS_KEY)
        .to_string(index=False)
    )

    extra_occurrences = int(
        normalized.duplicated(
            subset=BUSINESS_KEY,
        ).sum()
    )

    print("\nExtra duplicate business-key occurrences:")
    print(extra_occurrences)

    assert int(duplicate_mask.sum()) == 3
    assert extra_occurrences == 2

    return int(duplicate_mask.sum())


def demonstrate_duplicate_handling(
    normalized: pd.DataFrame,
) -> None:
    """Compare duplicate removal strategies using separate copies."""

    print("\n" + "=" * 72)
    print("4. DUPLICATE HANDLING STRATEGIES")
    print("=" * 72)

    print("\nOriginal normalized row count:")
    print(len(normalized))

    exact_deduplicated = normalized.drop_duplicates()

    print("\nAfter removing exact duplicates:")
    print(len(exact_deduplicated))

    keep_first = exact_deduplicated.drop_duplicates(
        subset=BUSINESS_KEY,
        keep="first",
    )

    print("\nBusiness-key deduplication - keep first:")
    print(len(keep_first))

    keep_last = exact_deduplicated.drop_duplicates(
        subset=BUSINESS_KEY,
        keep="last",
    )

    print("\nBusiness-key deduplication - keep last:")
    print(len(keep_last))

    remove_all_duplicate_keys = exact_deduplicated.drop_duplicates(
        subset=BUSINESS_KEY,
        keep=False,
    )

    print("\nRemove all rows with duplicated business keys:")
    print(len(remove_all_duplicate_keys))

    print("\nConflicting business-key records:")
    print(
        exact_deduplicated.loc[
            exact_deduplicated.duplicated(
                subset=BUSINESS_KEY,
                keep=False,
            )
        ].to_string(index=False)
    )

    assert len(exact_deduplicated) == 9
    assert len(keep_first) == 8
    assert len(keep_last) == 8
    assert len(remove_all_duplicate_keys) == 7

    print("\nAll duplicate handling checks passed.")
    print("No removal strategy was applied to the original dataset.")


def demonstrate_string_normalization(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize whitespace and text formatting."""

    print("\n" + "=" * 72)
    print("5. STRING NORMALIZATION")
    print("=" * 72)

    normalized = frame.copy()

    normalized["vehicle_class"] = (
        normalized["vehicle_class"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    normalized["manufacturer"] = (
        normalized["manufacturer"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    print("\nNormalized vehicle categories:")
    print(
        normalized["vehicle_class"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nNormalized manufacturers:")
    print(
        normalized["manufacturer"]
        .value_counts(dropna=False)
        .to_string()
    )

    assert normalized.loc[1, "vehicle_class"] == "THREE WHEELER"
    assert normalized.loc[1, "manufacturer"] == "Maker B"
    assert pd.isna(normalized.loc[5, "manufacturer"])

    return normalized


def demonstrate_numeric_conversion(
    normalized: pd.DataFrame,
) -> None:
    """Convert numeric strings into numeric data types."""

    print("\n" + "=" * 72)
    print("6. NUMERIC DATA TYPE CONVERSION")
    print("=" * 72)

    result = normalized.copy()

    result["registrations"] = pd.to_numeric(
        result["registrations"],
        errors="coerce",
    )

    print("\nConverted registration values:")
    print(result["registrations"].to_string(index=False))

    print("\nConverted data type:")
    print(result["registrations"].dtype)

    invalid_numeric = result["registrations"].isna()

    print("\nInvalid numeric values:")
    print(int(invalid_numeric.sum()))

    print("\nRecords with invalid numeric values:")
    print(
        result.loc[invalid_numeric]
        .to_string(index=False)
    )

    negative_values = result["registrations"] < 0

    print("\nNegative registration count:")
    print(int(negative_values.sum()))

    assert pd.api.types.is_numeric_dtype(
        result["registrations"]
    )

    assert int(invalid_numeric.sum()) == 1
    assert int(negative_values.sum()) == 1

    return result


def demonstrate_date_conversion(
    normalized: pd.DataFrame,
) -> pd.DataFrame:
    """Convert dates and identify invalid date records."""

    print("\n" + "=" * 72)
    print("7. DATE TYPE CONVERSION")
    print("=" * 72)

    result = normalized.copy()

    result["month"] = pd.to_datetime(
        result["month"],
        format="%Y-%m-%d",
        errors="coerce",
    )

    print("\nConverted dates:")
    print(result["month"].to_string(index=False))

    print("\nDate data type:")
    print(result["month"].dtype)

    invalid_dates = result["month"].isna()

    print("\nInvalid date count:")
    print(int(invalid_dates.sum()))

    print("\nRecords containing invalid dates:")
    print(
        result.loc[invalid_dates]
        .to_string(index=False)
    )

    assert pd.api.types.is_datetime64_any_dtype(
        result["month"]
    )

    assert int(invalid_dates.sum()) == 1

    return result


def demonstrate_category_validation(
    normalized: pd.DataFrame,
) -> None:
    """Validate vehicle categories against an allowed-value list."""

    print("\n" + "=" * 72)
    print("8. CATEGORY VALIDATION")
    print("=" * 72)

    valid_mask = normalized["vehicle_class"].isin(
        ALLOWED_VEHICLE_CLASSES
    )

    invalid_mask = ~valid_mask

    print("\nAllowed categories:")
    print(sorted(ALLOWED_VEHICLE_CLASSES))

    print("\nValid category records:")
    print(int(valid_mask.sum()))

    print("\nInvalid category records:")
    print(int(invalid_mask.sum()))

    if invalid_mask.any():
        print("\nUnexpected categories:")
        print(
            normalized.loc[
                invalid_mask,
                ["vehicle_class", "registrations"],
            ].to_string(index=False)
        )

    assert int(invalid_mask.sum()) == 1

    print("\nCategory validation completed.")


def validate_final_profile(
    original: pd.DataFrame,
    snapshot: pd.DataFrame,
    normalized: pd.DataFrame,
    numeric_frame: pd.DataFrame,
    date_frame: pd.DataFrame,
    exact_duplicate_count: int,
    business_duplicate_rows: int,
) -> None:
    """Verify all expected findings and preserve the original dataset."""

    print("\n" + "=" * 72)
    print("9. FINAL DATA QUALITY VALIDATION")
    print("=" * 72)

    pd.testing.assert_frame_equal(
        original,
        snapshot,
    )

    assert len(original) == 10
    assert exact_duplicate_count == 1
    assert business_duplicate_rows == 3

    assert normalized["manufacturer"].isna().sum() == 1

    assert numeric_frame["registrations"].isna().sum() == 1
    assert (numeric_frame["registrations"] < 0).sum() == 1

    assert date_frame["month"].isna().sum() == 1

    print("Original dataset row count: 10")
    print("Exact duplicate occurrences: 1")
    print("Duplicate business-key rows: 3")
    print("Missing manufacturer after normalization: 1")
    print("Invalid numeric values: 1")
    print("Negative registrations: 1")
    print("Invalid dates: 1")
    print("Unexpected vehicle categories: 1")
    print("Original dataset modified: No")
    print("Original data integrity: PASSED")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 05: DUPLICATES, DATA TYPES AND VALIDATION")
    print("=" * 72)

    original = create_raw_data()
    snapshot = original.copy(deep=True)

    demonstrate_raw_data_inspection(original)

    exact_duplicate_count = demonstrate_exact_duplicates(
        original
    )

    normalized = demonstrate_string_normalization(
        original
    )

    business_duplicate_rows = (
        demonstrate_business_key_duplicates(normalized)
    )

    demonstrate_duplicate_handling(normalized)

    numeric_frame = demonstrate_numeric_conversion(
        normalized
    )

    date_frame = demonstrate_date_conversion(
        normalized
    )

    demonstrate_category_validation(normalized)

    validate_final_profile(
        original,
        snapshot,
        normalized,
        numeric_frame,
        date_frame,
        exact_duplicate_count,
        business_duplicate_rows,
    )

    print("\n" + "=" * 72)
    print("ALL DUPLICATE, DATA TYPE AND VALIDATION CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
