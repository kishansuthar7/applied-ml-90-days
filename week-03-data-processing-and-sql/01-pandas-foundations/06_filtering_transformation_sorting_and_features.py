"""
Week 03 - Data Processing and SQL
Lesson 06: Filtering, Transformation, Sorting and Feature Creation

Uses synthetic EV registration data.
The original DataFrame is never modified.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


VEHICLE_CODES = {
    "TWO WHEELER": "2W",
    "THREE WHEELER": "3W",
    "FOUR WHEELER": "4W",
}


def create_sample_data() -> pd.DataFrame:
    """Create a synthetic monthly EV registration dataset."""

    data = {
        "month": [
            "2024-01-01", "2024-01-01", "2024-01-01",
            "2024-02-01", "2024-02-01", "2024-02-01",
            "2024-03-01", "2024-03-01", "2024-03-01",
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
        ],
        "registrations": [
            120, 40, 25,
            140, 45, 32,
            155, 50, 38,
        ],
        "manufacturer": [
            "Maker A", "Maker B", "Maker C",
            "Maker A", "Maker B", "Maker C",
            "Maker A", "Maker B", "Maker C",
        ],
    }

    frame = pd.DataFrame(data)

    frame["month"] = pd.to_datetime(
        frame["month"],
        format="%Y-%m-%d",
        errors="raise",
    )

    return frame


def demonstrate_column_selection(frame: pd.DataFrame) -> None:
    """Demonstrate selecting, renaming and reordering columns."""

    print("\n" + "=" * 72)
    print("1. COLUMN SELECTION AND RENAMING")
    print("=" * 72)

    print("\nOriginal columns:")
    print(frame.columns.tolist())

    single_column = frame["registrations"]

    print("\nSelect a single column:")
    print(single_column.to_string(index=False))

    multiple_columns = frame[
        ["month", "vehicle_class", "registrations"]
    ]

    print("\nSelect multiple columns:")
    print(multiple_columns.to_string(index=False))

    selected_with_loc = frame.loc[
        :,
        ["manufacturer", "registrations"],
    ]

    print("\nSelect columns using .loc:")
    print(selected_with_loc.to_string(index=False))

    renamed = frame.rename(
        columns={
            "registrations": "registration_count",
            "vehicle_class": "vehicle_category",
        }
    )

    print("\nRenamed columns:")
    print(renamed.columns.tolist())

    reordered = frame[
        [
            "month",
            "manufacturer",
            "registrations",
            "vehicle_class",
        ]
    ]

    print("\nReordered columns:")
    print(reordered.columns.tolist())

    assert isinstance(single_column, pd.Series)
    assert isinstance(multiple_columns, pd.DataFrame)
    assert "registration_count" in renamed.columns
    assert reordered.columns.tolist() == [
        "month",
        "manufacturer",
        "registrations",
        "vehicle_class",
    ]


def demonstrate_conditional_filtering(
    frame: pd.DataFrame,
) -> None:
    """Demonstrate boolean masks and multiple filtering conditions."""

    print("\n" + "=" * 72)
    print("2. CONDITIONAL ROW FILTERING")
    print("=" * 72)

    print("\nRegistrations greater than or equal to 100:")

    high_volume = frame.loc[
        frame["registrations"] >= 100
    ]

    print(high_volume.to_string(index=False))

    print("\nTwo-wheelers only:")

    two_wheelers = frame.loc[
        frame["vehicle_class"] == "TWO WHEELER"
    ]

    print(two_wheelers.to_string(index=False))

    print("\nTwo-wheelers with registrations >= 140:")

    combined_filter = frame.loc[
        (frame["vehicle_class"] == "TWO WHEELER")
        & (frame["registrations"] >= 140)
    ]

    print(combined_filter.to_string(index=False))

    print("\nTwo-wheelers or three-wheelers:")

    selected_classes = frame.loc[
        frame["vehicle_class"].isin(
            ["TWO WHEELER", "THREE WHEELER"]
        )
    ]

    print(selected_classes.to_string(index=False))

    print("\nRecords excluding four-wheelers:")

    excluded_four_wheelers = frame.loc[
        ~frame["vehicle_class"].eq("FOUR WHEELER")
    ]

    print(excluded_four_wheelers.to_string(index=False))

    assert len(high_volume) == 3
    assert len(two_wheelers) == 3
    assert len(combined_filter) == 2
    assert len(selected_classes) == 6
    assert len(excluded_four_wheelers) == 6


def demonstrate_query_method(
    frame: pd.DataFrame,
) -> None:
    """Demonstrate DataFrame.query with external variables."""

    print("\n" + "=" * 72)
    print("3. QUERY METHOD")
    print("=" * 72)

    threshold = 100

    filtered = frame.query(
        "registrations >= @threshold"
    )

    print(f"\nQuery: registrations >= {threshold}")
    print(filtered.to_string(index=False))

    selected_class = "TWO WHEELER"

    class_filtered = frame.query(
        "vehicle_class == @selected_class"
    )

    print(f"\nQuery: vehicle_class == {selected_class}")
    print(class_filtered.to_string(index=False))

    assert len(filtered) == 3
    assert len(class_filtered) == 3


def demonstrate_sorting(
    frame: pd.DataFrame,
) -> None:
    """Demonstrate ascending, descending and multi-column sorting."""

    print("\n" + "=" * 72)
    print("4. SORTING DATA")
    print("=" * 72)

    ascending = frame.sort_values(
        by="registrations",
        ascending=True,
    )

    print("\nRegistrations sorted in ascending order:")
    print(ascending.to_string(index=False))

    descending = frame.sort_values(
        by="registrations",
        ascending=False,
    )

    print("\nRegistrations sorted in descending order:")
    print(descending.to_string(index=False))

    top_three = frame.nlargest(
        3,
        columns="registrations",
    )

    print("\nTop three registration records:")
    print(top_three.to_string(index=False))

    multi_sorted = frame.sort_values(
        by=["month", "registrations"],
        ascending=[True, False],
        ignore_index=True,
    )

    print("\nSort by month ascending and registrations descending:")
    print(multi_sorted.to_string(index=False))

    assert ascending["registrations"].tolist() == [
        25, 32, 38, 40, 45, 50, 120, 140, 155
    ]

    assert descending["registrations"].tolist() == [
        155, 140, 120, 50, 45, 40, 38, 32, 25
    ]

    assert top_three["registrations"].tolist() == [
        155, 140, 120
    ]


def demonstrate_vectorized_transformation(
    frame: pd.DataFrame,
) -> None:
    """Create transformed columns using vectorized Pandas operations."""

    print("\n" + "=" * 72)
    print("5. VECTORIZED COLUMN TRANSFORMATION")
    print("=" * 72)

    transformed = frame.assign(
        registrations_thousands=(
            frame["registrations"] / 1000
        ).round(3),
        vehicle_class_upper=(
            frame["vehicle_class"]
            .str.strip()
            .str.upper()
        ),
    )

    print("\nDataFrame with transformed columns:")
    print(transformed.to_string(index=False))

    print("\nOriginal registration values:")
    print(frame["registrations"].tolist())

    print("\nRegistration values in thousands:")
    print(transformed["registrations_thousands"].tolist())

    assert transformed["registrations_thousands"].tolist() == [
        0.120, 0.040, 0.025,
        0.140, 0.045, 0.032,
        0.155, 0.050, 0.038,
    ]

    assert transformed["vehicle_class_upper"].equals(
        frame["vehicle_class"]
    )


def demonstrate_feature_creation(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Create date, category and volume features."""

    print("\n" + "=" * 72)
    print("6. FEATURE CREATION")
    print("=" * 72)

    features = frame.assign(
        year=frame["month"].dt.year,
        month_number=frame["month"].dt.month,
        quarter=frame["month"].dt.quarter,
        vehicle_code=frame["vehicle_class"].map(
            VEHICLE_CODES
        ),
        volume_band=np.where(
            frame["registrations"] >= 100,
            "HIGH",
            "STANDARD",
        ),
    )

    print("\nFeature-engineered DataFrame:")
    print(features.to_string(index=False))

    print("\nYear values:")
    print(features["year"].unique().tolist())

    print("\nMonth values:")
    print(features["month_number"].tolist())

    print("\nQuarter values:")
    print(features["quarter"].unique().tolist())

    print("\nVehicle code frequencies:")
    print(features["vehicle_code"].value_counts().to_string())

    print("\nVolume band frequencies:")
    print(features["volume_band"].value_counts().to_string())

    assert features["year"].unique().tolist() == [2024]

    assert features["month_number"].tolist() == [
        1, 1, 1, 2, 2, 2, 3, 3, 3
    ]

    assert features["quarter"].unique().tolist() == [1]

    assert features["vehicle_code"].tolist() == [
        "2W", "3W", "4W",
        "2W", "3W", "4W",
        "2W", "3W", "4W",
    ]

    assert features["volume_band"].value_counts().to_dict() == {
        "STANDARD": 6,
        "HIGH": 3,
    }

    return features


def demonstrate_business_filtering(
    features: pd.DataFrame,
) -> None:
    """Apply multiple filters to a feature-engineered DataFrame."""

    print("\n" + "=" * 72)
    print("7. BUSINESS-ORIENTED FILTERING")
    print("=" * 72)

    high_volume_two_wheelers = features.loc[
        (features["vehicle_class"] == "TWO WHEELER")
        & (features["volume_band"] == "HIGH"),
        [
            "month",
            "vehicle_class",
            "registrations",
            "manufacturer",
            "volume_band",
        ],
    ]

    print("\nHigh-volume two-wheeler registrations:")
    print(
        high_volume_two_wheelers.to_string(index=False)
    )

    print("\nTotal high-volume two-wheeler registrations:")
    print(
        high_volume_two_wheelers["registrations"].sum()
    )

    assert len(high_volume_two_wheelers) == 3
    assert high_volume_two_wheelers["registrations"].sum() == 415


def validate_results(
    original: pd.DataFrame,
    snapshot: pd.DataFrame,
    features: pd.DataFrame,
) -> None:
    """Verify feature creation and original dataset integrity."""

    print("\n" + "=" * 72)
    print("8. FINAL VALIDATION")
    print("=" * 72)

    pd.testing.assert_frame_equal(
        original,
        snapshot,
    )

    assert original.shape == (9, 4)
    assert original["registrations"].sum() == 645
    assert len(features) == 9



    assert features["vehicle_code"].notna().all()
    assert features["year"].notna().all()
    assert features["month_number"].between(1, 12).all()

    print("Original dataset rows: 9")
    print("Original total registrations: 645")
    print("Engineered dataset rows: 9")
    print("New feature columns: 5")
    print("Missing engineered values: 0")
    print("Original dataset modified: No")
    print("Original data integrity: PASSED")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 06: FILTERING, TRANSFORMATION, SORTING AND FEATURES")
    print("=" * 72)

    frame = create_sample_data()
    snapshot = frame.copy(deep=True)

    print("\nOriginal dataset:")
    print(frame.to_string(index=False))

    demonstrate_column_selection(frame)
    demonstrate_conditional_filtering(frame)
    demonstrate_query_method(frame)
    demonstrate_sorting(frame)
    demonstrate_vectorized_transformation(frame)

    features = demonstrate_feature_creation(frame)

    demonstrate_business_filtering(features)

    validate_results(
        frame,
        snapshot,
        features,
    )

    print("\n" + "=" * 72)
    print("ALL FILTERING, TRANSFORMATION, SORTING AND FEATURE CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
