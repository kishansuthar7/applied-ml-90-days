"""
Week 03 - Data Processing and SQL
Lesson 07: GroupBy, Aggregation, Merge and Concatenation

Uses synthetic EV registration data.
The original DataFrame is never modified.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def create_sample_data() -> pd.DataFrame:
    """Create synthetic monthly EV registration records."""

    data = {
        "month": [
            "2024-01-01", "2024-01-01", "2024-01-01",
            "2024-02-01", "2024-02-01", "2024-02-01",
            "2024-03-01", "2024-03-01", "2024-03-01",
        ],
        "vehicle_class": [
            "TWO WHEELER", "THREE WHEELER", "FOUR WHEELER",
            "TWO WHEELER", "THREE WHEELER", "FOUR WHEELER",
            "TWO WHEELER", "THREE WHEELER", "FOUR WHEELER",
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
    frame["month"] = pd.to_datetime(frame["month"])

    return frame


def demonstrate_single_groupby(frame: pd.DataFrame) -> None:
    """Group records by one categorical column."""

    print("\n" + "=" * 72)
    print("1. SINGLE-COLUMN GROUPBY")
    print("=" * 72)

    class_totals = (
        frame.groupby("vehicle_class")["registrations"]
        .sum()
        .sort_values(ascending=False)
    )

    print("\nTotal registrations by vehicle class:")
    print(class_totals)

    print("\nNumber of records in each vehicle class:")
    print(frame.groupby("vehicle_class").size())

    print("\nAverage registrations by vehicle class:")
    print(
        frame.groupby("vehicle_class")["registrations"].mean()
    )

    expected_totals = {
        "TWO WHEELER": 415,
        "THREE WHEELER": 135,
        "FOUR WHEELER": 95,
    }

    assert class_totals.to_dict() == expected_totals


def demonstrate_multiple_groupby(
    frame: pd.DataFrame,
) -> None:
    """Group records using multiple columns."""

    print("\n" + "=" * 72)
    print("2. MULTIPLE-COLUMN GROUPBY")
    print("=" * 72)

    monthly_class_totals = (
        frame.groupby(
            ["month", "vehicle_class"],
            as_index=False,
        )
        .agg(
            total_registrations=("registrations", "sum"),
            record_count=("registrations", "size"),
        )
    )

    print("\nRegistrations by month and vehicle class:")
    print(monthly_class_totals.to_string(index=False))

    monthly_totals = (
        frame.groupby("month")["registrations"].sum()
    )

    print("\nTotal registrations by month:")
    print(monthly_totals)

    expected_monthly_totals = [185, 217, 243]

    assert monthly_totals.tolist() == expected_monthly_totals
    assert monthly_class_totals.shape == (9, 4)


def demonstrate_named_aggregation(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate multiple summary statistics in one aggregation."""

    print("\n" + "=" * 72)
    print("3. AGGREGATION USING AGG")
    print("=" * 72)

    manufacturer_summary = (
        frame.groupby("manufacturer", as_index=False)
        .agg(
            total_registrations=("registrations", "sum"),
            average_registrations=("registrations", "mean"),
            minimum_registrations=("registrations", "min"),
            maximum_registrations=("registrations", "max"),
            record_count=("registrations", "count"),
        )
    )

    print("\nManufacturer performance summary:")
    print(manufacturer_summary.to_string(index=False))

    expected_totals = {
        "Maker A": 415,
        "Maker B": 135,
        "Maker C": 95,
    }

    actual_totals = manufacturer_summary.set_index(
        "manufacturer"
    )["total_registrations"].to_dict()

    assert actual_totals == expected_totals
    assert manufacturer_summary["record_count"].eq(3).all()

    maker_a_mean = manufacturer_summary.loc[
        manufacturer_summary["manufacturer"] == "Maker A",
        "average_registrations",
    ].iloc[0]

    assert np.isclose(maker_a_mean, 415 / 3)

    return manufacturer_summary


def demonstrate_transform_and_filter(
    frame: pd.DataFrame,
) -> None:
    """Use transform and filter to perform group-level operations."""

    print("\n" + "=" * 72)
    print("4. GROUPBY TRANSFORM AND FILTER")
    print("=" * 72)

    enriched = frame.copy()

    enriched["monthly_total"] = (
        enriched.groupby("month")["registrations"]
        .transform("sum")
    )

    enriched["monthly_contribution_pct"] = (
        enriched["registrations"]
        / enriched["monthly_total"]
        * 100
    )

    print("\nOriginal records with monthly group features:")
    print(enriched.to_string(index=False))

    contribution_totals = (
        enriched.groupby("month")["monthly_contribution_pct"].sum()
    )

    print("\nContribution percentages by month:")
    print(contribution_totals)

    assert np.allclose(contribution_totals.to_numpy(), 100.0)

    high_volume_classes = (
        frame.groupby("vehicle_class")
        .filter(
            lambda group: group["registrations"].sum() > 100
        )
    )

    print("\nClasses with total registrations greater than 100:")
    print(high_volume_classes.to_string(index=False))

    assert high_volume_classes["vehicle_class"].nunique() == 2
    assert len(high_volume_classes) == 6


def demonstrate_merge(
    frame: pd.DataFrame,
) -> None:
    """Demonstrate left and inner joins using lookup tables."""

    print("\n" + "=" * 72)
    print("5. MERGE AND RELATIONAL JOINS")
    print("=" * 72)

    manufacturer_dimension = pd.DataFrame({
        "manufacturer": ["Maker A", "Maker B", "Maker C"],
        "manufacturer_origin": ["India", "India", "India"],
        "product_focus": [
            "Electric two-wheelers",
            "Electric three-wheelers",
            "Electric four-wheelers",
        ],
    })

    print("\nManufacturer dimension:")
    print(manufacturer_dimension.to_string(index=False))

    left_join = frame.merge(
        manufacturer_dimension,
        on="manufacturer",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    print("\nLeft join result:")
    print(left_join.to_string(index=False))

    print("\nJoin indicator counts:")
    print(left_join["_merge"].value_counts())

    assert len(left_join) == len(frame)
    assert left_join["_merge"].eq("both").all()
    assert left_join["manufacturer_origin"].notna().all()

    inner_join = frame.merge(
        manufacturer_dimension,
        on="manufacturer",
        how="inner",
        validate="many_to_one",
    )

    print("\nInner join result:")
    print(inner_join.to_string(index=False))

    assert len(inner_join) == 9

    # Aggregate by vehicle class and merge a class lookup table.
    class_totals = (
        frame.groupby("vehicle_class", as_index=False)
        .agg(
            total_registrations=("registrations", "sum")
        )
    )

    vehicle_dimension = pd.DataFrame({
        "vehicle_class": [
            "TWO WHEELER",
            "THREE WHEELER",
            "FOUR WHEELER",
        ],
        "vehicle_code": ["2W", "3W", "4W"],
        "market_segment": [
            "Personal Mobility",
            "Commercial Mobility",
            "Passenger Mobility",
        ],
    })

    class_merged = class_totals.merge(
        vehicle_dimension,
        on="vehicle_class",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    print("\nVehicle-class aggregate joined with dimension:")
    print(class_merged.to_string(index=False))

    assert len(class_merged) == 3
    assert class_merged["_merge"].eq("both").all()

    print("\nAll merge checks passed.")


def demonstrate_row_concatenation(
    frame: pd.DataFrame,
) -> None:
    """Combine DataFrame batches vertically."""

    print("\n" + "=" * 72)
    print("6. ROW-WISE CONCATENATION")
    print("=" * 72)

    first_batch = frame.loc[
        frame["month"] < pd.Timestamp("2024-03-01")
    ]

    second_batch = frame.loc[
        frame["month"] >= pd.Timestamp("2024-03-01")
    ]

    print("\nFirst batch rows:", len(first_batch))
    print("Second batch rows:", len(second_batch))

    combined = pd.concat(
        [first_batch, second_batch],
        axis=0,
        ignore_index=True,
    )

    print("\nRecombined dataset:")
    print(combined.to_string(index=False))

    pd.testing.assert_frame_equal(
        combined,
        frame.reset_index(drop=True),
    )

    april_batch = pd.DataFrame({
        "month": pd.to_datetime([
            "2024-04-01",
            "2024-04-01",
            "2024-04-01",
        ]),
        "vehicle_class": [
            "TWO WHEELER",
            "THREE WHEELER",
            "FOUR WHEELER",
        ],
        "registrations": [170, 55, 41],
        "manufacturer": [
            "Maker A",
            "Maker B",
            "Maker C",
        ],
    })

    expanded = pd.concat(
        [combined, april_batch],
        axis=0,
        ignore_index=True,
    )

    print("\nDataset after appending April records:")
    print(expanded.to_string(index=False))

    print("\nExpanded row count:", len(expanded))
    print("Expanded total registrations:", expanded["registrations"].sum())

    assert len(combined) == 9
    assert len(expanded) == 12
    assert expanded["registrations"].sum() == 911


def demonstrate_column_concatenation(
    frame: pd.DataFrame,
) -> None:
    """Combine columns horizontally using index alignment."""

    print("\n" + "=" * 72)
    print("7. COLUMN-WISE CONCATENATION")
    print("=" * 72)

    identifiers = frame[
        ["month", "vehicle_class"]
    ]

    measures = frame[
        ["registrations", "manufacturer"]
    ]

    combined = pd.concat(
        [identifiers, measures],
        axis=1,
    )

    print("\nColumn-wise concatenated DataFrame:")
    print(combined.to_string(index=False))

    print("\nResult shape:")
    print(combined.shape)

    pd.testing.assert_frame_equal(
        combined,
        frame,
    )

    assert combined.shape == (9, 4)

    print("\nIndex alignment preserved all records.")


def validate_original_data(
    frame: pd.DataFrame,
    snapshot: pd.DataFrame,
) -> None:
    """Confirm that all operations preserved the source DataFrame."""

    print("\n" + "=" * 72)
    print("8. FINAL DATA INTEGRITY VALIDATION")
    print("=" * 72)

    pd.testing.assert_frame_equal(
        frame,
        snapshot,
    )

    assert len(frame) == 9
    assert frame["registrations"].sum() == 645

    print("Original row count: 9")
    print("Original total registrations: 645")
    print("Original dataset modified: No")
    print("Data integrity: PASSED")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 07: GROUPBY, AGGREGATION, MERGE AND CONCATENATION")
    print("=" * 72)

    frame = create_sample_data()
    snapshot = frame.copy(deep=True)

    print("\nOriginal dataset:")
    print(frame.to_string(index=False))

    demonstrate_single_groupby(frame)
    demonstrate_multiple_groupby(frame)

    demonstrate_named_aggregation(frame)

    demonstrate_transform_and_filter(frame)

    demonstrate_merge(frame)

    demonstrate_row_concatenation(frame)

    demonstrate_column_concatenation(frame)

    validate_original_data(frame, snapshot)

    print("\n" + "=" * 72)
    print("ALL GROUPBY, AGGREGATION, MERGE AND CONCATENATION CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
