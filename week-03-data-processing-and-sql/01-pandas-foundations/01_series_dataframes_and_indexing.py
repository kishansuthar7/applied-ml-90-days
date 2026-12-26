"""
Week 03 - Data Processing and SQL
Lesson 01: Pandas Series, DataFrames and Indexing

The lesson uses a small synthetic EV registration dataset.
It does not read or modify the existing India EV project data.
"""

from __future__ import annotations

import pandas as pd


def create_sample_data() -> pd.DataFrame:
    """Create a deterministic synthetic EV registration dataset."""

    data = {
        "month": [
            "2024-01-01",
            "2024-01-01",
            "2024-01-01",
            "2024-02-01",
            "2024-02-01",
            "2024-02-01",
        ],
        "vehicle_class": [
            "TWO WHEELER",
            "THREE WHEELER",
            "FOUR WHEELER",
            "TWO WHEELER",
            "THREE WHEELER",
            "FOUR WHEELER",
        ],
        "registrations": [120, 40, 25, 140, 45, 32],
        "manufacturer": [
            "Maker A",
            "Maker B",
            "Maker C",
            "Maker A",
            "Maker B",
            "Maker C",
        ],
    }

    frame = pd.DataFrame(data)

    frame["month"] = pd.to_datetime(
        frame["month"],
        format="%Y-%m-%d",
        errors="raise",
    )

    return frame


def demonstrate_series() -> None:
    """Demonstrate Series creation, indexing, and vectorized operations."""

    print("\n" + "=" * 72)
    print("1. PANDAS SERIES")
    print("=" * 72)

    monthly_registrations = pd.Series(
        [185, 217, 210],
        index=["2024-01", "2024-02", "2024-03"],
        name="monthly_registrations",
        dtype="int64",
    )

    print("\nMonthly registrations Series:")
    print(monthly_registrations)

    print("\nSeries values:")
    print(monthly_registrations.values)

    print("\nSeries index:")
    print(monthly_registrations.index)

    print("\nSeries name:")
    print(monthly_registrations.name)

    print("\nFirst observation using label-based indexing (.loc):")
    print(monthly_registrations.loc["2024-01"])

    print("\nFirst observation using position-based indexing (.iloc):")
    print(monthly_registrations.iloc[0])

    print("\nAdd 10 to every observation:")
    print(monthly_registrations + 10)

    assert monthly_registrations.loc["2024-01"] == 185
    assert monthly_registrations.iloc[0] == 185
    assert (monthly_registrations + 10).iloc[0] == 195

    print("\nSeries checks passed.")


def demonstrate_dataframe(frame: pd.DataFrame) -> None:
    """Demonstrate DataFrame structure and basic inspection."""

    print("\n" + "=" * 72)
    print("2. PANDAS DATAFRAME")
    print("=" * 72)

    print("\nComplete DataFrame:")
    print(frame.to_string(index=False))

    print("\nFirst three rows:")
    print(frame.head(3).to_string(index=False))

    print("\nLast two rows:")
    print(frame.tail(2).to_string(index=False))

    print("\nDataFrame shape (rows, columns):")
    print(frame.shape)

    print("\nNumber of rows:")
    print(len(frame))

    print("\nColumn names:")
    print(frame.columns.tolist())

    print("\nData types:")
    print(frame.dtypes)

    print("\nDataFrame information:")
    frame.info()

    print("\nNumerical summary:")
    print(frame.describe().to_string())


def demonstrate_column_and_row_selection(frame: pd.DataFrame) -> None:
    """Demonstrate selecting columns and rows."""

    print("\n" + "=" * 72)
    print("3. COLUMN AND ROW SELECTION")
    print("=" * 72)

    print("\nSelect one column - returns a Series:")
    registrations = frame["registrations"]
    print(registrations)

    assert isinstance(registrations, pd.Series)

    print("\nSelect multiple columns - returns a DataFrame:")
    selected_columns = frame[
        ["vehicle_class", "registrations"]
    ]
    print(selected_columns.to_string(index=False))

    assert isinstance(selected_columns, pd.DataFrame)

    print("\nSelect using .loc (row label and column name):")
    print(frame.loc[0, "registrations"])

    print("\nSelect using .iloc (row and column position):")
    print(frame.iloc[0, 2])

    print("\nFilter registrations greater than or equal to 100:")
    high_volume = frame.loc[
        frame["registrations"] >= 100,
        ["month", "vehicle_class", "registrations"],
    ]

    print(high_volume.to_string(index=False))

    assert high_volume.shape[0] == 2
    assert high_volume["registrations"].min() >= 100


def demonstrate_index_operations(frame: pd.DataFrame) -> None:
    """Demonstrate setting and resetting a DataFrame index."""

    print("\n" + "=" * 72)
    print("4. DATAFRAME INDEX OPERATIONS")
    print("=" * 72)

    indexed_frame = frame.set_index("month")

    print("\nDataFrame after setting month as the index:")
    print(indexed_frame)

    january = indexed_frame.loc["2024-01-01"]

    print("\nJanuary observations:")
    print(january)

    print("\nReset the index:")
    restored_frame = indexed_frame.reset_index()
    print(restored_frame.to_string(index=False))

    assert len(january) == 3
    assert "month" not in indexed_frame.columns
    assert "month" in restored_frame.columns


def demonstrate_vectorized_operations(frame: pd.DataFrame) -> None:
    """Demonstrate calculations without manually looping over rows."""

    print("\n" + "=" * 72)
    print("5. VECTORIZED OPERATIONS")
    print("=" * 72)

    enriched_frame = frame.assign(
        registrations_thousands=(
            frame["registrations"] / 1000
        ).round(3),
        is_high_volume=frame["registrations"] >= 100,
    )

    print("\nDataFrame with derived columns:")
    print(enriched_frame.to_string(index=False))

    print("\nTotal registrations:")
    print(frame["registrations"].sum())

    print("\nAverage registrations per record:")
    print(frame["registrations"].mean())

    print("\nMedian registrations:")
    print(frame["registrations"].median())

    assert enriched_frame["registrations_thousands"].notna().all()
    assert enriched_frame["is_high_volume"].sum() == 2


def validate_dataset(frame: pd.DataFrame) -> None:
    """Validate the structure and basic quality of the sample dataset."""

    print("\n" + "=" * 72)
    print("6. DATA VALIDATION")
    print("=" * 72)

    required_columns = {
        "month",
        "vehicle_class",
        "registrations",
        "manufacturer",
    }

    assert required_columns.issubset(frame.columns)
    assert frame.shape == (6, 4)
    assert frame.isna().sum().sum() == 0

    assert pd.api.types.is_datetime64_any_dtype(frame["month"])
    assert pd.api.types.is_integer_dtype(frame["registrations"])

    assert (frame["registrations"] >= 0).all()
    assert frame["vehicle_class"].nunique() == 3
    assert frame["manufacturer"].nunique() == 3

    assert frame["registrations"].sum() == 402
    assert frame["registrations"].mean() == 67.0

    print("Required columns: valid")
    print("Dataset shape: valid")
    print("Missing values: none")
    print("Month data type: datetime")
    print("Registration data type: integer")
    print("Negative registrations: none")
    print("Unique vehicle classes: 3")
    print("Unique manufacturers: 3")
    print("Total registrations: 402")
    print("Mean registrations: 67.0")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 01: PANDAS SERIES, DATAFRAMES AND INDEXING")
    print("=" * 72)

    demonstrate_series()

    frame = create_sample_data()

    demonstrate_dataframe(frame)
    demonstrate_column_and_row_selection(frame)
    demonstrate_index_operations(frame)
    demonstrate_vectorized_operations(frame)
    validate_dataset(frame)

    print("\n" + "=" * 72)
    print("ALL PANDAS FOUNDATIONS CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
