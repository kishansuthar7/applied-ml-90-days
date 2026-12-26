"""
Week 03 - Data Processing and SQL
Lesson 02: Reading CSV, Excel, JSON and SQL

Uses synthetic EV registration data.
All generated files are temporary and are automatically removed.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pandas as pd


def create_sample_data() -> pd.DataFrame:
    """Create deterministic synthetic EV registration records."""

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


def validate_loaded_data(
    source_name: str,
    loaded: pd.DataFrame,
    expected: pd.DataFrame,
) -> None:
    """Validate loaded records against the original dataset."""

    required_columns = [
        "month",
        "vehicle_class",
        "registrations",
        "manufacturer",
    ]

    assert loaded.columns.tolist() == required_columns
    assert loaded.shape == expected.shape

    loaded_months = pd.to_datetime(loaded["month"])

    assert loaded_months.tolist() == expected["month"].tolist()
    assert loaded["vehicle_class"].tolist() == expected["vehicle_class"].tolist()
    assert loaded["registrations"].tolist() == expected["registrations"].tolist()
    assert loaded["manufacturer"].tolist() == expected["manufacturer"].tolist()

    assert loaded["registrations"].sum() == 402
    assert loaded.isna().sum().sum() == 0

    print(f"{source_name}: validation passed")
    print(f"  Rows: {len(loaded)}")
    print(f"  Columns: {len(loaded.columns)}")
    print(f"  Total registrations: {loaded['registrations'].sum()}")


def demonstrate_csv(
    frame: pd.DataFrame,
    directory: Path,
) -> None:
    """Demonstrate CSV writing and reading."""

    print("\n" + "=" * 72)
    print("1. CSV FILE OPERATIONS")
    print("=" * 72)

    csv_path = directory / "ev_registrations.csv"

    frame.to_csv(
        csv_path,
        index=False,
        encoding="utf-8",
    )

    print("\nCSV file created:", csv_path.name)

    loaded = pd.read_csv(
        csv_path,
        encoding="utf-8",
        parse_dates=["month"],
        dtype={
            "vehicle_class": "string",
            "registrations": "int64",
            "manufacturer": "string",
        },
    )

    print("\nLoaded CSV preview:")
    print(loaded.to_string(index=False))

    validate_loaded_data("CSV", loaded, frame)


def demonstrate_excel(
    frame: pd.DataFrame,
    directory: Path,
) -> None:
    """Demonstrate Excel writing and reading."""

    print("\n" + "=" * 72)
    print("2. EXCEL FILE OPERATIONS")
    print("=" * 72)

    excel_path = directory / "ev_registrations.xlsx"

    frame.to_excel(
        excel_path,
        index=False,
        sheet_name="Registrations",
        engine="openpyxl",
    )

    print("\nExcel file created:", excel_path.name)

    loaded = pd.read_excel(
        excel_path,
        sheet_name="Registrations",
        engine="openpyxl",
    )

    loaded["month"] = pd.to_datetime(loaded["month"])

    print("\nLoaded Excel preview:")
    print(loaded.to_string(index=False))

    validate_loaded_data("Excel", loaded, frame)


def demonstrate_json(
    frame: pd.DataFrame,
    directory: Path,
) -> None:
    """Demonstrate JSON writing and reading."""

    print("\n" + "=" * 72)
    print("3. JSON FILE OPERATIONS")
    print("=" * 72)

    json_path = directory / "ev_registrations.json"

    frame.to_json(
        json_path,
        orient="records",
        date_format="iso",
        indent=2,
    )

    print("\nJSON file created:", json_path.name)

    # Parse dates explicitly instead of using deprecated convert_dates.
    loaded = pd.read_json(
        json_path,
        orient="records",
    )

    loaded["month"] = pd.to_datetime(
        loaded["month"],
        errors="raise",
    )

    print("\nLoaded JSON preview:")
    print(loaded.to_string(index=False))

    validate_loaded_data("JSON", loaded, frame)


def demonstrate_sqlite(
    frame: pd.DataFrame,
    directory: Path,
) -> None:
    """Demonstrate SQLite database writing and SQL queries."""

    print("\n" + "=" * 72)
    print("4. SQL DATABASE OPERATIONS")
    print("=" * 72)

    database_path = directory / "ev_registrations.db"

    connection = sqlite3.connect(database_path)

    try:
        # This context manages the database transaction.
        with connection:

            frame.to_sql(
                "ev_registrations",
                connection,
                if_exists="replace",
                index=False,
            )

            print("\nSQLite database created:", database_path.name)

            query = """
                SELECT
                    month,
                    vehicle_class,
                    registrations,
                    manufacturer
                FROM ev_registrations
                ORDER BY rowid;
            """

            loaded = pd.read_sql_query(
                query,
                connection,
                parse_dates=["month"],
            )

            print("\nRecords read using SQL:")
            print(loaded.to_string(index=False))

            validate_loaded_data("SQLite SQL", loaded, frame)

            filtered_query = """
                SELECT
                    vehicle_class,
                    registrations,
                    manufacturer
                FROM ev_registrations
                WHERE registrations >= ?
                ORDER BY registrations DESC;
            """

            filtered = pd.read_sql_query(
                filtered_query,
                connection,
                params=(100,),
            )

            print("\nParameterized SQL query results:")
            print(filtered.to_string(index=False))

            assert len(filtered) == 2
            assert filtered["registrations"].tolist() == [140, 120]

    finally:
        # Explicitly close the connection so Windows can delete the
        # temporary SQLite database file.
        connection.close()

        print("\nSQLite connection closed successfully.")


def demonstrate_reading_best_practices() -> None:
    """Summarize important file-reading practices."""

    print("\n" + "=" * 72)
    print("5. DATA READING BEST PRACTICES")
    print("=" * 72)

    print("CSV: Specify encoding, dtypes and date parsing.")
    print("Excel: Specify the sheet name and engine.")
    print("JSON: Select the correct orientation and parse dates explicitly.")
    print("SQL: Use explicit columns, ordering and parameterized queries.")
    print("Validation: Check schema, data types, row counts and values.")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 02: READING CSV, EXCEL, JSON AND SQL")
    print("=" * 72)

    frame = create_sample_data()

    with tempfile.TemporaryDirectory(
        prefix="applied_ml_week03_lesson02_"
    ) as temporary_directory:

        directory = Path(temporary_directory)

        print("\nOriginal synthetic dataset:")
        print(frame.to_string(index=False))

        demonstrate_csv(frame, directory)
        demonstrate_excel(frame, directory)
        demonstrate_json(frame, directory)
        demonstrate_sqlite(frame, directory)
        demonstrate_reading_best_practices()

        generated_files = list(directory.iterdir())

        assert len(generated_files) == 4

    # Reaching this point confirms temporary directory cleanup completed.
    print("\nTemporary files cleaned up successfully.")

    print("\n" + "=" * 72)
    print("ALL DATA READING AND SQL CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
