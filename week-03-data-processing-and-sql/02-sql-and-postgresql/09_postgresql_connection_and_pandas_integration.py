"""
Week 03 - Data Processing and SQL
Lesson 09: PostgreSQL Connection and Pandas Integration

Connects to the existing india_ev_analytics PostgreSQL database
using a read-only transaction.

Reads fact_ev_category_monthly and creates a Pandas summary.
No database records or schema objects are modified.
"""

from __future__ import annotations

from datetime import date
from getpass import getpass

import pandas as pd
import psycopg2


DATABASE_DEFAULT = "india_ev_analytics"
TABLE_NAME = "fact_ev_category_monthly"

EXPECTED_ROWS = 283
EXPECTED_TOTAL = 4_489_948
EXPECTED_CATEGORIES = 16

START_DATE = date(2001, 1, 1)
END_DATE = date(2024, 9, 1)


def get_database_settings() -> dict:
    """Collect connection settings without storing credentials."""

    print("\n" + "=" * 72)
    print("1. POSTGRESQL CONNECTION SETTINGS")
    print("=" * 72)

    host = input("PostgreSQL host [localhost]: ").strip() or "localhost"
    port = input("PostgreSQL port [5432]: ").strip() or "5432"
    database = input(
        f"Database name [{DATABASE_DEFAULT}]: "
    ).strip() or DATABASE_DEFAULT

    username = input("PostgreSQL username [postgres]: ").strip() or "postgres"
    password = getpass("PostgreSQL password: ")

    if not port.isdigit():
        raise ValueError("PostgreSQL port must be a valid integer.")

    if not password:
        raise ValueError("Database password cannot be empty.")

    return {
        "host": host,
        "port": int(port),
        "dbname": database,
        "user": username,
        "password": password,
        "connect_timeout": 10,
        "application_name": "applied_ml_week03_lesson09",
    }


def connect_read_only(settings: dict):
    """Open a PostgreSQL connection with read-only transaction access."""

    print("\nConnecting to PostgreSQL...")

    connection = psycopg2.connect(**settings)

    connection.set_session(
        readonly=True,
        autocommit=False,
    )

    print("PostgreSQL connection successful.")
    print("Transaction mode: READ ONLY")

    return connection


def inspect_database(connection) -> None:
    """Inspect the current database and connection mode."""

    print("\n" + "=" * 72)
    print("2. DATABASE INSPECTION")
    print("=" * 72)

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                current_database() AS database_name,
                current_user AS database_user,
                current_setting('transaction_read_only') AS read_only;
            """
        )

        result = cursor.fetchone()

    database_name, database_user, read_only = result

    print(f"\nDatabase: {database_name}")
    print(f"User: {database_user}")
    print(f"Transaction read-only: {read_only}")

    assert database_name == DATABASE_DEFAULT
    assert read_only == "on"

    print("\nDatabase inspection checks passed.")


def load_monthly_ev_data(connection) -> pd.DataFrame:
    """Aggregate monthly registrations directly from PostgreSQL."""

    print("\n" + "=" * 72)
    print("3. POSTGRESQL DATA EXTRACTION")
    print("=" * 72)

    query = """
        SELECT
            month_date,
            CAST(SUM(sales_quantity) AS BIGINT)
                AS total_ev_registrations,
            CAST(COUNT(DISTINCT vehicle_class_id) AS INTEGER)
                AS vehicle_categories
        FROM fact_ev_category_monthly
        WHERE month_date >= %s
          AND month_date < %s
        GROUP BY month_date
        ORDER BY month_date;
    """

    parameters = (
        START_DATE,
        END_DATE,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            query,
            parameters,
        )

        column_names = [
            description.name
            for description in cursor.description
        ]

        records = cursor.fetchall()

    print(f"\nRows extracted: {len(records)}")
    print("Selected columns:", column_names)

    # Build a DataFrame from the database cursor records.
    frame = pd.DataFrame.from_records(
        records,
        columns=column_names,
    )

    if frame.empty:
        raise ValueError(
            "The SQL query returned no records. "
            "Check the database and table."
        )

    frame["month_date"] = pd.to_datetime(
        frame["month_date"],
        errors="raise",
    )

    frame["total_ev_registrations"] = pd.to_numeric(
        frame["total_ev_registrations"],
        errors="raise",
    ).astype("int64")

    frame["vehicle_categories"] = pd.to_numeric(
        frame["vehicle_categories"],
        errors="raise",
    ).astype("int64")

    return frame


def demonstrate_dataframe_inspection(
    frame: pd.DataFrame,
) -> None:
    """Inspect the extracted Pandas DataFrame."""

    print("\n" + "=" * 72)
    print("4. PANDAS DATAFRAME INSPECTION")
    print("=" * 72)

    print("\nFirst ten records:")
    print(frame.head(10).to_string(index=False))

    print("\nLast five records:")
    print(frame.tail(5).to_string(index=False))

    print("\nDataFrame shape:")
    print(frame.shape)

    print("\nColumn names:")
    print(frame.columns.tolist())

    print("\nData types:")
    print(frame.dtypes)

    print("\nDataFrame information:")
    frame.info()

    print("\nNumerical summary:")
    print(frame.describe().to_string())


def demonstrate_monthly_analysis(
    frame: pd.DataFrame,
) -> None:
    """Perform basic monthly registration analysis."""

    print("\n" + "=" * 72)
    print("5. MONTHLY REGISTRATION ANALYSIS")
    print("=" * 72)

    print("\nTotal EV registrations:")
    print(f"{frame['total_ev_registrations'].sum():,}")

    print("\nAverage monthly registrations:")
    print(f"{frame['total_ev_registrations'].mean():,.2f}")

    print("\nMedian monthly registrations:")
    print(f"{frame['total_ev_registrations'].median():,.2f}")

    print("\nHighest monthly registrations:")
    highest = frame.loc[
        frame["total_ev_registrations"].idxmax()
    ]

    print(
        f"{highest['month_date'].date()}: "
        f"{highest['total_ev_registrations']:,}"
    )

    print("\nLowest monthly registrations:")
    lowest = frame.loc[
        frame["total_ev_registrations"].idxmin()
    ]

    print(
        f"{lowest['month_date'].date()}: "
        f"{lowest['total_ev_registrations']:,}"
    )


def audit_calendar_completeness(
    frame: pd.DataFrame,
) -> pd.DatetimeIndex:
    """Detect missing calendar months without imputing them."""

    print("\n" + "=" * 72)
    print("6. CALENDAR COMPLETENESS AUDIT")
    print("=" * 72)

    expected_calendar = pd.date_range(
        start=frame["month_date"].min(),
        end=frame["month_date"].max(),
        freq="MS",
    )

    observed_calendar = pd.DatetimeIndex(
        frame["month_date"]
    )

    missing_months = expected_calendar.difference(
        observed_calendar
    )

    print("\nExpected calendar months:")
    print(len(expected_calendar))

    print("\nObserved database records:")
    print(len(observed_calendar))

    print("\nMissing calendar months:")
    print(
        [month.strftime("%Y-%m") for month in missing_months]
    )

    # Preserve missing observations; do not replace them with zero.
    assert missing_months.tolist() == [
        pd.Timestamp("2011-05-01")
    ]

    return missing_months


def validate_extracted_data(
    frame: pd.DataFrame,
) -> None:
    """Verify schema, records and documented source-level totals."""

    print("\n" + "=" * 72)
    print("7. DATABASE AND DATAFRAME VALIDATION")
    print("=" * 72)

    required_columns = [
        "month_date",
        "total_ev_registrations",
        "vehicle_categories",
    ]

    assert frame.columns.tolist() == required_columns
    assert frame.shape == (EXPECTED_ROWS, 3)

    assert frame["month_date"].is_unique
    assert frame["month_date"].is_monotonic_increasing

    assert frame["month_date"].min() == pd.Timestamp("2001-01-01")
    assert frame["month_date"].max() == pd.Timestamp("2024-08-01")

    assert frame["total_ev_registrations"].notna().all()
    assert frame["vehicle_categories"].notna().all()

    assert (frame["total_ev_registrations"] >= 0).all()

    assert (
        frame["vehicle_categories"] == EXPECTED_CATEGORIES
    ).all()

    total = int(
        frame["total_ev_registrations"].sum()
    )

    assert total == EXPECTED_TOTAL

    print("Required columns: PASSED")
    print("Monthly records: 283")
    print("Duplicate month records: 0")
    print("Month ordering: PASSED")
    print("Vehicle categories per month: 16")
    print(f"Total registrations: {total:,}")
    print("Missing values in extracted summary: 0")
    print("Original database records modified: No")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 09: POSTGRESQL AND PANDAS INTEGRATION")
    print("=" * 72)

    settings = get_database_settings()

    connection = None

    try:
        connection = connect_read_only(settings)

        inspect_database(connection)

        frame = load_monthly_ev_data(connection)

        # End the read-only transaction.
        connection.rollback()

    except psycopg2.Error as error:
        print("\nPostgreSQL operation failed.")
        print(f"Error: {error}")
        raise

    finally:
        if connection is not None and not connection.closed:
            connection.close()
            print("\nPostgreSQL connection closed.")

    demonstrate_dataframe_inspection(frame)

    demonstrate_monthly_analysis(frame)

    audit_calendar_completeness(frame)

    validate_extracted_data(frame)

    print("\n" + "=" * 72)
    print("ALL POSTGRESQL AND PANDAS INTEGRATION CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
