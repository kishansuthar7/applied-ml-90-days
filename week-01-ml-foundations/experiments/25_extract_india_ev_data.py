"""Extract monthly India EV registrations from PostgreSQL.

This module is intentionally import-safe: database prompts and extraction only
run when the file is executed as a script. Data is validated before the CSV is
written, so an unexpected database result cannot silently replace the output.
"""

from __future__ import annotations

from getpass import getpass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Project paths and query
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "india-ev-forecasting"
OUTPUT_FILE = OUTPUT_DIR / "india_ev_monthly_sales.csv"

REQUIRED_COLUMNS = ("month_date", "total_ev_sales", "vehicle_categories")

MONTHLY_EV_QUERY = """
SELECT
    f.month_date,
    SUM(f.sales_quantity) AS total_ev_sales,
    COUNT(DISTINCT f.vehicle_class_id) AS vehicle_categories
FROM fact_ev_category_monthly AS f
GROUP BY f.month_date
ORDER BY f.month_date;
"""

# Snapshot-specific checks for the currently documented dataset. Keep these
# separate from structural validation so small synthetic test datasets can be
# validated with enforce_snapshot=False.
EXPECTED_SNAPSHOT = {
    "observations": 283,
    "total_ev_sales": 4_489_948,
    "vehicle_categories_per_month": 16,
    "first_month": pd.Timestamp("2001-01-01"),
    "last_month": pd.Timestamp("2024-08-01"),
    "missing_calendar_months": ["2011-05"],
}


# ---------------------------------------------------------------------------
# Configuration and database access
# ---------------------------------------------------------------------------


def prompt_database_config(
    input_func: Callable[[str], str] | None = None,
    password_func: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Prompt for PostgreSQL settings without exposing the password."""
    input_func = input if input_func is None else input_func
    password_func = getpass if password_func is None else password_func

    host = input_func("PostgreSQL host [localhost]: ").strip() or "localhost"
    port_text = input_func("PostgreSQL port [5432]: ").strip() or "5432"
    database = (
        input_func("Database name [india_ev_analytics]: ").strip()
        or "india_ev_analytics"
    )
    username = input_func("PostgreSQL username [postgres]: ").strip() or "postgres"
    password = password_func("PostgreSQL password: ")

    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError("PostgreSQL port must be an integer.") from exc

    if not 1 <= port <= 65535:
        raise ValueError("PostgreSQL port must be between 1 and 65535.")

    return {
        "host": host,
        "port": port,
        "database": database,
        "username": username,
        "password": password,
    }


def connect_to_database(
    config: dict[str, Any],
    connector: Callable[..., Any] | None = None,
):
    """Open a PostgreSQL connection; connector is injectable for tests."""
    if connector is None:
        # Import lazily so unit tests can import this module without opening or
        # requiring a live PostgreSQL connection. psycopg2 remains a project dependency.
        import psycopg2

        connector = psycopg2.connect
    return connector(
        host=config["host"],
        port=config["port"],
        dbname=config["database"],
        user=config["username"],
        password=config["password"],
        connect_timeout=10,
    )


def fetch_monthly_ev_data(connection) -> pd.DataFrame:
    """Run the monthly aggregation query and return a DataFrame.

    A psycopg2 cursor is used instead of passing a raw DB-API connection to
    pandas.read_sql_query. This avoids pandas' unsupported-connection warning.
    """
    cursor = connection.cursor()
    try:
        cursor.execute(MONTHLY_EV_QUERY)
        rows = cursor.fetchall()
        columns = [description[0] for description in cursor.description]
    finally:
        cursor.close()

    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Data validation
# ---------------------------------------------------------------------------


def validate_monthly_ev_data(
    source_df: pd.DataFrame,
    *,
    enforce_snapshot: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate the extracted data and return a normalized copy plus report.

    Structural checks always run. Snapshot checks are enabled by default for
    the documented Jan-2001 to Aug-2024 dataset and can be disabled in unit
    tests or when validating a deliberately different data extract.
    """
    if not isinstance(source_df, pd.DataFrame):
        raise TypeError("source_df must be a pandas DataFrame.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in source_df]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    df = source_df.loc[:, REQUIRED_COLUMNS].copy()
    if df.empty:
        raise ValueError("The database query returned no monthly observations.")

    try:
        df["month_date"] = pd.to_datetime(df["month_date"], errors="raise")
        df["total_ev_sales"] = pd.to_numeric(df["total_ev_sales"], errors="raise")
        df["vehicle_categories"] = pd.to_numeric(
            df["vehicle_categories"], errors="raise"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"One or more columns contain invalid values: {exc}") from exc

    missing_value_counts = df.isna().sum()
    if bool(missing_value_counts.any()):
        columns_with_missing = [
            column for column, count in missing_value_counts.items() if count > 0
        ]
        raise ValueError(
            "Data validation failed: no_missing_values "
            f"(columns with missing values: {', '.join(columns_with_missing)})"
        )

    duplicate_months = int(df["month_date"].duplicated().sum())
    is_month_start = bool((df["month_date"].dt.day == 1).all())
    is_sorted = bool(df["month_date"].is_monotonic_increasing)
    sales_finite = bool(np.isfinite(df["total_ev_sales"].astype(float)).all())
    categories_finite = bool(np.isfinite(df["vehicle_categories"].astype(float)).all())
    sales_non_negative = sales_finite and bool((df["total_ev_sales"] >= 0).all())
    categories_positive_integer = categories_finite and bool(
        (
            (df["vehicle_categories"] >= 1)
            & (df["vehicle_categories"] % 1 == 0)
        ).all()
    )
    sales_integer_counts = sales_finite and bool(
        (df["total_ev_sales"] % 1 == 0).all()
    )

    expected_months = pd.date_range(
        start=df["month_date"].min(),
        end=df["month_date"].max(),
        freq="MS",
    )
    missing_months = expected_months.difference(df["month_date"])
    missing_month_labels = [month.strftime("%Y-%m") for month in missing_months]

    checks: dict[str, bool] = {
        "non_empty_dataset": not df.empty,
        "no_missing_values": not bool(missing_value_counts.any()),
        "no_duplicate_months": duplicate_months == 0,
        "month_dates_are_month_start": is_month_start,
        "dates_sorted_ascending": is_sorted,
        "sales_are_finite_and_non_negative": sales_non_negative,
        "sales_are_integer_counts": sales_integer_counts,
        "vehicle_categories_are_positive_integers": categories_positive_integer,
    }

    total_sales = int(df["total_ev_sales"].sum()) if sales_finite else None
    snapshot_details: dict[str, Any] = {}

    if enforce_snapshot:
        snapshot_checks = {
            "expected_283_observations": len(df) == EXPECTED_SNAPSHOT["observations"],
            "expected_total_sales": total_sales == EXPECTED_SNAPSHOT["total_ev_sales"],
            "16_categories_per_month": bool(
                (df["vehicle_categories"] == EXPECTED_SNAPSHOT["vehicle_categories_per_month"]).all()
            ),
            "expected_first_month": df["month_date"].min()
            == EXPECTED_SNAPSHOT["first_month"],
            "expected_last_month": df["month_date"].max()
            == EXPECTED_SNAPSHOT["last_month"],
            "expected_missing_calendar_month": missing_month_labels
            == EXPECTED_SNAPSHOT["missing_calendar_months"],
        }
        checks.update(snapshot_checks)
        snapshot_details = {
            "expected_observations": EXPECTED_SNAPSHOT["observations"],
            "expected_total_ev_sales": EXPECTED_SNAPSHOT["total_ev_sales"],
            "expected_missing_calendar_months": EXPECTED_SNAPSHOT[
                "missing_calendar_months"
            ],
        }

    report = {
        "observations": len(df),
        "total_ev_sales": total_sales,
        "duplicate_months": duplicate_months,
        "first_month": df["month_date"].min().strftime("%Y-%m-%d"),
        "last_month": df["month_date"].max().strftime("%Y-%m-%d"),
        "missing_values": {
            column: int(count) for column, count in missing_value_counts.items()
        },
        "missing_calendar_months": missing_month_labels,
        "checks": checks,
        "snapshot_checks_enabled": enforce_snapshot,
        **snapshot_details,
    }

    failed_checks = [name for name, passed in checks.items() if not passed]
    if failed_checks:
        failures = ", ".join(failed_checks)
        raise ValueError(f"Data validation failed: {failures}")

    return df, report


# ---------------------------------------------------------------------------
# CSV export and reporting
# ---------------------------------------------------------------------------


def export_monthly_ev_data(
    df: pd.DataFrame,
    output_file: str | Path = OUTPUT_FILE,
) -> Path:
    """Write a validated DataFrame atomically and return the output path."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")

    try:
        df.to_csv(temporary_path, index=False, encoding="utf-8-sig")
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return output_path


def run_extraction(
    config: dict[str, Any],
    *,
    connector: Callable[..., Any] | None = None,
    output_file: str | Path = OUTPUT_FILE,
    enforce_snapshot: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Run connection, extraction, validation, and export as one testable unit.

    The connection is always closed. Validation completes before export begins.
    Inject a fake ``connector`` to test this full flow without PostgreSQL.
    """
    connection = None
    try:
        connection = connect_to_database(config, connector=connector)
        extracted_df = fetch_monthly_ev_data(connection)
    finally:
        if connection is not None:
            connection.close()

    validated_df, report = validate_monthly_ev_data(
        extracted_df,
        enforce_snapshot=enforce_snapshot,
    )
    saved_path = export_monthly_ev_data(validated_df, output_file)
    return validated_df, report, saved_path


def print_validation_report(df: pd.DataFrame, report: dict[str, Any]) -> None:
    """Print a readable summary of the validated dataset."""
    print("\n" + "=" * 65)
    print("                  DATA VALIDATION")
    print("=" * 65)
    print(f"\nDataset shape: {df.shape}")
    print("\nColumn information:")
    print(df.dtypes.to_string())
    print("\nFirst 5 records:")
    print(df.head().to_string(index=False))
    print("\nLast 5 records:")
    print(df.tail().to_string(index=False))

    print("\n" + "-" * 65)
    print("DATA QUALITY REPORT")
    print("-" * 65)
    print(f"Monthly observations : {report['observations']}")
    print(f"Total EV sales       : {report['total_ev_sales']:,}")
    print(f"Duplicate months     : {report['duplicate_months']}")
    print(f"First month          : {report['first_month']}")
    print(f"Last month           : {report['last_month']}")
    print("\nMissing values:")
    for column, count in report["missing_values"].items():
        print(f"{column:<22} {count}")

    print("\nMissing calendar months:")
    if report["missing_calendar_months"]:
        for month in report["missing_calendar_months"]:
            print(month)
    else:
        print("None")

    print("\n" + "-" * 65)
    print("VALIDATION CHECKS")
    print("-" * 65)
    for check_name, passed in report["checks"].items():
        print(f"{check_name}: {'PASSED' if passed else 'FAILED'}")


def main() -> int:
    """Run the interactive PostgreSQL extraction workflow."""
    print("=" * 65)
    print("       INDIA EV SALES - POSTGRESQL DATA EXTRACTION")
    print("=" * 65)

    try:
        config = prompt_database_config()
    except ValueError as error:
        print(f"\nConfiguration error: {error}")
        return 1

    try:
        import psycopg2
    except ImportError:
        print("\nPostgreSQL driver missing. Install requirements.txt first.")
        return 1

    connection = None
    try:
        print("\nConnecting to PostgreSQL...")
        connection = connect_to_database(config)
        print("Database connection successful!")

        print("\nFetching monthly EV sales data...")
        df = fetch_monthly_ev_data(connection)
        print("Data extraction successful!")
    except psycopg2.Error as error:
        print("\nPostgreSQL error:", error)
        return 1
    finally:
        if connection is not None:
            connection.close()
            print("Database connection closed.")

    try:
        validated_df, report = validate_monthly_ev_data(
            df,
            enforce_snapshot=True,
        )
    except (TypeError, ValueError) as error:
        print("\nDATA VALIDATION ERROR:", error)
        print("CSV export skipped. Existing output was not replaced.")
        return 1

    print_validation_report(validated_df, report)

    try:
        saved_path = export_monthly_ev_data(validated_df, OUTPUT_FILE)
    except OSError as error:
        print(f"\nCSV export failed: {error}")
        return 1

    print("\n" + "=" * 65)
    print("                  EXPORT COMPLETED")
    print("=" * 65)
    print(f"\nCSV saved successfully:\n{saved_path}")
    print("\nNext step: Exploratory Data Analysis (EDA)")
    print("=" * 65)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
