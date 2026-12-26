"""
APPLIED ML - WEEK 03
LESSON 10: END-TO-END ETL PIPELINE AND DATA QUALITY TESTING

Pipeline:
1. Generate and extract synthetic raw CSV data.
2. Normalize and validate records.
3. Remove exact duplicates.
4. Quarantine invalid records with rejection reasons.
5. Load valid records into SQLite.
6. Verify database contents and data-quality metrics.

The real India EV Analytics database is not accessed or modified.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile

from pathlib import Path

import pandas as pd


ALLOWED_VEHICLE_CLASSES = {
    "TWO WHEELER",
    "THREE WHEELER",
    "FOUR WHEELER",
}

EXPECTED_CLEAN_ROWS = 9
EXPECTED_QUARANTINE_ROWS = 4
EXPECTED_DUPLICATES = 1
EXPECTED_TOTAL_REGISTRATIONS = 645


def section(title: str) -> None:
    """Print a consistent section heading."""

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def create_raw_dataset() -> pd.DataFrame:
    """Create synthetic source records containing intentional quality issues."""

    records = [
        # January
        ("2024-01-01", 120, "TWO WHEELER", "Maker A"),
        ("2024-01-01", 40, "THREE WHEELER", "Maker B"),
        ("2024-01-01", 25, "FOUR WHEELER", "Maker C"),

        # February
        ("2024-02-01", 140, "TWO WHEELER", "Maker A"),
        ("2024-02-01", 45, "THREE WHEELER", "Maker B"),
        ("2024-02-01", 32, "FOUR WHEELER", "Maker C"),

        # March
        ("2024-03-01", 155, "TWO WHEELER", "Maker A"),
        ("2024-03-01", 50, "THREE WHEELER", "Maker B"),
        ("2024-03-01", 38, "FOUR WHEELER", "Maker C"),

        # Intentional exact duplicate
        ("2024-01-01", 120, "TWO WHEELER", "Maker A"),

        # Intentional invalid records
        ("not-a-date", 33, "TWO WHEELER", "Maker A"),
        ("2024-04-01", -5, "TWO WHEELER", "Maker A"),
        ("2024-04-01", 20, "ELECTRIC BUS", "Maker D"),
        ("2024-04-01", None, "THREE WHEELER", "Maker B"),
    ]

    return pd.DataFrame(
        records,
        columns=[
            "month_date",
            "registrations",
            "vehicle_class",
            "manufacturer",
        ],
    )


def extract_data(raw_path: Path) -> pd.DataFrame:
    """Extract source data from a CSV file."""

    section("1. EXTRACT - READ RAW CSV DATA")

    raw_dataset = create_raw_dataset()

    raw_dataset.to_csv(
        raw_path,
        index=False,
        encoding="utf-8",
    )

    print(f"\nSource file created: {raw_path.name}")
    print(f"Raw records generated: {len(raw_dataset)}")

    extracted = pd.read_csv(raw_path)

    print(f"Records extracted: {len(extracted)}")
    print("\nRaw data preview:")
    print(extracted.head(10).to_string(index=False))

    assert len(extracted) == 14
    assert list(extracted.columns) == [
        "month_date",
        "registrations",
        "vehicle_class",
        "manufacturer",
    ]

    print("\nExtraction checks passed.")

    return extracted


def normalize_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize dates, numeric values and string columns."""

    section("2. TRANSFORM - DATA NORMALIZATION")

    transformed = frame.copy(deep=True)

    transformed["month_date"] = pd.to_datetime(
        transformed["month_date"],
        errors="coerce",
    )

    transformed["registrations"] = pd.to_numeric(
        transformed["registrations"],
        errors="coerce",
    )

    transformed["vehicle_class"] = (
        transformed["vehicle_class"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    transformed["manufacturer"] = (
        transformed["manufacturer"]
        .astype("string")
        .str.strip()
    )

    print("\nNormalized data types:")
    print(transformed.dtypes)

    print("\nNormalized preview:")
    print(transformed.head(10).to_string(index=False))

    print("\nNormalization checks passed.")

    return transformed


def get_rejection_reason(row: pd.Series) -> str:
    """Return all applicable validation failures for a record."""

    reasons = []

    if pd.isna(row["month_date"]):
        reasons.append("invalid_date")

    elif row["month_date"].day != 1:
        reasons.append("date_not_month_start")

    registration = row["registrations"]

    if pd.isna(registration):
        reasons.append("missing_registration")

    elif registration < 0:
        reasons.append("negative_registration")

    elif not float(registration).is_integer():
        reasons.append("non_integer_registration")

    vehicle_class = row["vehicle_class"]

    if (
        pd.isna(vehicle_class)
        or vehicle_class not in ALLOWED_VEHICLE_CLASSES
    ):
        reasons.append("invalid_vehicle_class")

    manufacturer = row["manufacturer"]

    if pd.isna(manufacturer) or not str(manufacturer).strip():
        reasons.append("missing_manufacturer")

    return "; ".join(reasons)


def transform_and_validate(
    extracted: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Remove exact duplicates, validate records and quarantine failures."""

    section("3. TRANSFORM - DEDUPLICATION AND DATA QUALITY")

    transformed = normalize_data(extracted)

    raw_rows = len(transformed)

    duplicate_count = int(
        transformed.duplicated().sum()
    )

    deduplicated = transformed.drop_duplicates().copy()

    print(f"\nRaw rows: {raw_rows}")
    print(f"Exact duplicate rows: {duplicate_count}")
    print(f"Rows after deduplication: {len(deduplicated)}")

    duplicate_business_keys = deduplicated.duplicated(
        subset=["month_date", "vehicle_class"],
        keep=False,
    )

    duplicate_business_key_indices = set(
        deduplicated.index[duplicate_business_keys]
    )

    deduplicated["rejection_reason"] = deduplicated.apply(
        get_rejection_reason,
        axis=1,
    )

    # A month and vehicle class combination must be unique.
    for index in duplicate_business_key_indices:
        existing_reason = deduplicated.at[
            index,
            "rejection_reason",
        ]

        extra_reason = "duplicate_business_key"

        if existing_reason:
            deduplicated.at[index, "rejection_reason"] = (
                f"{existing_reason}; {extra_reason}"
            )
        else:
            deduplicated.at[index, "rejection_reason"] = extra_reason

    valid_mask = deduplicated["rejection_reason"].eq("")

    clean_data = deduplicated.loc[
        valid_mask,
        [
            "month_date",
            "vehicle_class",
            "manufacturer",
            "registrations",
        ],
    ].copy()

    quarantine = deduplicated.loc[
        ~valid_mask,
        [
            "month_date",
            "vehicle_class",
            "manufacturer",
            "registrations",
            "rejection_reason",
        ],
    ].copy()

    clean_data["registrations"] = (
        clean_data["registrations"].astype("int64")
    )

    clean_data = clean_data.reset_index(drop=True)
    quarantine = quarantine.reset_index(drop=True)

    issue_counts = {
        "invalid_date": int(
            deduplicated["rejection_reason"]
            .str.contains("invalid_date", regex=False)
            .sum()
        ),
        "missing_registration": int(
            deduplicated["rejection_reason"]
            .str.contains("missing_registration", regex=False)
            .sum()
        ),
        "negative_registration": int(
            deduplicated["rejection_reason"]
            .str.contains("negative_registration", regex=False)
            .sum()
        ),
        "invalid_vehicle_class": int(
            deduplicated["rejection_reason"]
            .str.contains("invalid_vehicle_class", regex=False)
            .sum()
        ),
        "duplicate_business_key": int(
            deduplicated["rejection_reason"]
            .str.contains("duplicate_business_key", regex=False)
            .sum()
        ),
    }

    print("\nData quality findings:")
    for issue, count in issue_counts.items():
        print(f"{issue}: {count}")

    print(f"\nClean records: {len(clean_data)}")
    print(f"Quarantined records: {len(quarantine)}")

    print("\nQuarantine preview:")
    print(quarantine.to_string(index=False))

    assert raw_rows == 14
    assert duplicate_count == EXPECTED_DUPLICATES
    assert len(clean_data) == EXPECTED_CLEAN_ROWS
    assert len(quarantine) == EXPECTED_QUARANTINE_ROWS

    assert clean_data["month_date"].notna().all()
    assert clean_data["registrations"].notna().all()
    assert (clean_data["registrations"] >= 0).all()

    assert clean_data["vehicle_class"].isin(
        ALLOWED_VEHICLE_CLASSES
    ).all()

    assert clean_data["manufacturer"].notna().all()

    assert not clean_data.duplicated(
        subset=["month_date", "vehicle_class"]
    ).any()

    assert int(clean_data["registrations"].sum()) == (
        EXPECTED_TOTAL_REGISTRATIONS
    )

    assert issue_counts["invalid_date"] == 1
    assert issue_counts["missing_registration"] == 1
    assert issue_counts["negative_registration"] == 1
    assert issue_counts["invalid_vehicle_class"] == 1
    assert issue_counts["duplicate_business_key"] == 0

    print("\nTransformation and data-quality checks passed.")

    return clean_data, quarantine, {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": duplicate_count,
        "clean_rows": len(clean_data),
        "quarantined_rows": len(quarantine),
        "issue_counts": issue_counts,
        "total_registrations": int(
            clean_data["registrations"].sum()
        ),
    }


def save_transformed_outputs(
    clean_data: pd.DataFrame,
    quarantine: pd.DataFrame,
    report: dict,
    output_dir: Path,
) -> None:
    """Persist clean data, quarantined data and an audit report."""

    section("4. TRANSFORM - SAVE PIPELINE OUTPUTS")

    clean_path = output_dir / "clean_ev_registrations.csv"
    quarantine_path = output_dir / "quarantined_ev_registrations.csv"
    report_path = output_dir / "etl_audit_report.json"

    clean_data.to_csv(
        clean_path,
        index=False,
        encoding="utf-8",
    )

    quarantine.to_csv(
        quarantine_path,
        index=False,
        encoding="utf-8",
    )

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nClean dataset: {clean_path.name}")
    print(f"Quarantine dataset: {quarantine_path.name}")
    print(f"Audit report: {report_path.name}")

    # Verify persisted files can be read back.
    saved_clean = pd.read_csv(clean_path)
    saved_quarantine = pd.read_csv(quarantine_path)

    with report_path.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert len(saved_clean) == EXPECTED_CLEAN_ROWS
    assert len(saved_quarantine) == EXPECTED_QUARANTINE_ROWS

    assert saved_report["total_registrations"] == (
        EXPECTED_TOTAL_REGISTRATIONS
    )

    print("\nOutput persistence checks passed.")


def load_into_sqlite(
    clean_data: pd.DataFrame,
    database_path: Path,
) -> pd.DataFrame:
    """Load clean records into a constrained SQLite fact table."""

    section("5. LOAD - SQLITE DATABASE")

    connection = sqlite3.connect(database_path)

    try:
        connection.execute(
            """
            CREATE TABLE fact_ev_registrations (
                month_date TEXT NOT NULL,
                vehicle_class TEXT NOT NULL,
                manufacturer TEXT NOT NULL,
                registrations INTEGER NOT NULL
                    CHECK (registrations >= 0),

                PRIMARY KEY (month_date, vehicle_class)
            );
            """
        )

        insert_query = """
            INSERT INTO fact_ev_registrations (
                month_date,
                vehicle_class,
                manufacturer,
                registrations
            )
            VALUES (?, ?, ?, ?);
        """

        records = [
            (
                row.month_date.strftime("%Y-%m-%d"),
                row.vehicle_class,
                row.manufacturer,
                int(row.registrations),
            )
            for row in clean_data.itertuples(index=False)
        ]

        connection.executemany(
            insert_query,
            records,
        )

        connection.commit()

        print(f"\nRows inserted: {len(records)}")

        loaded_data = pd.read_sql_query(
            """
            SELECT
                month_date,
                vehicle_class,
                manufacturer,
                registrations
            FROM fact_ev_registrations
            ORDER BY month_date, vehicle_class;
            """,
            connection,
            parse_dates=["month_date"],
        )

        integrity_result = connection.execute(
            "PRAGMA integrity_check;"
        ).fetchone()[0]

        print(f"SQLite integrity check: {integrity_result}")

        assert integrity_result == "ok"

    finally:
        connection.close()

    print("SQLite connection closed.")

    return loaded_data


def validate_loaded_database(
    loaded_data: pd.DataFrame,
) -> None:
    """Validate inserted rows and SQL aggregation results."""

    section("6. FINAL DATABASE VALIDATION")

    assert len(loaded_data) == EXPECTED_CLEAN_ROWS

    assert int(
        loaded_data["registrations"].sum()
    ) == EXPECTED_TOTAL_REGISTRATIONS

    assert not loaded_data.duplicated(
        subset=["month_date", "vehicle_class"]
    ).any()

    print("\nLoaded records:")
    print(loaded_data.to_string(index=False))

    print("\nSQL aggregation by vehicle class:")

    with sqlite3.connect(":memory:") as connection:

        loaded_data.to_sql(
            "fact_ev_registrations",
            connection,
            index=False,
            if_exists="replace",
        )

        class_summary = pd.read_sql_query(
            """
            SELECT
                vehicle_class,
                SUM(registrations) AS total_registrations
            FROM fact_ev_registrations
            GROUP BY vehicle_class
            ORDER BY vehicle_class;
            """,
            connection,
        )

        print(class_summary.to_string(index=False))

        actual_class_totals = {
            row.vehicle_class: int(row.total_registrations)
            for row in class_summary.itertuples(index=False)
        }

        expected_class_totals = {
            "TWO WHEELER": 415,
            "THREE WHEELER": 135,
            "FOUR WHEELER": 95,
        }

        assert actual_class_totals == expected_class_totals

        print("\nSQL aggregation by month:")

        month_summary = pd.read_sql_query(
            """
            SELECT
                month_date,
                SUM(registrations) AS monthly_total
            FROM fact_ev_registrations
            GROUP BY month_date
            ORDER BY month_date;
            """,
            connection,
        )

        print(month_summary.to_string(index=False))

        actual_month_totals = (
            month_summary["monthly_total"].astype(int).tolist()
        )

        assert actual_month_totals == [185, 217, 243]

    print("\nDatabase row count: 9")
    print("Database registrations total: 645")
    print("Duplicate business keys: 0")
    print("Negative registrations: 0")
    print("SQLite integrity: PASSED")

    print("\nFinal database validation checks passed.")


def run_pipeline() -> None:
    """Execute the complete ETL pipeline."""

    section("APPLIED ML - WEEK 03")
    print("LESSON 10: END-TO-END ETL PIPELINE")

    with tempfile.TemporaryDirectory(
        prefix="week03_etl_lesson10_"
    ) as temporary_directory:

        output_dir = Path(temporary_directory)

        raw_path = output_dir / "raw_ev_registrations.csv"
        database_path = output_dir / "ev_analytics.db"

        extracted = extract_data(raw_path)

        clean_data, quarantine, report = transform_and_validate(
            extracted
        )

        save_transformed_outputs(
            clean_data,
            quarantine,
            report,
            output_dir,
        )

        loaded_data = load_into_sqlite(
            clean_data,
            database_path,
        )

        validate_loaded_database(loaded_data)

        section("7. ETL PIPELINE SUMMARY")

        print(f"\nRaw records extracted: {report['raw_rows']}")
        print(
            "Exact duplicates removed: "
            f"{report['exact_duplicates_removed']}"
        )
        print(f"Clean records loaded: {report['clean_rows']}")
        print(
            "Invalid records quarantined: "
            f"{report['quarantined_rows']}"
        )
        print(
            "Total registrations loaded: "
            f"{report['total_registrations']:,}"
        )

        print("\nPipeline outputs were stored in a temporary directory.")
        print("Temporary files are automatically cleaned after execution.")

    section("ALL ETL PIPELINE AND DATA QUALITY CHECKS PASSED!")


if __name__ == "__main__":
    run_pipeline()
