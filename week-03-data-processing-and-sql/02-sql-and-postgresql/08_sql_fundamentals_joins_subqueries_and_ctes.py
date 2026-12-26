"""
Week 03 - Data Processing and SQL
Lesson 08: SQL Fundamentals, Joins, Subqueries and CTEs

Uses an in-memory SQLite database and synthetic EV registration data.
The existing PostgreSQL database and EV project are not modified.
"""

from __future__ import annotations

import sqlite3


def create_database() -> sqlite3.Connection:
    """Create an in-memory relational database and insert sample data."""

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    connection.executescript(
        """
        CREATE TABLE dim_vehicle_class (
            vehicle_class_id INTEGER PRIMARY KEY,
            vehicle_class TEXT NOT NULL UNIQUE
        );

        CREATE TABLE dim_manufacturer (
            manufacturer_id INTEGER PRIMARY KEY,
            manufacturer TEXT NOT NULL UNIQUE
        );

        CREATE TABLE fact_ev_registrations (
            registration_id INTEGER PRIMARY KEY,
            month TEXT NOT NULL,
            vehicle_class_id INTEGER NOT NULL,
            manufacturer_id INTEGER NOT NULL,
            registrations INTEGER NOT NULL CHECK (registrations >= 0),

            FOREIGN KEY (vehicle_class_id)
                REFERENCES dim_vehicle_class(vehicle_class_id),

            FOREIGN KEY (manufacturer_id)
                REFERENCES dim_manufacturer(manufacturer_id)
        );
        """
    )

    vehicle_classes = [
        (1, "TWO WHEELER"),
        (2, "THREE WHEELER"),
        (3, "FOUR WHEELER"),
    ]

    manufacturers = [
        (101, "Maker A"),
        (102, "Maker B"),
        (103, "Maker C"),
    ]

    registrations = [
        ("2024-01-01", 1, 101, 120),
        ("2024-01-01", 2, 102, 40),
        ("2024-01-01", 3, 103, 25),

        ("2024-02-01", 1, 101, 140),
        ("2024-02-01", 2, 102, 45),
        ("2024-02-01", 3, 103, 32),

        ("2024-03-01", 1, 101, 155),
        ("2024-03-01", 2, 102, 50),
        ("2024-03-01", 3, 103, 38),
    ]

    with connection:
        connection.executemany(
            """
            INSERT INTO dim_vehicle_class
                (vehicle_class_id, vehicle_class)
            VALUES (?, ?);
            """,
            vehicle_classes,
        )

        connection.executemany(
            """
            INSERT INTO dim_manufacturer
                (manufacturer_id, manufacturer)
            VALUES (?, ?);
            """,
            manufacturers,
        )

        connection.executemany(
            """
            INSERT INTO fact_ev_registrations
                (month, vehicle_class_id, manufacturer_id, registrations)
            VALUES (?, ?, ?, ?);
            """,
            registrations,
        )

    return connection


def display_query(
    connection: sqlite3.Connection,
    title: str,
    query: str,
    parameters: tuple = (),
) -> list[sqlite3.Row]:
    """Execute a SQL query and display its results."""

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

    rows = connection.execute(
        query,
        parameters,
    ).fetchall()

    if rows:
        print("\nColumns:")
        print(", ".join(rows[0].keys()))

        print("\nResults:")

        for row in rows:
            print(dict(row))
    else:
        print("\nNo records returned.")

    print(f"\nNumber of returned records: {len(rows)}")

    return rows


def demonstrate_select_and_filter(
    connection: sqlite3.Connection,
) -> None:
    """Demonstrate SELECT, WHERE, ORDER BY and LIMIT."""

    print("\n" + "=" * 72)
    print("1. SQL SELECT, WHERE, ORDER BY AND LIMIT")
    print("=" * 72)

    query = """
        SELECT
            month,
            registrations
        FROM fact_ev_registrations
        WHERE registrations >= 100
        ORDER BY registrations DESC
        LIMIT 3;
    """

    rows = display_query(
        connection,
        "Records with registrations >= 100",
        query,
    )

    assert len(rows) == 3

    assert [
        row["registrations"] for row in rows
    ] == [155, 140, 120]

    print("\nFiltering and sorting checks passed.")


def demonstrate_group_by(
    connection: sqlite3.Connection,
) -> None:
    """Demonstrate GROUP BY with SUM, COUNT and AVG."""

    query = """
        SELECT
            month,
            COUNT(*) AS record_count,
            SUM(registrations) AS monthly_total,
            AVG(registrations) AS average_registrations
        FROM fact_ev_registrations
        GROUP BY month
        ORDER BY month;
    """

    rows = display_query(
        connection,
        "2. SQL GROUP BY AND AGGREGATION",
        query,
    )

    expected = [
        ("2024-01-01", 3, 185),
        ("2024-02-01", 3, 217),
        ("2024-03-01", 3, 243),
    ]

    actual = [
        (
            row["month"],
            row["record_count"],
            row["monthly_total"],
        )
        for row in rows
    ]

    assert actual == expected

    assert sum(row["monthly_total"] for row in rows) == 645

    print("\nGROUP BY aggregation checks passed.")


def demonstrate_having(
    connection: sqlite3.Connection,
) -> None:
    """Demonstrate filtering aggregated groups with HAVING."""

    query = """
        SELECT
            vc.vehicle_class,
            SUM(f.registrations) AS total_registrations
        FROM fact_ev_registrations AS f
        INNER JOIN dim_vehicle_class AS vc
            ON f.vehicle_class_id = vc.vehicle_class_id
        GROUP BY vc.vehicle_class
        HAVING SUM(f.registrations) > 100
        ORDER BY total_registrations DESC;
    """

    rows = display_query(
        connection,
        "3. SQL HAVING",
        query,
    )

    expected = [
        ("TWO WHEELER", 415),
        ("THREE WHEELER", 135),
    ]

    actual = [
        (row["vehicle_class"], row["total_registrations"])
        for row in rows
    ]

    assert actual == expected

    print("\nHAVING checks passed.")


def demonstrate_case_when(
    connection: sqlite3.Connection,
) -> None:
    """Create conditional labels using CASE WHEN."""

    query = """
        SELECT
            CASE
                WHEN registrations >= 100 THEN 'HIGH'
                ELSE 'STANDARD'
            END AS volume_band,
            COUNT(*) AS record_count,
            SUM(registrations) AS total_registrations
        FROM fact_ev_registrations
        GROUP BY volume_band
        ORDER BY volume_band DESC;
    """

    rows = display_query(
        connection,
        "4. SQL CASE WHEN",
        query,
    )

    actual = {
        row["volume_band"]: row["record_count"]
        for row in rows
    }

    assert actual == {
        "HIGH": 3,
        "STANDARD": 6,
    }

    print("\nCASE WHEN checks passed.")


def demonstrate_inner_and_left_joins(
    connection: sqlite3.Connection,
) -> None:
    """Demonstrate INNER JOIN and LEFT JOIN."""

    inner_query = """
        SELECT
            f.month,
            vc.vehicle_class,
            m.manufacturer,
            f.registrations
        FROM fact_ev_registrations AS f
        INNER JOIN dim_vehicle_class AS vc
            ON f.vehicle_class_id = vc.vehicle_class_id
        INNER JOIN dim_manufacturer AS m
            ON f.manufacturer_id = m.manufacturer_id
        ORDER BY f.month, f.vehicle_class_id;
    """

    inner_rows = display_query(
        connection,
        "5. INNER JOIN",
        inner_query,
    )

    assert len(inner_rows) == 9

    assert all(
        row["manufacturer"] is not None
        for row in inner_rows
    )

    left_query = """
        SELECT
            vc.vehicle_class,
            COALESCE(SUM(f.registrations), 0) AS total_registrations
        FROM dim_vehicle_class AS vc
        LEFT JOIN fact_ev_registrations AS f
            ON vc.vehicle_class_id = f.vehicle_class_id
        GROUP BY vc.vehicle_class_id, vc.vehicle_class
        ORDER BY vc.vehicle_class_id;
    """

    left_rows = display_query(
        connection,
        "6. LEFT JOIN",
        left_query,
    )

    actual_totals = [
        row["total_registrations"]
        for row in left_rows
    ]

    assert actual_totals == [415, 135, 95]

    assert len(left_rows) == 3

    print("\nINNER JOIN and LEFT JOIN checks passed.")


def demonstrate_subquery(
    connection: sqlite3.Connection,
) -> None:
    """Find months whose registrations exceed the average monthly total."""

    query = """
        SELECT
            month,
            SUM(registrations) AS monthly_total
        FROM fact_ev_registrations
        GROUP BY month
        HAVING SUM(registrations) > (
            SELECT AVG(monthly_total)
            FROM (
                SELECT SUM(registrations) AS monthly_total
                FROM fact_ev_registrations
                GROUP BY month
            ) AS monthly_summaries
        )
        ORDER BY month;
    """

    rows = display_query(
        connection,
        "7. NESTED SUBQUERY",
        query,
    )

    expected = [
        ("2024-02-01", 217),
        ("2024-03-01", 243),
    ]

    actual = [
        (row["month"], row["monthly_total"])
        for row in rows
    ]

    assert actual == expected

    print("\nAverage monthly total: 215")
    print("Above-average months: February and March 2024")

    print("\nSubquery checks passed.")


def demonstrate_correlated_subquery(
    connection: sqlite3.Connection,
) -> None:
    """Find the highest-registration month for every vehicle class."""

    query = """
        SELECT
            vc.vehicle_class,
            f.month,
            f.registrations
        FROM fact_ev_registrations AS f
        INNER JOIN dim_vehicle_class AS vc
            ON f.vehicle_class_id = vc.vehicle_class_id
        WHERE f.registrations = (
            SELECT MAX(inner_f.registrations)
            FROM fact_ev_registrations AS inner_f
            WHERE inner_f.vehicle_class_id = f.vehicle_class_id
        )
        ORDER BY f.vehicle_class_id;
    """

    rows = display_query(
        connection,
        "8. CORRELATED SUBQUERY",
        query,
    )

    actual = [
        (
            row["vehicle_class"],
            row["month"],
            row["registrations"],
        )
        for row in rows
    ]

    expected = [
        ("TWO WHEELER", "2024-03-01", 155),
        ("THREE WHEELER", "2024-03-01", 50),
        ("FOUR WHEELER", "2024-03-01", 38),
    ]

    assert actual == expected

    print("\nCorrelated subquery checks passed.")


def demonstrate_cte_and_window_function(
    connection: sqlite3.Connection,
) -> None:
    """Use CTEs and LAG to calculate monthly changes."""

    query = """
        WITH monthly_totals AS (
            SELECT
                month,
                SUM(registrations) AS monthly_total
            FROM fact_ev_registrations
            GROUP BY month
        ),

        monthly_comparison AS (
            SELECT
                month,
                monthly_total,
                LAG(monthly_total) OVER (
                    ORDER BY month
                ) AS previous_month_total
            FROM monthly_totals
        )

        SELECT
            month,
            monthly_total,
            previous_month_total,
            CASE
                WHEN previous_month_total IS NULL THEN NULL
                ELSE monthly_total - previous_month_total
            END AS month_over_month_change
        FROM monthly_comparison
        ORDER BY month;
    """

    rows = display_query(
        connection,
        "9. COMMON TABLE EXPRESSIONS AND WINDOW FUNCTIONS",
        query,
    )

    expected_totals = [185, 217, 243]
    expected_changes = [None, 32, 26]

    assert [
        row["monthly_total"] for row in rows
    ] == expected_totals

    assert [
        row["month_over_month_change"] for row in rows
    ] == expected_changes

    print("\nCTE and LAG checks passed.")


def demonstrate_parameterized_query(
    connection: sqlite3.Connection,
) -> None:
    """Demonstrate safe SQL parameter binding."""

    query = """
        SELECT
            month,
            registrations
        FROM fact_ev_registrations
        WHERE vehicle_class_id = ?
        ORDER BY month;
    """

    vehicle_class_id = 1

    rows = display_query(
        connection,
        "10. PARAMETERIZED SQL QUERY",
        query,
        (vehicle_class_id,),
    )

    assert [
        row["registrations"] for row in rows
    ] == [120, 140, 155]

    print("\nSQL parameter binding checks passed.")


def validate_database(
    connection: sqlite3.Connection,
) -> None:
    """Validate the database schema, records and foreign keys."""

    print("\n" + "=" * 72)
    print("11. FINAL DATABASE VALIDATION")
    print("=" * 72)

    summary = connection.execute(
        """
        SELECT
            COUNT(*) AS record_count,
            SUM(registrations) AS total_registrations
        FROM fact_ev_registrations;
        """
    ).fetchone()

    assert summary["record_count"] == 9
    assert summary["total_registrations"] == 645

    class_count = connection.execute(
        "SELECT COUNT(*) FROM dim_vehicle_class;"
    ).fetchone()[0]

    manufacturer_count = connection.execute(
        "SELECT COUNT(*) FROM dim_manufacturer;"
    ).fetchone()[0]

    foreign_key_errors = connection.execute(
        "PRAGMA foreign_key_check;"
    ).fetchall()

    assert class_count == 3
    assert manufacturer_count == 3
    assert foreign_key_errors == []

    print("Fact table records: 9")
    print("Vehicle classes: 3")
    print("Manufacturers: 3")
    print("Total registrations: 645")
    print("Foreign key violations: 0")
    print("Database integrity: PASSED")


def main() -> None:
    print("=" * 72)
    print("APPLIED ML - WEEK 03")
    print("LESSON 08: SQL FUNDAMENTALS, JOINS, SUBQUERIES AND CTES")
    print("=" * 72)

    connection = create_database()

    try:
        demonstrate_select_and_filter(connection)
        demonstrate_group_by(connection)
        demonstrate_having(connection)
        demonstrate_case_when(connection)
        demonstrate_inner_and_left_joins(connection)
        demonstrate_subquery(connection)
        demonstrate_correlated_subquery(connection)
        demonstrate_cte_and_window_function(connection)
        demonstrate_parameterized_query(connection)
        validate_database(connection)

    finally:
        connection.close()
        print("\nIn-memory database connection closed.")

    print("\n" + "=" * 72)
    print("ALL SQL FUNDAMENTALS AND ADVANCED QUERY CHECKS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
