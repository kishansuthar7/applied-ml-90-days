# Week 03 - Data Processing and SQL

## Objective
Learn data processing, cleaning, SQL querying, PostgreSQL integration and ETL development using Python.

## Module Structure

| Section | Lessons | Focus |
|---|---|---|
| Pandas Foundations | 01-07 | Data manipulation and quality |
| SQL and PostgreSQL | 08-09 | SQL and database integration |
| ETL Pipelines | 10 | End-to-end data pipeline |

## Learning Outcomes
- Work with Pandas Series and DataFrames.
- Read CSV, Excel, JSON and SQL data.
- Inspect and clean datasets.
- Handle missing values and duplicates.
- Perform filtering, transformation and aggregation.
- Use joins, subqueries, CTEs and window functions.
- Connect Python to PostgreSQL.
- Build and validate ETL pipelines.
- Write automated tests.

## Technology Stack
Python, Pandas, NumPy, SQLite, PostgreSQL, psycopg2 and pytest.

## Automated Tests
Run: `python -m pytest tests/test_week03_data_processing_and_sql.py -v`

## Data Integrity
- Preserve original source data.
- Do not silently replace missing observations with zero.
- Quarantine invalid records with rejection reasons.
- Use parameterized SQL queries.
- Validate database constraints and loaded records.

The PostgreSQL exercise uses read-only access to `india_ev_analytics`.
The ETL exercise uses synthetic data and a temporary SQLite database.

## Completion Status
All ten lessons are implemented.
The Week 03 automated test suite passed 11 tests.
