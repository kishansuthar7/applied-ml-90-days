# 03 - ETL Pipelines

## Lesson 10
End-to-End ETL Pipeline and Data Quality Testing.

## Pipeline Stages
1. Extract synthetic records from CSV.
2. Normalize dates, numbers and strings.
3. Remove exact duplicates.
4. Validate business rules.
5. Quarantine invalid records with rejection reasons.
6. Save clean data, quarantine data and an audit report.
7. Load valid records into SQLite.
8. Validate database integrity and aggregations.

## Expected Results

| Metric | Expected |
|---|---:|
| Raw rows | 14 |
| Exact duplicates removed | 1 |
| Clean rows | 9 |
| Quarantined rows | 4 |
| Total registrations | 645 |

## Registrations by Vehicle Class

| Vehicle Class | Total |
|---|---:|
| Two Wheeler | 415 |
| Three Wheeler | 135 |
| Four Wheeler | 95 |

## Monthly Totals

| Month | Total |
|---|---:|
| January 2024 | 185 |
| February 2024 | 217 |
| March 2024 | 243 |

The exercise uses synthetic data and a temporary SQLite database. It does not modify the existing PostgreSQL database.
