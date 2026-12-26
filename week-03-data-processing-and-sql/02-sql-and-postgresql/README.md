# 02 - SQL and PostgreSQL

## Lessons

| Lesson | Topic |
|---|---|
| 08 | SQL Fundamentals, Joins, Subqueries and CTEs |
| 09 | PostgreSQL Connection and Pandas Integration |

## Lesson 08 - SQL Fundamentals
- SELECT, WHERE, ORDER BY and LIMIT
- GROUP BY and HAVING
- CASE WHEN
- INNER JOIN and LEFT JOIN
- Nested and correlated subqueries
- Common Table Expressions
- Window functions using LAG()
- Parameterized SQL
- Foreign-key validation

Uses an in-memory SQLite database.

## Lesson 09 - PostgreSQL Integration
- psycopg2 connection
- Read-only transactions
- Parameterized SQL extraction
- Pandas DataFrame integration
- Monthly registration analysis
- Calendar completeness validation

Database: `india_ev_analytics`

Source table: `fact_ev_category_monthly`

Expected validation:
- Monthly records: 283
- Vehicle categories per month: 16
- Total registrations: 4,489,948
- Missing calendar month: May 2011

The missing observation is preserved, not replaced with zero.

The PostgreSQL lesson requires live database credentials.
