
from getpass import getpass
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2 import Error

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "india-ev-forecasting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "india_ev_monthly_sales.csv"


# --------------------------------------------------
# 2. DATABASE CONFIGURATION
# --------------------------------------------------

print("=" * 65)
print("       INDIA EV SALES - POSTGRESQL DATA EXTRACTION")
print("=" * 65)

host = input("PostgreSQL host [localhost]: ").strip() or "localhost"
port = input("PostgreSQL port [5432]: ").strip() or "5432"
database = input("Database name [india_ev_analytics]: ").strip() or "india_ev_analytics"
username = input("PostgreSQL username [postgres]: ").strip() or "postgres"
password = getpass("PostgreSQL password: ")


# --------------------------------------------------
# 3. SQL QUERY
# --------------------------------------------------

query = """
SELECT
    f.month_date,
    SUM(f.sales_quantity) AS total_ev_sales,
    COUNT(DISTINCT f.vehicle_class_id) AS vehicle_categories
FROM fact_ev_category_monthly f
GROUP BY f.month_date
ORDER BY f.month_date;
"""


# --------------------------------------------------
# 4. CONNECT TO POSTGRESQL AND EXTRACT DATA
# --------------------------------------------------

connection = None

try:
    print("\nConnecting to PostgreSQL...")

    connection = psycopg2.connect(
        host=host,
        port=port,
        dbname=database,
        user=username,
        password=password,
        connect_timeout=10
    )

    print("Database connection successful!")

    print("\nFetching monthly EV sales data...")

    df = pd.read_sql_query(query, connection)

    print("Data extraction successful!")

except Error as error:
    print("\nPostgreSQL error:", error)
    raise SystemExit(1)

finally:
    if connection is not None:
        connection.close()
        print("Database connection closed.")


# --------------------------------------------------
# 5. BASIC DATA VALIDATION
# --------------------------------------------------

print("\n" + "=" * 65)
print("                  DATA VALIDATION")
print("=" * 65)

df["month_date"] = pd.to_datetime(df["month_date"])

print("\nDataset shape:", df.shape)
print("\nColumn information:")
print(df.dtypes)

print("\nFirst 5 records:")
print(df.head().to_string(index=False))

print("\nLast 5 records:")
print(df.tail().to_string(index=False))


# --------------------------------------------------
# 6. DATA QUALITY CHECKS
# --------------------------------------------------

total_records = len(df)
total_sales = int(df["total_ev_sales"].sum())

duplicate_months = int(df["month_date"].duplicated().sum())

missing_values = df.isnull().sum()

expected_months = pd.date_range(
    start=df["month_date"].min(),
    end=df["month_date"].max(),
    freq="MS"
)

missing_months = expected_months.difference(df["month_date"])

print("\n" + "-" * 65)
print("DATA QUALITY REPORT")
print("-" * 65)

print(f"Monthly observations : {total_records}")
print(f"Total EV sales       : {total_sales:,}")
print(f"Duplicate months     : {duplicate_months}")
print(f"First month          : {df['month_date'].min().date()}")
print(f"Last month           : {df['month_date'].max().date()}")

print("\nMissing values:")
print(missing_values.to_string())

print("\nMissing calendar months:")
if len(missing_months) == 0:
    print("None")
else:
    for month in missing_months:
        print(month.strftime("%Y-%m"))


# --------------------------------------------------
# 7. VALIDATE EXPECTED DATABASE RESULTS
# --------------------------------------------------

print("\n" + "-" * 65)
print("EXPECTED RESULT CHECKS")
print("-" * 65)

checks = {
    "Monthly observations = 283": total_records == 283,
    "Total sales = 4,489,948": total_sales == 4_489_948,
    "No duplicate months": duplicate_months == 0,
    "16 categories per month": (df["vehicle_categories"] == 16).all(),
    "No missing values": not df.isnull().any().any(),
}

for check_name, passed in checks.items():
    status = "PASSED" if passed else "FAILED"
    print(f"{check_name}: {status}")


# --------------------------------------------------
# 8. EXPORT DATA TO CSV
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\n" + "=" * 65)
print("                  EXPORT COMPLETED")
print("=" * 65)

print(f"\nCSV saved successfully:\n{OUTPUT_FILE}")

print("\nNext step: Exploratory Data Analysis (EDA)")
print("=" * 65)
