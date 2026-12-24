# Data Quality and Preparation

## Source and extracted table

The project references the Kaggle dataset [Detailed India EV Market Data 2001–2024](https://www.kaggle.com/datasets/srinrealyf/india-ev-market-data). A public repository describing the same source identifies `ev_cat_01-24.csv` as monthly EV registrations by vehicle category from January 2001 to August 2024: [dataset description and reference](https://github.com/RutujaSPawar04/India-EV-Market-Intelligence-PowerBI).

The PostgreSQL extraction reads `fact_ev_category_monthly` and produces one row per `month_date`:

```sql
SELECT
    f.month_date,
    SUM(f.sales_quantity) AS total_ev_sales,
    COUNT(DISTINCT f.vehicle_class_id) AS vehicle_categories
FROM fact_ev_category_monthly f
GROUP BY f.month_date
ORDER BY f.month_date;
```

Output columns:

| Column | Meaning |
|---|---|
| `month_date` | Month date from the fact table |
| `total_ev_sales` | Sum of category-level `sales_quantity` for that month; interpreted as an aggregate registration count in light of the source description |
| `vehicle_categories` | Number of distinct vehicle classes represented in that month |

The extraction output contained 283 observations, from January 2001 through August 2024, with 16 categories per observed month and a total aggregate of 4,489,948.

## Calendar completeness

The inclusive date range January 2001–August 2024 contains 284 calendar months. The source contains 283 observations because May 2011 is absent. The project treats this as a missing observation, not zero registrations.

This distinction is important: zero is a measured value, whereas a missing row means the source did not provide an observation. Filling the missing month with zero would create a false collapse in registrations and distort growth rates, decomposition, and model fitting.

## May 2011 handling

The original extracted CSV is not overwritten. The analysis uses separate calendar-aligned frames and separate model-input datasets.

- EDA/calendar audits preserve May 2011 as missing.
- STL uses a derived value obtained by interpolation in natural-log space for decomposition only.
- Forecasting preparation inserts the missing calendar row, interpolates in natural-log sales space, and records the derived value (approximately 519.92) in the model-input column.
- The observed-value field remains missing and `is_imputed=True` marks the derived row.
- The primary prepared dataset ends July 2024: 283 calendar months, 282 observed values, and one imputed value.
- The August 2024 sensitivity dataset contains 284 calendar months, 283 observed values, and one imputed value.

The imputed month occurs inside the training history. It is not used to populate validation or final-test actuals.

## August 2024 endpoint

August 2024 has 9,371 aggregate registrations compared with 127,912 in July 2024, a month-over-month decrease of approximately 92.67%. The analysis flags this endpoint as potentially incomplete. It does not claim to prove why the value is low.

The primary forecasting series therefore ends in July 2024. A separate sensitivity dataset extends through August 2024. In the STL endpoint check, the mean absolute log-trend difference over the last 24 overlapping months was approximately 0.00182 (about 0.182%), with a maximum of approximately 0.00721 (about 0.725%).

## Repeated year profile

A comparison of monthly category values found that every one of the 16 vehicle classes had identical month-wise values in 2001 and 2006. A broader year-profile check identified this as the exact matching year pair in the inspected period.

This is recorded as a suspicious source-quality issue. The project does not delete or alter either year because the underlying cause has not been established. The repeat may affect long-run trend interpretation and should be rechecked against an authoritative upstream source before operational use.

## Skew and outlier handling

The extracted monthly target is strongly right-skewed. The observed range is 26 to 209,813, with a mean of approximately 15,865.54 and median of 505. The log10-transformed distribution is less skewed than the original-scale distribution.

Temporal outlier detection uses monthly log changes and a trailing 12-calendar-month historical window. At least eight valid historical changes are required. The robust score uses median absolute deviation (MAD), with an interquartile-range fallback when MAD is zero. The current observation is excluded from its own historical baseline.

Outlier flags are candidates for investigation, not automatic deletion rules. Exceptional movements during 2020–2021 are preserved because they may reflect real structural disruption in the underlying market or reporting environment.

## Redistribution policy

The source dataset's applicable redistribution licence was not verified as part of this project. Do not include raw source data, derived row-level data, or database exports in a public repository until the licence and applicable terms have been checked. The repository should contain code and documentation, with instructions for users to obtain the dataset from its source.
