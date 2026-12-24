# Methodology

## 1. Analytical question

Can an aggregate monthly India EV registration-count series be described and forecast using simple statistical baselines and seasonal ARIMA-family models, with time-ordered validation and explicit data-quality controls?

The project is univariate: its forecast target is the monthly aggregate extracted from the category-level PostgreSQL fact table. No exogenous policy, macroeconomic, manufacturer, state, or charging-infrastructure variables are included.

## 2. Extraction and exploratory analysis

The extraction groups `fact_ev_category_monthly` by `month_date`, sums `sales_quantity`, and counts distinct vehicle classes. The resulting monthly series is sorted chronologically.

EDA checks include:

- required columns, types, date ordering, duplicate dates, and calendar completeness;
- total and annual aggregate values;
- month-of-year summaries and seasonality;
- original-scale and log-scale distributions;
- rolling 12-month means and month-over-month growth;
- robust temporal change outliers;
- STL decomposition and endpoint sensitivity.

The raw extracted CSV is treated as immutable. Derived frames and model inputs are written separately.

## 3. Calendar and missing-value policy

The target is aligned to a month-start calendar (`freq="MS"`). May 2011 is the only missing calendar month in the inspected date range. It remains missing in the observed-value field. A log-space interpolation is used only where a continuous numerical series is needed for STL or model fitting. The prepared data preserves the distinction between observed and imputed values through an observed-value column and an imputation flag.

The primary forecasting endpoint is July 2024. August 2024 is held out for endpoint sensitivity because its aggregate is unusually low relative to July and may be incomplete.

## 4. Temporal outlier method

Monthly changes are analysed in natural-log space. Each month is compared with a trailing 12-calendar-month history, requiring at least eight valid previous changes. A robust z-score based on MAD is used with a threshold of 3.5. An IQR-based fallback is used when MAD is zero. The current observation is not included in its own reference window.

These flags are diagnostic only. They do not trigger automatic winsorisation, row deletion, or replacement.

## 5. STL decomposition

A robust STL decomposition is applied to log monthly sales with a seasonal period of 12. The missing May 2011 value is interpolated in log space for the decomposition input only. A second decomposition/trend comparison ending July 2024 is used to inspect sensitivity to the August endpoint.

The seasonality estimates are descriptive averages of the fitted seasonal component by calendar month. They are not causal effects.

## 6. Forecasting data and chronological design

The primary modelling calendar runs January 2001–July 2024. It contains 283 calendar months: 282 observed months and one imputed month.

| Partition | Period | Calendar rows | Observations used as actuals |
|---|---|---:|---:|
| Training | Jan 2001–Dec 2022 | 264 | 263 observed + 1 imputed model input |
| Validation | Jan–Dec 2023 | 12 | 12 observed |
| Final test | Jan–Jul 2024 | 7 | 7 observed |
| Refit for final test | Jan 2001–Dec 2023 | 276 | 275 observed + 1 imputed model input |

Validation and final test contain observed actuals only. The final test is not used for model selection or parameter tuning.

## 7. Baselines

Two baselines are used:

- **Naive:** repeat the last value available at the forecast origin for every step in the forecast window.
- **Seasonal naive:** use the value from the corresponding month one seasonal cycle earlier.

Baselines are essential reference points. A more complex model is not considered useful merely because it fits the training history or beats another statistical model.

## 8. ARIMA/SARIMA selection

Candidate ARIMA and SARIMA specifications are fitted to log sales, with forecasts evaluated on the original count scale. Candidate selection is performed using the 12-month 2023 validation period. S06, SARIMA(0,1,1)(1,0,0,12), was selected as the primary validation model. S05, SARIMA(1,1,0)(1,0,0,12), was retained as a pre-specified challenger.

A five-fold expanding-window rolling-origin exercise provides a second historical stability check. Each fold forecasts 12 months after a December cutoff, covering forecast years 2018–2022. These folds include the 2020–2021 disruption period and are not expected to have the same difficulty as a stable-market period.

## 9. Residual diagnostics

For S06 and S05, models are fitted on training data through December 2022. The first 12 in-sample residuals are excluded from the diagnostic sample. Checks include residual time series, ACF, histogram, normal Q-Q plot, Jarque–Bera normality test, and Ljung–Box tests at lags 12 and 24.

Absence of statistically significant residual autocorrelation at selected lags does not mean that residuals are independent in every respect or that forecasts are unbiased. Residual normality is assessed separately.

## 10. Final test protocol

The pre-specified S06 primary and S05 challenger are refitted through December 2023, then forecast January–July 2024. Saved naive and seasonal-naive baseline forecasts are evaluated on the same seven actual months. No model is switched after observing the final-test ranking.

The output also includes signed error defined as `actual - predicted`:

- positive signed error: underprediction;
- negative signed error: overprediction.

The reported exponentiated log-scale model forecast is not bias-corrected to a conditional mean. The exponentiated log prediction is median-scale; this distinction matters when interpreting an asymmetric, log-transformed target.

## 11. Metrics

- **MAE:** average absolute forecast error, in registrations.
- **RMSE:** square root of mean squared error, in registrations; more sensitive to large misses.
- **MAPE:** mean absolute percentage error; can be unstable when actual values are small.
- **WAPE:** sum of absolute errors divided by sum of actual values; reported as a percentage.
- **sMAPE:** symmetric percentage error variant; its exact implementation is in the experiment scripts.

Metric values are comparable only when models are evaluated on the same actual months and same forecast setup.

## 12. Forecast uncertainty audit

The uncertainty audit uses saved historical rolling-origin forecasts from 2018–2022. It reports error distributions, fold metrics, pooled comparisons, and horizon buckets. These are empirical historical diagnostics, not calibrated prediction intervals.

Each fold forecasts January through December. Therefore, a given forecast horizon is tied to a particular calendar month across folds (for example, horizon 1 is January and horizon 4 is April). Differences between horizon buckets are confounded with calendar-month effects and must not be presented as a pure effect of forecast lead time.
