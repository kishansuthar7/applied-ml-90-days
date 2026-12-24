# Model Evaluation and Findings

## 1. Evaluation protocol

The project uses a chronological design:

- Training: January 2001–December 2022.
- Validation: January–December 2023.
- Final test: January–July 2024.

S06 was selected as primary using 2023 validation performance. S05 was retained as the challenger. The final test is reported as-is; the model is not changed after observing those results.

## 2. 2023 validation results

The selected S06 model outperformed the simple baselines on the fixed-origin 2023 validation window.

| Model | WAPE | RMSE |
|---|---:|---:|
| S06 — SARIMA(0,1,1)(1,0,0,12) | **10.41%** | **17,614.24** |
| S05 — SARIMA(1,1,0)(1,0,0,12) | 10.66% | 18,293.12 |
| Naive | 18.35% | 29,461 |
| Seasonal naive | 33.11% | 45,561 |

This validation result motivated the S06 primary designation. It does not guarantee that S06 will outperform on later months.

## 3. Expanding-window rolling-origin validation

Six model/baseline candidates were evaluated over five expanding-window folds, each producing a 12-month forecast. The combined forecast set contains 360 model-month rows. Forecast years cover 2018–2022.

| Model | Pooled WAPE | Pooled RMSE |
|---|---:|---:|
| S05 — SARIMA(1,1,0)(1,0,0,12) | **36.50%** | **16,871.14** |
| S06 — SARIMA(0,1,1)(1,0,0,12) | 36.85% | 17,088.88 |
| SARIMA(1,1,1)(1,0,0,12) | 37.75% | — |
| Naive | 39.63% | — |
| ARIMA(0,1,1) | 40.82% | — |
| Seasonal naive | 58.35% | — |

S05 was marginally better than S06 on pooled rolling-origin WAPE, while S06 had been marginally better on the 2023 fixed-origin validation period. The results show that model rankings vary by evaluation window. The 2020–2021 folds were particularly difficult and include extreme low-activity observations.

## 4. Residual diagnostics

The residual diagnostics were calculated after dropping the first 12 in-sample residuals (252 residuals retained).

| Diagnostic | S06 | S05 |
|---|---:|---:|
| AIC | 192.164 | 193.839 |
| Residual mean | 0.02377 | 0.02244 |
| Residual standard deviation | 0.35136 | 0.35260 |
| Ljung–Box p-value, lag 12 | 0.760 | 0.562 |
| Ljung–Box p-value, lag 24 | 0.563 | 0.403 |
| Jarque–Bera normality test | p approximately 0 | p approximately 0 |

At the tested lags, the Ljung–Box results do not provide evidence of remaining autocorrelation at the 5% level. The residuals are nevertheless strongly non-normal, with pronounced tail behaviour. The diagnostics do not prove that the model is correctly specified or that its uncertainty intervals are calibrated.

## 5. Final test: January–July 2024

The final test has seven actual months. The comparison below is on the original registration-count scale.

| Model | MAE | RMSE | MAPE | WAPE | sMAPE |
|---|---:|---:|---:|---:|---:|
| Naive | **23,504.86** | 31,674.80 | **16.47%** | **16.94%** | **16.18%** |
| S05 challenger | 25,256.43 | 31,067.79 | 18.38% | 18.21% | 17.39% |
| S06 primary | 25,280.10 | **31,065.55** | 18.40% | 18.22% | 17.41% |
| Seasonal naive | 28,586.86 | 36,032.50 | — | 20.61% | — |

Interpretation:

- Naive had the lowest MAE, MAPE, WAPE, and sMAPE on this seven-month test.
- S06 had the lowest RMSE, but its RMSE advantage over naive was small (approximately 609 in the reported units).
- S05 and S06 had almost identical final-test performance.
- The test result does not invalidate the earlier validation selection; it shows that the selected statistical model did not beat the simplest baseline on most final-test metrics.
- Seven months is a short evaluation period. These results should not be generalized into a claim that naive forecasting is always superior.

## 6. Error direction

The signed error convention is `actual - predicted`. The mean signed error was approximately:

| Model | Mean signed error | Interpretation |
|---|---:|---|
| S06 | −8,063 | Average overprediction |
| S05 | −8,063 (approximately) | Average overprediction |
| Naive | −3,229 | Smaller average overprediction |

The SARIMA models overpredicted on average over the final seven months. Monthly errors were not uniform: March 2024 was materially underpredicted, while several later months were overpredicted.

## 7. Prediction intervals

The reported 95% SARIMA intervals covered all seven final-test observations. However, the intervals were extremely wide: median interval width was approximately 419,652, and the median upper-to-lower bound ratio was about 10.32. A 7/7 coverage result on such a small test set does not establish calibrated coverage.

The residuals were non-normal, so Gaussian normal-theory interval assumptions deserve caution. The intervals should be treated as exploratory and not as a reliable service-level uncertainty guarantee. The point estimate obtained by exponentiating a log-scale forecast is median-scale, not a bias-corrected conditional mean.

## 8. Historical uncertainty and horizon buckets

Historical rolling-origin error analysis showed large misses in 2020 and 2021. For example, the 2020 April and May observations were exceptionally low compared with forecasts generated from pre-disruption training history. These cases demonstrate sensitivity to structural breaks and abrupt changes.

The bucket-level WAPE results were:

| Forecast sequence bucket | S06 | S05 | Naive |
|---|---:|---:|---:|
| 1–3 months | 16.16% | 15.99% | 18.19% |
| 4–6 months | 49.07% | 48.80% | 43.48% |
| 7–9 months | 36.55% | 36.03% | 40.85% |
| 10–12 months | 43.12% | 42.73% | 49.50% |

**Important interpretation caveat:** each annual fold forecasts January to December. Therefore, the first horizon bucket always represents early calendar months, the second bucket represents spring months, and so on. These bucket values are a combined lead-month/calendar-month profile, not an isolated forecast-horizon effect.

Historical error quantiles are descriptive summaries of the observed backtest errors. They are not calibrated prediction intervals and should not be used as guaranteed future bounds.

## 9. Overall conclusion

S06 was the best candidate on the selected 2023 validation window and was retained as the pre-specified primary model. Across five historical rolling-origin folds S05 was marginally better on pooled WAPE. On the final seven-month holdout, naive was better on WAPE and most other reported metrics, while S06 was marginally better on RMSE.

The main project conclusion is not that one model wins in every setting. It is that baseline comparison, chronological validation, residual checks, data-quality controls, and transparent final-test reporting materially change how a forecasting result should be interpreted. For an operational forecast, this work would need a longer evaluation period, verified upstream data, model monitoring, structural-break handling, and calibrated uncertainty estimates.
