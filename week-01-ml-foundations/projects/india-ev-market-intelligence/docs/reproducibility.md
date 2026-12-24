# Reproducibility Checklist

## Before running

- [ ] Use the repository's `.venv` Python interpreter.
- [ ] Install dependencies from the root `requirements.txt`.
- [ ] Obtain the referenced source data and check its current terms/licence.
- [ ] Load the relevant category-month data into PostgreSQL.
- [ ] Confirm `fact_ev_category_monthly` contains `month_date`, `sales_quantity`, and `vehicle_class_id`.
- [ ] Confirm PostgreSQL is reachable from the machine running the extraction.

## Run order

Run the scripts from the repository root, in sequence:

1. `25_extract_india_ev_data.py`
2. `26_eda_india_ev_sales.py`
3. `27_distribution_histogram_fix.py`
4. `28_temporal_change_outliers.py`
5. `29_stl_decomposition.py`
6. `30_prepare_forecasting_datasets.py`
7. `31_create_forecasting_splits.py`
8. `32_arima_sarima_model_selection.py`
9. `33_rolling_origin_validation.py`
10. `34_sarima_residual_diagnostics.py`
11. `35_final_test_evaluation.py`
12. `36_create_clean_final_test_charts.py`
13. `37_forecast_uncertainty_audit.py`

Each script consumes files created by earlier scripts. If an earlier step is rerun, rerun downstream steps so the reports and charts are based on a consistent set of outputs.

## Automated unit tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The committed suite is `tests/test_india_ev_forecasting.py`. Its 19 tests cover selected calculation and data-handling behaviours plus compilation of experiment scripts 25–37.

The tests do not connect to PostgreSQL, rebuild all outputs, fit every candidate model, or validate the entire pipeline end to end. Run the workflow itself to verify those integration steps.

## Output policy

Generated files are written beneath:

```text
week-01-ml-foundations/outputs/india-ev-forecasting/
```

The working-output directory is ignored by Git. Keep the code, test suite, and documentation under version control. Do not commit the raw CSV, prepared datasets, rolling forecast rows, or other derived data exports until the source terms have been verified.

## Reproducibility notes

- Model fitting can produce slightly different floating-point values across library/platform versions.
- Preserve the chronological cutoffs and model definitions when comparing results.
- Do not use final-test metrics to retune the model and then continue to describe the same period as an untouched test set.
- Retain the source-quality flags: missing May 2011, repeated 2001/2006 profiles, and the August 2024 endpoint concern.
