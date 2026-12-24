# India EV Market Intelligence — Monthly Registration Forecasting

A reproducible time-series analysis of India's aggregated monthly electric-vehicle registration counts, using PostgreSQL, Python, exploratory analysis, statistical forecasting, chronological validation, and forecast-error auditing.

> **Repository context:** This project belongs to the `applied-ml-90-days` learning repository. The project documentation lives in `week-01-ml-foundations/projects/india-ev-market-intelligence/`. Experiment scripts remain in `week-01-ml-foundations/experiments/`, while generated working data and charts remain under `week-01-ml-foundations/outputs/india-ev-forecasting/` and are excluded from Git.

## Project objectives

- Build a clean monthly aggregate from the category-level PostgreSQL fact table.
- Audit missing calendar observations, skew, seasonality, temporal outliers, and suspicious repeated records.
- Prepare a forecasting series without changing the original extracted data.
- Compare simple baselines with ARIMA/SARIMA models using time-ordered validation.
- Preserve a final holdout period for an honest out-of-sample evaluation.
- Examine residual behaviour and the stability of historical forecast errors.

This is a forecasting and analytical portfolio project. It is not a production forecasting service and its model results should not be interpreted as a guarantee of future EV registrations.

## Dataset and target

The analysis uses the category-level monthly EV data referenced as **Detailed India EV Market Data 2001–2024** on [Kaggle](https://www.kaggle.com/datasets/srinrealyf/india-ev-market-data). A [public project referencing the same dataset](https://github.com/RutujaSPawar04/India-EV-Market-Intelligence-PowerBI) describes `ev_cat_01-24.csv` as monthly registrations by vehicle category from January 2001 through August 2024.

The forecasting target is the monthly sum of `sales_quantity` in PostgreSQL table `fact_ev_category_monthly`. The extraction script names this aggregate `total_ev_sales`; the referenced source describes the underlying measure as EV registrations. In this project, interpret it as an **aggregate monthly registration-count series**, not as a verified retail-sales or revenue measure.

| Item | Observed value |
|---|---:|
| Source observations | 283 monthly records |
| Source date span | January 2001–August 2024 |
| Expected calendar months in that span | 284 |
| Missing calendar month | May 2011 |
| Vehicle categories per observed month | 16 |
| Sum of extracted monthly values | 4,489,948 |
| Primary modelling endpoint | July 2024 |
| Endpoint sensitivity observation | August 2024 |

The two largest category totals were `TWO WHEELER(NT)` (2,308,887) and `THREE WHEELER(T)` (1,932,683), together representing approximately 94.5% of the extracted category total. These category totals are descriptive context; the forecasting scripts model the aggregate monthly series.

### Data licensing and redistribution

The dataset is referenced, not bundled. **The dataset's redistribution licence has not been verified for this project.** Obtain the data directly from the source and review the current dataset terms before using or redistributing it. Do not commit the raw source file, derived row-level datasets, or database exports to this repository unless the applicable licence clearly permits that use. The generated working outputs are ignored by `.gitignore`.

## Data-quality findings

1. **Missing May 2011:** the source has no observation for this calendar month. It is not replaced with zero. For STL decomposition and modelling inputs, a derived value of approximately 519.92 is created by interpolation in natural-log space; the prepared data retains the observed value as missing and flags the model-input value with `is_imputed=True`.
2. **Potentially incomplete August 2024 endpoint:** August 2024 is 9,371 versus 127,912 in July 2024 (approximately a 92.67% decrease). It is retained for a sensitivity analysis but excluded from the primary training/evaluation series. This is treated as an endpoint-quality concern, not proven evidence of an error.
3. **Repeated historical profile:** all 12 month-level category values for 2001 and 2006 were found to match across all 16 vehicle classes. This is a suspicious source-quality pattern. It is documented and retained rather than silently deleted or corrected.
4. **Highly skewed target:** monthly values range from 26 to 209,813 in the extracted series. Log-scale analysis is used where appropriate; summary statistics on the original scale remain available.

See [Data quality and preparation](docs/data-quality.md) for the handling rules and audit details.

## Workflow and experiment scripts

Run the numbered scripts from the repository root. They write generated outputs to `week-01-ml-foundations/outputs/india-ev-forecasting/`.

| Script | Purpose | Main output area |
|---|---|---|
| `25_extract_india_ev_data.py` | Aggregate category-level PostgreSQL records to month-level data | Project output root |
| `26_eda_india_ev_sales.py` | Structural validation, profiling, annual summaries, seasonality, and EDA charts | `eda/` |
| `27_distribution_histogram_fix.py` | Log-space distribution histogram with explicit NumPy bin counts | `eda/` |
| `28_temporal_change_outliers.py` | Trailing robust outlier analysis on monthly log changes | `eda/temporal-outliers/` |
| `29_stl_decomposition.py` | Robust STL decomposition and endpoint sensitivity analysis | `eda/stl-decomposition/` |
| `30_prepare_forecasting_datasets.py` | Build primary and endpoint-sensitivity model inputs | `prepared/` |
| `31_create_forecasting_splits.py` | Chronological split and naive baselines | `modeling/chronological-splits/` |
| `32_arima_sarima_model_selection.py` | Candidate ARIMA/SARIMA search on 2023 validation | `modeling/arima-sarima-selection/` |
| `33_rolling_origin_validation.py` | Five expanding-window, 12-month historical validation folds | `modeling/rolling-origin-validation/` |
| `34_sarima_residual_diagnostics.py` | Residual diagnostics for shortlisted SARIMA candidates | `modeling/sarima-residual-diagnostics/` |
| `35_final_test_evaluation.py` | Refit pre-specified SARIMA models and evaluate Jan–Jul 2024 | `modeling/final-test-evaluation/` |
| `36_create_clean_final_test_charts.py` | Clean final-test charts; no model refitting | `modeling/final-test-evaluation/clean-charts/` |
| `37_forecast_uncertainty_audit.py` | Historical error, fold, and lead-month profile audit | `modeling/forecast-uncertainty-audit/` |

Detailed design decisions are in [Methodology](docs/methodology.md). Results and caveats are in [Model evaluation](docs/model-evaluation.md).

## Modelling design

- **Primary series:** January 2001–July 2024, with the single missing calendar month represented by a flagged derived input value.
- **Training:** January 2001–December 2022 (264 calendar months; 263 observed and one imputed).
- **Validation:** January–December 2023 (12 observed months).
- **Final test:** January–July 2024 (7 observed months).
- **Final refit period:** January 2001–December 2023 (276 calendar months; 275 observed and one imputed).
- **Validation-selected primary model:** SARIMA(0,1,1)(1,0,0,12), called S06 in the experiment outputs.
- **Pre-specified challenger:** SARIMA(1,1,0)(1,0,0,12), called S05.
- **Baselines:** naive and seasonal naive.

Model choice is made with the validation period, not by switching models after inspecting the final test. This matters because the naive baseline performs better than either SARIMA model on final-test WAPE and MAE, while SARIMA has a marginally lower RMSE.

## Key results at a glance

| Evaluation | Model | WAPE |
|---|---|---:|
| 2023 validation | S06: SARIMA(0,1,1)(1,0,0,12) | 10.41% |
| 2023 validation | S05: SARIMA(1,1,0)(1,0,0,12) | 10.66% |
| 2023 validation | Naive baseline | 18.35% |
| Jan–Jul 2024 final test | Naive baseline | 16.94% |
| Jan–Jul 2024 final test | S05 challenger | 18.21% |
| Jan–Jul 2024 final test | S06 primary | 18.22% |
| Jan–Jul 2024 final test | Seasonal naive | 20.61% |

The final test contains only seven months, so the ranking should be interpreted cautiously. Full metric tables, monthly error direction, residual diagnostics, interval caveats, and historical rolling-origin results are in [Model evaluation](docs/model-evaluation.md).

## Reproducing the project

### 1. Environment

From the repository root in PowerShell:

```powershell
cd D:\Machine_Learning\applied-ml-90-days

.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

The current dependency list includes NumPy, pandas, Matplotlib, scikit-learn, SciPy, statsmodels, Plotly, psycopg2-binary, pytest, and tabulate.

### 2. PostgreSQL prerequisite

The database must contain `fact_ev_category_monthly` with at least these fields:

- `month_date`
- `sales_quantity`
- `vehicle_class_id`

The extraction query groups by `month_date`, sums `sales_quantity`, and counts distinct `vehicle_class_id`. Run:

```powershell
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\25_extract_india_ev_data.py
```

The script prompts for PostgreSQL host, port, database, username, and password. The password is requested with a masked prompt; do not add credentials to source files.

### 3. Run the analysis in order

After extraction, execute scripts `26` through `37` in numerical order. Example:

```powershell
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\26_eda_india_ev_sales.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\27_distribution_histogram_fix.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\28_temporal_change_outliers.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\29_stl_decomposition.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\30_prepare_forecasting_datasets.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\31_create_forecasting_splits.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\32_arima_sarima_model_selection.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\33_rolling_origin_validation.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\34_sarima_residual_diagnostics.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\35_final_test_evaluation.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\36_create_clean_final_test_charts.py
.\.venv\Scripts\python.exe .\week-01-ml-foundations\experiments\37_forecast_uncertainty_audit.py
```

Each step expects outputs from earlier steps. Do not run later steps against stale or partially generated output folders.

### 4. Run automated tests

The repository-level unit-test suite currently contains 19 tests covering selected data-preparation, calendar, metric, baseline, rolling-origin, uncertainty, and script-compilation behaviours:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Recorded local verification: **19 passed** on Python 3.13.5 with pytest 9.2.0. These are unit tests; they do not constitute a full PostgreSQL integration test or a fresh end-to-end refit of every statistical model.

## Repository layout

```text
applied-ml-90-days/
├── requirements.txt
├── tests/
│   └── test_india_ev_forecasting.py
└── week-01-ml-foundations/
    ├── experiments/
    │   ├── 25_extract_india_ev_data.py
    │   ├── 26_eda_india_ev_sales.py
    │   ├── ...
    │   └── 37_forecast_uncertainty_audit.py
    ├── outputs/
    │   └── india-ev-forecasting/   # generated locally; Git-ignored
    └── projects/
        └── india-ev-market-intelligence/
            ├── README.md
            └── docs/
```

## Limitations and interpretation

- The source has one missing month, a duplicated-looking 2001/2006 monthly profile, and a potentially incomplete August 2024 endpoint. These issues limit confidence in the historical series.
- The final holdout has only seven months. A small test window can produce unstable rankings and does not establish robust long-term superiority.
- The rolling-origin folds include the extraordinary low-activity period in 2020–2021; large errors reflect structural disruption as well as model limitations.
- The forecast-horizon bucket audit uses annual January–December forecast sequences. Horizon is therefore confounded with calendar month; the bucket differences must not be described as a pure lead-time effect.
- Residuals are non-normal. The exponentiated log-scale prediction intervals are wide and their seven-month empirical coverage is not a reliable guarantee of future coverage.
- Historical error quantiles are descriptive diagnostics, not calibrated prediction intervals.
- No causal interpretation is made. The model does not include policy, macroeconomic, charging-infrastructure, manufacturer, or state-level explanatory variables.

## Project status

Completed: extraction workflow, EDA, data-quality audit, forecasting dataset preparation, chronological split, baseline and statistical model comparisons, rolling-origin validation, residual diagnostics, final holdout evaluation, uncertainty audit, and 19 unit tests.

Not claimed as completed: production deployment, live automated data refresh, full integration testing, calibrated probabilistic forecasting, or causal market analysis.
