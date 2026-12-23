
"""
DAY 14 - LESSON 26

AR, MA, ARMA and ARIMA Forecasting

Dataset:
Synthetic monthly EV sales (2019-2024)

Experiments:
1. Naive baseline
2. ARIMA(1,1,0) - AR component
3. ARIMA(0,1,1) - MA component
4. ARIMA(1,1,1) - AR + MA
5. ARIMA(2,1,1)
6. ARIMA(1,1,2)

Workflow:
- Historical model fitting
- Validation-based model selection
- Final model refitting
- Independent test evaluation
- Forecast confidence intervals

Metrics:
- MAE
- RMSE
- MAPE
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from statsmodels.tsa.arima.model import ARIMA

# ============================================================
# STEP 1: PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "week-01-ml-foundations"
    / "outputs"
    / "time-series-fundamentals"
    / "monthly_ev_sales_timeseries.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "week-01-ml-foundations"
    / "outputs"
    / "arima-forecasting"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Run Lesson 24 first."
    )

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"],
    index_col="date"
)

sales = (
    df["sales"]
    .astype(float)
    .asfreq("MS")
)

if sales.isna().any():

    raise ValueError(
        "Missing values found in monthly sales data."
    )

print("\n========== DATASET INFORMATION ==========")

print(f"Total Observations: {len(sales)}")

print(f"Start Date: {sales.index.min()}")

print(f"End Date: {sales.index.max()}")


# ============================================================
# STEP 3: TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# Last 12 months reserved for final testing.

train = sales.iloc[:-12]

test = sales.iloc[-12:]


# Last 12 months of training used for validation.

fit_train = train.iloc[:-12]

validation = train.iloc[-12:]


print("\n========== DATA SPLIT ==========")

print(f"Model Fitting Samples: {len(fit_train)}")

print(f"Validation Samples: {len(validation)}")

print(f"Final Training Samples: {len(train)}")

print(f"Test Samples: {len(test)}")

print(f"Validation Start: {validation.index.min()}")

print(f"Validation End: {validation.index.max()}")

print(f"Test Start: {test.index.min()}")

print(f"Test End: {test.index.max()}")


# ============================================================
# STEP 4: DEFINE FORECAST EVALUATION METRICS
# ============================================================

def calculate_metrics(
    actual,
    predicted
):

    actual = np.asarray(actual)

    predicted = np.asarray(predicted)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = np.sqrt(mse)

    mape = (
        mean_absolute_percentage_error(
            actual,
            predicted
        ) * 100
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape
    }


# ============================================================
# STEP 5: DEFINE ARIMA MODEL CONFIGURATIONS
# ============================================================

model_specs = {

    "ARIMA (1,1,0) - AR": (1, 1, 0),

    "ARIMA (0,1,1) - MA": (0, 1, 1),

    "ARIMA (1,1,1) - ARMA": (1, 1, 1),

    "ARIMA (2,1,1)": (2, 1, 1),

    "ARIMA (1,1,2)": (1, 1, 2)

}


# ============================================================
# STEP 6: NAIVE BASELINE FORECAST
# ============================================================

naive_validation_forecast = np.repeat(
    fit_train.iloc[-1],
    len(validation)
)

naive_validation_metrics = calculate_metrics(
    validation,
    naive_validation_forecast
)

print("\n========== NAIVE VALIDATION BASELINE ==========")

for metric, value in naive_validation_metrics.items():

    print(f"{metric}: {value:.4f}")


# ============================================================
# STEP 7: FIT AND EVALUATE ARIMA CANDIDATES
# ============================================================

validation_results = []

fitted_validation_models = {}

validation_forecasts = {}

print("\n========== ARIMA VALIDATION RESULTS ==========")

for model_name, order in model_specs.items():

    print(f"\nTraining: {model_name}")

    try:

        model = ARIMA(
            fit_train,
            order=order,
            trend="t"
        )

        fitted_model = model.fit()

        forecast = fitted_model.forecast(
            steps=len(validation)
        )

        metrics = calculate_metrics(
            validation,
            forecast
        )

        validation_results.append({

            "Model": model_name,

            "Order": str(order),

            "AIC": fitted_model.aic,

            **metrics

        })

        fitted_validation_models[
            model_name
        ] = fitted_model

        validation_forecasts[
            model_name
        ] = forecast

        print(f"AIC: {fitted_model.aic:.4f}")

        print(f"MAE: {metrics['MAE']:.4f}")

        print(f"RMSE: {metrics['RMSE']:.4f}")

        print(f"MAPE: {metrics['MAPE']:.2f}%")

    except Exception as error:

        print(
            f"Model failed: {model_name}"
        )

        print(f"Reason: {error}")


if not validation_results:

    raise RuntimeError(
        "No ARIMA model fitted successfully."
    )


# ============================================================
# STEP 8: VALIDATION COMPARISON
# ============================================================

validation_df = pd.DataFrame(
    validation_results
)

validation_df = validation_df.sort_values(
    by="RMSE",
    ascending=True
)

print("\n========== VALIDATION MODEL RANKING ==========")

print(
    validation_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# STEP 9: SELECT BEST MODEL USING VALIDATION RMSE
# ============================================================

best_model_name = validation_df.iloc[0]["Model"]

best_order = model_specs[
    best_model_name
]

print("\n========== SELECTED MODEL ==========")

print(f"Selected Model: {best_model_name}")

print(f"Selected Order: {best_order}")

print(
    f"Validation RMSE: "
    f"{validation_df.iloc[0]['RMSE']:.4f}"
)


# ============================================================
# STEP 10: REFIT SELECTED MODEL ON ALL TRAINING DATA
# ============================================================

final_model = ARIMA(
    train,
    order=best_order,
    trend="t"
)

final_fit = final_model.fit()

print("\n========== FINAL MODEL SUMMARY ==========")

print(final_fit.summary())


# ============================================================
# STEP 11: FORECAST FINAL TEST PERIOD
# ============================================================

forecast_result = final_fit.get_forecast(
    steps=len(test)
)

forecast_mean = forecast_result.predicted_mean

confidence_interval = (
    forecast_result.conf_int()
)

lower_bound = confidence_interval.iloc[:, 0]

upper_bound = confidence_interval.iloc[:, 1]


# ============================================================
# STEP 12: NAIVE TEST BASELINE
# ============================================================

naive_test_forecast = pd.Series(
    np.repeat(
        train.iloc[-1],
        len(test)
    ),
    index=test.index,
    name="Naive Forecast"
)


# ============================================================
# STEP 13: FINAL TEST EVALUATION
# ============================================================

arima_test_metrics = calculate_metrics(
    test,
    forecast_mean
)

naive_test_metrics = calculate_metrics(
    test,
    naive_test_forecast
)

test_results = pd.DataFrame([

    {
        "Model": best_model_name,
        **arima_test_metrics
    },

    {
        "Model": "Naive Baseline",
        **naive_test_metrics
    }

])

print("\n========== FINAL TEST EVALUATION ==========")

print(
    test_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# STEP 14: CREATE FORECAST DATAFRAME
# ============================================================

forecast_df = pd.DataFrame({

    "actual_sales": test,

    "arima_forecast": forecast_mean,

    "naive_forecast": naive_test_forecast,

    "lower_confidence_interval": lower_bound,

    "upper_confidence_interval": upper_bound

})


print("\n========== TEST FORECAST PREVIEW ==========")

print(forecast_df.round(2))


# ============================================================
# STEP 15: VISUALIZE VALIDATION MODEL COMPARISON
# ============================================================

plt.figure(figsize=(11, 5))

plt.bar(
    validation_df["Model"],
    validation_df["RMSE"]
)

plt.title(
    "ARIMA Model Selection - Validation RMSE"
)

plt.xlabel("Model")

plt.ylabel("Validation RMSE")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.grid(
    axis="y"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "arima_validation_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 16: VISUALIZE FINAL FORECAST
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    train.index,
    train,
    label="Training Sales"
)

plt.plot(
    test.index,
    test,
    marker="o",
    label="Actual Test Sales"
)

plt.plot(
    forecast_mean.index,
    forecast_mean,
    marker="o",
    linestyle="--",
    label=best_model_name
)

plt.plot(
    naive_test_forecast.index,
    naive_test_forecast,
    linestyle=":",
    label="Naive Baseline"
)

plt.fill_between(
    test.index,
    lower_bound,
    upper_bound,
    alpha=0.2,
    label="95% Confidence Interval"
)

plt.title(
    "Monthly EV Sales: ARIMA Forecast vs Actual"
)

plt.xlabel("Date")

plt.ylabel("EV Sales")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "arima_test_forecast.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 17: SAVE RESULTS
# ============================================================

validation_df.to_csv(
    OUTPUT_DIR / "arima_validation_results.csv",
    index=False
)

test_results.to_csv(
    OUTPUT_DIR / "arima_test_metrics.csv",
    index=False
)

forecast_df.to_csv(
    OUTPUT_DIR / "arima_test_forecast.csv"
)


# ============================================================
# STEP 18: FINAL SUMMARY
# ============================================================

print("\n========== FINAL PROJECT SUMMARY ==========")

print(f"Selected Model: {best_model_name}")

print(f"ARIMA Order: {best_order}")

print(f"Training Samples: {len(train)}")

print(f"Validation Samples: {len(validation)}")

print(f"Test Samples: {len(test)}")

print(
    f"Test ARIMA RMSE: "
    f"{arima_test_metrics['RMSE']:.4f}"
)

print(
    f"Test Naive RMSE: "
    f"{naive_test_metrics['RMSE']:.4f}"
)

print("\n========== GENERATED FILES ==========")

for path in OUTPUT_DIR.iterdir():

    if path.is_file():

        print(path)

print("\nARIMA FORECASTING EXPERIMENT COMPLETED!")
