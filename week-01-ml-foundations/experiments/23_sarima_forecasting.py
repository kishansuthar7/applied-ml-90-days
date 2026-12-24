
"""
DAY 14 - LESSON 27
ARIMA vs SARIMA Forecasting

Dataset: Monthly synthetic EV sales (2019-2024)

Models:
1. ARIMA
2. SARIMA
3. Naive Baseline
4. Seasonal Naive Baseline

Evaluation:
- MAE
- MSE
- RMSE
- MAPE

Visualizations:
- Interactive validation comparison
- Interactive final forecast
- Interactive monthly sales pattern
- Interactive residual analysis
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from statsmodels.tsa.statespace.sarimax import SARIMAX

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
    / "sarima-forecasting"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEASONAL_PERIOD = 12
FORECAST_HORIZON = 12
MAX_ITERATIONS = 500


# ============================================================
# STEP 2: HELPER FUNCTIONS
# ============================================================

def calculate_metrics(actual, predicted):
    """Calculate forecasting evaluation metrics."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted lengths must match."
        )

    if np.any(actual == 0):
        raise ValueError(
            "MAPE cannot be calculated when actual values contain zero."
        )

    mse = mean_squared_error(actual, predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAPE": (
            mean_absolute_percentage_error(
                actual,
                predicted
            ) * 100
        )
    }


def fit_model(series, order, seasonal_order, trend):
    """Fit one SARIMAX model and capture warnings."""

    model = SARIMAX(
        endog=series,
        order=order,
        seasonal_order=seasonal_order,
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")

        fitted = model.fit(
            disp=False,
            maxiter=MAX_ITERATIONS
        )

    return fitted, captured


def generate_forecast(model, steps, forecast_index):
    """Generate forecast and 95% confidence interval."""

    result = model.get_forecast(
        steps=steps
    )

    confidence_interval = result.conf_int(
        alpha=0.05
    )

    forecast = pd.Series(
        np.asarray(result.predicted_mean, dtype=float),
        index=forecast_index
    )

    lower = pd.Series(
        confidence_interval.iloc[:, 0].to_numpy(),
        index=forecast_index
    )

    upper = pd.Series(
        confidence_interval.iloc[:, 1].to_numpy(),
        index=forecast_index
    )

    values = np.concatenate([
        forecast.to_numpy(),
        lower.to_numpy(),
        upper.to_numpy()
    ])

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite forecast or confidence interval values found."
        )

    if np.any(lower.to_numpy() > upper.to_numpy()):
        raise ValueError(
            "Invalid confidence interval boundaries."
        )

    return forecast, lower, upper


def save_interactive_chart(fig, filename):
    """Save a Plotly chart as an interactive HTML file."""

    output_path = OUTPUT_DIR / filename

    fig.write_html(
        str(output_path),
        include_plotlyjs="cdn",
        full_html=True
    )

    return output_path


# ============================================================
# STEP 3: LOAD DATASET
# ============================================================

print("\n========== DATASET INFORMATION ==========")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Run Lesson 24 first."
    )

raw_df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"]
)

if not {"date", "sales"}.issubset(raw_df.columns):
    raise ValueError(
        "CSV must contain date and sales columns."
    )

sales = (
    raw_df
    .set_index("date")["sales"]
    .astype(float)
    .sort_index()
    .asfreq("MS")
)

if sales.isna().any():
    raise ValueError(
        "Missing monthly observations detected."
    )

if len(sales) < 48:
    raise ValueError(
        "At least 48 monthly observations are required."
    )

print(f"Total Observations: {len(sales)}")
print(f"Start Date: {sales.index.min().date()}")
print(f"End Date: {sales.index.max().date()}")


# ============================================================
# STEP 4: TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train = sales.iloc[:-FORECAST_HORIZON]

test = sales.iloc[-FORECAST_HORIZON:]

fit_train = train.iloc[:-FORECAST_HORIZON]

validation = train.iloc[-FORECAST_HORIZON:]

print("\n========== DATA SPLIT ==========")

print(f"Model Fitting: {len(fit_train)}")
print(f"Validation: {len(validation)}")
print(f"Final Training: {len(train)}")
print(f"Final Test: {len(test)}")

print(
    f"Validation Period: "
    f"{validation.index.min().date()} to "
    f"{validation.index.max().date()}"
)

print(
    f"Test Period: "
    f"{test.index.min().date()} to "
    f"{test.index.max().date()}"
)


# ============================================================
# STEP 5: CREATE BASELINE FORECASTS
# ============================================================

naive_validation = pd.Series(
    np.repeat(
        float(fit_train.iloc[-1]),
        len(validation)
    ),
    index=validation.index
)

seasonal_naive_validation = pd.Series(
    fit_train.iloc[-SEASONAL_PERIOD:].to_numpy(),
    index=validation.index
)

validation_rows = []

for name, prediction in [
    ("Naive Baseline", naive_validation),
    ("Seasonal Naive Baseline", seasonal_naive_validation)
]:

    metrics = calculate_metrics(
        validation,
        prediction
    )

    validation_rows.append({
        "Model": name,
        "Type": "Baseline",
        "Order": "-",
        "Seasonal Order": "-",
        "AIC": np.nan,
        "Converged": True,
        **metrics
    })


# ============================================================
# STEP 6: DEFINE MODEL CONFIGURATIONS
# ============================================================

# The synthetic series has a deterministic linear trend
# and a recurring annual pattern.
#
# We compare seasonal AR structures without automatically
# applying seasonal differencing to every candidate.
#
# trend="ct" represents constant + linear trend.
#
# For ARIMA(1,1,2), trend="t" is used.

model_specs = {

    "ARIMA (1,1,2)": {
        "order": (1, 1, 2),
        "seasonal_order": (0, 0, 0, 0),
        "trend": "t",
        "type": "ARIMA"
    },

    "SARIMA (1,0,0)(1,0,0,12)": {
        "order": (1, 0, 0),
        "seasonal_order": (1, 0, 0, 12),
        "trend": "ct",
        "type": "SARIMA"
    },

    "SARIMA (1,0,1)(1,0,0,12)": {
        "order": (1, 0, 1),
        "seasonal_order": (1, 0, 0, 12),
        "trend": "ct",
        "type": "SARIMA"
    },

    "SARIMA (0,0,1)(1,0,0,12)": {
        "order": (0, 0, 1),
        "seasonal_order": (1, 0, 0, 12),
        "trend": "ct",
        "type": "SARIMA"
    },

    "SARIMA (0,0,0)(1,0,0,12)": {
        "order": (0, 0, 0),
        "seasonal_order": (1, 0, 0, 12),
        "trend": "ct",
        "type": "SARIMA"
    }

}


# ============================================================
# STEP 7: FIT VALIDATION MODELS
# ============================================================

print("\n========== VALIDATION MODEL EXPERIMENTS ==========")

candidate_rows = []

for model_name, config in model_specs.items():

    print(f"\nFitting: {model_name}")

    try:

        fitted, captured_warnings = fit_model(
            fit_train,
            config["order"],
            config["seasonal_order"],
            config["trend"]
        )

        converged = bool(
            fitted.mle_retvals.get("converged", False)
        )

        forecast, _, _ = generate_forecast(
            fitted,
            len(validation),
            validation.index
        )

        metrics = calculate_metrics(
            validation,
            forecast
        )

        candidate_rows.append({

            "Model": model_name,
            "Type": config["type"],
            "Order": str(config["order"]),
            "Seasonal Order": str(config["seasonal_order"]),
            "AIC": float(fitted.aic),
            "Converged": converged,
            "Warnings": len(captured_warnings),
            **metrics

        })

        print(f"AIC: {fitted.aic:.3f}")
        print(f"Validation MAE: {metrics['MAE']:.3f}")
        print(f"Validation RMSE: {metrics['RMSE']:.3f}")
        print(f"Validation MAPE: {metrics['MAPE']:.2f}%")
        print(f"Converged: {converged}")

        if captured_warnings:
            print(
                f"Warnings captured: {len(captured_warnings)}"
            )

    except Exception as error:  # noqa: BLE001

        print(
            f"Skipped {model_name}: "
            f"{type(error).__name__}: {error}"
        )


if not candidate_rows:
    raise RuntimeError(
        "No ARIMA/SARIMA model could be fitted."
    )


# ============================================================
# STEP 8: VALIDATION MODEL RANKING
# ============================================================

candidate_df = pd.DataFrame(
    candidate_rows
)

converged_df = candidate_df[
    candidate_df["Converged"]
].copy()

if converged_df.empty:
    raise RuntimeError(
        "No candidate model converged successfully."
    )

all_validation_df = pd.concat(
    [
        pd.DataFrame(validation_rows),
        candidate_df
    ],
    ignore_index=True,
    sort=False
)

all_validation_df = all_validation_df.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\n========== VALIDATION MODEL RANKING ==========")

print(
    all_validation_df[
        [
            "Model",
            "RMSE",
            "MAE",
            "MAPE",
            "AIC",
            "Converged"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


# ============================================================
# STEP 9: SELECT BEST CONVERGED MODEL
# ============================================================

ranked_candidates = converged_df.sort_values(
    "RMSE"
)

best_model_name = None
best_config = None
final_fit = None

print("\n========== FINAL MODEL REFIT ==========")

# If the best validation candidate does not converge
# during refitting, try the next candidate.

for _, row in ranked_candidates.iterrows():

    candidate_name = row["Model"]

    config = model_specs[candidate_name]

    print(f"Trying: {candidate_name}")

    try:

        fitted, captured_warnings = fit_model(
            train,
            config["order"],
            config["seasonal_order"],
            config["trend"]
        )

        converged = bool(
            fitted.mle_retvals.get("converged", False)
        )

        if not converged:
            print(
                "Refit did not converge. Trying next candidate."
            )
            continue

        # Verify forecast stability before accepting the model.

        generate_forecast(
            fitted,
            len(test),
            test.index
        )

        final_fit = fitted
        best_model_name = candidate_name
        best_config = config

        print("Final refit converged successfully!")

        break

    except Exception as error:  # noqa: BLE001

        print(
            f"Refit skipped: {type(error).__name__}: {error}"
        )


if final_fit is None:
    raise RuntimeError(
        "No candidate passed final refit checks."
    )

best_validation_row = candidate_df[
    candidate_df["Model"] == best_model_name
].iloc[0]

print(f"\nSelected Model: {best_model_name}")
print(f"Order: {best_config['order']}")
print(f"Seasonal Order: {best_config['seasonal_order']}")
print(
    f"Validation RMSE: "
    f"{best_validation_row['RMSE']:.3f}"
)

print("\n========== FINAL MODEL SUMMARY ==========")
print(final_fit.summary())


# ============================================================
# STEP 10: GENERATE FINAL TEST FORECAST
# ============================================================

forecast_mean, lower_bound, upper_bound = generate_forecast(
    final_fit,
    len(test),
    test.index
)


# ============================================================
# STEP 11: TEST BASELINES
# ============================================================

naive_test = pd.Series(
    np.repeat(
        float(train.iloc[-1]),
        len(test)
    ),
    index=test.index
)

seasonal_naive_test = pd.Series(
    train.iloc[-SEASONAL_PERIOD:].to_numpy(),
    index=test.index
)


# ============================================================
# STEP 12: FINAL TEST EVALUATION
# ============================================================

test_predictions = {

    best_model_name: forecast_mean,

    "Naive Baseline": naive_test,

    "Seasonal Naive Baseline": seasonal_naive_test

}

test_rows = []

print("\n========== FINAL TEST RESULTS ==========")

for model_name, prediction in test_predictions.items():

    metrics = calculate_metrics(
        test,
        prediction
    )

    test_rows.append({
        "Model": model_name,
        **metrics
    })

    print(f"\nModel: {model_name}")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.3f}")


test_metrics_df = pd.DataFrame(
    test_rows
).sort_values("RMSE")


# ============================================================
# STEP 13: FORECAST TABLE
# ============================================================

forecast_df = pd.DataFrame({

    "actual_sales": test,

    "selected_model_forecast": forecast_mean,

    "naive_forecast": naive_test,

    "seasonal_naive_forecast": seasonal_naive_test,

    "lower_95_interval": lower_bound,

    "upper_95_interval": upper_bound

})

print("\n========== FORECAST PREVIEW ==========")

print(
    forecast_df.round(2).to_string()
)


# ============================================================
# STEP 14: RESIDUALS
# ============================================================

residuals = pd.Series(
    np.asarray(final_fit.resid, dtype=float),
    index=train.index,
    name="residual"
)

residual_df = pd.DataFrame({
    "actual_sales": train,
    "residual": residuals
})


# ============================================================
# STEP 15: INTERACTIVE VALIDATION CHART
# ============================================================

chart_data = all_validation_df.sort_values(
    "RMSE"
)

fig_validation = go.Figure()

fig_validation.add_trace(
    go.Bar(
        x=chart_data["RMSE"],
        y=chart_data["Model"],
        orientation="h",
        customdata=chart_data[
            ["MAE", "MAPE", "AIC"]
        ].to_numpy(),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "RMSE: %{x:.2f}<br>"
            "MAE: %{customdata[0]:.2f}<br>"
            "MAPE: %{customdata[1]:.2f}%<br>"
            "AIC: %{customdata[2]:.2f}"
            "<extra></extra>"
        ),
        name="Validation RMSE"
    )
)

fig_validation.update_layout(
    title={
        "text": "ARIMA vs SARIMA - Validation RMSE",
        "x": 0.5
    },
    xaxis_title="Validation RMSE",
    yaxis_title="Forecasting Model",
    template="plotly_white",
    height=620,
    margin={
        "l": 300,
        "r": 40,
        "t": 85,
        "b": 70
    },
    showlegend=False
)

save_interactive_chart(
    fig_validation,
    "validation_model_comparison.html"
)


# ============================================================
# STEP 16: INTERACTIVE FINAL FORECAST CHART
# ============================================================

fig_forecast = go.Figure()

# Upper confidence limit.

fig_forecast.add_trace(
    go.Scatter(
        x=test.index,
        y=upper_bound,
        mode="lines",
        line={"width": 0},
        showlegend=False,
        hoverinfo="skip"
    )
)

# Lower confidence limit and shaded interval.

fig_forecast.add_trace(
    go.Scatter(
        x=test.index,
        y=lower_bound,
        mode="lines",
        line={"width": 0},
        fill="tonexty",
        fillcolor="rgba(99,110,250,0.15)",
        name="95% Forecast Interval",
        hovertemplate=(
            "Date: %{x|%b %Y}<br>"
            "Lower limit: %{y:.1f}"
            "<extra></extra>"
        )
    )
)

# Training series.

fig_forecast.add_trace(
    go.Scatter(
        x=train.index,
        y=train,
        mode="lines",
        name="Training Sales",
        hovertemplate=(
            "Date: %{x|%b %Y}<br>"
            "Sales: %{y:.0f}"
            "<extra></extra>"
        )
    )
)

# Actual test values.

fig_forecast.add_trace(
    go.Scatter(
        x=test.index,
        y=test,
        mode="lines+markers",
        name="Actual Test Sales",
        hovertemplate=(
            "Date: %{x|%b %Y}<br>"
            "Actual: %{y:.1f}"
            "<extra></extra>"
        )
    )
)

# Selected model forecast.

fig_forecast.add_trace(
    go.Scatter(
        x=test.index,
        y=forecast_mean,
        mode="lines+markers",
        line={"dash": "dash"},
        name=best_model_name,
        hovertemplate=(
            "Date: %{x|%b %Y}<br>"
            "Forecast: %{y:.1f}"
            "<extra></extra>"
        )
    )
)

# Naive baseline.

fig_forecast.add_trace(
    go.Scatter(
        x=test.index,
        y=naive_test,
        mode="lines",
        line={"dash": "dot"},
        name="Naive Baseline",
        hovertemplate=(
            "Date: %{x|%b %Y}<br>"
            "Forecast: %{y:.1f}"
            "<extra></extra>"
        )
    )
)

# Seasonal naive baseline.

fig_forecast.add_trace(
    go.Scatter(
        x=test.index,
        y=seasonal_naive_test,
        mode="lines",
        line={"dash": "dashdot"},
        name="Seasonal Naive Baseline",
        hovertemplate=(
            "Date: %{x|%b %Y}<br>"
            "Forecast: %{y:.1f}"
            "<extra></extra>"
        )
    )
)

fig_forecast.update_layout(
    title={
        "text": "Monthly EV Sales - Actual vs Forecast",
        "x": 0.5
    },
    xaxis_title="Date",
    yaxis_title="EV Sales",
    template="plotly_white",
    height=620,
    margin={
        "l": 85,
        "r": 40,
        "t": 115,
        "b": 80
    },
    hovermode="x unified",
    legend={
        "orientation": "h",
        "y": 1.15,
        "x": 0
    }
)

save_interactive_chart(
    fig_forecast,
    "final_test_forecast.html"
)


# ============================================================
# STEP 17: INTERACTIVE MONTHLY SALES PATTERN
# ============================================================

monthly_profile = sales.groupby(
    sales.index.month
).mean()

month_names = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

profile_df = pd.DataFrame({

    "month_number": monthly_profile.index,

    "month": month_names,

    "average_sales": monthly_profile.to_numpy()

})

fig_seasonal = go.Figure()

fig_seasonal.add_trace(
    go.Scatter(
        x=profile_df["month"],
        y=profile_df["average_sales"],
        mode="lines+markers",
        name="Average Monthly Sales",
        hovertemplate=(
            "Month: %{x}<br>"
            "Average Sales: %{y:.1f}"
            "<extra></extra>"
        )
    )
)

fig_seasonal.update_layout(
    title={
        "text": "Average EV Sales by Calendar Month",
        "x": 0.5
    },
    xaxis_title="Calendar Month",
    yaxis_title="Average Sales",
    template="plotly_white",
    height=480,
    margin={
        "l": 85,
        "r": 40,
        "t": 85,
        "b": 75
    },
    hovermode="x unified"
)

save_interactive_chart(
    fig_seasonal,
    "monthly_sales_pattern.html"
)


# ============================================================
# STEP 18: INTERACTIVE RESIDUAL CHART
# ============================================================

fig_residual = go.Figure()

fig_residual.add_trace(
    go.Scatter(
        x=residuals.index,
        y=residuals,
        mode="lines+markers",
        name="Residuals",
        hovertemplate=(
            "Date: %{x|%b %Y}<br>"
            "Residual: %{y:.2f}"
            "<extra></extra>"
        )
    )
)

fig_residual.add_hline(
    y=0,
    line_dash="dash",
    annotation_text="Zero Residual"
)

fig_residual.update_layout(
    title={
        "text": f"Residual Analysis - {best_model_name}",
        "x": 0.5
    },
    xaxis_title="Date",
    yaxis_title="Actual minus fitted value",
    template="plotly_white",
    height=480,
    margin={
        "l": 85,
        "r": 40,
        "t": 85,
        "b": 75
    },
    hovermode="x unified",
    showlegend=False
)

save_interactive_chart(
    fig_residual,
    "model_residuals.html"
)


# ============================================================
# STEP 19: SAVE CSV OUTPUTS
# ============================================================

all_validation_df.to_csv(
    OUTPUT_DIR / "validation_model_comparison.csv",
    index=False
)

test_metrics_df.to_csv(
    OUTPUT_DIR / "final_test_metrics.csv",
    index=False
)

forecast_df.to_csv(
    OUTPUT_DIR / "sarima_test_forecast.csv"
)

residual_df.to_csv(
    OUTPUT_DIR / "model_residuals.csv"
)

profile_df.to_csv(
    OUTPUT_DIR / "monthly_sales_profile.csv",
    index=False
)


# ============================================================
# STEP 20: FINAL SUMMARY
# ============================================================

selected_test_rmse = float(
    test_metrics_df.loc[
        test_metrics_df["Model"] == best_model_name,
        "RMSE"
    ].iloc[0]
)

seasonal_naive_rmse = float(
    test_metrics_df.loc[
        test_metrics_df["Model"] == "Seasonal Naive Baseline",
        "RMSE"
    ].iloc[0]
)

if seasonal_naive_rmse > 0:

    improvement = (
        (seasonal_naive_rmse - selected_test_rmse)
        / seasonal_naive_rmse
    ) * 100

else:

    improvement = np.nan


print("\n========== FINAL PROJECT SUMMARY ==========")

print(f"Selected Model: {best_model_name}")

print(f"Order: {best_config['order']}")

print(f"Seasonal Order: {best_config['seasonal_order']}")

print(
    "Final Refit Converged:",
    bool(final_fit.mle_retvals.get("converged", False))
)

print(f"Final Test RMSE: {selected_test_rmse:.3f}")

print(f"Seasonal Naive RMSE: {seasonal_naive_rmse:.3f}")

print(
    f"RMSE Improvement vs Seasonal Naive: "
    f"{improvement:.2f}%"
)


# ============================================================
# STEP 21: DISPLAY GENERATED FILES
# ============================================================

print("\n========== GENERATED FILES ==========")

for path in sorted(OUTPUT_DIR.iterdir()):

    if path.is_file():
        print(path)

print("\nSARIMA FORECASTING COMPLETED SUCCESSFULLY!")
