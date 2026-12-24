
"""
LESSON 28: TIME SERIES WALK-FORWARD BACKTESTING

Objective:
1. Perform expanding-window walk-forward validation.
2. Forecast 6 months in each fold.
3. Compare SARIMA against Naive and Seasonal Naive baselines.
4. Keep the final 12 months (2024) completely untouched.
5. Generate CSV reports and interactive Plotly charts.

Project: applied-ml-90-days
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ============================================================
# 1. PROJECT CONFIGURATION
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
    / "time-series-backtesting"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Selected model from Lesson 27
SARIMA_ORDER = (0, 0, 0)
SARIMA_SEASONAL_ORDER = (1, 0, 0, 12)
SARIMA_TREND = "ct"

# Backtesting configuration
INITIAL_TRAIN_SIZE = 36
FORECAST_HORIZON = 6
STEP_SIZE = 6

# Keep the final 12 observations as an untouched holdout.
FINAL_HOLDOUT_SIZE = 12


# ============================================================
# 2. LOAD AND VALIDATE TIME SERIES DATA
# ============================================================

def load_time_series(path: Path) -> pd.Series:

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Run Lesson 24 first to generate the dataset."
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("The input CSV is empty.")

    # Normalize column names.
    df.columns = [
        column.strip().lower().replace(" ", "_")
        for column in df.columns
    ]

    # Identify date column.
    date_candidates = [
        "date",
        "datetime",
        "month",
        "ds",
        "timestamp",
    ]

    date_column = next(
        (
            column
            for column in date_candidates
            if column in df.columns
        ),
        None,
    )

    if date_column is None:
        raise ValueError(
            "Date column not found. Expected one of: "
            + ", ".join(date_candidates)
        )

    # Identify sales column.
    sales_candidates = [
        "sales",
        "ev_sales",
        "monthly_sales",
        "value",
        "y",
    ]

    sales_column = next(
        (
            column
            for column in sales_candidates
            if column in df.columns
        ),
        None,
    )

    if sales_column is None:
        numeric_columns = (
            df.select_dtypes(include=np.number)
            .columns
            .tolist()
        )

        if len(numeric_columns) == 1:
            sales_column = numeric_columns[0]
        else:
            raise ValueError(
                "Sales column could not be identified. "
                f"Available columns: {df.columns.tolist()}"
            )

    df[date_column] = pd.to_datetime(
        df[date_column],
        errors="coerce",
    )

    df[sales_column] = pd.to_numeric(
        df[sales_column],
        errors="coerce",
    )

    df = df.dropna(
        subset=[date_column, sales_column]
    )

    # Convert dates to monthly periods.
    df["month"] = (
        df[date_column]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    # Aggregate duplicate months, if any.
    series = (
        df.groupby("month")[sales_column]
        .sum()
        .sort_index()
        .astype(float)
    )

    # Ensure that every month exists.
    expected_index = pd.date_range(
        start=series.index.min(),
        end=series.index.max(),
        freq="MS",
    )

    series = series.reindex(expected_index)
    series.index.name = "date"
    series.name = "sales"

    if series.isna().any():
        missing_dates = (
            series[series.isna()]
            .index.strftime("%Y-%m-%d")
            .tolist()
        )

        raise ValueError(
            "Missing monthly observations found: "
            f"{missing_dates}"
        )

    if len(series) < (
        INITIAL_TRAIN_SIZE
        + FORECAST_HORIZON
        + FINAL_HOLDOUT_SIZE
    ):
        raise ValueError(
            "Insufficient observations for configured "
            "backtesting and final holdout."
        )

    if (series == 0).any():
        print(
            "WARNING: Zero sales observations exist. "
            "MAPE will exclude zero-valued actuals."
        )

    return series


# ============================================================
# 3. EVALUATION METRICS
# ============================================================

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    nonzero_mask = np.abs(actual) > 1e-12

    if nonzero_mask.any():
        mape = (
            np.mean(
                np.abs(
                    errors[nonzero_mask]
                    / actual[nonzero_mask]
                )
            )
            * 100
        )
    else:
        mape = np.nan

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAPE": float(mape),
    }


# ============================================================
# 4. FIT SARIMA AND FORECAST ONE FOLD
# ============================================================

def forecast_with_sarima(
    training_data: pd.Series,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    model = SARIMAX(
        training_data,
        order=SARIMA_ORDER,
        seasonal_order=SARIMA_SEASONAL_ORDER,
        trend=SARIMA_TREND,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        fitted_model = model.fit(
            disp=False,
            maxiter=500,
        )

    convergence_info = getattr(
        fitted_model,
        "mle_retvals",
        {},
    )

    converged = (
        convergence_info.get("converged", True)
        if isinstance(convergence_info, dict)
        else True
    )

    if not converged:
        print(
            "WARNING: SARIMA did not report convergence "
            "for this fold."
        )

    if caught:
        print(
            f"Warnings during SARIMA fitting: {len(caught)}"
        )

    forecast_result = fitted_model.get_forecast(
        steps=horizon
    )

    predicted = np.asarray(
        forecast_result.predicted_mean,
        dtype=float,
    )

    confidence_interval = forecast_result.conf_int(
        alpha=0.05
    )

    lower = confidence_interval.iloc[:, 0].to_numpy(
        dtype=float
    )

    upper = confidence_interval.iloc[:, 1].to_numpy(
        dtype=float
    )

    return predicted, lower, upper


# ============================================================
# 5. WALK-FORWARD BACKTESTING
# ============================================================

def run_backtesting(
    series: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    print("\n========== BACKTESTING CONFIGURATION ==========")

    total_observations = len(series)

    backtest_end = (
        total_observations - FINAL_HOLDOUT_SIZE
    )

    print(f"Total observations: {total_observations}")
    print(f"Initial training size: {INITIAL_TRAIN_SIZE}")
    print(f"Forecast horizon: {FORECAST_HORIZON} months")
    print(f"Step size: {STEP_SIZE} months")
    print(f"Final holdout size: {FINAL_HOLDOUT_SIZE}")

    print(
        "\nFinal holdout period:",
        series.index[-FINAL_HOLDOUT_SIZE].date(),
        "to",
        series.index[-1].date(),
    )

    all_forecasts = []
    all_metrics = []

    origins = range(
        INITIAL_TRAIN_SIZE,
        backtest_end - FORECAST_HORIZON + 1,
        STEP_SIZE,
    )

    fold_number = 0

    for origin in origins:

        fold_number += 1

        # Expanding training window.
        train = series.iloc[:origin]

        # Next 6 months are forecasted.
        actual = series.iloc[
            origin:origin + FORECAST_HORIZON
        ]

        if len(actual) != FORECAST_HORIZON:
            continue

        forecast_dates = actual.index

        print(
            f"\n========== FOLD {fold_number} =========="
        )

        print(
            "Training:",
            train.index[0].date(),
            "to",
            train.index[-1].date(),
        )

        print(
            "Forecast:",
            forecast_dates[0].date(),
            "to",
            forecast_dates[-1].date(),
        )

        print(f"Training observations: {len(train)}")

        # ----------------------------------------------------
        # Model 1: SARIMA
        # ----------------------------------------------------

        sarima_prediction, lower, upper = (
            forecast_with_sarima(
                training_data=train,
                horizon=FORECAST_HORIZON,
            )
        )

        # ----------------------------------------------------
        # Model 2: Naive baseline
        # ----------------------------------------------------

        last_observation = float(train.iloc[-1])

        naive_prediction = np.repeat(
            last_observation,
            FORECAST_HORIZON,
        )

        # ----------------------------------------------------
        # Model 3: Seasonal Naive baseline
        # ----------------------------------------------------

        if len(train) < 12:
            raise ValueError(
                "At least 12 observations are required "
                "for Seasonal Naive forecasting."
            )

        previous_year = train.iloc[-12:].to_numpy()

        seasonal_naive_prediction = (
            previous_year[:FORECAST_HORIZON]
        )

        predictions = {
            "SARIMA": sarima_prediction,
            "Naive Baseline": naive_prediction,
            "Seasonal Naive Baseline": (
                seasonal_naive_prediction
            ),
        }

        # ----------------------------------------------------
        # Calculate metrics for each model
        # ----------------------------------------------------

        for model_name, prediction in predictions.items():

            metrics = calculate_metrics(
                actual.to_numpy(),
                prediction,
            )

            all_metrics.append(
                {
                    "Fold": f"Fold {fold_number}",
                    "Model": model_name,
                    "Training Observations": len(train),
                    "Training End": train.index[-1],
                    "Forecast Start": forecast_dates[0],
                    "Forecast End": forecast_dates[-1],
                    **metrics,
                }
            )

            print(
                f"{model_name:<25} "
                f"RMSE: {metrics['RMSE']:.3f} "
                f"| MAE: {metrics['MAE']:.3f}"
            )

        # ----------------------------------------------------
        # Store individual forecast observations
        # ----------------------------------------------------

        fold_forecasts = pd.DataFrame(
            {
                "date": forecast_dates,
                "fold": f"Fold {fold_number}",
                "training_end": train.index[-1],
                "actual_sales": actual.to_numpy(),
                "sarima_forecast": sarima_prediction,
                "naive_forecast": naive_prediction,
                "seasonal_naive_forecast": (
                    seasonal_naive_prediction
                ),
                "lower_95_interval": lower,
                "upper_95_interval": upper,
            }
        )

        all_forecasts.append(fold_forecasts)

    if not all_forecasts:
        raise RuntimeError(
            "No backtesting folds were generated."
        )

    forecasts_df = pd.concat(
        all_forecasts,
        ignore_index=True,
    )

    metrics_df = pd.DataFrame(all_metrics)

    return forecasts_df, metrics_df


# ============================================================
# 6. AGGREGATE METRICS ACROSS ALL FOLDS
# ============================================================

def calculate_aggregate_metrics(
    forecasts_df: pd.DataFrame,
) -> pd.DataFrame:

    model_columns = {
        "SARIMA": "sarima_forecast",
        "Naive Baseline": "naive_forecast",
        "Seasonal Naive Baseline": (
            "seasonal_naive_forecast"
        ),
    }

    results = []

    actual = forecasts_df["actual_sales"].to_numpy()

    for model_name, column in model_columns.items():

        prediction = forecasts_df[column].to_numpy()

        metrics = calculate_metrics(
            actual,
            prediction,
        )

        results.append(
            {
                "Model": model_name,
                "Total Forecast Observations": len(actual),
                **metrics,
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values("RMSE")
        .reset_index(drop=True)
    )


# ============================================================
# 7. INTERACTIVE CHARTS
# ============================================================

def create_fold_rmse_chart(
    metrics_df: pd.DataFrame,
) -> None:

    fig = go.Figure()

    for model_name in metrics_df["Model"].unique():

        model_data = metrics_df[
            metrics_df["Model"] == model_name
        ]

        fig.add_trace(
            go.Bar(
                x=model_data["Fold"],
                y=model_data["RMSE"],
                name=model_name,
                text=model_data["RMSE"].round(2),
                textposition="outside",
                hovertemplate=(
                    "Fold: %{x}<br>"
                    "RMSE: %{y:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Walk-Forward Backtesting - RMSE by Fold",
        xaxis_title="Backtesting Fold",
        yaxis_title="RMSE",
        barmode="group",
        template="plotly_white",
        height=650,
        margin={"l": 80, "r": 50, "t": 100, "b": 80},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
        },
    )

    fig.write_html(
        OUTPUT_DIR / "fold_rmse_comparison.html",
        include_plotlyjs="cdn",
    )


def create_walk_forward_forecast_chart(
    series: pd.Series,
    forecasts_df: pd.DataFrame,
) -> None:

    fig = go.Figure()

    backtest_start = forecasts_df["date"].min()
    backtest_end = forecasts_df["date"].max()

    actual_history = series.loc[
        backtest_start:backtest_end
    ]

    # Actual observed sales.
    fig.add_trace(
        go.Scatter(
            x=actual_history.index,
            y=actual_history.values,
            mode="lines+markers",
            name="Actual Sales",
            line={"width": 3},
        )
    )

    # 95% forecast interval.
    fig.add_trace(
        go.Scatter(
            x=forecasts_df["date"],
            y=forecasts_df["upper_95_interval"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=forecasts_df["date"],
            y=forecasts_df["lower_95_interval"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(99, 110, 250, 0.15)",
            name="SARIMA 95% Interval",
            hoverinfo="skip",
        )
    )

    # SARIMA forecasts.
    fig.add_trace(
        go.Scatter(
            x=forecasts_df["date"],
            y=forecasts_df["sarima_forecast"],
            mode="lines+markers",
            name="SARIMA Forecast",
            line={"width": 2},
        )
    )

    # Naive baseline.
    fig.add_trace(
        go.Scatter(
            x=forecasts_df["date"],
            y=forecasts_df["naive_forecast"],
            mode="lines+markers",
            name="Naive Baseline",
            line={"dash": "dot"},
        )
    )

    # Seasonal naive baseline.
    fig.add_trace(
        go.Scatter(
            x=forecasts_df["date"],
            y=forecasts_df["seasonal_naive_forecast"],
            mode="lines+markers",
            name="Seasonal Naive Baseline",
            line={"dash": "dash"},
        )
    )

    fig.update_layout(
        title="Walk-Forward Forecasts vs Actual EV Sales",
        xaxis_title="Date",
        yaxis_title="EV Sales",
        template="plotly_white",
        hovermode="x unified",
        height=700,
        margin={"l": 80, "r": 50, "t": 110, "b": 80},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
        },
    )

    fig.write_html(
        OUTPUT_DIR / "walk_forward_forecasts.html",
        include_plotlyjs="cdn",
    )


def create_residual_boxplot(
    forecasts_df: pd.DataFrame,
) -> None:

    residual_records = []

    model_columns = {
        "SARIMA": "sarima_forecast",
        "Naive Baseline": "naive_forecast",
        "Seasonal Naive Baseline": (
            "seasonal_naive_forecast"
        ),
    }

    for model_name, column in model_columns.items():

        residuals = (
            forecasts_df["actual_sales"]
            - forecasts_df[column]
        )

        for residual in residuals:

            residual_records.append(
                {
                    "Model": model_name,
                    "Residual": residual,
                }
            )

    residual_df = pd.DataFrame(residual_records)

    fig = px.box(
        residual_df,
        x="Model",
        y="Residual",
        color="Model",
        points="all",
        title="Walk-Forward Forecast Residual Comparison",
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        annotation_text="Zero Residual",
    )

    fig.update_layout(
        template="plotly_white",
        height=650,
        xaxis_title="Forecasting Model",
        yaxis_title="Actual - Forecast",
        showlegend=False,
        margin={"l": 80, "r": 50, "t": 100, "b": 100},
    )

    fig.write_html(
        OUTPUT_DIR / "residual_comparison.html",
        include_plotlyjs="cdn",
    )


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\n==========================================")
    print("   TIME SERIES WALK-FORWARD BACKTESTING")
    print("==========================================")

    # Load data.
    series = load_time_series(DATA_PATH)

    print("\n========== DATASET INFORMATION ==========")
    print(f"Observations: {len(series)}")
    print(f"Start: {series.index[0].date()}")
    print(f"End: {series.index[-1].date()}")

    # Reserve final 12 months.
    final_holdout = series.iloc[
        -FINAL_HOLDOUT_SIZE:
    ]

    series.iloc[
        :-FINAL_HOLDOUT_SIZE
    ]

    print("\nFinal holdout is excluded from backtesting:")
    print(
        final_holdout.index[0].date(),
        "to",
        final_holdout.index[-1].date(),
    )

    # Run backtesting only on pre-holdout observations.
    forecasts_df, metrics_df = run_backtesting(
        series
    )

    # Aggregate metrics across all folds.
    aggregate_df = calculate_aggregate_metrics(
        forecasts_df
    )

    print("\n========== FOLD METRICS ==========")
    print(
        metrics_df[
            [
                "Fold",
                "Model",
                "Training Observations",
                "RMSE",
                "MAE",
                "MAPE",
            ]
        ].to_string(index=False)
    )

    print("\n========== AGGREGATE BACKTEST RESULTS ==========")
    print(aggregate_df.to_string(index=False))

    # Determine best model using aggregate RMSE.
    best_model = aggregate_df.iloc[0]

    print("\n========== BEST BACKTEST MODEL ==========")
    print(f"Model: {best_model['Model']}")
    print(f"Aggregate RMSE: {best_model['RMSE']:.3f}")
    print(f"Aggregate MAE: {best_model['MAE']:.3f}")
    print(f"Aggregate MAPE: {best_model['MAPE']:.3f}%")

    # Save CSV outputs.
    forecasts_df.to_csv(
        OUTPUT_DIR / "walk_forward_forecasts.csv",
        index=False,
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    aggregate_df.to_csv(
        OUTPUT_DIR / "aggregate_backtesting_metrics.csv",
        index=False,
    )

    # Generate interactive Plotly charts.
    create_fold_rmse_chart(metrics_df)

    create_walk_forward_forecast_chart(
        series,
        forecasts_df,
    )

    create_residual_boxplot(forecasts_df)

    print("\n========== GENERATED FILES ==========")

    for file_path in sorted(OUTPUT_DIR.iterdir()):
        if file_path.is_file():
            print(file_path)

    print("\nBACKTESTING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
