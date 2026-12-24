
"""
INDIA EV MARKET INTELLIGENCE
Clean Final Test Visualizations

Reads:
    final_test_monthly_errors.csv
    sarima_test_predictions_with_intervals.csv

Creates:
    01_actual_vs_point_forecasts.html
    02_s06_prediction_interval_log_scale.html
    03_monthly_forecast_errors.html

No model is retrained.
No forecast values are modified.
No source dataset is modified.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ============================================================
# 1. PATHS AND MODEL NAMES
# ============================================================

WEEK_ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
    / "modeling"
    / "final-test-evaluation"
)

MONTHLY_ERRORS_FILE = (
    BASE_DIR / "final_test_monthly_errors.csv"
)

INTERVALS_FILE = (
    BASE_DIR / "sarima_test_predictions_with_intervals.csv"
)

OUTPUT_DIR = BASE_DIR / "clean-charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


MODEL_NAMES = {
    "primary": "SARIMA(0,1,1)(1,0,0,12)",
    "challenger": "SARIMA(1,1,0)(1,0,0,12)",
    "naive": "naive",
    "seasonal_naive": "seasonal_naive",
}

EXPECTED_MONTHS = pd.date_range(
    start="2024-01-01",
    end="2024-07-01",
    freq="MS",
)


# ============================================================
# 2. LOAD AND VALIDATE EXISTING FORECAST RESULTS
# ============================================================

def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the previously generated test predictions."""

    print("\n[1/5] Loading existing forecast results...")

    if not MONTHLY_ERRORS_FILE.exists():
        raise FileNotFoundError(
            f"Monthly errors file not found:\n{MONTHLY_ERRORS_FILE}"
        )

    if not INTERVALS_FILE.exists():
        raise FileNotFoundError(
            f"Prediction intervals file not found:\n{INTERVALS_FILE}"
        )

    errors = pd.read_csv(MONTHLY_ERRORS_FILE)
    intervals = pd.read_csv(INTERVALS_FILE)

    required_error_columns = {
        "model_name",
        "month_date",
        "actual_sales",
        "predicted_sales",
        "forecast_error_actual_minus_predicted",
    }

    required_interval_columns = {
        "model_name",
        "month_date",
        "actual_sales",
        "predicted_sales",
        "prediction_lower_95",
        "prediction_upper_95",
    }

    if not required_error_columns.issubset(errors.columns):
        raise ValueError(
            "Monthly error CSV is missing required columns."
        )

    if not required_interval_columns.issubset(intervals.columns):
        raise ValueError(
            "Prediction interval CSV is missing required columns."
        )

    for dataframe in [errors, intervals]:
        dataframe["month_date"] = pd.to_datetime(
            dataframe["month_date"],
            errors="raise",
        )

    numeric_columns = [
        "actual_sales",
        "predicted_sales",
    ]

    for column in numeric_columns:
        errors[column] = pd.to_numeric(
            errors[column],
            errors="raise",
        )

        intervals[column] = pd.to_numeric(
            intervals[column],
            errors="raise",
        )

    for column in [
        "forecast_error_actual_minus_predicted",
    ]:
        errors[column] = pd.to_numeric(
            errors[column],
            errors="raise",
        )

    for column in [
        "prediction_lower_95",
        "prediction_upper_95",
    ]:
        intervals[column] = pd.to_numeric(
            intervals[column],
            errors="raise",
        )

    expected_models = set(MODEL_NAMES.values())

    if set(errors["model_name"].unique()) != expected_models:
        raise ValueError(
            "Unexpected model names in monthly error file."
        )

    # --------------------------------------------------------
    # Validate each model's forecast dates.
    # --------------------------------------------------------

    for model_name in expected_models:

        model_rows = (
            errors.loc[
                errors["model_name"] == model_name
            ]
            .sort_values("month_date")
        )

        if len(model_rows) != 7:
            raise ValueError(
                f"{model_name}: expected 7 predictions, "
                f"found {len(model_rows)}."
            )

        if not pd.DatetimeIndex(
            model_rows["month_date"]
        ).equals(EXPECTED_MONTHS):
            raise ValueError(
                f"{model_name}: unexpected forecast dates."
            )

        actual = model_rows["actual_sales"].to_numpy(
            dtype=float
        )

        predicted = model_rows["predicted_sales"].to_numpy(
            dtype=float
        )

        recorded_errors = model_rows[
            "forecast_error_actual_minus_predicted"
        ].to_numpy(dtype=float)

        if not np.isfinite(actual).all():
            raise ValueError("Invalid actual sales.")

        if not np.isfinite(predicted).all():
            raise ValueError("Invalid predicted sales.")

        if not np.isfinite(recorded_errors).all():
            raise ValueError("Invalid forecast errors.")

        if not np.allclose(
            actual - predicted,
            recorded_errors,
            rtol=1e-8,
            atol=1e-6,
        ):
            raise ValueError(
                f"Forecast error reconciliation failed for {model_name}."
            )

    # --------------------------------------------------------
    # Validate that all models use identical actual values.
    # --------------------------------------------------------

    actual_reference = (
        errors.loc[
            errors["model_name"] == "naive"
        ]
        .sort_values("month_date")["actual_sales"]
        .to_numpy(dtype=float)
    )

    for model_name in expected_models:

        values = (
            errors.loc[
                errors["model_name"] == model_name
            ]
            .sort_values("month_date")["actual_sales"]
            .to_numpy(dtype=float)
        )

        if not np.allclose(
            values,
            actual_reference,
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(
                "Actual observations differ between model results."
            )

    # --------------------------------------------------------
    # Validate SARIMA intervals.
    # --------------------------------------------------------

    expected_sarima_models = {
        MODEL_NAMES["primary"],
        MODEL_NAMES["challenger"],
    }

    if set(intervals["model_name"].unique()) != (
        expected_sarima_models
    ):
        raise ValueError(
            "Unexpected SARIMA models in interval file."
        )

    if len(intervals) != 14:
        raise ValueError(
            f"Expected 14 SARIMA interval rows, found {len(intervals)}."
        )

    for model_name in expected_sarima_models:

        rows = (
            intervals.loc[
                intervals["model_name"] == model_name
            ]
            .sort_values("month_date")
        )

        if len(rows) != 7:
            raise ValueError(
                f"{model_name}: expected 7 interval rows."
            )

        if not pd.DatetimeIndex(
            rows["month_date"]
        ).equals(EXPECTED_MONTHS):
            raise ValueError(
                f"{model_name}: unexpected interval dates."
            )

        lower = rows["prediction_lower_95"].to_numpy(dtype=float)
        upper = rows["prediction_upper_95"].to_numpy(dtype=float)
        point = rows["predicted_sales"].to_numpy(dtype=float)

        if not (
            np.isfinite(lower).all()
            and np.isfinite(upper).all()
            and np.isfinite(point).all()
        ):
            raise ValueError(
                f"{model_name}: non-finite prediction interval."
            )

        if not (
            (lower > 0).all()
            and (lower <= point).all()
            and (point <= upper).all()
        ):
            raise ValueError(
                f"{model_name}: invalid prediction interval bounds."
            )

    print(f"Monthly forecast rows: {len(errors)}")
    print(f"SARIMA interval rows: {len(intervals)}")
    print("Forecast error reconciliation: passed.")
    print("All models use identical actual observations.")
    print("Prediction interval validation: passed.")

    return errors, intervals


# ============================================================
# 3. PREPARE ACTUAL SERIES
# ============================================================

def get_actual_series(
    errors: pd.DataFrame,
) -> pd.DataFrame:
    """Extract one verified actual sales series."""

    actual = (
        errors.loc[
            errors["model_name"] == "naive",
            ["month_date", "actual_sales"],
        ]
        .sort_values("month_date")
        .drop_duplicates("month_date")
        .reset_index(drop=True)
    )

    if len(actual) != 7:
        raise ValueError(
            "Expected seven actual monthly observations."
        )

    return actual


# ============================================================
# 4. CHART 1 — ACTUAL VS POINT FORECASTS
# ============================================================

def create_point_forecast_chart(
    errors: pd.DataFrame,
    actual: pd.DataFrame,
) -> None:
    """
    Compare actual sales and all four point forecasts.

    Prediction intervals are deliberately excluded from this chart.
    """

    print("\n[2/5] Creating clean point-forecast comparison...")

    fig = go.Figure()

    # --------------------------------------------------------
    # Actual sales
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=actual["month_date"],
            y=actual["actual_sales"],
            mode="lines+markers",
            name="Actual sales",
            line={"width": 3.5},
            marker={"size": 9},
            hovertemplate=(
                "<b>Actual sales</b>"
                "<br>Month: %{x|%b %Y}"
                "<br>Sales: %{y:,.0f}"
                "<extra></extra>"
            ),
        )
    )

    # --------------------------------------------------------
    # Primary SARIMA
    # --------------------------------------------------------

    primary_name = MODEL_NAMES["primary"]

    primary = (
        errors.loc[
            errors["model_name"] == primary_name
        ]
        .sort_values("month_date")
    )

    fig.add_trace(
        go.Scatter(
            x=primary["month_date"],
            y=primary["predicted_sales"],
            mode="lines+markers",
            name="SARIMA S06 — Primary",
            line={
                "width": 2.5,
                "dash": "solid",
            },
            marker={"size": 7, "symbol": "circle"},
            hovertemplate=(
                "<b>SARIMA S06 — Primary</b>"
                "<br>Month: %{x|%b %Y}"
                "<br>Forecast: %{y:,.2f}"
                "<extra></extra>"
            ),
        )
    )

    # --------------------------------------------------------
    # Challenger SARIMA
    # --------------------------------------------------------

    challenger_name = MODEL_NAMES["challenger"]

    challenger = (
        errors.loc[
            errors["model_name"] == challenger_name
        ]
        .sort_values("month_date")
    )

    fig.add_trace(
        go.Scatter(
            x=challenger["month_date"],
            y=challenger["predicted_sales"],
            mode="lines+markers",
            name="SARIMA S05 — Challenger",
            line={
                "width": 2.3,
                "dash": "dash",
            },
            marker={"size": 7, "symbol": "square"},
            hovertemplate=(
                "<b>SARIMA S05 — Challenger</b>"
                "<br>Month: %{x|%b %Y}"
                "<br>Forecast: %{y:,.2f}"
                "<extra></extra>"
            ),
        )
    )

    # --------------------------------------------------------
    # Naive baseline
    # --------------------------------------------------------

    naive = (
        errors.loc[
            errors["model_name"] == MODEL_NAMES["naive"]
        ]
        .sort_values("month_date")
    )

    fig.add_trace(
        go.Scatter(
            x=naive["month_date"],
            y=naive["predicted_sales"],
            mode="lines",
            name="Naive baseline",
            line={
                "width": 2,
                "dash": "dot",
            },
            hovertemplate=(
                "<b>Naive baseline</b>"
                "<br>Month: %{x|%b %Y}"
                "<br>Forecast: %{y:,.2f}"
                "<extra></extra>"
            ),
        )
    )

    # --------------------------------------------------------
    # Seasonal naive baseline
    # --------------------------------------------------------

    seasonal = (
        errors.loc[
            errors["model_name"] == MODEL_NAMES["seasonal_naive"]
        ]
        .sort_values("month_date")
    )

    fig.add_trace(
        go.Scatter(
            x=seasonal["month_date"],
            y=seasonal["predicted_sales"],
            mode="lines+markers",
            name="Seasonal naive baseline",
            line={
                "width": 2,
                "dash": "dashdot",
            },
            marker={"size": 6, "symbol": "diamond"},
            hovertemplate=(
                "<b>Seasonal naive baseline</b>"
                "<br>Month: %{x|%b %Y}"
                "<br>Forecast: %{y:,.2f}"
                "<extra></extra>"
            ),
        )
    )

    # --------------------------------------------------------
    # Layout
    # --------------------------------------------------------

    maximum_value = max(
        actual["actual_sales"].max(),
        errors["predicted_sales"].max(),
    )

    fig.update_layout(
        title={
            "text": (
                "India EV Sales — Final Test: "
                "Actual vs Point Forecasts"
            ),
            "x": 0.03,
            "xanchor": "left",
        },
        xaxis_title="Month",
        yaxis_title="EV sales",
        template="plotly_white",
        hovermode="x unified",
        height=720,
        margin={
            "l": 90,
            "r": 40,
            "t": 105,
            "b": 165,
        },
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": -0.25,
            "yanchor": "top",
            "traceorder": "normal",
            "font": {"size": 12},
        },
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=EXPECTED_MONTHS,
        ticktext=[
            date.strftime("%b %Y")
            for date in EXPECTED_MONTHS
        ],
        tickangle=-25,
        showgrid=True,
    )

    # Keep the origin at zero because this chart
    # compares absolute monthly sales.
    fig.update_yaxes(
        range=[0, maximum_value * 1.12],
        tickformat=",",
        separatethousands=True,
        showgrid=True,
    )

    fig.write_html(
        str(OUTPUT_DIR / "01_actual_vs_point_forecasts.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print("Created: 01_actual_vs_point_forecasts.html")


# ============================================================
# 5. CHART 2 — PRIMARY MODEL PREDICTION INTERVAL
# ============================================================

def create_primary_interval_chart(
    intervals: pd.DataFrame,
    actual: pd.DataFrame,
) -> None:
    """
    Show only the primary model's approximate 95% interval.

    A log y-axis is used because the interval is multiplicative
    after exponentiating predictions from log space.
    """

    print("\n[3/5] Creating separate prediction-interval chart...")

    primary_name = MODEL_NAMES["primary"]

    data = (
        intervals.loc[
            intervals["model_name"] == primary_name
        ]
        .sort_values("month_date")
        .reset_index(drop=True)
    )

    lower = data["prediction_lower_95"].to_numpy(dtype=float)
    upper = data["prediction_upper_95"].to_numpy(dtype=float)

    lower_line = go.Scatter(
        x=data["month_date"],
        y=lower,
        mode="lines",
        name="Lower interval bound",
        line={"width": 1},
        showlegend=False,
        hovertemplate=(
            "Month: %{x|%b %Y}"
            "<br>Lower bound: %{y:,.0f}"
            "<extra></extra>"
        ),
    )

    # Add lower boundary first, then fill to it with the upper boundary.
    fig = go.Figure()

    fig.add_trace(lower_line)

    fig.add_trace(
        go.Scatter(
            x=data["month_date"],
            y=upper,
            mode="lines",
            name="Approximate 95% prediction interval",
            line={"width": 1},
            fill="tonexty",
            hovertemplate=(
                "Month: %{x|%b %Y}"
                "<br>Upper bound: %{y:,.0f}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=data["month_date"],
            y=data["predicted_sales"],
            mode="lines+markers",
            name="S06 point forecast",
            line={"width": 2.5},
            marker={"size": 8},
            hovertemplate=(
                "<b>S06 forecast</b>"
                "<br>Month: %{x|%b %Y}"
                "<br>Forecast: %{y:,.0f}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=actual["month_date"],
            y=actual["actual_sales"],
            mode="lines+markers",
            name="Actual sales",
            line={"width": 3},
            marker={"size": 9},
            hovertemplate=(
                "<b>Actual sales</b>"
                "<br>Month: %{x|%b %Y}"
                "<br>Actual: %{y:,.0f}"
                "<extra></extra>"
            ),
        )
    )

    overall_minimum = float(
        min(lower.min(), actual["actual_sales"].min())
    )

    overall_maximum = float(
        max(upper.max(), actual["actual_sales"].max())
    )

    print("\nPRIMARY MODEL INTERVAL SUMMARY")
    print("-" * 60)

    print(
        f"Minimum lower bound: {lower.min():,.2f}"
    )

    print(
        f"Maximum upper bound: {upper.max():,.2f}"
    )

    print(
        "Median upper/lower ratio: "
        f"{np.median(upper / lower):.2f}x"
    )

    print(
        "Median interval width: "
        f"{np.median(upper - lower):,.2f}"
    )

    fig.update_layout(
        title={
            "text": (
                "SARIMA S06 — Approximate 95% "
                "Prediction Interval (Logarithmic Scale)"
            ),
            "x": 0.03,
            "xanchor": "left",
        },
        xaxis_title="Month",
        yaxis_title="EV sales (log scale)",
        yaxis_type="log",
        template="plotly_white",
        hovermode="x unified",
        height=680,
        margin={
            "l": 90,
            "r": 40,
            "t": 110,
            "b": 145,
        },
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": -0.22,
            "yanchor": "top",
            "font": {"size": 12},
        },
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=EXPECTED_MONTHS,
        ticktext=[
            date.strftime("%b %Y")
            for date in EXPECTED_MONTHS
        ],
        tickangle=-25,
    )

    fig.update_yaxes(
        range=[
            np.log10(overall_minimum * 0.90),
            np.log10(overall_maximum * 1.10),
        ],
        tickformat=",.0f",
        showgrid=True,
    )

    fig.write_html(
        str(OUTPUT_DIR / "02_s06_prediction_interval_log_scale.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print(
        "Created: 02_s06_prediction_interval_log_scale.html"
    )


# ============================================================
# 6. CHART 3 — MONTHLY FORECAST ERRORS
# ============================================================

def create_error_chart(
    errors: pd.DataFrame,
) -> None:
    """
    Show signed monthly errors:

        actual - predicted > 0:
            Model underpredicted.

        actual - predicted < 0:
            Model overpredicted.
    """

    print("\n[4/5] Creating monthly forecast-error chart...")

    fig = go.Figure()

    display_names = {
        MODEL_NAMES["primary"]: "SARIMA S06 — Primary",
        MODEL_NAMES["challenger"]: "SARIMA S05 — Challenger",
        MODEL_NAMES["naive"]: "Naive",
        MODEL_NAMES["seasonal_naive"]: "Seasonal naive",
    }

    line_styles = {
        MODEL_NAMES["primary"]: "solid",
        MODEL_NAMES["challenger"]: "dash",
        MODEL_NAMES["naive"]: "dot",
        MODEL_NAMES["seasonal_naive"]: "dashdot",
    }

    for model_name in MODEL_NAMES.values():

        group = (
            errors.loc[
                errors["model_name"] == model_name
            ]
            .sort_values("month_date")
        )

        fig.add_trace(
            go.Scatter(
                x=group["month_date"],
                y=group[
                    "forecast_error_actual_minus_predicted"
                ],
                mode="lines+markers",
                name=display_names[model_name],
                line={
                    "width": 2,
                    "dash": line_styles[model_name],
                },
                marker={"size": 7},
                hovertemplate=(
                    f"<b>{display_names[model_name]}</b>"
                    "<br>Month: %{x|%b %Y}"
                    "<br>Actual − forecast: %{y:,.0f}"
                    "<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_width=1.5,
    )

    fig.update_layout(
        title={
            "text": (
                "Final Test — Monthly Forecast Errors "
                "(Actual − Predicted)"
            ),
            "x": 0.03,
            "xanchor": "left",
        },
        xaxis_title="Month",
        yaxis_title="Forecast error (sales units)",
        template="plotly_white",
        hovermode="x unified",
        height=680,
        margin={
            "l": 90,
            "r": 40,
            "t": 110,
            "b": 145,
        },
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": -0.22,
            "yanchor": "top",
            "font": {"size": 12},
        },
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=EXPECTED_MONTHS,
        ticktext=[
            date.strftime("%b %Y")
            for date in EXPECTED_MONTHS
        ],
        tickangle=-25,
    )

    fig.update_yaxes(
        tickformat=",",
        showgrid=True,
        zeroline=True,
    )

    fig.write_html(
        str(OUTPUT_DIR / "03_monthly_forecast_errors.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print("Created: 03_monthly_forecast_errors.html")


# ============================================================
# 7. PRINT MONTH-WISE PRIMARY MODEL SUMMARY
# ============================================================

def print_monthly_summary(
    errors: pd.DataFrame,
) -> None:
    """Print a compact monthly comparison for all four models."""

    print("\n[5/5] Monthly forecast comparison")
    print("-" * 90)

    for model_name in [
        MODEL_NAMES["primary"],
        MODEL_NAMES["challenger"],
        MODEL_NAMES["naive"],
        MODEL_NAMES["seasonal_naive"],
    ]:

        group = (
            errors.loc[
                errors["model_name"] == model_name
            ]
            .sort_values("month_date")
        )

        print(f"\n{model_name}")

        for _, row in group.iterrows():

            actual = float(row["actual_sales"])
            predicted = float(row["predicted_sales"])
            error = float(
                row["forecast_error_actual_minus_predicted"]
            )

            direction = (
                "UNDERPREDICTED"
                if error > 0
                else "OVERPREDICTED"
                if error < 0
                else "EXACT"
            )

            print(
                f"{row['month_date']:%b %Y} | "
                f"Actual: {actual:,.0f} | "
                f"Forecast: {predicted:,.0f} | "
                f"Error: {error:,.0f} | "
                f"{direction}"
            )


# ============================================================
# 8. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("       INDIA EV MARKET — CLEAN FINAL TEST CHARTS")
    print("=" * 70)

    errors, intervals = load_results()

    actual = get_actual_series(errors)

    create_point_forecast_chart(
        errors,
        actual,
    )

    create_primary_interval_chart(
        intervals,
        actual,
    )

    create_error_chart(errors)

    print_monthly_summary(errors)

    print("\n" + "=" * 70)
    print("CLEAN VISUALIZATIONS CREATED")
    print("=" * 70)

    print("Forecast calculations changed: No")
    print("Models retrained: No")
    print("Original CSV modified: No")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("=" * 70)


if __name__ == "__main__":
    main()
