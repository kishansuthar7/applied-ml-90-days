
"""
INDIA EV MARKET INTELLIGENCE
SARIMA Residual Diagnostics

Shortlisted models:
    1. SARIMA(0,1,1)(1,0,0,12)
    2. SARIMA(1,1,0)(1,0,0,12)

Training:
    January 2001 - December 2022

Validation:
    January 2023 - December 2023

Diagnostics:
    - Residual time series
    - Residual ACF
    - Residual histogram
    - Normal Q-Q plot
    - Ljung-Box at lags 12 and 24
    - Jarque-Bera test
    - Validation forecast error analysis

Important:
    - Models are fitted only on training data.
    - Validation forecasts are read from the previous experiment.
    - No test data is accessed.
    - First 12 in-sample residuals are excluded from diagnostics.
    - May 2011 imputation is explicitly flagged.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import probplot
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf

# ============================================================
# 1. CONFIGURATION
# ============================================================

WEEK_ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    WEEK_ROOT
    / "outputs"
    / "india-ev-forecasting"
)

CHRONOLOGICAL_DIR = (
    BASE_DIR
    / "modeling"
    / "chronological-splits"
)

SELECTION_DIR = (
    BASE_DIR
    / "modeling"
    / "arima-sarima-selection"
)

OUTPUT_DIR = (
    BASE_DIR
    / "modeling"
    / "sarima-residual-diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = CHRONOLOGICAL_DIR / "train.csv"

VALIDATION_FORECASTS_FILE = (
    SELECTION_DIR
    / "validation_model_forecasts.csv"
)

BURN_IN_MONTHS = 12

DIAGNOSTIC_LAGS = [12, 24]
MODEL_DF = 2

MAX_ITERATIONS = 500

ALPHA = 0.05


# ============================================================
# 2. SHORTLISTED MODELS
# ============================================================

CANDIDATES = [
    {
        "model_id": "S06",
        "model_name": "SARIMA(0,1,1)(1,0,0,12)",
        "order": (0, 1, 1),
        "seasonal_order": (1, 0, 0, 12),
    },
    {
        "model_id": "S05",
        "model_name": "SARIMA(1,1,0)(1,0,0,12)",
        "order": (1, 1, 0),
        "seasonal_order": (1, 0, 0, 12),
    },
]


# ============================================================
# 3. LOAD TRAINING AND VALIDATION FORECASTS
# ============================================================

def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training data and previously generated validation forecasts."""

    print("\n[1/6] Loading diagnostic inputs...")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}"
        )

    if not VALIDATION_FORECASTS_FILE.exists():
        raise FileNotFoundError(
            "Validation forecasts not found. "
            "Run model selection experiment first."
        )

    train = pd.read_csv(TRAIN_FILE)

    forecasts = pd.read_csv(
        VALIDATION_FORECASTS_FILE
    )

    train["month_date"] = pd.to_datetime(
        train["month_date"],
        errors="raise",
    )

    forecasts["month_date"] = pd.to_datetime(
        forecasts["month_date"],
        errors="raise",
    )

    required_train_columns = {
        "month_date",
        "log_sales_model_input",
        "sales_observed",
        "is_imputed",
    }

    required_forecast_columns = {
        "model_name",
        "month_date",
        "actual_sales",
        "predicted_sales",
    }

    if not required_train_columns.issubset(train.columns):
        raise ValueError(
            "Training CSV is missing required columns."
        )

    if not required_forecast_columns.issubset(forecasts.columns):
        raise ValueError(
            "Validation forecast CSV is missing required columns."
        )

    train = (
        train.sort_values("month_date")
        .reset_index(drop=True)
    )

    if len(train) != 264:
        raise ValueError(
            f"Expected 264 training months, got {len(train)}."
        )

    if train["month_date"].max() != pd.Timestamp("2022-12-01"):
        raise ValueError("Unexpected training cutoff.")

    train_index = pd.date_range(
        start="2001-01-01",
        end="2022-12-01",
        freq="MS",
    )

    if not pd.DatetimeIndex(train["month_date"]).equals(
        train_index
    ):
        raise ValueError(
            "Training calendar is not continuous."
        )

    log_sales = train[
        "log_sales_model_input"
    ].to_numpy(dtype=float)

    if not np.isfinite(log_sales).all():
        raise ValueError(
            "Non-finite training log-sales values."
        )

    if train["is_imputed"].astype(bool).sum() != 1:
        raise ValueError(
            "Expected one imputed training observation."
        )

    print(f"Training months: {len(train)}")
    print(f"Validation forecast rows: {len(forecasts)}")
    print("Input validation passed.")

    return train, forecasts


# ============================================================
# 4. FIT MODEL AND EXTRACT RESIDUALS
# ============================================================

def fit_model(
    train: pd.DataFrame,
    candidate: dict,
) -> tuple[object, pd.Series, list[str]]:
    """Fit a shortlisted SARIMA candidate on training data only."""

    index = pd.date_range(
        start=train["month_date"].min(),
        periods=len(train),
        freq="MS",
    )

    series = pd.Series(
        train["log_sales_model_input"].to_numpy(dtype=float),
        index=index,
        name="log_sales",
    )

    model = SARIMAX(
        series,
        order=candidate["order"],
        seasonal_order=candidate["seasonal_order"],
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        fitted = model.fit(
            disp=False,
            method="lbfgs",
            maxiter=MAX_ITERATIONS,
        )

    warning_messages = [
        (
            f"{warning.category.__name__}: "
            f"{warning.message}"
        )
        for warning in caught
    ]

    mle_retvals = getattr(
        fitted,
        "mle_retvals",
        {},
    )

    if not bool(mle_retvals.get("converged", True)):
        raise RuntimeError(
            f"{candidate['model_name']} failed to converge."
        )

    residual_values = np.asarray(
        fitted.resid,
        dtype=float,
    )

    if len(residual_values) != len(train):
        raise ValueError(
            "Residual count does not equal training length."
        )

    if not np.isfinite(residual_values).all():
        raise ValueError(
            "Non-finite residuals detected."
        )

    residuals = pd.Series(
        residual_values,
        index=index,
        name="residual_log",
    )

    return fitted, residuals, warning_messages


# ============================================================
# 5. CALCULATE RESIDUAL DIAGNOSTICS
# ============================================================

def calculate_diagnostics(
    residuals: pd.Series,
    candidate: dict,
    train: pd.DataFrame,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Calculate residual statistics and diagnostic tests.

    First 12 observations are omitted to reduce initialization effects.
    The imputed May 2011 residual remains identified in the output.
    """

    # Remove initial initialization period.
    diagnostic_residuals = residuals.iloc[
        BURN_IN_MONTHS:
    ].copy()

    if len(diagnostic_residuals) <= max(DIAGNOSTIC_LAGS) + MODEL_DF:
        raise ValueError(
            "Not enough residual observations for Ljung-Box."
        )

    values = diagnostic_residuals.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Invalid residuals in diagnostic sample."
        )

    # --------------------------------------------------------
    # Residual distribution
    # --------------------------------------------------------

    residual_mean = float(np.mean(values))
    residual_std = float(np.std(values, ddof=1))
    residual_skewness = float(
        pd.Series(values).skew()
    )

    residual_excess_kurtosis = float(
        pd.Series(values).kurt()
    )

    jb_stat, jb_pvalue, _jb_skew, _jb_kurtosis = (
        jarque_bera(values)
    )

    # --------------------------------------------------------
    # Ljung-Box
    # --------------------------------------------------------

    ljung_box = acorr_ljungbox(
        values,
        lags=DIAGNOSTIC_LAGS,
        model_df=MODEL_DF,
        return_df=True,
    )

    # --------------------------------------------------------
    # Residual autocorrelation
    # --------------------------------------------------------

    acf_values = acf(
        values,
        nlags=36,
        fft=False,
    )

    acf_df = pd.DataFrame(
        {
            "lag": np.arange(len(acf_values)),
            "autocorrelation": acf_values,
        }
    )

    # --------------------------------------------------------
    # Residual time series with imputation marker
    # --------------------------------------------------------

    residual_frame = pd.DataFrame(
        {
            "month_date": residuals.index,
            "residual_log": residuals.to_numpy(),
        }
    )

    imputed_dates = train.loc[
        train["is_imputed"].astype(bool),
        "month_date",
    ]

    residual_frame["is_imputed"] = (
        residual_frame["month_date"].isin(imputed_dates)
    )

    residual_frame["after_initial_burn_in"] = (
        residual_frame.index >= BURN_IN_MONTHS
    )

    # Imputed point is still used in fitting, but explicitly identified.
    imputed_residual_in_sample = residual_frame.loc[
        residual_frame["is_imputed"],
        "residual_log",
    ]

    imputed_residual_value = (
        float(imputed_residual_in_sample.iloc[0])
        if not imputed_residual_in_sample.empty
        else None
    )

    ljung_box_records = []

    for lag, row in ljung_box.iterrows():

        p_value = float(row["lb_pvalue"])

        ljung_box_records.append(
            {
                "lag": int(lag),
                "ljung_box_statistic": float(row["lb_stat"]),
                "p_value": p_value,
                "significant_at_05": bool(p_value < ALPHA),
            }
        )

    diagnostics = {
        "model_id": candidate["model_id"],
        "model_name": candidate["model_name"],
        "converged": True,
        "aic": float("nan"),
        "bic": float("nan"),
        "residual_count_total": (len(residuals)),
        "residual_count_diagnostic": (len(values)),
        "burn_in_months_removed": BURN_IN_MONTHS,
        "imputed_may_2011_residual": imputed_residual_value,
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "residual_skewness": residual_skewness,
        "residual_excess_kurtosis": residual_excess_kurtosis,
        "jarque_bera_statistic": float(jb_stat),
        "jarque_bera_p_value": float(jb_pvalue),
        "ljung_box": ljung_box_records,
        "warning_count": None,
    }

    return diagnostics, residual_frame, acf_df


# ============================================================
# 6. VALIDATION ERROR ANALYSIS
# ============================================================

def evaluate_validation_forecasts(
    forecasts: pd.DataFrame,
    candidate: dict,
) -> tuple[dict, pd.DataFrame]:
    """Evaluate the already-generated 2023 validation forecasts."""

    selected = forecasts.loc[
        forecasts["model_name"] == candidate["model_name"]
    ].copy()

    selected = (
        selected.sort_values("month_date")
        .reset_index(drop=True)
    )

    if len(selected) != 12:
        raise ValueError(
            f"{candidate['model_name']} expected 12 validation forecasts, "
            f"got {len(selected)}."
        )

    if selected["month_date"].min() != pd.Timestamp("2023-01-01"):
        raise ValueError("Unexpected validation start.")

    if selected["month_date"].max() != pd.Timestamp("2023-12-01"):
        raise ValueError("Unexpected validation end.")

    actual = selected["actual_sales"].to_numpy(dtype=float)
    predicted = selected["predicted_sales"].to_numpy(dtype=float)

    errors = actual - predicted

    if not np.isfinite(actual).all():
        raise ValueError("Invalid validation actuals.")

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid validation predictions.")

    if (predicted <= 0).any():
        raise ValueError("Non-positive validation forecasts.")

    wape = (
        np.sum(np.abs(errors))
        / np.sum(actual)
        * 100
    )

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    mae = np.mean(
        np.abs(errors)
    )

    bias = np.mean(errors)

    selected["forecast_error_actual_minus_predicted"] = errors

    metrics = {
        "validation_observations": (len(selected)),
        "validation_mae": float(mae),
        "validation_rmse": float(rmse),
        "validation_wape_pct": float(wape),
        "validation_mean_error": float(bias),
        "validation_mean_absolute_error": float(mae),
    }

    return metrics, selected


# ============================================================
# 7. CREATE RESIDUAL DIAGNOSTIC CHART
# ============================================================

def create_residual_chart(
    residual_frame: pd.DataFrame,
    acf_df: pd.DataFrame,
    candidate: dict,
    diagnostics: dict,
) -> None:
    """Create time-series, histogram, ACF and Q-Q plots."""

    residuals = residual_frame.loc[
        residual_frame["after_initial_burn_in"],
        "residual_log",
    ].to_numpy(dtype=float)

    theoretical, ordered = probplot(
        residuals,
        dist="norm",
        fit=False,
    )

    theoretical = np.asarray(theoretical, dtype=float)
    ordered = np.asarray(ordered, dtype=float)

    slope, intercept = np.polyfit(
        theoretical,
        ordered,
        1,
    )

    qq_line = (
        intercept + slope * theoretical
    )

    imputed = residual_frame.loc[
        residual_frame["is_imputed"]
        & residual_frame["after_initial_burn_in"]
    ]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Training residuals over time",
            "Residual distribution",
            "Residual ACF",
            "Normal Q-Q plot",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.12,
    )

    # --------------------------------------------------------
    # Residual time series
    # --------------------------------------------------------

    plot_data = residual_frame.loc[
        residual_frame["after_initial_burn_in"]
    ]

    fig.add_trace(
        go.Scatter(
            x=plot_data["month_date"],
            y=plot_data["residual_log"],
            mode="lines",
            name="Residual",
            line={"width": 1.2},
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=imputed["month_date"],
            y=imputed["residual_log"],
            mode="markers",
            name="Imputed May 2011",
            marker={
                "symbol": "diamond",
                "size": 11,
                "color": "red",
            },
        ),
        row=1,
        col=1,
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_width=1,
        row=1,
        col=1,
    )

    # --------------------------------------------------------
    # Histogram
    # --------------------------------------------------------

    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=35,
            name="Residual distribution",
        ),
        row=1,
        col=2,
    )

    # --------------------------------------------------------
    # ACF
    # --------------------------------------------------------

    fig.add_trace(
        go.Bar(
            x=acf_df["lag"],
            y=acf_df["autocorrelation"],
            name="ACF",
        ),
        row=2,
        col=1,
    )

    n = len(residuals)

    confidence = 1.96 / np.sqrt(n)

    fig.add_hline(
        y=confidence,
        line_dash="dash",
        line_width=1,
        row=2,
        col=1,
    )

    fig.add_hline(
        y=-confidence,
        line_dash="dash",
        line_width=1,
        row=2,
        col=1,
    )

    # --------------------------------------------------------
    # Q-Q plot
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=theoretical,
            y=ordered,
            mode="markers",
            name="Q-Q observations",
            marker={"size": 5},
        ),
        row=2,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=theoretical,
            y=qq_line,
            mode="lines",
            name="Normal reference",
            line={
                "dash": "dash",
                "width": 2,
            },
        ),
        row=2,
        col=2,
    )

    fig.update_xaxes(
        title_text="Month",
        row=1,
        col=1,
    )

    fig.update_yaxes(
        title_text="Log residual",
        row=1,
        col=1,
    )

    fig.update_xaxes(
        title_text="Residual",
        row=1,
        col=2,
    )

    fig.update_yaxes(
        title_text="Frequency",
        row=1,
        col=2,
    )

    fig.update_xaxes(
        title_text="Lag (months)",
        row=2,
        col=1,
    )

    fig.update_yaxes(
        title_text="Autocorrelation",
        row=2,
        col=1,
    )

    fig.update_xaxes(
        title_text="Theoretical normal quantiles",
        row=2,
        col=2,
    )

    fig.update_yaxes(
        title_text="Observed residual quantiles",
        row=2,
        col=2,
    )

    fig.update_layout(
        title=(
            f"{candidate['model_name']} — "
            "Training Residual Diagnostics"
        ),
        template="plotly_white",
        height=900,
        hovermode="closest",
    )

    filename = (
        candidate["model_id"].lower()
        + "_residual_diagnostics.html"
    )

    fig.write_html(
        str(OUTPUT_DIR / filename),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print(f"Created: {filename}")


# ============================================================
# 8. CREATE VALIDATION FORECAST CHART
# ============================================================

def create_validation_chart(
    validation_frames: list[pd.DataFrame],
) -> None:
    """Compare 2023 validation actuals and predictions."""

    fig = go.Figure()

    first = validation_frames[0]

    fig.add_trace(
        go.Scatter(
            x=first["month_date"],
            y=first["actual_sales"],
            mode="lines+markers",
            name="Actual sales",
            line={
                "width": 2.5,
            },
        )
    )

    for frame in validation_frames:

        fig.add_trace(
            go.Scatter(
                x=frame["month_date"],
                y=frame["predicted_sales"],
                mode="lines+markers",
                name=str(frame["model_name"].iloc[0]),
            )
        )

    fig.update_layout(
        title="2023 Validation — Shortlisted SARIMA Models",
        xaxis_title="Month",
        yaxis_title="EV sales",
        template="plotly_white",
        hovermode="x unified",
        height=650,
    )

    fig.write_html(
        str(OUTPUT_DIR / "validation_forecast_comparison.html"),
        include_plotlyjs="cdn",
        full_html=True,
    )

    print("Created: validation_forecast_comparison.html")


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main() -> None:

    print("=" * 75)
    print("       INDIA EV MARKET — SARIMA RESIDUAL DIAGNOSTICS")
    print("=" * 75)

    train, validation_forecasts = load_inputs()

    print("\n[2/6] Fitting shortlisted models on training data...")

    summary_rows = []
    all_residual_frames = []
    validation_frames = []

    for candidate in CANDIDATES:

        print("\n" + "-" * 70)
        print(candidate["model_name"])
        print("-" * 70)

        fitted, residuals, warning_messages = fit_model(
            train,
            candidate,
        )

        diagnostics, residual_frame, acf_df = (
            calculate_diagnostics(
                residuals,
                candidate,
                train,
            )
        )

        diagnostics["aic"] = float(fitted.aic)
        diagnostics["bic"] = float(fitted.bic)
        diagnostics["warning_count"] = (
            len(warning_messages)
        )
        diagnostics["warnings"] = " | ".join(
            warning_messages
        )

        validation_metrics, validation_frame = (
            evaluate_validation_forecasts(
                validation_forecasts,
                candidate,
            )
        )

        diagnostics.update(validation_metrics)

        ljung_box_pass = all(
            record["p_value"] >= ALPHA
            for record in diagnostics["ljung_box"]
        )

        diagnostics["ljung_box_all_lags_pass"] = bool(
            ljung_box_pass
        )

        diagnostics["normality_rejected_at_05"] = bool(
            diagnostics["jarque_bera_p_value"] < ALPHA
        )

        print(f"AIC: {fitted.aic:.3f}")
        print(f"BIC: {fitted.bic:.3f}")
        print(
            f"Residual sample: "
            f"{diagnostics['residual_count_diagnostic']}"
        )
        print(
            f"Residual mean: "
            f"{diagnostics['residual_mean']:.6f}"
        )
        print(
            f"Residual standard deviation: "
            f"{diagnostics['residual_std']:.6f}"
        )

        print(
            f"Jarque-Bera p-value: "
            f"{diagnostics['jarque_bera_p_value']:.6f}"
        )

        for record in diagnostics["ljung_box"]:
            print(
                f"Ljung-Box lag {record['lag']}: "
                f"stat={record['ljung_box_statistic']:.3f}, "
                f"p-value={record['p_value']:.6f}"
            )

        print(
            f"2023 validation WAPE: "
            f"{diagnostics['validation_wape_pct']:.2f}%"
        )

        print(
            f"2023 validation RMSE: "
            f"{diagnostics['validation_rmse']:,.2f}"
        )

        print(
            f"2023 validation mean error "
            f"(actual - predicted): "
            f"{diagnostics['validation_mean_error']:,.2f}"
        )

        print(
            f"Ljung-Box all lags non-significant: "
            f"{ljung_box_pass}"
        )

        print(
            f"Normality rejected at 5%: "
            f"{diagnostics['normality_rejected_at_05']}"
        )

        summary_rows.append(diagnostics)

        residual_frame["model_id"] = candidate["model_id"]
        residual_frame["model_name"] = candidate["model_name"]

        acf_df["model_id"] = candidate["model_id"]
        acf_df["model_name"] = candidate["model_name"]

        all_residual_frames.append(residual_frame)
        validation_frames.append(validation_frame)

        # ----------------------------------------------------
        # Save separate diagnostics chart
        # ----------------------------------------------------

        create_residual_chart(
            residual_frame,
            acf_df,
            candidate,
            diagnostics,
        )

    print("\n[3/6] Saving residual and validation reports...")

    summary_df = pd.DataFrame(
        [
            {
                key: value
                for key, value in row.items()
                if key != "ljung_box"
            }
            for row in summary_rows
        ]
    )

    all_ljung_box_rows = []

    for row in summary_rows:
        for record in row["ljung_box"]:
            all_ljung_box_rows.append(
                {
                    "model_name": row["model_name"],
                    **record,
                }
            )

    pd.DataFrame(summary_rows).to_json(
        OUTPUT_DIR / "residual_diagnostics_full.json",
        orient="records",
        indent=4,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "residual_diagnostics_summary.csv",
        index=False,
    )

    pd.DataFrame(all_ljung_box_rows).to_csv(
        OUTPUT_DIR / "ljung_box_diagnostics.csv",
        index=False,
    )

    pd.concat(
        all_residual_frames,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "training_residuals.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    validation_all = pd.concat(
        validation_frames,
        ignore_index=True,
    )

    validation_all.to_csv(
        OUTPUT_DIR / "shortlisted_validation_forecasts.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    create_validation_chart(validation_frames)

    print("\n[4/6] Diagnostic summary")
    print("-" * 85)

    display_columns = [
        "model_name",
        "aic",
        "bic",
        "residual_mean",
        "residual_std",
        "residual_skewness",
        "jarque_bera_p_value",
        "validation_wape_pct",
        "validation_rmse",
        "warning_count",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            formatters={
                "aic": lambda value: f"{value:.2f}",
                "bic": lambda value: f"{value:.2f}",
                "residual_mean": lambda value: f"{value:.5f}",
                "residual_std": lambda value: f"{value:.5f}",
                "residual_skewness": lambda value: f"{value:.4f}",
                "jarque_bera_p_value": lambda value: f"{value:.6f}",
                "validation_wape_pct": lambda value: f"{value:.2f}%",
                "validation_rmse": lambda value: f"{value:,.2f}",
            },
        )
    )

    print("\n[5/6] Final integrity checks...")

    expected_residual_rows = len(train) * len(CANDIDATES)

    actual_residual_rows = sum(
        len(frame)
        for frame in all_residual_frames
    )

    if actual_residual_rows != expected_residual_rows:
        raise RuntimeError(
            f"Expected {expected_residual_rows} residual rows, "
            f"found {actual_residual_rows}."
        )

    if len(validation_all) != 24:
        raise RuntimeError(
            "Expected 24 validation forecast rows across two models."
        )

    if not all(
        bool(row["converged"])
        for row in summary_rows
    ):
        raise RuntimeError(
            "At least one shortlisted model did not converge."
        )

    print("Training residual rows:", actual_residual_rows)
    print("Validation forecast rows:", len(validation_all))
    print("Both models converged.")
    print("2024 test data accessed: No.")
    print("Original data modified: No.")

    print("\n[6/6] Completed.")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("=" * 75)
    print("SARIMA RESIDUAL DIAGNOSTICS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
