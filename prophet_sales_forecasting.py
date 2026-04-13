"""
Revenue Forecasting with Prophet and External Regressors
=========================================================
Forecasts daily revenue for a chocolate company using Facebook Prophet.
Discount rate and coupon rate (and their one-day lags) are incorporated
as multiplicative external regressors. Includes cross-validation, grid
search over Prophet hyperparameters, regressor coefficient extraction,
and a 31-day forward forecast.

Datasets:
    daily_revenue.csv       – historical revenue with discount/coupon rates
    future_regressors.csv   – future values of the regressors
"""

import warnings
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from prophet.plot import plot_cross_validation_metric
from prophet.utilities import regressor_coefficients
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_squared_error


# ── Data Loading and Formatting ───────────────────────────────────────────────

def load_and_format(filepath: str) -> pd.DataFrame:
    """
    Load the daily revenue CSV, parse dates, rename columns to Prophet
    conventions (ds, y), strip percentage signs from rate columns,
    and convert them to decimal floats.
    """
    df = pd.read_csv(filepath)
    df["date"]         = pd.to_datetime(df["date"], format="%d/%m/%Y")
    df                 = df.rename(columns={"date": "ds", "revenue": "y"})
    df["y"]            = df["y"].str.replace(",", "", regex=False).astype(float)
    df["discount_rate"] = df["discount_rate"].str.rstrip("%").astype(float) / 100.0
    df["coupon_rate"]   = df["coupon_rate"].str.rstrip("%").astype(float) / 100.0
    return df


# ── Feature Engineering ───────────────────────────────────────────────────────

def add_lagged_regressors(df: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """
    Shift discount_rate and coupon_rate by `lag` days to create
    lagged features that capture delayed influence on revenue.
    Rows with resulting NaN values are dropped.
    """
    df[f"discount_rate_lag{lag}"] = df["discount_rate"].shift(lag)
    df[f"coupon_rate_lag{lag}"]   = df["coupon_rate"].shift(lag)
    df = df.dropna()
    return df


# ── Baseline Prophet Model ────────────────────────────────────────────────────

def build_prophet_model(seasonality_mode: str = "additive",
                        seasonality_prior_scale: float = 10.0,
                        holidays_prior_scale: float = 10.0,
                        changepoint_prior_scale: float = 0.05) -> Prophet:
    """
    Instantiate a Prophet model with yearly and weekly seasonality.
    Daily seasonality is disabled.
    """
    model = Prophet(
        growth="linear",
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode=seasonality_mode,
        seasonality_prior_scale=seasonality_prior_scale,
        holidays_prior_scale=holidays_prior_scale,
        changepoint_prior_scale=changepoint_prior_scale,
    )
    for regressor in ["discount_rate", "coupon_rate",
                      "discount_rate_lag1", "coupon_rate_lag1"]:
        model.add_regressor(regressor, mode="multiplicative")
    return model


def fit_model(model: Prophet, df: pd.DataFrame) -> Prophet:
    """Fit the Prophet model to the prepared dataframe."""
    model.fit(df)
    return model


# ── Cross-Validation ──────────────────────────────────────────────────────────

def run_cross_validation(model: Prophet, initial: str = "1180 days",
                         period: str = "15 days", horizon: str = "30 days"):
    """
    Evaluate model performance with Prophet's built-in cross-validation.
    Returns the CV dataframe and a performance metrics summary.
    """
    df_cv = cross_validation(model, initial=initial, period=period, horizon=horizon)
    df_perf = performance_metrics(df_cv)
    print("\nCross-Validation Performance Metrics (head):")
    print(df_perf.head().to_string())

    plot_cross_validation_metric(df_cv, metric="mape")
    plt.savefig("cv_mape.png", dpi=150)
    plt.show()
    print("Saved: cv_mape.png")

    return df_cv, df_perf


# ── Hyperparameter Grid Search ────────────────────────────────────────────────

def grid_search(df: pd.DataFrame,
                initial: str = "1180 days",
                period: str = "15 days",
                horizon: str = "30 days") -> dict:
    """
    Exhaustive search over seasonality_mode, seasonality_prior_scale,
    holidays_prior_scale, and changepoint_prior_scale. Selects the
    configuration with the lowest cross-validated RMSE.
    """
    param_grid = {
        "seasonality_mode":        ["additive", "multiplicative"],
        "seasonality_prior_scale": [5.0, 10.0],
        "holidays_prior_scale":    [5.0, 10.0],
        "changepoint_prior_scale": [0.05, 0.1],
    }
    grid   = list(ParameterGrid(param_grid))
    rmse_list = []

    for i, params in enumerate(grid, 1):
        print(f"Grid search [{i}/{len(grid)}]: {params}")
        m = build_prophet_model(**params)
        m.fit(df)
        df_cv  = cross_validation(m, initial=initial, period=period, horizon=horizon)
        df_p   = performance_metrics(df_cv)
        rmse_list.append(np.sqrt(df_p["mse"].mean()))

    best_idx    = int(np.argmin(rmse_list))
    best_params = grid[best_idx]
    print(f"\nBest parameters (RMSE={rmse_list[best_idx]:.2f}):")
    print(best_params)
    return best_params


# ── Regressor Coefficients ────────────────────────────────────────────────────

def print_regressor_coefficients(model: Prophet):
    """Display the multiplicative coefficient for each external regressor."""
    coeffs = regressor_coefficients(model)
    print("\nRegressor Coefficients:")
    print(coeffs.to_string())


# ── Forecast ──────────────────────────────────────────────────────────────────

def generate_forecast(model: Prophet, df: pd.DataFrame,
                      future_regressors_path: str,
                      periods: int = 31) -> pd.DataFrame:
    """
    Build the future dataframe, attach future regressor values,
    and generate predictions.
    """
    future = model.make_future_dataframe(periods=periods)

    future_reg = pd.read_csv(future_regressors_path)
    future_reg["date"]        = pd.to_datetime(future_reg["date"], format="%d/%m/%Y")
    future_reg                = future_reg.rename(columns={"date": "ds", "revenue": "y"})
    future_reg["discount_rate"] = future_reg["discount_rate"].str.rstrip("%").astype(float) / 100.0
    future_reg["coupon_rate"]   = future_reg["coupon_rate"].str.rstrip("%").astype(float) / 100.0
    future_reg["discount_rate_lag1"] = future_reg["discount_rate"].shift(1)
    future_reg["coupon_rate_lag1"]   = future_reg["coupon_rate"].shift(1)

    complete_df = pd.concat([df, future_reg], ignore_index=True)
    future      = pd.concat([future, complete_df.iloc[:, 2:].reset_index(drop=True)], axis=1)

    forecast = model.predict(future)
    return forecast


def plot_forecast(model: Prophet, forecast: pd.DataFrame):
    """Plot the full forecast and its components."""
    model.plot(forecast)
    plt.title("Revenue Forecast")
    plt.tight_layout()
    plt.savefig("forecast.png", dpi=150)
    plt.show()
    print("Saved: forecast.png")

    model.plot_components(forecast)
    plt.tight_layout()
    plt.savefig("forecast_components.png", dpi=150)
    plt.show()
    print("Saved: forecast_components.png")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_PATH            = "daily_revenue.csv"
    FUTURE_REGRESSORS    = "future_regressors.csv"

    df = load_and_format(DATA_PATH)
    df = add_lagged_regressors(df, lag=1)
    print(f"Dataset ready: {df.shape[0]} rows")

    print("\nFitting baseline Prophet model...")
    baseline = build_prophet_model()
    baseline = fit_model(baseline, df)

    print("\nRunning cross-validation on baseline model...")
    run_cross_validation(baseline)

    print("\nRunning hyperparameter grid search (this will take several minutes)...")
    best_params = grid_search(df)

    print("\nFitting optimised model with best parameters...")
    best_model = build_prophet_model(**best_params)
    best_model = fit_model(best_model, df)

    print_regressor_coefficients(best_model)

    print("\nGenerating 31-day forecast...")
    forecast = generate_forecast(best_model, df, FUTURE_REGRESSORS, periods=31)
    plot_forecast(best_model, forecast)
