# Revenue Forecasting with Prophet and External Regressors

Forecasts daily revenue for a chocolate company using Facebook Prophet. Discount rate and coupon rate are included as multiplicative external regressors alongside their one-day lags. The project covers cross-validation, a full hyperparameter grid search, regressor coefficient analysis, and a 31-day forward forecast.

## Business Context

Daily revenue is influenced by both internal levers (discount and coupon promotions) and temporal patterns (weekly and yearly seasonality). This project quantifies each factor's contribution, ranks the regressors by their effect size, and produces a calibrated forecast that the finance team can use for budget planning.

## Datasets

| File | Description |
|------|-------------|
| `daily_revenue.csv` | Historical daily revenue with `discount_rate` and `coupon_rate` columns |
| `future_regressors.csv` | Future values of the same regressors for the forecast horizon |

## Methodology

**Preprocessing:**
- Date column parsed from `%d/%m/%Y` format and renamed to `ds`
- Revenue column cleaned of commas and renamed to `y`
- Rate columns stripped of `%` symbols and converted to decimal fractions

**Feature Engineering:** One-day lagged features for both `discount_rate` and `coupon_rate` capture the delayed effect of promotional activity on revenue. The first row with NaN lags is dropped.

**Model Configuration:**
- Prophet with linear growth, yearly and weekly seasonality (no daily)
- Four multiplicative external regressors: `discount_rate`, `coupon_rate`, `discount_rate_lag1`, `coupon_rate_lag1`

**Cross-Validation:** Prophet's built-in cross-validation with `initial=1180 days`, `period=15 days`, `horizon=30 days`. MAPE is plotted over the forecast horizon.

**Hyperparameter Grid Search:** Exhaustive search over seasonality_mode (additive/multiplicative), seasonality_prior_scale (5/10), holidays_prior_scale (5/10), and changepoint_prior_scale (0.05/0.1). Best configuration selected by lowest cross-validated RMSE.

**Regressor Coefficients:** The `regressor_coefficients` utility extracts the multiplicative weight of each regressor from the fitted model.

**Forecast:** 31-day forward prediction using the optimised model, with full forecast plot and component breakdown.

## Project Structure

```
19_prophet_sales_forecasting/
├── prophet_sales_forecasting.py  # Full pipeline
├── requirements.txt
└── README.md
```

## Requirements

```
pandas
numpy
matplotlib
prophet
scikit-learn
```

Install with:

```bash
pip install -r requirements.txt
```

## Usage

Place `daily_revenue.csv` and `future_regressors.csv` in the same directory and run:

```bash
python prophet_sales_forecasting.py
```

Outputs: `cv_mape.png`, `forecast.png`, `forecast_components.png`, and printed CV metrics and regressor coefficients.

## Notes

The grid search runs multiple rounds of cross-validation and may take 15-30 minutes depending on hardware. The cross-validation step on the baseline model alone takes several minutes. Consider reducing `period` and `horizon` values for faster iteration during development.
