import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import viz_style as ft
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def run_adf_test(series: pd.Series) -> dict:
    """Executes the Augmented Dickey-Fuller test for stationarity."""
    clean_s = series.dropna()
    if len(clean_s) < 10:
        return {"error": "Under 10 datapunkter er tilgjengelig for ADF-test."}
    
    res = adfuller(clean_s)
    p_val = res[1]
    is_stat = p_val < 0.05
    
    return {
        "adf_statistic": float(res[0]),
        "p_value": float(p_val),
        "lags_used": int(res[2]),
        "n_obs": int(res[3]),
        "critical_values": {k: float(v) for k, v in res[4].items()},
        "is_stationary": is_stat,
        "interpretation": "Serien er stasjonær (p < 0.05)." if is_stat else "Serien er IKKE stasjonær (p >= 0.05) – differensiering kreves."
    }


def get_seasonal_decomposition(series: pd.Series, model_type: str = 'additive', period: int = None):
    """Decomposes time series into Trend, Seasonal, and Residual components."""
    clean_s = series.dropna()
    if period is None or period <= 1:
        period = max(2, min(12, len(clean_s) // 2))
    
    decomp = seasonal_decompose(clean_s, model=model_type, period=period, extrapolate_trend='freq')
    return decomp, period


def compute_acf_pacf(series: pd.Series, nlags: int = 20):
    """Computes ACF and PACF values and returns Matplotlib figure."""
    clean_s = series.dropna()
    max_lags = min(nlags, (len(clean_s) // 2) - 1)
    if max_lags < 2:
        max_lags = 2
    
    acf_vals = acf(clean_s, nlags=max_lags)
    pacf_vals = pacf(clean_s, nlags=max_lags)
    
    conf = 1.96 / np.sqrt(len(clean_s))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    n_sig_acf = int((np.abs(acf_vals[1:]) > conf).sum())
    n_sig_pacf = int((np.abs(pacf_vals[1:]) > conf).sum())
    ft.autocorrelation_bars(acf_vals, conf, f"ACF: {n_sig_acf} significant lags",
                            "Teal = outside 95% band (shaded)", ax=ax1)
    ft.autocorrelation_bars(pacf_vals, conf, f"PACF: {n_sig_pacf} significant lags",
                            "Partial autocorrelation, direct effect per lag", ax=ax2)
    fig.tight_layout()
    return fig, acf_vals, pacf_vals


def fit_univariate_sarimax(series: pd.Series, p: int = 1, d: int = 1, q: int = 1, 
                          P: int = 0, D: int = 0, Q: int = 0, s: int = 0, forecast_steps: int = 10):
    """Fits SARIMAX model without exogenous factors and predicts future steps."""
    clean_s = series.dropna()
    
    model = SARIMAX(
        clean_s,
        order=(p, d, q),
        seasonal_order=(P, D, Q, s),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted = model.fit(disp=False)
    
    in_sample_pred = fitted.fittedvalues
    mae = mean_absolute_error(clean_s, in_sample_pred)
    rmse = np.sqrt(mean_squared_error(clean_s, in_sample_pred))
    
    # Forecast
    forecast_obj = fitted.get_forecast(steps=forecast_steps)
    forecast_mean = forecast_obj.predicted_mean
    ci_df = forecast_obj.conf_int(alpha=0.05)
    
    forecast_df = pd.DataFrame({
        "forecast": forecast_mean,
        "lower_ci": ci_df.iloc[:, 0],
        "upper_ci": ci_df.iloc[:, 1]
    })
    
    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "AIC": float(fitted.aic),
        "BIC": float(fitted.bic)
    }
    
    return fitted, forecast_df, in_sample_pred, metrics


def fit_multivariate_sarimax(series: pd.Series, exog: pd.DataFrame, future_exog: pd.DataFrame = None,
                            p: int = 1, d: int = 1, q: int = 1,
                            P: int = 0, D: int = 0, Q: int = 0, s: int = 0, forecast_steps: int = 10):
    """Fits SARIMAX model WITH exogenous factors and predicts future steps."""
    clean_s = series.dropna()
    clean_exog = exog.loc[clean_s.index].dropna()
    clean_s = clean_s.loc[clean_exog.index]
    
    model = SARIMAX(
        clean_s,
        exog=clean_exog,
        order=(p, d, q),
        seasonal_order=(P, D, Q, s),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted = model.fit(disp=False)
    
    in_sample_pred = fitted.fittedvalues
    mae = mean_absolute_error(clean_s, in_sample_pred)
    rmse = np.sqrt(mean_squared_error(clean_s, in_sample_pred))
    
    # Generate future exog if not provided (use mean/last value extension)
    if future_exog is None or len(future_exog) < forecast_steps:
        last_rows = clean_exog.iloc[-1:].values
        future_exog_data = np.tile(last_rows, (forecast_steps, 1))
        future_exog = pd.DataFrame(future_exog_data, columns=clean_exog.columns)
    else:
        future_exog = future_exog.iloc[:forecast_steps]
    
    forecast_obj = fitted.get_forecast(steps=forecast_steps, exog=future_exog)
    forecast_mean = forecast_obj.predicted_mean
    ci_df = forecast_obj.conf_int(alpha=0.05)
    
    forecast_df = pd.DataFrame({
        "forecast": forecast_mean.values,
        "lower_ci": ci_df.iloc[:, 0].values,
        "upper_ci": ci_df.iloc[:, 1].values
    })
    
    # Exogenous params summary
    params = fitted.params
    pvalues = fitted.pvalues
    exog_summary = []
    for col in clean_exog.columns:
        if col in params:
            exog_summary.append({
                "Exogenous Feature": col,
                "Coefficient": float(params[col]),
                "p-value": float(pvalues[col]) if col in pvalues else np.nan,
                "Impact": "Statistisk Signifikant (p < 0.05)" if (col in pvalues and pvalues[col] < 0.05) else "Ikke Signifikant"
            })
    
    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "AIC": float(fitted.aic),
        "BIC": float(fitted.bic)
    }
    
    return fitted, forecast_df, in_sample_pred, metrics, pd.DataFrame(exog_summary)
