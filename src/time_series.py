import numpy as np
import pandas as pd

from src.infer import parse_dates
import matplotlib.pyplot as plt

from src import viz_style as ft
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX


def run_adf_test(series: pd.Series) -> dict:
    """Executes the Augmented Dickey-Fuller test for stationarity."""
    clean_s = series.dropna()
    if len(clean_s) < 10:
        return {"error": "Under 10 datapunkter er tilgjengelig for ADF-test."}
    
    if clean_s.nunique() == 1:
        return {"error": "Alle verdiene er like, så det er ingenting å teste."}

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


FREQUENCIES = {"Daglig (D)": "D", "Ukentlig (W)": "W", "Månedlig (MS)": "MS", "Kvartalsvis (QS)": "QS", "Årlig (YS)": "YS"}


def build_dated_series(df: pd.DataFrame, date_col: str, value_cols: list, freq: str, how: str = "sum") -> pd.DataFrame:
    """
    One row per period, in date order. Periods without data stay empty (NaN), not 0,
    so missing data is not read as zero activity.
    """
    dates = parse_dates(df[date_col])
    if dates.isna().all():
        raise ValueError(f"'{date_col}' inneholder ingen gyldige datoer.")
    data = df.loc[dates.notna(), value_cols].set_index(pd.DatetimeIndex(dates[dates.notna()]))
    grouped = data.resample(freq)
    out = grouped.sum(min_count=1) if how == "sum" else grouped.mean()
    out.index.name = date_col
    return out


def _fit(y, exog, order, seasonal_order):
    return SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order,
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)


def _naive(y: pd.Series, steps: int, season: int) -> np.ndarray:
    """Last value, or the value one season ago when the model is seasonal."""
    y = y.ffill()
    if season > 1 and len(y) >= season:
        return np.resize(y.to_numpy()[-season:], steps)
    return np.repeat(y.iloc[-1], steps)


def holdout_metrics(y, exog, order, seasonal_order, steps) -> dict:
    """Fits without the last periods and compares the forecast for them with a naive forecast."""
    h = min(steps, max(1, len(y) // 5))
    train, test = y.iloc[:-h], y.iloc[-h:]
    if len(train) < 8 or test.notna().sum() == 0:
        return {"MAE": np.nan, "Naive MAE": np.nan, "Holdout periods": 0}
    fitted = _fit(train, None if exog is None else exog.iloc[:-h], order, seasonal_order)
    pred = fitted.get_forecast(h, exog=None if exog is None else exog.iloc[-h:]).predicted_mean
    return {"MAE": float(np.nanmean(np.abs(test.to_numpy() - np.asarray(pred)))),
            "Naive MAE": float(np.nanmean(np.abs(test.to_numpy() - _naive(train, h, seasonal_order[3])))),
            "Holdout periods": h}


def fit_sarimax(series: pd.Series, exog: pd.DataFrame = None, future_exog: pd.DataFrame = None,
                p: int = 1, d: int = 1, q: int = 1, P: int = 0, D: int = 0, Q: int = 0, s: int = 0,
                forecast_steps: int = 10):
    """
    SARIMAX on a dated series from build_dated_series, with or without exogenous factors.
    Returns (fitted, forecast table, in-sample fit, metrics, exogenous summary). MAE is measured on held-out periods.
    With exogenous factors the hold-out test uses their actual values, so it is somewhat optimistic.
    """
    y = series.loc[series.first_valid_index():series.last_valid_index()]
    if y.notna().sum() < 8:
        raise ValueError("Minst 8 perioder med data trengs.")
    if s == 1:
        raise ValueError("Sesongperioden må være 0 eller minst 2.")
    if exog is not None:
        exog = exog.loc[y.index].ffill().bfill()
        if future_exog is None or len(future_exog) < forecast_steps:
            raise ValueError("Fremtidige verdier for de eksogene faktorene mangler.")
        future_exog = future_exog.iloc[:forecast_steps]
    order, seasonal = (p, d, q), (P, D, Q, s)
    fitted = _fit(y, exog, order, seasonal)
    fc = fitted.get_forecast(forecast_steps, exog=None if future_exog is None else future_exog.to_numpy())
    ci = np.asarray(fc.conf_int(alpha=0.05))
    index = pd.date_range(y.index[-1], periods=forecast_steps + 1, freq=y.index.freq)[1:]
    forecast_df = pd.DataFrame({"forecast": np.asarray(fc.predicted_mean), "lower_ci": ci[:, 0], "upper_ci": ci[:, 1]},
                               index=index)
    metrics = {**holdout_metrics(y, exog, order, seasonal, forecast_steps),
               "AIC": float(fitted.aic), "BIC": float(fitted.bic)}
    summary = pd.DataFrame([{
        "Exogenous Feature": c, "Coefficient": float(fitted.params[c]), "p-value": float(fitted.pvalues[c]),
        "Impact": "Statistisk signifikant (p < 0.05)" if fitted.pvalues[c] < 0.05 else "Ikke signifikant"
    } for c in (exog.columns if exog is not None else [])])
    return fitted, forecast_df, fitted.fittedvalues, metrics, summary
