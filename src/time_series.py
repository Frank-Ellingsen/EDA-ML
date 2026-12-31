from functools import lru_cache

import numpy as np
import pandas as pd

from src.infer import parse_dates
from src.time_profile import INTRADAY, detect_granularity, suggest_frequency
import matplotlib.pyplot as plt

from src import viz_style as ft
from statsmodels.tsa.stattools import acf, acovf, adfuller, levinson_durbin, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX


# The two calculations below take seconds on long series. The answers are remembered by the full content of the series:
# Streamlit's cache only looks at a sample of tables above 50,000 rows, and could show an old answer after a small change.

def _bytes(series: pd.Series) -> bytes:
    return series.to_numpy(dtype=float).tobytes()


def _best_lag(x: np.ndarray) -> int | None:
    """
    The number of lags adfuller picks by AIC. It fits one regression per lag; the regressions only differ in how many
    columns they use, so one QR factorisation gives the unexplained part of them all. None when that is not exact enough.
    """
    most = min(int(np.ceil(12 * (len(x) / 100) ** 0.25)), len(x) // 2 - 2)
    step = np.diff(x)
    n = len(step) - most
    columns = [np.ones(n), x[most:-1], *(step[most - i:len(step) - i] for i in range(1, most + 1)), step[most:]]
    table = np.column_stack(columns)
    if not np.isfinite(table).all():
        return None
    size = np.linalg.norm(table, axis=0)
    r = np.linalg.qr(table, mode="r")
    if (np.abs(np.diag(r)) <= 1e-7 * size).any():          # columns that repeat each other, or nothing left to explain
        return None
    left = np.cumsum(r[::-1, -1] ** 2)[::-1][2:]           # unexplained with 0, 1, 2 ... lags
    return int(np.argmin(n * np.log(left / n) + 2 * np.arange(2, most + 3)))


@lru_cache(maxsize=16)
def _adf(data: bytes) -> tuple:
    x = np.frombuffer(data)
    lag = _best_lag(x)
    return adfuller(x) if lag is None else adfuller(x, maxlag=lag, autolag=None)


@lru_cache(maxsize=16)
def _correlations(data: bytes, lags: int) -> tuple:
    """ACF and PACF. The Fourier transform gives the same covariances as going through all the rows for every lag."""
    x = np.frombuffer(data)
    partial = levinson_durbin(acovf(x, adjusted=False, fft=True, nlag=lags), nlags=lags, isacov=True)[2]
    if not (np.abs(partial) <= 1 + 1e-9).all():            # a very regular series: rounding errors grow
        partial = pacf(x, nlags=lags, method="ywm")
    return acf(x, nlags=lags), partial


def run_adf_test(series: pd.Series) -> dict:
    """Executes the Augmented Dickey-Fuller test for stationarity."""
    clean_s = series.dropna()
    if len(clean_s) < 10:
        return {"error": "Fewer than 10 data points are available for the ADF test."}
    
    if clean_s.nunique() == 1:
        return {"error": "All the values are equal, so there is nothing to test."}

    res = _adf(_bytes(clean_s))
    p_val = res[1]
    is_stat = p_val < 0.05
    
    return {
        "adf_statistic": float(res[0]),
        "p_value": float(p_val),
        "lags_used": int(res[2]),
        "n_obs": int(res[3]),
        "critical_values": {k: float(v) for k, v in res[4].items()},
        "is_stationary": is_stat,
        "interpretation": "The series is stationary (p < 0.05)." if is_stat else "The series is NOT stationary (p >= 0.05) – differencing is needed."
    }


def get_seasonal_decomposition(series: pd.Series, model_type: str = 'additive', period: int = None):
    """Decomposes time series into Trend, Seasonal, and Residual components."""
    clean_s = series.dropna()
    if period is None or period <= 1:
        period = max(2, min(12, len(clean_s) // 2))
    
    decomp = seasonal_decompose(clean_s, model=model_type, period=period, extrapolate_trend='freq')
    return decomp, period


def compute_acf_pacf(series: pd.Series, nlags: int = 20, diff: int = 1):
    """
    ACF and PACF with a figure. The series is differenced `diff` times first: with a trend left in, nearly every lag
    looks significant and hides the pattern.
    """
    clean_s = series.dropna()
    for _ in range(diff):
        clean_s = clean_s.diff().dropna()
    if len(clean_s) < 6:
        raise ValueError("At least 6 values are needed.")
    if clean_s.std() <= 1e-9 * max(1.0, series.abs().max()):
        raise ValueError("All the values are equal" + (" once the trend is removed" if diff else "") + ", so there is no pattern to show.")
    basis = {0: "", 1: " · change from the period before", 2: " · differenced twice"}[diff]
    max_lags = min(nlags, (len(clean_s) // 2) - 1)
    if max_lags < 2:
        max_lags = 2
    
    # Yule-Walker without adjustment ("ywm") stays within -1 to 1; the statsmodels default can give impossible values
    acf_vals, pacf_vals = (v.copy() for v in _correlations(_bytes(clean_s), max_lags))
    
    conf = 1.96 / np.sqrt(len(clean_s))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    n_sig_acf = int((np.abs(acf_vals[1:]) > conf).sum())
    n_sig_pacf = int((np.abs(pacf_vals[1:]) > conf).sum())
    ft.autocorrelation_bars(acf_vals, conf, f"ACF: {n_sig_acf} significant lags",
                            "Teal = outside 95% band (shaded)" + basis, ax=ax1)
    ft.autocorrelation_bars(pacf_vals, conf, f"PACF: {n_sig_pacf} significant lags",
                            "Direct effect per lag" + basis, ax=ax2)
    fig.tight_layout()
    return fig, acf_vals, pacf_vals


def _repeats(v: np.ndarray, period: int) -> float:
    """Share of the movement around a moving average that is the same in every round. About 0 for noise."""
    c = np.cumsum(np.r_[0, v])
    half = period // 2
    if period % 2:
        trend = (c[period:] - c[:-period]) / period
    else:       # an even window has no middle: average two neighbouring ones
        trend = (c[period:] - c[:-period]) / period
        trend = (trend[1:] + trend[:-1]) / 2
    rest = v[half:half + len(trend)] - trend
    n, phase = len(rest), np.arange(len(rest)) % period
    total = ((rest - rest.mean()) ** 2).sum()
    if n < 1.5 * period or total <= 1e-18 * max(1.0, (v ** 2).sum()):
        return 0.0
    level = np.bincount(phase, rest) / np.bincount(phase)
    left = ((rest - level[phase]) ** 2).sum()
    return float(1 - left / total * (n - 1) / max(1, n - period))


def season_length(series: pd.Series) -> int:
    """
    Periods between repeats, or 0 when nothing repeats clearly. Short lengths are all tried; longer ones where the
    autocorrelation peaks. Twice the season repeats just as well, so the shortest good length is used.
    """
    v = series.dropna().to_numpy(float)
    top = min(len(v) // 2, 1000)
    if top < 3 or v.std() <= 1e-9 * max(1.0, np.abs(v).max()):
        return 0
    tries = set(range(2, min(top, 60) + 1))
    if top > 60:
        line = v - np.polyval(np.polyfit(np.arange(len(v)), v, 1), np.arange(len(v)))
        for x in (np.diff(v), line):
            if x.std() > 1e-9 * max(1.0, np.abs(v).max()):
                a = acf(x, nlags=top, fft=True)
                peaks = [k for k in range(61, top) if a[k] >= a[k - 1] and a[k] >= a[k + 1] and a[k] > 0.1]
                tries |= {n for k in sorted(peaks, key=lambda k: -a[k])[:15] for n in range(k - 3, k + 4) if n <= top}
    # Two or three alike rounds can be chance, so few rounds must agree much more than many
    score = {k: r for k in sorted(tries) if (r := _repeats(v, k)) >= max(0.25, 4 / np.sqrt(len(v)), min(0.9, 2.4 * k / len(v)))}
    if not score:
        return 0
    best = max(score.values())
    first = next(k for k in score if score[k] >= 0.8 * best)
    return max((k for k in score if first <= k <= 1.3 * first), key=score.get)


def season_type(series: pd.Series, period: int) -> str:
    """'multiplicative' when the swings follow the level: that split then leaves clearly less unexplained."""
    s = series.dropna()
    if period < 2 or len(s) < 2 * period or not (s > 0).all():
        return "additive"
    add = seasonal_decompose(s, model="additive", period=period)
    mul = seasonal_decompose(s, model="multiplicative", period=period)
    left = (add.resid ** 2).sum()
    left_mul = ((s - mul.trend * mul.seasonal) ** 2).sum()
    return "multiplicative" if left_mul < 0.9 * left else "additive"


FREQUENCIES = {"Hourly (H)": "h", "Daily (D)": "D", "Weekly (W)": "W", "Monthly (MS)": "MS", "Quarterly (QS)": "QS", "Yearly (YS)": "YS"}


FREQUENCY_LABELS = dict(zip(FREQUENCIES, ["Hour", "Day", "Week", "Month", "Quarter", "Year"]))      # names in time_profile


def frequency_choices(dates: pd.Series) -> tuple[list, str]:
    """Frequencies that make sense for the dates, and the suggested one. Hours only when the data is measured within the day."""
    step = detect_granularity(dates)
    hourly = step in INTRADAY and INTRADAY[step] <= 60
    best = suggest_frequency(dates)
    if hourly and (dates.max() - dates.min()).days <= 31:
        best = "Hour"
    return [f for f in FREQUENCIES if hourly or FREQUENCIES[f] != "h"], next(k for k, v in FREQUENCY_LABELS.items() if v == best)


def build_dated_series(df: pd.DataFrame, date_col: str, value_cols: list, freq: str, how: str = "sum") -> pd.DataFrame:
    """
    One row per period, in date order. Periods without data stay empty (NaN), not 0,
    so missing data is not read as zero activity.
    """
    dates = parse_dates(df[date_col])
    if dates.isna().all():
        raise ValueError(f"'{date_col}' contains no valid dates.")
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


def sarimax_predictor(order, seasonal_order):
    """A function (train, x, x_ahead, steps) -> table with forecast, lower_ci and upper_ci."""
    def predict(train, x, ahead, steps):
        fc = _fit(train, x, order, seasonal_order).get_forecast(steps, exog=None if ahead is None else np.asarray(ahead))
        ci = np.asarray(fc.conf_int(alpha=0.05))
        index = pd.date_range(train.index[-1], periods=steps + 1, freq=train.index.freq)[1:]
        return pd.DataFrame({"forecast": np.asarray(fc.predicted_mean), "lower_ci": ci[:, 0], "upper_ci": ci[:, 1]}, index=index)
    return predict


def with_data(series: pd.Series) -> pd.Series:
    """Without empty periods before the first and after the last value."""
    return series.loc[series.first_valid_index():series.last_valid_index()]


def mape(actual: pd.Series, forecast: pd.Series) -> float:
    """Average error in per cent of each actual value. Not defined when an actual value is 0."""
    a = actual.dropna()
    return np.nan if a.empty or (a == 0).any() else float(100 * ((a - forecast[a.index]) / a).abs().mean())


def holdout_metrics(y, exog, predict, steps, season: int = 0) -> dict:
    """Fits without the last periods and compares the forecast for them with a naive forecast."""
    h = min(steps, max(1, len(y) // 5))
    train, test = y.iloc[:-h], y.iloc[-h:]
    if len(train) < 8 or test.notna().sum() == 0:
        return {"MAE": np.nan, "Naive MAE": np.nan, "MAPE": np.nan, "Holdout periods": 0}
    x, ahead = (None, None) if exog is None else (exog.iloc[:-h], exog.iloc[-h:])
    out = pd.DataFrame({"actual": test, "forecast": predict(train, x, ahead, h).forecast.to_numpy(),
                        "naive": _naive(train, h, season)}, index=test.index)
    return {"MAE": float((out.actual - out.forecast).abs().mean()), "Naive MAE": float((out.actual - out.naive).abs().mean()),
            "MAPE": mape(out.actual, out.forecast), "Holdout periods": h, "Holdout": out}


def recent(predict, window: int):
    """The same model, trained on only the last `window` periods it is given."""
    return lambda train, x, ahead, steps: predict(train.iloc[-window:], None if x is None else x.iloc[-window:], ahead, steps)


SCENARIOS = {
    "Last known value": lambda x, i: x.iloc[-1],
    "Growth +2% per period": lambda x, i: x.iloc[-1] * 1.02 ** i,
    "Historical mean": lambda x, i: x.mean(),
}


def future_exog(exog: pd.DataFrame, steps: int, scenario: str) -> pd.DataFrame:
    """Assumed values for the next periods, built only from the rows in `exog`."""
    return pd.DataFrame([SCENARIOS[scenario](exog, i) for i in range(1, steps + 1)], columns=exog.columns)


SEASONS = {"h": 24, "D": 7, "W": 52, "MS": 12, "QS": 4}


def season_hint(series: pd.Series, freq: str) -> int:
    """The usual season length for the frequency when changes repeat after that many periods, otherwise 0."""
    s = SEASONS.get(freq, 0)
    change = series.diff().dropna()
    if not s or len(change) < 3 * s or change.std() == 0:
        return 0
    return s if change.autocorr(s) > 0.5 else 0


def backtest_origins(n: int, horizon: int, tests: int, min_train: int) -> list:
    """
    Number of training periods in each test, oldest first. The last test ends at the last period. Test periods do not
    overlap when the series is long enough; otherwise the tests start closer together, and there may be fewer of them.
    """
    room = n - horizon - min_train
    if room < 0:
        return []
    step = max(1, min(horizon, room // max(1, tests - 1)))
    return [n - horizon - i * step for i in range(tests) if n - horizon - i * step >= min_train][::-1]


def sarimax_min_train(order, seasonal_order) -> int:
    s = seasonal_order[3]
    if s == 1:
        raise ValueError("The season length must be 0 or at least 2.")
    lost = order[1] + seasonal_order[1] * s
    return max(12, 2 * s, lost + 3 * (order[0] + order[2] + seasonal_order[0] + seasonal_order[2] + 1))


def backtest_sarimax(series, exog=None, scenario=None, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), horizon=12, tests=5,
                     progress=None) -> dict:
    return backtest(series, sarimax_predictor(order, seasonal_order), exog, scenario, horizon, tests,
                    sarimax_min_train(order, seasonal_order), seasonal_order[3], progress)


def backtest(series: pd.Series, predict, exog: pd.DataFrame = None, scenario: str = None, horizon: int = 12, tests: int = 5,
             min_train: int = 12, season: int = 0, progress=None) -> dict:
    """
    Trains a model again from several earlier dates and compares each forecast with what happened.

    Each test only sees data up to its own start, exogenous factors included. Error = actual - forecast.
    Two models tested with the same `min_train` get the same dates and can be compared.
    Returns rows (one per test and period), folds, steps (error by periods ahead), summary and failed (start dates).
    """
    y = with_data(series)
    origins = backtest_origins(len(y), horizon, tests, min_train)
    if not origins:
        raise ValueError(f"The series is too short: {len(y)} periods, but the test needs at least {min_train} for training and "
                         f"{horizon} for checking. Choose fewer periods ahead or a simpler model.")
    rows, failed = [], []
    for i, k in enumerate(origins):
        train, test = y.iloc[:k], y.iloc[k:k + horizon]
        try:
            x = None if exog is None else exog.loc[y.index].iloc[:k].ffill().bfill()
            ahead = None if exog is None else future_exog(x, horizon, scenario)
            table = predict(train, x, ahead, horizon)
            if not np.isfinite(table.forecast).all():
                raise ValueError("no finite forecast")
            rows.append(pd.DataFrame({"trained_to": train.index[-1], "period": test.index, "ahead": range(1, horizon + 1),
                                      "actual": test.to_numpy(), "forecast": table.forecast.to_numpy(),
                                      "naive": _naive(train, horizon, season), "lower_ci": table.lower_ci.to_numpy(),
                                      "upper_ci": table.upper_ci.to_numpy()}))
        except Exception:       # one date where the model cannot be estimated must not stop the others
            failed.append(train.index[-1])
        if progress:
            progress((i + 1) / len(origins))
    done = pd.concat(rows, ignore_index=True).dropna(subset=["actual"]) if rows else pd.DataFrame()
    if done.empty:
        raise ValueError("The model could not be trained on any of the test dates. Try a simpler model.")
    done["error"] = done.actual - done.forecast
    done["abs_error"], done["naive_abs_error"] = done.error.abs(), (done.actual - done.naive).abs()
    done["inside"] = done.actual.between(done.lower_ci, done.upper_ci)
    pick = {"mae": ("abs_error", "mean"), "naive_mae": ("naive_abs_error", "mean"), "bias": ("error", "mean")}
    folds = done.groupby("trained_to", observed=True).agg(first=("period", "min"), last=("period", "max"), **pick).reset_index()
    size = done.actual.abs().sum()
    return {"rows": done, "folds": folds, "steps": done.groupby("ahead", observed=True).agg(**pick, tests=("error", "size")).reset_index(),
            "failed": failed, "overlap": bool(done.period.duplicated().any()),
            "summary": {"MAE": done.abs_error.mean(), "Naive MAE": done.naive_abs_error.mean(),
                        "RMSE": float(np.sqrt((done.error ** 2).mean())), "Bias": done.error.mean(),
                        "Error %": 100 * done.abs_error.sum() / size if size else np.nan,
                        "MAPE": mape(done.actual, done.forecast),
                        "Coverage": done.inside.mean(), "Tests": len(folds), "Wins": int((folds.mae < folds.naive_mae).sum())}}


def fit_sarimax(series: pd.Series, exog: pd.DataFrame = None, future_exog: pd.DataFrame = None,
                p: int = 1, d: int = 1, q: int = 1, P: int = 0, D: int = 0, Q: int = 0, s: int = 0,
                forecast_steps: int = 10, naive_season: int = 0):
    """
    SARIMAX on a dated series from build_dated_series, with or without exogenous factors.
    Returns (fitted, forecast table, in-sample fit, metrics, exogenous summary). MAE is measured on held-out periods.
    With exogenous factors the hold-out test uses their actual values, so it is somewhat optimistic.
    """
    y = with_data(series)
    if y.notna().sum() < 8:
        raise ValueError("At least 8 periods with data are needed.")
    if s == 1:
        raise ValueError("The season length must be 0 or at least 2.")
    if exog is not None:
        exog = exog.loc[y.index].ffill().bfill()
        if future_exog is None or len(future_exog) < forecast_steps:
            raise ValueError("Future values for the exogenous factors are missing.")
        future_exog = future_exog.iloc[:forecast_steps]
    order, seasonal = (p, d, q), (P, D, Q, s)
    fitted = _fit(y, exog, order, seasonal)
    fc = fitted.get_forecast(forecast_steps, exog=None if future_exog is None else future_exog.to_numpy())
    ci = np.asarray(fc.conf_int(alpha=0.05))
    index = pd.date_range(y.index[-1], periods=forecast_steps + 1, freq=y.index.freq)[1:]
    forecast_df = pd.DataFrame({"forecast": np.asarray(fc.predicted_mean), "lower_ci": ci[:, 0], "upper_ci": ci[:, 1]},
                               index=index)
    metrics = {**holdout_metrics(y, exog, sarimax_predictor(order, seasonal), forecast_steps, s or naive_season),
               "AIC": float(fitted.aic), "BIC": float(fitted.bic)}
    summary = pd.DataFrame([{
        "Exogenous Feature": c, "Coefficient": float(fitted.params[c]), "p-value": float(fitted.pvalues[c]),
        "Impact": "Statistically significant (p < 0.05)" if fitted.pvalues[c] < 0.05 else "Not significant"
    } for c in (exog.columns if exog is not None else [])])
    return fitted, forecast_df, fitted.fittedvalues, metrics, summary
