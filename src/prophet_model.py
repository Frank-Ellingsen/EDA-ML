"""Prophet forecasts with the same inputs and outputs as SARIMAX. The app works without the package installed."""
from __future__ import annotations

import logging
from importlib.util import find_spec

import numpy as np
import pandas as pd

MIN_TRAIN = 12
PER_YEAR = {"H": 8760, "D": 365, "W": 52, "M": 12, "Q": 4, "Y": 1, "A": 1}     # pandas 2.1 calls yearly data A
PARTS = {"trend": "Trend", "yearly": "Yearly season", "weekly": "Weekly season", "daily": "Daily season", "holidays": "Holidays"}


def available() -> bool:
    return find_spec("prophet") is not None


def countries() -> list:
    from holidays import list_supported_countries
    return sorted(list_supported_countries())


def _seasons(index: pd.DatetimeIndex) -> dict:
    """Seasonal patterns the data can show: at least two full rounds, and no finer than the periods allow."""
    per_year = PER_YEAR[index.freqstr[0]] if index.freqstr[0] in PER_YEAR else 12
    days = (index[-1] - index[0]).days
    return {"yearly_seasonality": min(10, per_year // 2) if days >= 725 and per_year > 1 else False,
            "weekly_seasonality": bool(index.freqstr in ("H", "D") and days >= 14),
            "daily_seasonality": bool(index.freqstr == "H" and days >= 2)}


def _train(y: pd.Series, x: pd.DataFrame | None, flexibility: float, mode: str, country: str | None):
    from prophet import Prophet
    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)
    model = Prophet(interval_width=0.95, changepoint_prior_scale=flexibility, seasonality_mode=mode, **_seasons(y.index))
    if country:
        model.add_country_holidays(country_name=country)
    frame = pd.DataFrame({"ds": y.index, "y": y.to_numpy(float)})
    for i, c in enumerate(x.columns if x is not None else []):
        model.add_regressor(f"x{i}")        # own names: Prophet reserves some words
        frame[f"x{i}"] = x[c].to_numpy(float)
    return model.fit(frame)


def _predict(model, index: pd.DatetimeIndex, x) -> pd.DataFrame:
    frame = pd.DataFrame({"ds": index})
    if x is not None:
        for i, values in enumerate(np.asarray(x, float).T):
            frame[f"x{i}"] = values
    state = np.random.get_state()       # the interval is simulated: same data must give the same answer
    np.random.seed(0)
    try:
        return model.predict(frame).set_index(pd.DatetimeIndex(index))
    finally:
        np.random.set_state(state)


def predictor(flexibility: float = 0.05, mode: str = "additive", country: str | None = None):
    """A function (train, x, x_ahead, steps) -> table with forecast, lower_ci and upper_ci."""
    def predict(train: pd.Series, x, ahead, steps: int) -> pd.DataFrame:
        index = pd.date_range(train.index[-1], periods=steps + 1, freq=train.index.freq)[1:]
        out = _predict(_train(train, x, flexibility, mode, country), index, ahead)
        return out[["yhat", "yhat_lower", "yhat_upper"]].set_axis(["forecast", "lower_ci", "upper_ci"], axis=1)
    return predict


def components(y: pd.Series, x=None, ahead=None, steps: int = 12, flexibility: float = 0.05, mode: str = "additive",
               country: str | None = None) -> pd.DataFrame:
    """Trend, seasons and holidays for the history and the forecast. Multiplicative parts are shares of the trend."""
    index = y.index.append(pd.date_range(y.index[-1], periods=steps + 1, freq=y.index.freq)[1:])
    both = None if x is None else np.vstack([np.asarray(x, float), np.asarray(ahead, float)])
    out = _predict(_train(y, x, flexibility, mode, country), index, both)
    return out[[c for c in PARTS if c in out]]
