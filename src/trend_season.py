"""
Forecasts from a linear regression on time: a straight trend, one level per season (hour, weekday, month) and optional
factors. Same inputs and outputs as the other models. Fast, and every number in it can be read and explained.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import infer

# name -> (label, days in one full round, which level a date belongs to)
SEASONS = {"hour": ("Hour of day", 1, lambda i: i.hour), "weekday": ("Weekday", 7, lambda i: i.dayofweek),
           "month": ("Month", 365, lambda i: i.month), "quarter": ("Quarter", 365, lambda i: i.quarter)}
BY_FREQUENCY = {"H": ["hour", "weekday", "month"], "D": ["weekday", "month"], "W": ["month"], "M": ["month"], "Q": ["quarter"]}
ADDITIVE, MULTIPLICATIVE = "additive", "multiplicative"


def seasons_in(index: pd.DatetimeIndex) -> list:
    """Seasons the data covers at least twice. With only one round, season and trend cannot be told apart."""
    days = (index[-1] + index.freq - index[0]) / pd.Timedelta(days=1)
    return [s for s in BY_FREQUENCY.get(infer.time_unit(index.freqstr), []) if days >= 2 * SEASONS[s][1]]


def _levels(index, seasons) -> dict:
    return {s: np.asarray(SEASONS[s][2](index)) for s in seasons}


def _design(index, start: int, seasons, seen: dict, x) -> np.ndarray:
    """Constant, trend, a 0/1 column per season level except the first, and the factors."""
    cols = [np.ones(len(index)), np.arange(start, start + len(index), dtype=float)]
    for s, level in _levels(index, seasons).items():
        known = np.isin(level, seen[s])
        # A level without history (e.g. Saturdays in weekday data) gets the average level
        cols += [np.where(known, level == v, 1 / len(seen[s])) for v in seen[s][1:]]
    if x is not None:
        cols += list(np.asarray(x, float).T)
    return np.column_stack(cols).astype(float)


def _train(y: pd.Series, x, seasons, mode: str):
    seasons = [s for s in seasons if s in seasons_in(y.index)]
    has = y.notna().to_numpy()
    if mode == MULTIPLICATIVE and not (y[has] > 0).all():
        raise ValueError("A multiplicative model needs all values to be above 0. Choose additive.")
    seen = {s: np.unique(v) for s, v in _levels(y.index[has], seasons).items()}
    design = _design(y.index, 0, seasons, seen, x)[has]
    if has.sum() < design.shape[1] + 3:
        raise ValueError("Too few periods for this many seasons and factors.")
    target = y[has].to_numpy(float)
    return sm.OLS(np.log(target) if mode == MULTIPLICATIVE else target, design).fit(), seasons, seen


def predictor(seasons=(), mode: str = ADDITIVE):
    """A function (train, x, x_ahead, steps) -> table with forecast, lower_ci and upper_ci."""
    def predict(train: pd.Series, x, ahead, steps: int) -> pd.DataFrame:
        model, used, seen = _train(train, x, seasons, mode)
        index = pd.date_range(train.index[-1], periods=steps + 1, freq=train.index.freq)[1:]
        out = model.get_prediction(_design(index, len(train), used, seen, ahead)).summary_frame(alpha=0.05)
        out = out[["mean", "obs_ci_lower", "obs_ci_upper"]].set_axis(["forecast", "lower_ci", "upper_ci"], axis=1).set_index(index)
        return np.exp(out) if mode == MULTIPLICATIVE else out
    return predict


def min_train(index: pd.DatetimeIndex, seasons) -> int:
    """Periods needed to estimate the model: two rounds of each season, when that leaves room for a test."""
    span = (index[-1] - index[0]) / pd.Timedelta(days=1)
    rounds = [int(np.ceil(2 * SEASONS[s][1] * (len(index) - 1) / span)) + 1 for s in seasons]
    levels = sum(len(np.unique(v)) - 1 for v in _levels(index, seasons).values())
    return max([12, levels + 6] + [r for r in rounds if r <= 0.7 * len(index)])


def suggest(y: pd.Series) -> tuple[list, str]:
    """
    The seasons and the type (additive or multiplicative) that fit the values best. BIC charges for every extra level,
    so a season is only included when the data clearly has it. The changes between periods are checked as well: there,
    slow swings around the trend cannot hide a short season.
    """
    options, best = seasons_in(y.index), (np.inf, [], ADDITIVE)
    positive = bool((y.dropna() > 0).all())
    for mode in [ADDITIVE, MULTIPLICATIVE][:1 + positive]:
        shift = 2 * np.log(y.dropna()).sum() if mode == MULTIPLICATIVE else 0     # puts both types on the same scale
        for k in range(len(options) + 1):
            for seasons in combinations(options, k):
                try:
                    bic = _train(y, None, seasons, mode)[0].bic + shift
                except ValueError:
                    continue
                if bic < best[0]:
                    best = bic, list(seasons), mode
    change = y.diff()
    found = set(best[1]) | {s for s in options if _in_changes(change, s)}
    return [s for s in options if s in found], best[2]


def _in_changes(change: pd.Series, season: str) -> bool:
    c = change.dropna()
    level = _levels(c.index, [season])[season]
    total = ((c - c.mean()) ** 2).sum()
    left = ((c - c.groupby(level, observed=True).transform("mean")) ** 2).sum()
    n, k = len(c), len(np.unique(level)) - 1
    return bool(n > k + 3 and total > 0 and (left <= 1e-12 * total or n * np.log(left / total) + k * np.log(n) < 0))


def explain(y: pd.Series, x=None, seasons=(), mode: str = ADDITIVE) -> dict:
    """
    trend: change per period. seasons: each level against the average of its season. factors: effect of one unit more.
    Multiplicative models give shares (0.05 = 5 %). p-values allow for errors that follow each other in time.
    """
    model, used, seen = _train(y, x, seasons, mode)
    size = np.expm1 if mode == MULTIPLICATIVE else lambda v: v
    b, at, parts = np.asarray(model.params), 2, {}
    for s in used:
        effect = np.r_[0, b[at:at + len(seen[s]) - 1]]
        parts[s] = pd.Series(size(effect - effect.mean()), index=seen[s])
        at += len(seen[s]) - 1
    robust = model.get_robustcov_results("HAC", maxlags=max(1, int(4 * (model.nobs / 100) ** (2 / 9))))
    factors = pd.DataFrame([{"Exogenous Feature": c, "Coefficient": float(size(b[at + i])), "p-value": float(robust.pvalues[at + i]),
                             "Impact": "Statistically significant (p < 0.05)" if robust.pvalues[at + i] < 0.05 else "Not significant"}
                            for i, c in enumerate(x.columns if x is not None else [])])
    return {"trend": float(size(b[1])), "seasons": parts, "factors": factors, "r2": float(model.rsquared)}
