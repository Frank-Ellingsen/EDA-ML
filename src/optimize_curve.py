"""Where the answer is not on a corner: the best volume with rising costs, the best price when demand falls, and the portfolio with the least variance."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


def best_volume(price: float, fixed: float, per_unit: float, rising: float, most: float | None = None) -> dict:
    """Profit = price·x - (fixed + per_unit·x + rising·x²). It is highest where one more unit gives as much as it costs."""
    if rising <= 0:
        raise ValueError("The rising cost must be above zero. Without it the model is linear, and the best volume is at a limit.")
    free = (price - per_unit) / (2 * rising)
    x = max(0.0, free if most is None else min(free, most))
    profit = lambda v: price * v - (fixed + per_unit * v + rising * v ** 2)
    return {"volume": x, "profit": profit(x), "free": free, "worth": max(0.0, price - per_unit - 2 * rising * x), "make": profit(x) > -fixed, "function": profit}


@dataclass
class Price:
    price: float
    volume: float
    profit: float
    start: float            # demand = start - slope · price
    slope: float
    low: float              # the best price could lie between these, from the uncertainty in the line
    high: float
    share: float            # how much of the variation in volume the price explains
    outside: bool           # the best price lies outside the prices that have been tried


def best_price(prices, volumes, cost: float = 0.0, lowest: float | None = None, highest: float | None = None) -> Price:
    """A straight demand line is fitted to what has been sold at each price. Profit = (price - cost)·(start - slope·price)."""
    d = pd.DataFrame({"p": np.asarray(prices, float), "q": np.asarray(volumes, float)}).dropna()
    if len(d) < 3 or d.p.nunique() < 3:
        raise ValueError("At least three different prices are needed.")
    b, a = np.polyfit(d.p, d.q, 1)
    if b >= 0:
        raise ValueError("People do not buy less at a higher price in these numbers, so there is no best price to find. Something else may have moved at the same time.")
    def best(a, b):
        p = (a / -b + cost) / 2
        return float(np.clip(p, lowest if lowest is not None else -np.inf, highest if highest is not None else np.inf))
    p = best(a, b)
    rest = d.q - (a + b * d.p)
    few = stats.t.ppf(0.95, len(d) - 2) / stats.norm.ppf(0.95) * np.sqrt(len(d) / (len(d) - 2))      # a line through few points is less certain than it looks
    again = (a + b * d.p).to_numpy() + np.random.default_rng(42).choice(rest, (2000, len(d))) * few          # the same prices, with other chance errors
    off = (d.p - d.p.mean()).to_numpy()
    b1 = again @ off / (off @ off)
    a1 = again.mean(axis=1) - b1 * d.p.mean()
    low, high = np.quantile([best(x, y) for x, y in zip(a1[b1 < 0], b1[b1 < 0])], [0.05, 0.95])
    q = max(0.0, a + b * p)
    return Price(p, q, (p - cost) * q, float(a), float(-b), float(low), float(high), float(1 - rest.var() / d.q.var()) if d.q.var() > 0 else 0.0, bool(p < d.p.min() or p > d.p.max()))


def least_variance(returns: pd.DataFrame, target: float | None = None, most: float = 1.0) -> pd.Series | None:
    """Shares that give the smallest swings, with at least `target` in average return. None when the target cannot be reached."""
    mean, cov, n = returns.mean().to_numpy(), returns.cov().to_numpy(), returns.shape[1]
    if most * n < 1 - 1e-9:
        raise ValueError("The highest share is too low to place all the money.")
    order, top, left = np.argsort(-mean), np.zeros(n), 1.0
    for i in order:
        top[i] = min(most, left)
        left -= top[i]
    if target is not None and target > mean @ top + 1e-12:
        return None
    scale = max(np.trace(cov) / n, 1e-12)
    rules = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]
    if target is not None:
        rules.append({"type": "ineq", "fun": lambda w: w @ mean - target, "jac": lambda w: mean})
    start = top if target is not None else np.full(n, 1 / n)
    found = minimize(lambda w: w @ cov @ w / scale, start, jac=lambda w: 2 * cov @ w / scale, bounds=[(0, most)] * n, constraints=rules, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    if not found.success:
        raise ValueError(f"The portfolio could not be found ({found.message}).")
    w = np.clip(found.x, 0, most)
    return pd.Series(w / w.sum(), index=returns.columns)
