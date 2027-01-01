"""
Choosing projects when the costs are uncertain. The costs are drawn many times; each draw is a possible future. Shows the chance that a plan
goes over the money, which projects are chosen in most futures, and the best plan that stays within the money often enough.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src import optimize as op

LOW, HIGH = "Cost low (%)", "Cost high (%)"
DRAWS, MOST_LISTED, MOST_ROUNDS = 2000, 16, 200


@dataclass
class Risk:
    plan: pd.Series              # project -> 1 or 0
    value: float
    over: float                  # chance that at least one limit is passed
    limits: pd.DataFrame         # Limit, Available, Expected, In a bad case, Chance over


def _money(p: op.Problem) -> tuple:
    """(names, value, [cost per limit], [amount]) for the limits that someone can change and that draw on the projects."""
    names = [d.name for d in p.decisions]
    limits = [x for x in p.limits if not x.firm and x.sense == op.AT_MOST]
    cost = np.array([[float(x.terms.get(n, 0.0)) for n in names] for x in limits]).reshape(len(limits), len(names))
    if (cost < 0).any():
        raise ValueError("Uncertain costs need costs of zero or more.")
    return names, np.array([d.worth for d in p.decisions], float), cost, np.array([x.amount for x in limits], float), [x.name for x in limits]


def draws(low, high, n: int = DRAWS, together: float = 0.3, seed: int = 42) -> np.ndarray:
    """(futures, projects): what each cost is multiplied by. `low` and `high` are percent from the estimate, such as -10 and 30, and the
    estimate is the most likely. `together` is how far the costs rise and fall at the same time, from 0 to 1."""
    low, high = np.asarray(low, float) / 100, np.asarray(high, float) / 100
    if (low > 0).any() or (high < 0).any() or (low < -1).any():
        raise ValueError("The low cost must be from -100 to 0 percent, and the high cost 0 percent or more.")
    r = np.random.default_rng(seed)
    z = np.sqrt(together) * r.normal(size=(n, 1)) + np.sqrt(1 - together) * r.normal(size=(n, len(low)))
    u, wide = stats.norm.cdf(z), high - low
    share = np.divide(-low, wide, out=np.zeros_like(wide), where=wide > 0)
    left = low + np.sqrt(u * wide * -low)
    right = high - np.sqrt((1 - u) * wide * high)
    return 1 + np.where(wide > 0, np.where(u < share, left, right), 0.0)


def measure(p: op.Problem, plan: pd.Series, futures: np.ndarray) -> Risk:
    names, value, cost, amount, limits = _money(p)
    x = plan.reindex(names).to_numpy(float).round()
    used = futures @ (cost * x).T                                    # futures x limits
    passed = used > amount * (1 + 1e-9) + 1e-9
    t = pd.DataFrame({"Limit": limits, "Available": amount, "Estimate": cost @ x, "Expected": used.mean(axis=0), "In a bad case": np.quantile(used, 0.95, axis=0) if len(limits) else [], "Chance over": passed.mean(axis=0)})
    return Risk(pd.Series(x, index=names), float(value @ x), float(passed.any(axis=1).mean()) if len(limits) else 0.0, t)


def _sets(p: op.Problem, names: list) -> np.ndarray:
    """All choices that keep the rules between projects, the highest value first."""
    n = len(names)
    x = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
    ok = np.ones(len(x), bool)
    for i, d in enumerate(p.decisions):
        ok &= x[:, i] >= d.low
    for k in p.limits:
        if k.firm or k.sense != op.AT_MOST:
            used = x @ np.array([float(k.terms.get(m, 0.0)) for m in names])
            ok &= used <= k.amount + 1e-9 if k.sense == op.AT_MOST else used >= k.amount - 1e-9 if k.sense == op.AT_LEAST else np.abs(used - k.amount) < 1e-9
    x = x[ok]
    return x[np.argsort(-(x @ np.array([d.worth for d in p.decisions])), kind="stable")]


def safe(p: op.Problem, futures: np.ndarray, sure: float = 0.95) -> tuple[Risk | None, bool]:
    """(the highest value that keeps all the limits in at least `sure` of the futures, whether it is proven to be the best). None when no plan does."""
    names, _, cost, amount, _ = _money(p)
    if len(names) <= MOST_LISTED:
        x = _sets(p, names)
        for start in range(0, len(x), 256):                          # the best come first, so the search can stop early
            part = x[start:start + 256]
            kept = np.ones((len(part), len(futures)), bool)
            for c, a in zip(cost, amount):
                kept &= (part * c) @ futures.T <= a * (1 + 1e-9) + 1e-9
            good = np.flatnonzero(kept.mean(axis=1) >= sure)
            if len(good):
                return measure(p, pd.Series(part[good[0]], index=names), futures), True
        return None, True
    cuts = []
    for i in range(MOST_ROUNDS):                                     # the best plan that is not ruled out yet. What fails also fails with more projects in it
        s = op.solve(op.Problem(p.goal, p.decisions, (*p.limits, *cuts), p.measure), seconds=5, value_of_limits=False)
        if not s.solved:
            return None, s.status == op.IMPOSSIBLE
        r = measure(p, s.plan, futures)
        if 1 - r.over >= sure:
            return r, s.status == op.BEST
        chosen = [n for n in names if r.plan[n] > 0.5]
        cuts.append(op.Limit(f"Not all of these {i}", dict.fromkeys(chosen, 1.0), op.AT_MOST, len(chosen) - 1.0, True))
    return None, False


def often(p: op.Problem, futures: np.ndarray, most: int = 200) -> pd.Series:
    """Share of the futures where each project is in the best plan, if the costs had been known beforehand."""
    names, _, cost, amount, _ = _money(p)
    if len(names) <= MOST_LISTED:
        x, futures = _sets(p, names), futures[:500]
        first = np.full(len(futures), -1)
        for start in range(0, len(x), 1024):
            open_ = np.flatnonzero(first < 0)
            if not len(open_):
                break
            part = x[start:start + 1024]
            kept = np.ones((len(part), len(open_)), bool)
            for c, a in zip(cost, amount):
                kept &= (part * c) @ futures[open_].T <= a * (1 + 1e-9) + 1e-9
            hit = kept.any(axis=0)
            first[open_[hit]] = start + kept.argmax(axis=0)[hit]
        found = x[first[first >= 0]]
    else:
        found = []
        for f in futures[:min(most, 60)]:
            limits = tuple(x if x.firm or x.sense != op.AT_MOST else op.Limit(x.name, {n: v * f[names.index(n)] for n, v in x.terms.items()}, x.sense, x.amount) for x in p.limits)
            s = op.solve(op.Problem(p.goal, p.decisions, limits, p.measure), seconds=2, value_of_limits=False)
            if s.solved:
                found.append(s.plan[names].to_numpy(float).round())
        found = np.array(found)
    return pd.Series(found.mean(axis=0) if len(found) else 0.0, index=names).sort_values(ascending=False)
