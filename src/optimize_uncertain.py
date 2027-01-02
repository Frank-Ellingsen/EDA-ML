"""
A linear model where some numbers are uncertain: what the total becomes, how often a limit breaks, and a plan that is safe enough.
For a limit with an uncertain amount, "holds in 95 of 100 futures" is the same as a limit at the 5% worst amount, so the safe plan is exact.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src import optimize as op
from src.simulate import BELL, EVEN, FIXED, SHAPES, TAIL, TRIANGLE, Shape

COLUMNS = ["Number", "Shape", "Low (%)", "High (%)"]
KINDS = [s for s in SHAPES if s not in (FIXED, TAIL)]
WORTH = "Worth of "


def numbers(p: op.Problem) -> dict:
    """What can be uncertain: name -> the number now."""
    return {**{WORTH + d.name: d.worth for d in p.decisions if d.worth}, **{x.name: x.amount for x in p.limits if not x.firm and x.amount}}


def shapes(p: op.Problem, table: pd.DataFrame) -> dict:
    """number -> Shape. The table says how far each can be from the number now, in percent."""
    known, out = numbers(p), {}
    for r in table.dropna(how="all").to_dict("records"):
        name = r.get("Number")
        if name not in known:
            continue
        if name in out:
            raise ValueError(f"{name} is there twice.")
        low, high = (pd.to_numeric(r.get(c), errors="coerce") for c in ("Low (%)", "High (%)"))
        if pd.isna(low) or pd.isna(high):
            raise ValueError(f"{name} lacks how far down or up it can go.")
        if not low <= 0 <= high or low == high:
            raise ValueError(f"{name}: low must be 0 or less, and high 0 or more, such as -10 and 20.")
        now = known[name]
        ends = sorted((now * (1 + low / 100), now * (1 + high / 100)))
        out[name] = Shape(r.get("Shape") if r.get("Shape") in KINDS else TRIANGLE, ends[0], now, ends[1])
    return out


@dataclass
class Futures:
    totals: np.ndarray
    broken: pd.DataFrame            # Limit, Chance to break
    any: float                      # share of the futures where at least one limit breaks


def _u(p: op.Problem, runs: int, seed: int) -> dict:
    """The luck of each number. It follows the name, so that two plans and two tables meet the same futures."""
    r = np.random.default_rng(seed).random((runs, len(numbers(p))))
    return {n: r[:, i] for i, n in enumerate(numbers(p))}


def futures(p: op.Problem, plan: pd.Series, uncertain: dict, runs: int = 5000, seed: int = 1) -> Futures:
    u = _u(p, runs, seed)
    at = lambda name, now: uncertain[name].at(u[name]) if name in uncertain else np.full(runs, float(now))
    total = sum((at(WORTH + d.name, d.worth) * plan[d.name] for d in p.decisions), np.zeros(runs))
    bad, rows = np.zeros(runs, bool), []
    for x in p.limits:
        used, amount = sum(v * plan[n] for n, v in x.terms.items()), at(x.name, x.amount)
        slack = 1e-6 * np.maximum(1, np.abs(amount))
        off = used > amount + slack if x.sense == op.AT_MOST else used < amount - slack if x.sense == op.AT_LEAST else np.abs(used - amount) > slack
        bad |= off
        if not x.firm:
            rows.append((x.name, x.sense, float(used), float(x.amount), float(off.mean())))
    return Futures(total, pd.DataFrame(rows, columns=["Limit", "Rule", "Used", "Amount", "Chance to break"]), float(bad.mean()))


def safe(p: op.Problem, uncertain: dict, sure: float) -> op.Problem:
    """The model where each limit holds in at least `sure` of the futures, and each worth is its average. A limit of exactly cannot hold when the amount is uncertain, so it uses the average."""
    def amount(x: op.Limit) -> float:
        s = uncertain.get(x.name)
        if s is None:
            return x.amount
        return s.mean if x.sense == op.EXACTLY else float(s.at(np.array([1 - sure if x.sense == op.AT_MOST else sure]))[0])
    return replace(p, decisions=tuple(replace(d, worth=uncertain[WORTH + d.name].mean) if WORTH + d.name in uncertain else d for d in p.decisions), limits=tuple(replace(x, amount=amount(x)) for x in p.limits))


def prices_of_safety(p: op.Problem, uncertain: dict, levels=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)) -> pd.DataFrame:
    """The expected total for each degree of safety."""
    rows = []
    for v in levels:
        s = op.solve(safe(p, uncertain, v), seconds=3, value_of_limits=False)
        rows.append((v, s.total if s.solved else np.nan))
    return pd.DataFrame(rows, columns=["Safe in", "Total"])
