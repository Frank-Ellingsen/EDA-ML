"""
Simulation: chance, distributions, a working day with uncertain numbers, and waiting lines.
Everything is drawn from uniform numbers with a fixed start, so two versions of a plan meet the same customers and the difference is the plan.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, replace
from math import comb, factorial

import numpy as np
import pandas as pd
from scipy import stats

FIXED, EVEN, BELL, TRIANGLE, TAIL = "Always the same", "Equally likely", "Bell curve", "Triangle", "Long tail"
SHAPES = [FIXED, EVEN, BELL, TRIANGLE, TAIL]
RUNS = 10_000


# ---- Dice ------------------------------------------------------------------------
def dice_exact(dice: int) -> pd.Series:
    """Chance of each sum, counted and not simulated."""
    one, out = np.full(6, 1 / 6), np.array([1.0])
    for _ in range(dice):
        out = np.convolve(out, one)
    return pd.Series(out, index=range(dice, 6 * dice + 1))


def dice_rolls(dice: int, rolls: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).integers(1, 7, (rolls, dice)).sum(axis=1)


def ways(n: int, k: int) -> dict:
    """In how many ways k can be taken from n."""
    return {"order": factorial(n) // factorial(n - k), "set": comb(n, k)}


# ---- Shapes ------------------------------------------------------------------------
@dataclass(frozen=True)
class Shape:
    """A number that is not certain. Bell curve: 9 of 10 values lie between low and high. Long tail: starts at low and has `likely` as the average."""
    kind: str
    low: float
    likely: float
    high: float

    def check(self, name: str = "The number") -> None:
        if not np.isfinite([self.low, self.likely, self.high]).all():
            raise ValueError(f"{name} lacks a number.")
        if self.kind == FIXED:
            return
        if self.kind == TAIL:
            if self.likely <= self.low:
                raise ValueError(f"{name}: with a long tail the average must be above the lowest.")
        elif not self.low < self.high or self.kind == TRIANGLE and not self.low <= self.likely <= self.high:
            raise ValueError(f"{name}: the lowest, most likely and highest must come in that order.")

    def dist(self):
        a, b, c = self.low, self.likely, self.high
        return {EVEN: lambda: stats.uniform(a, c - a), BELL: lambda: stats.norm((a + c) / 2, (c - a) / (2 * stats.norm.ppf(0.95))),
                TRIANGLE: lambda: stats.triang((b - a) / (c - a), a, c - a), TAIL: lambda: stats.expon(a, b - a)}[self.kind]()

    @property
    def mean(self) -> float:
        return float(self.likely if self.kind == FIXED else self.dist().mean())

    def at(self, u) -> np.ndarray:
        """Values for uniform numbers between 0 and 1."""
        return np.full(np.shape(u), float(self.likely)) if self.kind == FIXED else self.dist().ppf(np.clip(u, 1e-12, 1 - 1e-12))


def fits(values) -> pd.DataFrame:
    """How well each shape follows the values. Furthest is the largest distance between the two cumulative curves (Kolmogorov-Smirnov)."""
    v = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    if len(v) < 20 or np.ptp(v) == 0:
        raise ValueError("At least 20 numbers that are not all alike are needed.")
    low, high, mean, sd = v.min(), v.max(), v.mean(), v.std(ddof=1)
    wide = stats.norm.ppf(0.95) * sd
    top = float(np.clip(3 * mean - low - high, low, high))
    rows = [(k, s, float(stats.kstest(v, s.dist().cdf).statistic)) for k, s in ((EVEN, Shape(EVEN, low, mean, high)), (BELL, Shape(BELL, mean - wide, mean, mean + wide)), (TRIANGLE, Shape(TRIANGLE, low, top, high)), (TAIL, Shape(TAIL, low, mean, high)))]
    return pd.DataFrame(rows, columns=["Shape", "Model", "Furthest"]).sort_values("Furthest", ignore_index=True)


# ---- A day with uncertain numbers ---------------------------------------------------
@dataclass(frozen=True)
class Day:
    customers: Shape
    spend: Shape
    cost: Shape
    fixed: float
    room: float | None = None            # the most customers that can be served
    bad: float = 0.0                     # share of the days that are bad, such as rain
    fewer: float = 0.0                   # how much smaller the number of customers is on a bad day

    def check(self) -> None:
        for n, s in (("Customers", self.customers), ("What each spends", self.spend), ("What each costs", self.cost)):
            s.check(n)
        if not 0 <= self.bad <= 1 or not 0 <= self.fewer <= 1:
            raise ValueError("The shares must be between 0 and 100 percent.")


def _still(s: Shape) -> Shape:
    return Shape(FIXED, s.low, s.mean, s.high)


def steps(day: Day) -> dict:
    """The same day in four models, each with one more thing that is uncertain. The average of each input is the same, also of customers when bad days are left out."""
    mean = 1 - day.bad * day.fewer
    def usual(s: Shape) -> Shape:
        return Shape(s.kind, s.low * mean, s.likely * mean, s.high * mean)
    calm = replace(day, customers=usual(day.customers), bad=0.0, fewer=0.0)
    return {"1 · Only averages": replace(calm, customers=_still(calm.customers), spend=_still(day.spend), cost=_still(day.cost)),
            "2 · Customers vary": replace(calm, spend=_still(day.spend), cost=_still(day.cost)),
            "3 · Spending and cost vary too": calm,
            "4 · Some days are bad": day}


def simulate(day: Day, runs: int = RUNS, seed: int = 1) -> pd.DataFrame:
    """One row per day. The same seed gives the same luck, whatever the numbers are."""
    day.check()
    u = np.random.default_rng(seed).random((runs, 4))
    bad = u[:, 3] < day.bad
    came = np.round(np.maximum(0, day.customers.at(u[:, 0])) * np.where(bad, 1 - day.fewer, 1.0), 6)
    served = came if day.room is None else np.minimum(came, day.room)
    spend, cost = day.spend.at(u[:, 1]), day.cost.at(u[:, 2])
    return pd.DataFrame({"Customers": came, "Served": served, "Turned away": came - served, "Spend": spend, "Cost": cost, "Bad day": bad, "Profit": served * (spend - cost) - day.fixed})


def summary(profit) -> dict:
    p = np.asarray(profit, float)
    low, mid, high = np.quantile(p, [0.05, 0.5, 0.95])
    return {"mean": p.mean(), "error": p.std(ddof=1) / np.sqrt(len(p)) if len(p) > 1 else 0.0, "loss": float((p < 0).mean()), "low": low, "middle": mid, "high": high}


def drivers(day: Day) -> pd.DataFrame:
    """The profit on an otherwise average day when one number is low (1 of 10) or high (1 of 10)."""
    still = {n: _still(getattr(day, n)) for n in ("customers", "spend", "cost")}
    usual = 1 - day.bad * day.fewer
    def profit(**more) -> float:
        at = {n: float((more.get(n) or s).likely) for n, s in still.items()}
        came = at["customers"] * (more.get("share", usual))
        return min(came, np.inf if day.room is None else day.room) * (at["spend"] - at["cost"]) - day.fixed
    rows = []
    for n, label in (("customers", "Customers"), ("spend", "What each spends"), ("cost", "What each costs")):
        s = getattr(day, n)
        if s.kind != FIXED:
            a, b = (float(max(v, 0) if n == "customers" else v) for v in s.at(np.array([0.1, 0.9])))
            rows.append((label, a, b, profit(**{n: Shape(FIXED, a, a, a)}), profit(**{n: Shape(FIXED, b, b, b)})))
    if day.bad and day.fewer:
        rows.append(("Bad or good day", 1 - day.fewer, 1.0, profit(share=1 - day.fewer), profit(share=1.0)))
    t = pd.DataFrame(rows, columns=["Number", "From", "To", "Profit from", "Profit to"]).assign(Middle=profit())
    return t.iloc[np.argsort(-(t["Profit to"] - t["Profit from"]).abs().to_numpy(), kind="stable")].reset_index(drop=True)


# ---- Waiting lines --------------------------------------------------------------------
def queue_theory(per_hour: float, minutes: float, servers: int) -> dict:
    """Long run averages when people come at random and the time each takes is random too (M/M/c, Erlang C). Times are in minutes."""
    if per_hour <= 0 or minutes <= 0 or servers < 1:
        raise ValueError("People per hour, minutes and servers must be above zero.")
    load = per_hour * minutes / 60
    busy = load / servers
    if busy >= 1:
        return {"busy": busy, "chance": 1.0, "line": np.inf, "wait": np.inf, "inside": np.inf, "time": np.inf, "empty": 0.0}
    b = 1.0                                              # Erlang B step by step, which stays exact for many servers
    for k in range(1, servers + 1):
        b = load * b / (k + load * b)
    chance = b / (1 - busy * (1 - b))
    line = chance * busy / (1 - busy)
    wait = line / per_hour * 60
    top = sum(np.exp(k * np.log(load) - sum(np.log(range(1, k + 1)))) for k in range(servers))
    last = np.exp(servers * np.log(load) - sum(np.log(range(1, servers + 1)))) / (1 - busy)
    return {"busy": busy, "chance": chance, "line": line, "wait": wait, "inside": line + load, "time": wait + minutes, "empty": 1 / (top + last)}


def queue(per_hour: float, minutes: float, servers: int, people: int = 20_000, seed: int = 1, own=None, same: bool = False, hours: float | None = None) -> pd.DataFrame:
    """Each person that comes, in order, with times in minutes from the start. `own` holds measured service times to draw from, `same` gives everybody
    the average. With `hours`, only those who come before closing time are in the day."""
    r = np.random.default_rng(seed)
    come = np.cumsum(r.exponential(60 / per_hour, people))
    u = r.random(people)
    if own is not None:
        own = np.sort(np.asarray(own, float))
        take = own[np.minimum((u * len(own)).astype(int), len(own) - 1)]
    else:
        take = np.full(people, float(minutes)) if same else -np.log1p(-u) * minutes
    if hours is not None:
        keep = come <= hours * 60
        come, take = come[keep], take[keep]
    free, start, who = [(0.0, i) for i in range(servers)], np.empty(len(come)), np.empty(len(come), int)
    for i, (a, t) in enumerate(zip(come.tolist(), take.tolist())):
        ready, s = heapq.heappop(free)
        start[i], who[i] = max(a, ready), s + 1
        heapq.heappush(free, (start[i] + t, s))
    return pd.DataFrame({"Came": come, "Started": start, "Left": start + take, "Server": who, "Waited": start - come})


def line_length(day: pd.DataFrame) -> pd.DataFrame:
    """How many are waiting after each change."""
    at = np.concatenate([day.Came, day.Started])
    step = np.concatenate([np.ones(len(day)), -np.ones(len(day))])
    order = np.lexsort((-step, at))
    t = pd.DataFrame({"Minute": at[order], "Waiting": np.cumsum(step[order]).astype(int)})
    return pd.concat([pd.DataFrame({"Minute": [0.0], "Waiting": [0]}), t.drop_duplicates("Minute", keep="last")], ignore_index=True)


def staffing(per_hour: float, minutes: float, pay: float, waiting: float, most: int = 8) -> pd.DataFrame:
    """Cost per hour for each number of servers that can keep up: pay, and what it costs that people stand in line."""
    first = int(np.floor(per_hour * minutes / 60)) + 1
    rows = []
    for c in range(first, first + most):
        q = queue_theory(per_hour, minutes, c)
        rows.append((c, q["busy"], q["wait"], c * pay, q["line"] * waiting, c * pay + q["line"] * waiting))
    return pd.DataFrame(rows, columns=["Servers", "Busy", "Wait (minutes)", "Pay", "Cost of waiting", "Total"])
