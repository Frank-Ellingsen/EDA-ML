"""Common uses of linear programming as ready models with made-up numbers, what data they need, and a check of what a model has."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src import optimize as op

MOST, LEAST, SAME = op.AT_MOST, op.AT_LEAST, op.EXACTLY


@dataclass(frozen=True)
class Case:
    decide: str
    goal: str
    limits: str
    data: str
    make: Callable[[], op.Problem]


def _all(names, amount: float = 1.0) -> dict:
    return dict.fromkeys(names, amount)


def production() -> op.Problem:
    return op.Problem(op.MAX, (op.Decision("Standard", 45, 0, 120), op.Decision("Comfort", 70, 20, 80), op.Decision("Deluxe", 110, 0, 40)),
                      (op.Limit("Machine hours", {"Standard": 1, "Comfort": 1.5, "Deluxe": 2.5}, MOST, 220), op.Limit("Labour hours", {"Standard": 0.5, "Comfort": 1, "Deluxe": 2}, MOST, 150), op.Limit("Material (kg)", {"Standard": 4, "Comfort": 5, "Deluxe": 7}, MOST, 850)), "Margin")


def distribution() -> op.Problem:
    cost = {"Plant A": {"North": 4, "West": 6, "South": 9}, "Plant B": {"North": 8, "West": 5, "South": 3}}
    name = "{} to {}".format
    ways = {name(a, b): c for a, to in cost.items() for b, c in to.items()}
    return op.Problem(op.MIN, tuple(op.Decision(n, c, 0, 200 if n == "Plant B to South" else None) for n, c in ways.items()),
                      (*(op.Limit(f"{a} can send", _all(name(a, b) for b in cost[a]), MOST, v) for a, v in (("Plant A", 400), ("Plant B", 500))),
                       *(op.Limit(f"{b} needs", _all(name(a, b) for a in cost), LEAST, v) for b, v in (("North", 250), ("West", 300), ("South", 260)))), "Transport cost")


def shifts() -> op.Problem:
    """Each person works two blocks of four hours in a row, and the day goes round."""
    starts, need = ["00", "04", "08", "12", "16", "20"], [4, 8, 10, 7, 12, 4]
    names = [f"Start at {s}" for s in starts]
    return op.Problem(op.MIN, tuple(op.Decision(n, 1, kind=op.WHOLE) for n in names), tuple(op.Limit(f"On duty from {s}", {names[i - 1]: 1, names[i]: 1}, LEAST, v) for i, (s, v) in enumerate(zip(starts, need))), "People")


def stock() -> op.Problem:
    """What is made and what was stored must cover the demand and what is stored next. 50 are in store at the start."""
    months, demand, cost = ["January", "February", "March", "April"], [300, 450, 600, 350], [20, 22, 27, 24]
    make, keep = [f"Make in {m}" for m in months], [f"Store after {m}" for m in months]
    return op.Problem(op.MIN, (*(op.Decision(n, c, 0, 480) for n, c in zip(make, cost)), *(op.Decision(n, 1.5, 30, 200) for n in keep)),
                      tuple(op.Limit(f"Demand in {m}", {make[i]: 1, keep[i]: -1, **({keep[i - 1]: 1} if i else {})}, SAME, demand[i] - (0 if i else 50)) for i, m in enumerate(months)), "Production and storage cost")


def invest() -> op.Problem:
    assets = {"Bonds": (3.0, 1, 100), "Property": (5.0, 3, 30), "Shares": (7.5, 6, 50), "New markets": (9.0, 9, 20)}
    return op.Problem(op.MAX, tuple(op.Decision(n, r / 100, 0, most) for n, (r, _, most) in assets.items()),
                      (op.Limit("All the money (%)", _all(assets), SAME, 100), op.Limit("Risk points", {n: s / 100 for n, (_, s, _) in assets.items()}, MOST, 4), op.Limit("Easy to sell", {"Bonds": 1, "Shares": 1}, LEAST, 50)), "Expected return (%)")


def energy() -> op.Problem:
    source = {"Water": (0.20, 40, 0), "Wind": (0.15, 25, 0), "Gas": (0.90, 80, 0.4), "Bought": (1.10, 60, 0.2)}
    return op.Problem(op.MIN, tuple(op.Decision(n, c, 0, most) for n, (c, most, _) in source.items()),
                      (op.Limit("Demand (MWh)", _all(source), LEAST, 120), op.Limit("Emissions (tonnes)", {n: e for n, (_, _, e) in source.items()}, MOST, 18)), "Energy cost")


def blend() -> op.Problem:
    """Each row is the content of one kilo."""
    mix = {"Oats": (4.0, 0.12, 0.07, 0.10), "Soya": (9.0, 0.44, 0.19, 0.06), "Barley": (3.2, 0.11, 0.02, 0.17), "Fish meal": (14.0, 0.65, 0.09, 0.01)}
    part = lambda i: {n: v[i] for n, v in mix.items()}
    return op.Problem(op.MIN, tuple(op.Decision(n, v[0], 0, 60) for n, v in mix.items()),
                      (op.Limit("Weight (kg)", _all(mix), SAME, 100), op.Limit("Protein (kg)", part(1), LEAST, 20), op.Limit("Fat (kg)", part(2), MOST, 9), op.Limit("Fibre (kg)", part(3), MOST, 12)), "Cost of the mix")


def routes() -> op.Problem:
    """What comes into a place must leave it again. Each way has room for some loads."""
    ways = {("Port", "East"): (4, 8), ("Port", "West"): (2, 6), ("West", "East"): (1, 4), ("East", "City"): (5, 9), ("West", "City"): (8, 7)}
    name = "{} to {}".format
    through = lambda place: {**{name(*w): 1 for w in ways if w[1] == place}, **{name(*w): -1 for w in ways if w[0] == place}}
    return op.Problem(op.MIN, tuple(op.Decision(name(*w), c, 0, room) for w, (c, room) in ways.items()),
                      (op.Limit("Arrives in City", through("City"), SAME, 12), op.Limit("In and out of East", through("East"), SAME, 0), op.Limit("In and out of West", through("West"), SAME, 0)), "Transport cost")


def make_or_buy() -> op.Problem:
    parts = {"Pump": (52, 75, 2, 200), "Valve": (28, 36, 1, 350), "Motor": (90, 130, 4, 100)}
    return op.Problem(op.MIN, tuple(op.Decision(f"{w} {n}", c) for n, (own, other, _, _) in parts.items() for w, c in (("Make", own), ("Buy", other))),
                      (op.Limit("Own hours", {f"Make {n}": h for n, (_, _, h, _) in parts.items()}, MOST, 700), *(op.Limit(f"{n} needed", {f"Make {n}": 1, f"Buy {n}": 1}, LEAST, need) for n, (_, _, _, need) in parts.items())), "Cost")


CASES = {
    "Production planning": Case("How many units of each product to make", "Highest margin, or lowest production cost", "Machine hours, labour, materials and demand", "Margin per unit, hours and materials per unit, capacity, and the most you can sell", production),
    "Supply and distribution": Case("How much to send from each plant to each warehouse", "Lowest cost for transport and handling", "What each plant has, what each warehouse needs, and room on the route", "Cost per route, supply per plant, demand per warehouse", distribution),
    "Workforce scheduling": Case("How many people start on each shift", "Fewest people, or lowest pay", "People needed at each time of day, and the length of a shift", "Need per time of day, working hours, cost per person", shifts),
    "Inventory planning": Case("How much to make, buy or store in each period", "Lowest total cost", "Room in the store, safety stock and demand", "Forecast demand, cost per period, cost of storing, and stock at the start", stock),
    "Portfolio allocation": Case("How much of the money goes into each asset", "Highest expected return", "The whole budget, a limit for each asset, and how much risk you accept", "Expected return and a risk score per asset. The Portfolio tab measures the risk from real prices instead", invest),
    "Energy management": Case("How much power to produce or buy", "Lowest cost, or lowest emissions", "Capacity per source, demand and emissions", "Cost, capacity and emissions per source, and the demand", energy),
    "Blending": Case("How much of each ingredient goes into the mix", "Lowest cost that still meets the quality", "Nutrition, chemistry or other quality demands", "Price and content per kilo of each ingredient, and the demands for the mix", blend),
    "Transport and routes": Case("How much goes along each way in a network", "Shortest distance, time or cost", "Room on each way. What comes into a place must leave it again", "Cost and room per way, where it starts, and where it ends", routes),
    "Make or buy": Case("Which parts to make, and which to buy", "Lowest cost", "Own hours, and the parts that are needed", "Cost of making and buying each part, hours per part, and how many are needed", make_or_buy),
}

WRONG = pd.DataFrame([
    ("Twice as much does not cost twice as much, such as discounts or overtime", "Split it in steps, or use a curve", "Share a budget (steps) · Curves and prices"),
    ("There is a start-up cost, or something is done fully or not at all", "Whole numbers and yes or no (MILP)", "Kind in the table · Lesson 5"),
    ("If one thing is chosen, another must be chosen too", "Yes or no with rules", "Portfolio · Choose projects"),
    ("Demand, cost or time is uncertain", "Scenarios and simulation", "What if a limit changes? · Simulation tab"),
    ("People or machines wait in line", "Queue simulation", "Simulation · Waiting lines"),
    ("The numbers are old or guessed", "Sensitivity: find the numbers that matter, and check those first", "Which number matters most?"),
], columns=["When the model is wrong", "What to do", "Where in the app"])


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def has(p: op.Problem) -> pd.DataFrame:
    """The kinds of data a linear model needs, and what this model has of them."""
    n, plain = len(p.decisions), [x for x in p.limits if not x.firm]
    cells = sum(bool(v) for x in p.limits for v in x.terms.values())
    zero = [d.name for d in p.decisions if not d.worth]
    up, need = [x for x in plain if x.sense == MOST], [x for x in plain if x.sense != MOST]
    low, high, whole = ([d for d in p.decisions if t(d)] for t in (lambda d: d.low, lambda d: d.high is not None, lambda d: d.kind != op.NUMBER))
    rows = [("Decisions", True, f"{n}: {', '.join(d.name for d in p.decisions[:6])}{' …' if n > 6 else ''}"),
            ("Worth or cost of one unit", n > len(zero), f"{n - len(zero)} of {n}" + (f". Without: {', '.join(zero[:4])}" if zero else "")),
            ("How much each unit uses", cells > 0, f"{_count(cells, 'number', 'numbers')} in {_count(len(p.limits), 'limit', 'limits')}"),
            ("Capacity", bool(up), _count(len(up), "limit", "limits") + " of at most" if up else "None. What do you have too little of?"),
            ("Demand and needs", bool(need or high), " and ".join([*([_count(len(need), "need that must be covered", "needs that must be covered")] if need else []), *([_count(len(high), "decision", "decisions") + " with a highest amount"] if high else [])]) if need or high else "None. How much can be sold or is needed?"),
            ("Agreements and rules", bool(low) or len(plain) < len(p.limits), _count(len(low), "decision", "decisions") + " with a lowest amount" if low else "None. Is something promised, such as a smallest delivery?"),
            ("Whole numbers", True, _count(len(whole), "decision", "decisions") + " in whole numbers, or yes or no" if whole else "None, so parts of a unit are possible")]
    return pd.DataFrame([("✅" if ok else "➖", k, t) for k, ok, t in rows], columns=["", "Data", "In this model"])


def doubts(p: op.Problem) -> list:
    """Things that are often mistakes."""
    out = []
    for d in p.decisions:
        used = [x for x in p.limits if x.terms.get(d.name)]
        if not used and d.high is None:
            out.append(f"Nothing stops {d.name}: it uses no limit and has no highest amount.")
    for x in p.limits:
        v = np.abs([t for t in x.terms.values() if t])
        if len(v) > 1 and v.max() / v.min() > 1000:
            out.append(f"{x.name} has both very large and very small numbers. Are they in the same unit, such as hours and not minutes?")
        if not len(v):
            out.append(f"{x.name} is not used by any decision.")
    return out
