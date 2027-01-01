"""How a solver finds the best plan, shown with real steps: along the edge, through the middle, and by splitting whole numbers."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import optimize as op
from src.optimize_lessons import corners

# What to use when. In the order of how far most people get before they need the next one
TOOLS = pd.DataFrame([
    ("Excel Solver", "A small model that others will open", "200 decisions. Comes with Excel", "Linear, whole numbers, curves"),
    ("OpenSolver", "Excel models that are too large for Solver", "Add-in for Excel, free. Linear only", "Linear, whole numbers"),
    ("SciPy (HiGHS)", "Linear models in Python. What this app uses", "Already in most Python installations. You write the model as tables of numbers", "Linear, whole numbers. Other parts of SciPy handle curves"),
    ("PuLP", "The same, written almost as in mathematics", "Small and easy to read", "Linear, whole numbers"),
    ("Pyomo", "Large models with many index sets, or curves", "More to learn, and the solver is installed on its own", "Linear, whole numbers, curves"),
    ("CVXPY", "Portfolios, risk and other smooth curves", "Checks that the problem has one best answer", "Linear, squares, cones"),
    ("OR-Tools", "Schedules, routes and who does what", "Very strong on rules such as “never two nights in a row”", "Linear, whole numbers, schedules, routes"),
], columns=["Tool", "Good for", "Worth knowing", "Kinds of model"])


def along_the_edge(p: op.Problem) -> pd.DataFrame:
    """The corners the simplex method visits for two decisions: from a neighbouring corner to a better one, until none is better."""
    t = corners(p)
    a, b = (d.name for d in p.decisions)
    middle = t[[a, b]].mean()
    ring = t.assign(turn=np.arctan2(t[b] - middle[b], t[a] - middle[a])).sort_values("turn", ignore_index=True)
    worth = (ring[a] * p.decisions[0].worth + ring[b] * p.decisions[1].worth) * (1 if p.goal == op.MAX else -1)
    at, path = int((ring[a].abs() + ring[b].abs()).idxmin()), []
    while True:
        path.append(at)
        near = max(((at - 1) % len(ring), (at + 1) % len(ring)), key=lambda i: worth[i])
        if worth[near] <= worth[at] + 1e-9:
            break
        at = near
    out = ring.loc[path, [a, b]].reset_index(drop=True)
    return out.assign(**{p.measure: out[a] * p.decisions[0].worth + out[b] * p.decisions[1].worth})


def through_the_middle(p: op.Problem, steps: int = 7) -> pd.DataFrame:
    """The way an interior point method goes: the best point when coming close to a limit costs something, and that cost is made smaller and smaller. For two decisions and limits of at most."""
    if any(x.sense != op.AT_MOST for x in p.limits):
        raise ValueError("Only limits of at most can be drawn here.")
    A = np.array([[x.terms.get(d.name, 0.0) for d in p.decisions] for x in p.limits], float)
    most, worth = np.array([x.amount for x in p.limits], float), np.array([d.worth for d in p.decisions], float) * (1 if p.goal == op.MAX else -1)
    at, out = corners(p)[[d.name for d in p.decisions]].mean().to_numpy(), []

    def cost(x, push):
        room = np.concatenate([most - A @ x, x])
        return np.inf if (room <= 0).any() else -(worth @ x) - push * np.log(room).sum()
    push = float(np.abs(worth) @ at) or 1.0
    for _ in range(steps):
        at = minimize(cost, at, args=(push,), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000}).x
        out.append([*at, float(worth @ at)])
        push /= 5
    return pd.DataFrame(out, columns=[*(d.name for d in p.decisions), p.measure])


def branches(p: op.Problem, most: int = 25) -> pd.DataFrame:
    """Branch and bound: solve without whole numbers, split on a decision that is not whole, and drop the branches that cannot win.
    Node, From, Split, Total, Plan, What happened."""
    sign = 1 if p.goal == op.MAX else -1
    loose = replace(p, decisions=tuple(replace(d, kind=op.NUMBER, high=1.0 if d.kind == op.YES_NO else d.high) for d in p.decisions))
    whole = [d.name for d in p.decisions if d.kind != op.NUMBER]
    rows, queue, best = [], [(None, "Without whole numbers", loose)], None
    while queue and len(rows) < most:
        parent, split, q = queue.pop(0)
        n, s = len(rows) + 1, op.solve(q, value_of_limits=False) if all(d.high is None or d.low <= d.high for d in q.decisions) else None
        if s is None or not s.solved:
            rows.append((n, parent, split, None, "", "Not possible"))
            continue
        plan = ", ".join(f"{k} {v:.4g}" for k, v in s.plan.items())
        if best is not None and sign * s.total <= sign * best + 1e-9:
            rows.append((n, parent, split, s.total, plan, "Dropped: a whole plan is already as good"))
            continue
        broken = [k for k in whole if abs(s.plan[k] - round(s.plan[k])) > 1e-6]
        if not broken:
            best = s.total
            rows.append((n, parent, split, s.total, plan, "Whole numbers: the best so far"))
            continue
        k = max(broken, key=lambda k: 0.5 - abs(s.plan[k] % 1 - 0.5))
        down = math.floor(s.plan[k])
        rows.append((n, parent, split, s.total, plan, f"{k} is not whole: split"))
        for text, low, high in ((f"{k} ≤ {down}", None, float(down)), (f"{k} ≥ {down + 1}", float(down + 1), None)):
            queue.append((n, text, replace(q, decisions=tuple(d if d.name != k else replace(d, low=d.low if low is None else max(d.low, low), high=d.high if high is None else high if d.high is None else min(d.high, high)) for d in q.decisions))))
    return pd.DataFrame(rows, columns=["Node", "From", "Split", "Total", "Plan", "What happened"])


def as_graph(t: pd.DataFrame) -> str:
    """The branches as a drawing in the DOT language."""
    colour = lambda w: "#cfe8e8" if w.startswith("Whole") else "#eeeeee" if w.startswith(("Not", "Dropped")) else "white"
    lines = ['digraph { node [shape=box style="rounded,filled" fontname="sans-serif" fontsize=11]; edge [fontname="sans-serif" fontsize=10 color="#7f7f7f"];']
    for r in t.itertuples(index=False):
        total = "" if pd.isna(r.Total) else f"{r.Total:,.4g}\\n"
        lines.append(f'n{r.Node} [label="{total}{r.Plan}\\n{r[5]}" fillcolor="{colour(r[5])}"];')
        if not pd.isna(r.From):
            lines.append(f'n{int(r.From)} -> n{r.Node} [label="{r.Split}"];')
    return "\n".join(lines) + "\n}"
