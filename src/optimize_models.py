"""Builds models for the engine from tables: budgets, needs, staffing, schedules, projects to invest in, and portfolios."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src import optimize as op

OPTIONS = ["Name", "Worth", "Lowest", "Highest", "Kind"]
LIMITS = ["Limit", "Rule", "Amount"]
MOST_PERIODS = 3000


# ---- Reading tables -----------------------------------------------------------
def _rows(df: pd.DataFrame, name: str) -> list:
    """The filled rows, with the name as text. A row with numbers but no name stops it."""
    out = []
    for r in df.to_dict("records"):
        r = {k: None if v is None or not isinstance(v, (list, dict)) and pd.isna(v) or isinstance(v, str) and not v.strip() else v for k, v in r.items()}
        if r.get(name) is None:
            if any(v is not None and not isinstance(v, (str, bool, np.bool_)) for v in r.values()):
                raise ValueError(f"One row has numbers but nothing under {name}.")
            continue
        out.append(r | {name: str(r[name]).strip()})
    names = [r[name] for r in out]
    if twice := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"{', '.join(twice)} is there twice. Each row needs its own name.")
    if not out:
        raise ValueError(f"Fill in at least one row under {name}.")
    return out


def _n(r: dict, column: str, who: str, empty: float | None = None, least: float | None = None) -> float:
    v = r.get(column)
    if v is None:
        if empty is None:
            raise ValueError(f"{who} lacks a number under {column}.")
        return empty
    v = float(v)
    if not np.isfinite(v) or least is not None and v < least:
        raise ValueError(f"{who} has {v:g} under {column}." + (f" It cannot be below {least:g}." if least is not None else ""))
    return v


def _linked(text, known: list, who: str, column: str) -> list:
    """Names of other rows, separated by a semicolon or a comma."""
    if text is None:
        return []
    text = str(text).strip()
    parts = [text] if text in known else [t.strip() for t in re.split(r"[;,]", text) if t.strip()]
    for t in parts:
        if t not in known:
            raise ValueError(f"{who} has “{t}” under {column}, and no row has that name.")
        if t == who:
            raise ValueError(f"{who} cannot have itself under {column}.")
    return parts


# ---- Any model typed as two tables --------------------------------------------
def from_tables(goal: str, measure: str, options: pd.DataFrame, limits: pd.DataFrame) -> op.Problem:
    """`options` has OPTIONS as columns. `limits` has LIMITS and one column per option; an empty cell there means that the option does not use it."""
    made = tuple(op.Decision(r["Name"], _n(r, "Worth", r["Name"]), _n(r, "Lowest", r["Name"], 0.0), r["Highest"] if r.get("Highest") is None else float(r["Highest"]), r.get("Kind") or op.NUMBER) for r in _rows(options, "Name"))
    filled = limits.dropna(how="all")
    rows = _rows(filled, "Limit") if len(filled) else []
    p = op.Problem(goal, made, tuple(op.Limit(r["Limit"], {d.name: _n(r, d.name, r["Limit"], 0.0) for d in made}, r.get("Rule") or op.AT_MOST, _n(r, "Amount", r["Limit"])) for r in rows), measure)
    op.check(p)
    return p


def fit(limits: pd.DataFrame, names: list) -> pd.DataFrame:
    """The limits table with one column per option, when options have been added, removed or renamed."""
    out = limits[[c for c in LIMITS if c in limits]].copy()
    for n in names:
        out[n] = limits[n] if n in limits else np.nan
    return out


# ---- Financial ----------------------------------------------------------------
BUDGET = ["Unit", "Now", "Return", "Lowest", "Highest", "Step", "Return above"]


def budget(units: pd.DataFrame, total: float, all_of_it: bool = False) -> op.Problem:
    """Shares `total` between units. `Return` is what one more krone gives; above `Step` it gives `Return above`, which must be lower."""
    decisions, terms = [], {}
    for r in _rows(units, "Unit"):
        who = r["Unit"]
        gives, low, high = _n(r, "Return", who), _n(r, "Lowest", who, 0.0, 0.0), _n(r, "Highest", who, float(total), 0.0)
        if low > high:
            raise ValueError(f"{who} has a lowest amount above its highest.")
        step, after = r.get("Step"), r.get("Return above")
        if (step is None) != (after is None):
            raise ValueError(f"{who} needs both Step and Return above, or none of them.")
        if step is None:
            decisions.append(op.Decision(who, gives, low, high))
            continue
        step, after = _n(r, "Step", who, least=0.0), float(after)
        if after > gives:
            raise ValueError(f"{who} gives more above the step than below. This model only handles an effect that falls, since the best plan would otherwise be wrong.")
        decisions.append(op.Decision(who, gives, min(low, step), min(high, step)))
        if high > step:
            decisions.append(op.Decision(above(who), after, max(0.0, low - step), high - step))
    for d in decisions:
        terms[d.name] = 1.0
    return op.Problem(op.MAX, tuple(decisions), (op.Limit("Budget", terms, op.EXACTLY if all_of_it else op.AT_MOST, float(total)),), "Expected return")


def above(unit: str) -> str:
    return f"{unit} (above the step)"


def budget_plan(s: op.Solution, units: pd.DataFrame) -> pd.DataFrame:
    """One row per unit: now, the plan, and plan minus now."""
    out = []
    for r in _rows(units, "Unit"):
        plan = float(s.plan[r["Unit"]] + s.plan.get(above(r["Unit"]), 0.0))
        out.append({"Unit": r["Unit"], "Now": _n(r, "Now", r["Unit"], np.nan), "Plan": plan})
    t = pd.DataFrame(out)
    return t.assign(Change=t.Plan - t.Now)


def budget_from_file(df: pd.DataFrame, group: str, cost: str, gives: str | None, room: float = 0.2) -> pd.DataFrame:
    """One row per group: what is spent now, the average return per krone, and lowest and highest `room` below and above now."""
    d = df[[group, cost, *([gives] if gives else [])]].dropna(subset=[group, cost])
    t = d.groupby(group, observed=True)[[cost, *([gives] if gives and gives != cost else [])]].sum()
    t = t[t[cost] > 0]
    if t.empty:
        raise ValueError(f"No group has an amount above zero in {cost}.")
    t = t.sort_values(cost, ascending=False).head(40)
    now = t[cost].astype(float)
    return pd.DataFrame({"Unit": t.index.astype(str), "Now": now.values, "Return": (t[gives] / now).values.astype(float) if gives else np.nan, "Lowest": (now * (1 - room)).values, "Highest": (now * (1 + room)).values, "Step": np.nan, "Return above": np.nan})


# ---- Project: staffing --------------------------------------------------------
def staffing(needs: pd.DataFrame, start: float, hours: float, pay: float, hire: float, leave: float, overtime_share: float, overtime_cost: float, help_cost: float | None, late_cost: float | None, most: float | None = None, whole: bool = True) -> op.Problem:
    """
    `needs` has Period and Hours. `hours` is what one person works in a period and `pay` what it costs. Without `help_cost` no help can be hired, and without `late_cost` nothing can wait.
    """
    rows = _rows(needs, "Period")
    if hours <= 0:
        raise ValueError("The hours per person must be above zero.")
    for v, what in ((start, "people at the start"), (pay, "cost per person"), (hire, "cost of hiring"), (leave, "cost of letting go"), (overtime_share, "overtime"), (overtime_cost, "cost of overtime"), (help_cost or 0, "cost of hired help"), (late_cost or 0, "cost of waiting")):
        if v < 0:
            raise ValueError(f"The {what} cannot be below zero.")
    kind, decisions, limits, before = op.WHOLE if whole else op.NUMBER, [], [], None
    for i, r in enumerate(rows):
        t, need = r["Period"], _n(r, "Hours", r["Period"], least=0.0)
        staff, new, out, over, hired, wait = (f"{w} · {t}" for w in ("Staff", "Hire", "Let go", "Overtime hours", "Hired help hours", "Hours waiting"))
        decisions += [op.Decision(staff, pay, 0, most, kind), op.Decision(new, hire, 0, None, kind), op.Decision(out, leave, 0, None, kind), op.Decision(over, overtime_cost)]
        covers = {staff: hours, over: 1.0}
        if help_cost is not None:
            decisions.append(op.Decision(hired, help_cost))
            covers[hired] = 1.0
        if late_cost is not None:
            if i < len(rows) - 1:                      # all the work must be done in the last period
                decisions.append(op.Decision(wait, late_cost))
                covers[wait] = 1.0
            if before is not None:
                covers[before[1]] = -1.0
        limits += [op.Limit(f"Work in {t}", covers, op.AT_LEAST, need), op.Limit(f"Staff carried into {t}", {staff: 1.0, new: -1.0, out: 1.0, **({before[0]: -1.0} if before else {})}, op.EXACTLY, 0.0 if before else float(start), True), op.Limit(f"Overtime in {t}", {over: 1.0, staff: -overtime_share * hours}, op.AT_MOST, 0.0, True)]
        before = (staff, wait)
    return op.Problem(op.MIN, tuple(decisions), tuple(limits), "Cost")


def staffing_plan(s: op.Solution) -> pd.DataFrame:
    """One row per period, one column per kind of decision."""
    parts = [n.split(" · ", 1) for n in s.plan.index]
    t = pd.DataFrame({"What": [a for a, _ in parts], "Period": [b for _, b in parts], "v": s.plan.values})
    return t.pivot(index="Period", columns="What", values="v").reindex(list(dict.fromkeys(t.Period)))[list(dict.fromkeys(t.What))].fillna(0).reset_index().rename_axis(columns=None)


# ---- Project: schedule --------------------------------------------------------
ACTIVITIES = ["Activity", "Days", "Shortest", "Cost per day saved", "After"]
DEADLINE = "Deadline"


def _activities(df: pd.DataFrame) -> list:
    """Checked activities in an order where each comes after those it waits for."""
    rows = _rows(df, "Activity")
    known = [r["Activity"] for r in rows]
    for r in rows:
        who = r["Activity"]
        r["Days"] = _n(r, "Days", who, least=0.0)
        r["Shortest"] = _n(r, "Shortest", who, r["Days"], 0.0)
        if r["Shortest"] > r["Days"]:
            raise ValueError(f"{who} has a shortest time above its normal time.")
        if r["Shortest"] < r["Days"]:
            r["Cost per day saved"] = _n(r, "Cost per day saved", who, least=0.0)
        r["After"] = _linked(r.get("After"), known, who, "After")
    done, left = [], rows
    while left:
        ready = [r for r in left if all(a in {d["Activity"] for d in done} for a in r["After"])]
        if not ready:
            raise ValueError(f"These activities wait for each other in a circle: {', '.join(r['Activity'] for r in left)}.")
        done += ready
        left = [r for r in left if r not in ready]
    return done


def timetable(activities: pd.DataFrame, saved: dict | None = None) -> pd.DataFrame:
    """Earliest start and end, and the slack: how many days an activity can slip without delaying the end. No slack means critical."""
    rows, saved = _activities(activities), saved or {}
    start, end = {}, {}
    for r in rows:
        who = r["Activity"]
        start[who] = max((end[a] for a in r["After"]), default=0.0)
        end[who] = start[who] + r["Days"] - saved.get(who, 0.0)
    finish, late = max(end.values()), {}
    for r in reversed(rows):
        late[r["Activity"]] = min((late[o["Activity"]] - (end[o["Activity"]] - start[o["Activity"]]) for o in rows if r["Activity"] in o["After"]), default=finish)
    t = pd.DataFrame({"Activity": [r["Activity"] for r in rows], "Start": [start[r["Activity"]] for r in rows], "End": [end[r["Activity"]] for r in rows], "Days saved": [saved.get(r["Activity"], 0.0) for r in rows], "Slack": [late[r["Activity"]] - end[r["Activity"]] for r in rows]})
    t["Slack"] = t.Slack.where(t.Slack.abs() > 1e-6, 0.0)
    return t.assign(Critical=t.Slack == 0)


def schedule(activities: pd.DataFrame, daily: float, deadline: float | None = None) -> op.Problem:
    """Saving days costs money, and each day the project lasts costs `daily`."""
    rows = _activities(activities)
    if daily < 0:
        raise ValueError("The cost per day cannot be below zero.")
    length = sum(r["Days"] for r in rows)
    decisions = [op.Decision("Project days", daily, 0.0, length)]
    limits = []
    if deadline is not None:
        limits.append(op.Limit(DEADLINE, {"Project days": 1.0}, op.AT_MOST, float(deadline)))
    for r in rows:
        who = r["Activity"]
        decisions.append(op.Decision(f"Start · {who}", 0.0, 0.0, length))
        cut = r["Days"] > r["Shortest"]
        if cut:
            decisions.append(op.Decision(f"Days saved · {who}", r["Cost per day saved"], 0.0, r["Days"] - r["Shortest"]))
        runs = {f"Days saved · {who}": 1.0} if cut else {}
        for name, later in [(f"The project ends after {who}", "Project days"), *((f"{o['Activity']} after {who}", f"Start · {o['Activity']}") for o in rows if who in o["After"])]:
            limits.append(op.Limit(name, {later: 1.0, f"Start · {who}": -1.0, **runs}, op.AT_LEAST, r["Days"], True))
    return op.Problem(op.MIN, tuple(decisions), tuple(limits), "Cost")


def days_saved(s: op.Solution) -> dict:
    return {n.split(" · ", 1)[1]: float(v) for n, v in s.plan.items() if n.startswith("Days saved · ")}


# ---- Portfolio: choose projects -----------------------------------------------
PROJECTS = ["Project", "Value", "Must", "Needs", "Only one of"]


def choose(projects: pd.DataFrame, capital: dict) -> op.Problem:
    """Yes or no to each project. `capital` is cost column -> money available. `Needs` names other projects, and at most one is chosen from each group."""
    rows = _rows(projects, "Project")
    known, groups, limits = [r["Project"] for r in rows], {}, []
    decisions = tuple(op.Decision(r["Project"], _n(r, "Value", r["Project"]), 1.0 if r.get("Must") else 0.0, 1.0, op.YES_NO) for r in rows)
    for column, amount in capital.items():
        limits.append(op.Limit(column, {r["Project"]: _n(r, column, r["Project"]) for r in rows}, op.AT_MOST, float(amount)))
    for r in rows:
        for other in _linked(r.get("Needs"), known, r["Project"], "Needs"):
            limits.append(op.Limit(f"{r['Project']} needs {other}", {r["Project"]: 1.0, other: -1.0}, op.AT_MOST, 0.0, True))
        if r.get("Only one of") is not None:
            groups.setdefault(str(r["Only one of"]).strip(), []).append(r["Project"])
    for g, members in groups.items():
        limits.append(op.Limit(f"Only one of {g}", dict.fromkeys(members, 1.0), op.AT_MOST, 1.0, True))
    p = op.Problem(op.MAX, decisions, tuple(limits), "Value")
    op.check(p)
    return p


# ---- Portfolio: return against risk -------------------------------------------
def looks_like_prices(df: pd.DataFrame) -> bool:
    """Returns go below zero and jump around it. Prices are positive, and each is close to the one before."""
    v = df.to_numpy(float)
    return bool(np.nanmin(v) > 0)


def returns_from(df: pd.DataFrame, prices: bool) -> tuple[pd.DataFrame, int]:
    """(returns in percent per period, rows that were left out because something was missing). The rows must be in time order."""
    v = df.astype(float)
    if prices:
        v = v.dropna()
        if (v <= 0).any().any():
            raise ValueError("Prices must be above zero. Choose returns if the columns already are changes in percent.")
        out = (v / v.shift(1) - 1).iloc[1:] * 100
    else:
        out = v.dropna()
    if len(out) < 10:
        raise ValueError(f"Only {len(out)} periods have a number for all the chosen columns. At least 10 are needed.")
    if len(out) > MOST_PERIODS:
        raise ValueError(f"There are {len(out):,} periods, and at most {MOST_PERIODS:,} can be used. Choose a shorter time, or use weeks or months.")
    return out, len(df) - len(out) - int(prices)


def risk(returns: pd.DataFrame, weights: pd.Series, level: float) -> tuple[float, float]:
    """(average loss in the worst cases, the loss that is only passed in the worst cases), both in percent. Counted straight from the rows."""
    loss = np.sort(-(returns.to_numpy() @ weights.reindex(returns.columns).to_numpy()))[::-1]
    share = (1 - level) * len(loss)
    full = int(np.floor(share + 1e-9))
    part = max(0.0, share - full)
    total = loss[:full].sum() + (part * loss[full] if part > 1e-9 else 0.0)
    return float(total / share), float(loss[min(full, len(loss) - 1)])


def spread(returns: pd.DataFrame, level: float, target: float | None = None, most: float = 1.0) -> op.Problem:
    """The weights with the smallest average loss in the worst cases (CVaR), after Rockafellar and Uryasev."""
    names = [str(c) for c in returns.columns]
    if not 0.5 <= level < 1:
        raise ValueError("The level must be from 50% to just below 100%.")
    if most * len(names) < 1 - 1e-9:
        raise ValueError(f"With at most {most:.0%} in each of {len(names)}, the money cannot all be placed.")
    R, T = returns.to_numpy(), len(returns)
    far, share = float(np.abs(R).max()), 1 / ((1 - level) * T)
    decisions = (*(op.Decision(n, 0.0, 0.0, most) for n in names), op.Decision("\0edge", 1.0, -far, far), *(op.Decision(f"\0{t}", share) for t in range(T)))
    limits = [op.Limit("All money placed", dict.fromkeys(names, 1.0), op.EXACTLY, 1.0)]
    if target is not None:
        limits.append(op.Limit("Return", dict(zip(names, map(float, returns.mean()))), op.AT_LEAST, float(target)))
    limits += [op.Limit(f"\0{t}", {**dict(zip(names, map(float, R[t]))), "\0edge": 1.0, f"\0{t}": 1.0}, op.AT_LEAST, 0.0) for t in range(T)]
    return op.Problem(op.MIN, decisions, tuple(limits), "Average loss in the worst cases")


def best_spread(returns: pd.DataFrame, level: float, target: float | None = None, most: float = 1.0) -> pd.Series | None:
    """Weight per asset, or None when no portfolio reaches the target."""
    returns = returns.set_axis([str(c) for c in returns.columns], axis=1)
    s = op.solve(spread(returns, level, target, most), seconds=30)
    return s.plan[list(returns.columns)] if s.solved else None


def highest_return(returns: pd.DataFrame, most: float) -> float:
    """What the assets with the highest average give, with at most `most` in each."""
    left, total = 1.0, 0.0
    for m in sorted(returns.mean(), reverse=True):
        part = min(most, left)
        total, left = total + part * m, left - part
    return float(total)


def frontier(returns: pd.DataFrame, level: float, most: float = 1.0, points: int = 10) -> pd.DataFrame:
    """The lowest risk for each return, from the safest portfolio to the one with the highest return."""
    returns = returns.set_axis([str(c) for c in returns.columns], axis=1)
    safest = best_spread(returns, level, None, most)
    low, high = float(returns.mean() @ safest), highest_return(returns, most)
    rows = []
    for i, goal in enumerate(np.linspace(low, high, points if high - low > 1e-9 else 1)):
        w = safest if i == 0 else best_spread(returns, level, goal - 1e-7, most)
        if w is not None:
            rows.append({"Return": float(returns.mean() @ w), "Risk": risk(returns, w, level)[0], **w.to_dict()})
    return pd.DataFrame(rows)


def as_allocation(returns: pd.DataFrame, weights: dict, most: float) -> dict:
    """Portfolios as answers the downloads can read: name -> weights becomes name -> solution. The total is the average return."""
    names = [str(c) for c in returns.columns]
    mean, out = dict(zip(names, map(float, returns.mean()))), {}
    for name, w in weights.items():
        p = op.Problem(op.MAX, tuple(op.Decision(n, mean[n], 0.0, most) for n in names), (op.Limit("All money placed", dict.fromkeys(names, 1.0), op.EXACTLY, 1.0),), "Average return per period (%)")
        used = float(w.sum())
        t = pd.DataFrame({"Limit": ["All money placed"], "Rule": [op.EXACTLY], "Available": [1.0], "Used": [used], "Left": [0.0], "Worth of one more": [np.nan], "Bottleneck": [False]})
        out[name] = op.Solution(op.BEST, p, float(sum(mean[n] * w[n] for n in names)), w[names].astype(float), t)
    return out


# ---- Suggestions from the open file -------------------------------------------
def suggest(df: pd.DataFrame) -> tuple[list, list]:
    """(columns that can name the rows or groups, columns with amounts), the best first. Chosen from the values, never the names."""
    from src import infer
    names = [c for c in df.columns if infer.is_text(df[c]) and 2 <= df[c].nunique() <= max(40, len(df))]
    spaced = {c: df[c].dropna().astype(str).str.len().mean() for c in names}
    names = sorted((c for c in names if spaced[c] <= 60), key=lambda c: (df[c].nunique() > 40, abs(df[c].nunique() - 8)))
    return names, infer.measures(df)


def options_from_file(df: pd.DataFrame, name: str, worth: str, uses: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One option per group with the average of `worth`, and one limit per column in `uses`. The amounts of the limits are left empty."""
    if twice := [c for c in uses if c == worth]:
        raise ValueError(f"{twice[0]} cannot both be what an option is worth and what it uses.")
    t = df.dropna(subset=[name, worth]).groupby(name, observed=True)[[worth, *uses]].mean()
    if t.empty:
        raise ValueError("No row has both a name and a number in the chosen columns.")
    if len(t) > 60:
        raise ValueError(f"{name} has {len(t)} different values, and at most 60 fit here. Choose a column with fewer groups.")
    options = pd.DataFrame({"Name": t.index.astype(str), "Worth": t[worth].astype(float).values, "Lowest": 0.0, "Highest": np.nan, "Kind": op.NUMBER})
    limits = pd.DataFrame({"Limit": [str(c) for c in uses], "Rule": op.AT_MOST, "Amount": np.nan})
    for n in t.index:
        limits[str(n)] = [float(t.at[n, c]) for c in uses]
    return options, limits
