"""Which jobs to do, and on which day or by whom, within the hours there are."""
from __future__ import annotations

import pandas as pd

from src import optimize as op
from src.optimize_models import _linked, _n, _rows

JOBS, SLOTS = ["Job", "Value", "Hours", "First", "Last", "Must", "Only on"], ["Who or when", "Hours"]
ARROW, MOST = " → ", 6000


def assign(jobs: pd.DataFrame, slots: pd.DataFrame, all_of_them: bool = False) -> op.Problem:
    """Each job goes to one day or person, or is left out. `First` and `Last` are row numbers among the slots, counted from 1. `Only on` names the slots that can take it."""
    places, work = _rows(slots, "Who or when"), _rows(jobs, "Job")
    names = [r["Who or when"] for r in places]
    room = {r["Who or when"]: _n(r, "Hours", r["Who or when"], least=0.0) for r in places}
    decisions, limits, used = [], [], {n: {} for n in names}
    for r in work:
        job = r["Job"]
        hours, value = _n(r, "Hours", job, least=0.0), _n(r, "Value", job, 1.0)
        first, last = int(_n(r, "First", job, 1.0, 1.0)), int(_n(r, "Last", job, float(len(names)), 1.0))
        if first > last:
            raise ValueError(f"{job} has a first place after its last.")
        only = _linked(r.get("Only on"), names, job, "Only on")
        open_ = [n for i, n in enumerate(names, 1) if first <= i <= last and (not only or n in only) and hours <= room[n] + 1e-9]
        must = all_of_them or bool(r.get("Must"))
        if not open_:
            if must:
                raise ValueError(f"{job} must be done, but no place has {hours:g} hours free within its limits.")
            continue
        for n in open_:
            decisions.append(op.Decision(f"{job}{ARROW}{n}", value, 0.0, 1.0, op.YES_NO))
            used[n][f"{job}{ARROW}{n}"] = hours
        limits.append(op.Limit(f"{job} once", {f"{job}{ARROW}{n}": 1.0 for n in open_}, op.EXACTLY if must else op.AT_MOST, 1.0, True))
    if not decisions:
        raise ValueError("No job fits anywhere.")
    if len(decisions) > MOST:
        raise ValueError(f"That is {len(decisions):,} possible pairs of job and place, and at most {MOST:,} can be solved here. Use fewer jobs, or group the days into weeks.")
    return op.Problem(op.MAX, tuple(decisions), (*(op.Limit(n, t, op.AT_MOST, room[n]) for n, t in used.items() if t), *limits), "Value")


def table(s: op.Solution, jobs: pd.DataFrame) -> pd.DataFrame:
    """The jobs with the place each got, and those that were left out last."""
    at = dict(k.rsplit(ARROW, 1) for k, v in s.plan.items() if v > 0.5)
    d = pd.DataFrame(_rows(jobs, "Job"))
    d.insert(1, "Place", d.Job.map(at))
    order = {n: i for i, n in enumerate(x.name for x in s.problem.limits if not x.firm)}
    return d.sort_values("Place", key=lambda c: c.map(order).fillna(len(order)), kind="stable", ignore_index=True)


def load(s: op.Solution) -> pd.DataFrame:
    """Hours used and free per place."""
    t = s.limits[~s.limits.Limit.isin([x.name for x in s.problem.limits if x.firm])]
    return t[["Limit", "Used", "Left"]].rename(columns={"Limit": "Place", "Left": "Free"}).reset_index(drop=True)
