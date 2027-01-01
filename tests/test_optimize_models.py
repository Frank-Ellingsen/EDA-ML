"""Budgets, staffing, schedules and portfolios: known answers, every possibility, and risk counted straight from the rows."""
import itertools

import numpy as np
import pandas as pd
import pytest

from src import optimize as op
from src import optimize_lessons as ol
from src import optimize_models as om

NAN = np.nan


# ---- Lessons
@pytest.mark.parametrize("n", range(7))
def test_every_lesson_has_a_model_and_code_that_runs(n):
    title, text, make = ol.LESSONS[n]
    s = op.solve(make())
    assert title.startswith(f"{n + 1} ·") and len(text) > 300 and s.solved == (n != 5)
    if s.solved:
        space = {}
        exec(op.code(make()), space)
        assert space["total"] == pytest.approx(s.total)


def test_what_the_lessons_say_is_true():
    s = op.solve(ol.workshop())
    t = ol.corners(ol.workshop())
    assert t.Margin.max() == pytest.approx(s.total) == 3600 and len(t) == 5
    w = s.limits["Worth of one more"]
    assert w @ [4, 12, 18] == pytest.approx(s.total) and w[0] + 3 * w[2] >= 300 - 1e-6 and 2 * w[1] + 2 * w[2] >= 500 - 1e-6
    loose = op.Problem(op.MAX, tuple(op.Decision(d.name, d.worth) for d in ol.rounding().decisions), ol.rounding().limits)
    assert op.solve(loose).plan.tolist() == pytest.approx([3.75, 2.25]) and 9 * 4 + 5 * 2 > 45
    best = op.solve(ol.rounding())
    assert best.total > 8 * 3 + 5 * 2 and best.plan.tolist() not in ([4, 2], [3, 2])
    first, second = ol.one_at_a_time(0.95)
    assert second.total < first.plan["Overtime"] and 300 * second.plan["Chairs"] + 500 * second.plan["Tables"] >= 0.95 * first.total - 1e-3


def test_an_area_that_never_ends_is_closed_for_the_picture():
    p = op.Problem(op.MIN, (op.Decision("a", 1), op.Decision("b", 1)), (op.Limit("l", {"a": 1, "b": 1}, op.AT_LEAST, 2),))
    assert len(ol.corners(p)) == 2 and len(ol.corners(p, 5)) == 5


# ---- Tables
def test_tables_become_a_model_and_back_to_the_known_answer():
    options = pd.DataFrame({"Name": ["a", "b", None], "Worth": [3, 5, NAN], "Lowest": [NAN, 0, NAN], "Highest": [NAN] * 3, "Kind": [None, op.NUMBER, None]})
    limits = pd.DataFrame({"Limit": ["l1", "l2", "l3"], "Rule": [None, op.AT_MOST, op.AT_MOST], "Amount": [4, 12, 18], "a": [1, NAN, 3], "b": [NAN, 2, 2]})
    assert op.solve(om.from_tables(op.MAX, "Margin", options, limits)).total == pytest.approx(36)
    assert list(om.fit(limits, ["b", "c"]).columns) == ["Limit", "Rule", "Amount", "b", "c"]
    with pytest.raises(ValueError, match="l2 lacks a number under Amount"):
        om.from_tables(op.MAX, "Margin", options, limits.assign(Amount=[4, NAN, 18]))
    with pytest.raises(ValueError, match="nothing under Name"):
        om.from_tables(op.MAX, "Margin", options.assign(Name=["a", None, None]), limits)


def test_columns_are_suggested_from_the_values(frame=None):
    r = np.random.default_rng(3)
    df = pd.DataFrame({"q1": np.repeat(["north", "south", "east"], 20), "q2": r.uniform(10, 90, 60), "q3": r.uniform(1, 5, 60), "q4": range(1000, 1060)})
    names, nums = om.suggest(df)
    assert names == ["q1"] and nums[0] in ("q2", "q3")
    options, limits = om.options_from_file(df, "q1", "q2", ["q3"])
    assert options.Worth.tolist() == pytest.approx(df.groupby("q1").q2.mean().tolist()) and limits.Amount.isna().all()
    with pytest.raises(ValueError, match="lacks a number under Amount"):
        om.from_tables(op.MAX, "x", options, limits)
    b = om.budget_from_file(df, "q1", "q2", "q3")
    assert (b.Return * b.Now).sum() == pytest.approx(df.q3.sum()) and b.Now.sum() == pytest.approx(df.q2.sum())


# ---- Budget
def units(**change):
    return pd.DataFrame({"Unit": ["A", "B", "C"], "Now": [100, 100, 100], "Return": [2.0, 1.5, 1.0], "Lowest": [50, 50, 50], "Highest": [200, 200, NAN], "Step": [80, NAN, NAN], "Return above": [1.2, NAN, NAN]} | change)


def test_a_budget_goes_where_the_next_krone_gives_most():
    s = op.solve(om.budget(units(), 300))
    t = om.budget_plan(s, units()).set_index("Unit")
    assert t.Plan.to_dict() == pytest.approx({"A": 80, "B": 170, "C": 50}) and t.Change.sum() == pytest.approx(0) and s.total == pytest.approx(80 * 2 + 170 * 1.5 + 50)
    assert s.limits["Worth of one more"][0] == pytest.approx(1.5)


def test_the_step_is_never_passed_before_it_is_full():
    for total in (160, 250, 400, 600):
        s = op.solve(om.budget(units(Lowest=[90, 0, 0]), total))
        assert s.plan["A"] == pytest.approx(80) or s.plan[om.above("A")] == 0
        assert om.budget_plan(s, units()).Plan[0] >= 90 - 1e-6


@pytest.mark.parametrize("change,text", [(dict(Step=[80, 10, NAN]), "both"), ({"Return above": [3.0, NAN, NAN]}, "falls"), (dict(Lowest=[500, 0, 0]), "above its highest"), (dict(Return=[2, NAN, 1]), "B lacks")])
def test_budgets_that_cannot_be_used_are_stopped(change, text):
    with pytest.raises(ValueError, match=text):
        om.budget(units(**change), 300)


# ---- Staffing
def test_staffing_against_every_possibility():
    needs = pd.DataFrame({"Period": ["p1", "p2", "p3"], "Hours": [300, 620, 250]})
    p = om.staffing(needs, 2, 150, 1000, 400, 300, 0.2, 12, 15, None, 6)
    s = op.solve(p)
    best = np.inf
    for staff in itertools.product(range(7), repeat=3):
        cost, before = 0.0, 2
        for n, h in zip(staff, needs.Hours):
            short = max(0, h - 150 * n)
            over = min(short, 0.2 * 150 * n)
            cost += 1000 * n + 400 * max(0, n - before) + 300 * max(0, before - n) + 12 * over + 15 * (short - over)
            before = n
        best = min(best, cost)
    assert s.total == pytest.approx(best) and op.open_limits(s).Limit.tolist() == ["Work in p1", "Work in p2", "Work in p3"]
    t = om.staffing_plan(s)
    assert t.Period.tolist() == ["p1", "p2", "p3"] and (t.Staff * 150 + t["Overtime hours"] + t["Hired help hours"] >= needs.Hours - 1e-6).all()


def test_work_can_wait_but_not_past_the_end():
    needs = pd.DataFrame({"Period": ["a", "b"], "Hours": [200, 0]})
    s = op.solve(om.staffing(needs, 1, 100, 10, 1000, 0, 0, 5, None, 1))
    t = om.staffing_plan(s)
    assert t["Hours waiting"].tolist() == pytest.approx([100, 0]) and t.Staff.tolist() == [1, 1]
    assert not op.solve(om.staffing(needs, 1, 100, 10, 1000, 0, 0, 5, None, None, 1)).solved


# ---- Schedule
def work(**change):
    return pd.DataFrame({"Activity": ["D", "A", "B", "C"], "Days": [3, 5, 8, 4], "Shortest": [3, 3, 5, NAN], "Cost per day saved": [NAN, 100, 60, NAN], "After": ["B; C", None, "A", "A"]} | change)


def test_the_timetable_finds_the_critical_path():
    t = om.timetable(work()).set_index("Activity")
    assert t.End.max() == 16 and t.Critical.to_dict() == {"A": True, "B": True, "C": False, "D": True} and t.Slack["C"] == 4


def test_days_are_saved_while_it_pays():
    s = op.solve(om.schedule(work(), 80))            # B is cheaper than a day, A is not
    assert om.days_saved(s) == pytest.approx({"A": 0, "B": 3}) and s.total == pytest.approx(13 * 80 + 180)
    assert om.timetable(work(), om.days_saved(s)).End.max() == pytest.approx(13)
    d = op.solve(om.schedule(work(), 80, 11))
    assert om.timetable(work(), om.days_saved(d)).End.max() == pytest.approx(11) and d.total == pytest.approx(11 * 80 + 3 * 60 + 2 * 100)
    short = op.solve(om.schedule(work(), 80, 10))
    assert not short.solved and short.conflict.Limit.tolist() == [om.DEADLINE]


@pytest.mark.parametrize("seed", range(6))
def test_schedules_against_every_possibility(seed):
    r = np.random.default_rng(seed)
    days = r.integers(2, 6, 5)
    df = pd.DataFrame({"Activity": list("vwxyz"), "Days": days, "Shortest": np.maximum(1, days - r.integers(0, 3, 5)), "Cost per day saved": r.integers(10, 90, 5), "After": [";".join("vwxyz"[j] for j in range(i) if r.random() < 0.5) or None for i in range(5)]})
    daily = 50
    every = [om.timetable(df, dict(zip("vwxyz", cut))).End.max() * daily + np.dot(cut, df["Cost per day saved"]) for cut in itertools.product(*[range(int(a - b) + 1) for a, b in zip(df.Days, df.Shortest)])]
    assert op.solve(om.schedule(df, daily)).total == pytest.approx(min(every))


@pytest.mark.parametrize("change,text", [(dict(After=["B", None, "D", None]), "circle"), (dict(After=["Q", None, None, None]), "no row"), (dict(After=["D", None, None, None]), "itself"), (dict(Shortest=[9, 3, 5, 4]), "shortest"), ({"Cost per day saved": [NAN] * 4}, "Cost per day")])
def test_schedules_that_cannot_be_used_are_stopped(change, text):
    with pytest.raises(ValueError, match=text):
        om.schedule(work(**change), 1)


# ---- Projects
def test_projects_against_every_possibility():
    df = pd.DataFrame({"Project": list("abcdef"), "Value": [40, 35, 30, 25, 20, -5], "Y1": [30, 25, 20, 15, 12, 4], "Y2": [5, 15, 10, 12, 8, 2], "Must": [False, False, False, False, False, True], "Needs": [None, None, "e", None, None, None], "Only one of": ["g", "g", None, None, None, None]})
    s = op.solve(om.choose(df, {"Y1": 60, "Y2": 32}))
    best = max(df.Value @ np.array(x) for x in itertools.product((0, 1), repeat=6) if df.Y1 @ np.array(x) <= 60 and df.Y2 @ np.array(x) <= 32 and x[5] and x[2] <= x[4] and x[0] + x[1] <= 1)
    assert s.total == pytest.approx(best) and s.plan["f"] == 1
    with pytest.raises(ValueError, match="b lacks a number under Y1"):
        om.choose(df.assign(Y1=[1, NAN, 1, 1, 1, 1]), {"Y1": 5})


# ---- Return against risk
def history(n=120, seed=0):
    r = np.random.default_rng(seed)
    common = r.normal(0, 1, n)
    return pd.DataFrame({"k1": 0.1 + 0.3 * r.normal(0, 1, n), "k2": 0.6 + common + r.normal(0, 1, n), "k3": 0.9 + 2 * common + r.standard_t(3, n), "k4": 0.4 - 0.5 * common + r.normal(0, 1, n)})


@pytest.mark.parametrize("level", [0.8, 0.9, 0.95, 0.99])
def test_the_risk_in_the_model_is_the_risk_in_the_rows(level):
    x = history(130)
    s = op.solve(om.spread(x, level, 0.5))
    w = s.plan[list(x.columns)]
    assert w.sum() == pytest.approx(1) and om.risk(x, w, level)[0] == pytest.approx(s.total, abs=1e-5) and x.mean() @ w >= 0.5 - 1e-5
    r = np.random.default_rng(1)
    for v in r.dirichlet(np.ones(4) * 0.7, 800):
        if x.mean() @ v >= 0.5:
            assert om.risk(x, pd.Series(v, x.columns), level)[0] >= s.total - 1e-5


def test_the_frontier_rises_and_keeps_to_the_limit():
    f = om.frontier(history(), 0.95, 0.5, 8)
    assert len(f) == 8 and f.Return.is_monotonic_increasing and (f.Risk.diff().dropna() > -1e-5).all() and (f[["k1", "k2", "k3", "k4"]] <= 0.5 + 1e-6).all().all()
    assert f.Return.iloc[-1] == pytest.approx(om.highest_return(history(), 0.5), abs=1e-5)
    assert om.best_spread(history(), 0.95, 99) is None


def test_prices_become_returns():
    x = history()
    prices = 100 * (1 + x / 100).cumprod()
    assert om.looks_like_prices(prices) and not om.looks_like_prices(x)
    got, lost = om.returns_from(prices, True)
    assert np.allclose(got, x.iloc[1:]) and lost == 0
    assert om.returns_from(x.reindex(range(-1, 120)), False)[1] == 1
    with pytest.raises(ValueError, match="At least 10"):
        om.returns_from(x.head(5), False)
    with pytest.raises(ValueError, match="cannot all be placed"):
        om.spread(x, 0.95, None, 0.2)


def test_portfolios_can_be_downloaded():
    from src import optimize_export as ox
    x = history()
    found = om.as_allocation(x, {"Chosen": om.best_spread(x, 0.95), "Equal": pd.Series(0.25, x.columns)}, 1.0)
    assert found["Equal"].total == pytest.approx(x.mean().mean())
    assert ox.excel(found["Chosen"], pd.DataFrame({"Scenario": ["Chosen"]}), "t")[:2] == b"PK" and ox.power_bi(found, "t")[:2] == b"PK"
