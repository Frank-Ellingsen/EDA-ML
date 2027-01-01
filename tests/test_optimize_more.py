"""Uncertain costs, jobs to places, and curves. Checked against results that can be calculated by hand."""
import itertools

import numpy as np
import pandas as pd
import pytest

from src import optimize as op
from src import optimize_assign as oa
from src import optimize_curve as oc
from src import optimize_models as om
from src import optimize_risk as ri


def projects(n=6, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"Project": [f"P{i}" for i in range(n)], "Value": r.integers(20, 200, n).astype(float), "c1": r.integers(20, 150, n).astype(float), "c2": r.integers(0, 60, n).astype(float)})


# ---- Uncertain costs ------------------------------------------------------------
def test_draws_follow_the_triangle_and_move_together():
    f = ri.draws([-10, -20, 0], [30, 20, 0], 40000, 0.5)
    assert f[:, 0].mean() == pytest.approx(1 + (0.3 - 0.1) / 3, abs=0.003) and f[:, 0].min() >= 0.9 and f[:, 0].max() <= 1.3
    assert (f[:, 2] == 1).all() and np.corrcoef(f[:, 0], f[:, 1])[0, 1] == pytest.approx(0.48, abs=0.05)
    assert abs(np.corrcoef(ri.draws([-10] * 2, [30] * 2, 40000, 0.0).T)[0, 1]) < 0.02
    with pytest.raises(ValueError):
        ri.draws([5], [10])


def test_the_chance_of_going_over_is_right_for_one_project():
    p = om.choose(pd.DataFrame({"Project": ["A"], "Value": [1.0], "c": [100.0]}), {"c": 110.0})
    r = ri.measure(p, pd.Series({"A": 1.0}), ri.draws([-10], [30], 200_000))
    assert r.over == pytest.approx(0.2 ** 2 / (0.4 * 0.3), abs=0.004)               # the top of a triangle from 90 over 100 to 130


@pytest.mark.parametrize("seed", range(4))
def test_the_safe_plan_is_the_best_of_all_that_are_safe(seed):
    t = projects(7, seed)
    p = om.choose(t, {"c1": t.c1.sum() / 2, "c2": t.c2.sum() / 2})
    f = ri.draws([-10] * 7, [40] * 7, 400)
    r, sure = ri.safe(p, f, 0.9)
    best = max((t.Value.to_numpy() @ np.array(x) for x in itertools.product((0.0, 1.0), repeat=7) if ((f * np.array(x)) @ t[["c1", "c2"]].to_numpy() <= [t.c1.sum() / 2, t.c2.sum() / 2]).all(axis=1).mean() >= 0.9))
    assert sure and r.value == pytest.approx(best) and r.over <= 0.1
    assert r.value <= op.solve(p).total + 1e-9


def test_many_projects_give_the_same_answer_by_the_other_way(monkeypatch):
    t = projects(9, 3)
    p, f = om.choose(t, {"c1": t.c1.sum() / 2, "c2": t.c2.sum() / 2}), ri.draws([-10] * 9, [30] * 9, 300)
    listed, share = ri.safe(p, f, 0.9)[0], ri.often(p, f[:60])
    monkeypatch.setattr(ri, "MOST_LISTED", 2)
    solved, _ = ri.safe(p, f, 0.9)
    assert solved.value == pytest.approx(listed.value)
    pd.testing.assert_series_equal(ri.often(p, f[:60]).sort_index(), share.sort_index(), atol=0.05)


def test_rules_between_projects_hold_and_no_safe_plan_is_said():
    t = projects(4).assign(Needs=[None, "P0", None, None], Must=[False, False, True, False])
    p = om.choose(t, {"c1": 1000.0})
    f = ri.draws([0] * 4, [50] * 4, 200)
    r, _ = ri.safe(p, f)
    assert r.plan["P2"] == 1 and r.plan["P1"] <= r.plan["P0"]
    assert ri.safe(p.with_amounts({"c1": 1.0}), f)[0] is None
    assert ri.often(p, f)["P2"] == 1


# ---- Jobs -------------------------------------------------------------------------
def test_jobs_are_placed_as_well_as_when_all_ways_are_tried():
    r = np.random.default_rng(1)
    for _ in range(5):
        v, h = r.integers(5, 30, 6), r.integers(2, 7, 6)
        jobs = pd.DataFrame({"Job": [f"j{i}" for i in range(6)], "Value": v.astype(float), "Hours": h.astype(float)})
        s = op.solve(oa.assign(jobs, pd.DataFrame({"Who or when": ["Mon", "Tue"], "Hours": [8.0, 9.0]})), value_of_limits=False)
        best = max(sum(v[i] for i in range(6) if x[i]) for x in itertools.product((0, 1, 2), repeat=6) if sum(h[i] for i in range(6) if x[i] == 1) <= 8 and sum(h[i] for i in range(6) if x[i] == 2) <= 9)
        assert s.total == pytest.approx(best)
        t, load = oa.table(s, jobs), oa.load(s)
        assert t.groupby("Place").Hours.sum().to_dict() == {k: u for k, u in zip(load.Place, load.Used) if u > 0}


def test_time_windows_skills_and_musts():
    jobs = pd.DataFrame({"Job": ["a", "b", "c"], "Value": [1.0, 50, 50], "Hours": [5.0, 5, 5], "First": [2.0, np.nan, np.nan], "Last": [2.0, np.nan, np.nan], "Must": [True, False, False], "Only on": [None, "Tue", None]})
    slots = pd.DataFrame({"Who or when": ["Mon", "Tue"], "Hours": [5.0, 5.0]})
    s = op.solve(oa.assign(jobs, slots), value_of_limits=False)
    assert oa.table(s, jobs).set_index("Job").Place.fillna("out").to_dict() == {"a": "Tue", "c": "Mon", "b": "out"}
    with pytest.raises(ValueError, match="must be done"):
        oa.assign(jobs.assign(Hours=9.0), slots)
    assert not op.solve(oa.assign(jobs, slots, all_of_them=True), value_of_limits=False).solved
    with pytest.raises(ValueError, match="first place after"):
        oa.assign(jobs.assign(First=2.0, Last=1.0), slots)


# ---- Curves -----------------------------------------------------------------------
def test_best_volume_with_rising_costs():
    r = oc.best_volume(60, 100, 20, 0.5)
    assert (r["volume"], r["profit"]) == (40, 700) and r["worth"] == 0
    r = oc.best_volume(60, 100, 20, 0.5, most=30)                                   # the worth of one more is the slope at the limit
    assert r["volume"] == 30 and r["worth"] == pytest.approx(10) == pytest.approx(r["function"](30.5) - r["function"](29.5))
    assert oc.best_volume(10, 100, 20, 0.5)["volume"] == 0


def test_best_price_on_a_straight_line():
    p = np.linspace(50, 200, 16)
    r = oc.best_price(p, 1001 - 3.7 * p)
    assert r.price == pytest.approx(1001 / 3.7 / 2) and r.profit == pytest.approx(1001 ** 2 / 4 / 3.7) and not r.outside and r.share == pytest.approx(1)
    assert oc.best_price(p, 1001 - 3.7 * p, highest=120).price == 120
    tries = [oc.best_price(p, 1001 - 3.7 * p + np.random.default_rng(s).normal(0, 60, 16), cost=20) for s in range(200)]
    assert 0.84 <= np.mean([t.low < (1001 / 3.7 + 20) / 2 < t.high for t in tries]) <= 0.96          # a 90% range
    with pytest.raises(ValueError, match="higher price"):
        oc.best_price(p, 100 + p)


def test_least_variance_of_two_has_a_known_answer():
    r = np.random.default_rng(2)
    d = pd.DataFrame({"a": r.normal(1, 2, 400), "b": r.normal(0.5, 1, 400), "c": r.normal(0.1, 5, 400)})
    c = d[["a", "b"]].cov().to_numpy()
    w = oc.least_variance(d[["a", "b"]])
    assert w["a"] == pytest.approx((c[1, 1] - c[0, 1]) / (c[0, 0] + c[1, 1] - 2 * c[0, 1]), abs=1e-4)
    high = oc.least_variance(d, target=0.8)
    assert high @ d.mean() >= 0.8 - 1e-6 and high.sum() == pytest.approx(1) and d.to_numpy().dot(high).var() > d[["a", "b"]].to_numpy().dot(w).var()
    assert oc.least_variance(d, target=50) is None and oc.least_variance(d, most=0.4).max() <= 0.4 + 1e-9
