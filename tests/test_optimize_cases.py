"""Textbook models with known answers, the ready use cases, and the special cases that a solver does not mention by itself."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from src import optimize as op
from src import optimize_cases as oc
from src import optimize_lessons as ol

L, G, E = op.AT_MOST, op.AT_LEAST, op.EXACTLY


def model(goal, worth, *limits):
    return op.Problem(goal, tuple(op.Decision(n, *(w if isinstance(w, tuple) else (w,))) for n, w in worth.items()), tuple(op.Limit(*x) for x in limits))


KNOWN = {
    "two products in three plants": (model(op.MAX, {"x": 3, "y": 5}, ("a", {"x": 1}, L, 4), ("b", {"y": 2}, L, 12), ("c", {"x": 3, "y": 2}, L, 18)), 36, [0, 1.5, 1]),
    "paint from two materials": (model(op.MAX, {"x": 5, "y": 4}, ("a", {"x": 6, "y": 4}, L, 24), ("b", {"x": 1, "y": 2}, L, 6), ("c", {"x": -1, "y": 1}, L, 1), ("d", {"y": 1}, L, 2)), 21, [0.75, 0.5, 0, 0]),
    "feed mix": (model(op.MIN, {"x": 0.3, "y": 0.9}, ("a", {"x": 1, "y": 1}, G, 800), ("b", {"x": 0.21, "y": -0.3}, L, 0), ("c", {"x": 0.03, "y": -0.01}, G, 0)), 437.6470588, None),
    "round the clock": (oc.shifts(), 26, None),
}


@pytest.mark.parametrize("name", KNOWN)
def test_known_answers(name):
    p, total, worth = KNOWN[name]
    s = op.solve(p)
    assert s.total == pytest.approx(total)
    if worth:
        assert s.limits["Worth of one more"].tolist() == pytest.approx(worth, abs=1e-6)


@pytest.mark.parametrize("name", oc.CASES)
def test_every_use_case_is_solved_like_another_solver_does(name):
    p = oc.CASES[name].make()
    op.check(p)
    s = op.solve(p)
    sign = 1 if p.goal == op.MIN else -1
    names = [d.name for d in p.decisions]
    A = lambda kinds, flip: ([[flip[x.sense] * x.terms.get(n, 0) for n in names] for x in p.limits if x.sense in kinds], [flip[x.sense] * x.amount for x in p.limits if x.sense in kinds])
    (ub, b), (eq, be) = A((L, G), {L: 1, G: -1}), A((E,), {E: 1})
    got = linprog([sign * d.worth for d in p.decisions], A_ub=ub or None, b_ub=b or None, A_eq=eq or None, b_eq=be or None, bounds=[(d.low, d.high) for d in p.decisions], integrality=[int(d.kind != op.NUMBER) for d in p.decisions], method="highs")
    assert s.solved and s.total == pytest.approx(sign * got.fun) and s.limits.Bottleneck.any() and not oc.doubts(p)
    assert len(oc.has(p)) == 7


def test_several_best_plans_are_told():
    s = op.solve(model(op.MAX, {"x": 3, "y": 2}, ("a", {"x": 3, "y": 2}, L, 18), ("b", {"x": 1}, L, 4), ("c", {"y": 1}, L, 6)))
    other = op.another(s)
    assert other is not None and 3 * other.x + 2 * other.y == pytest.approx(18) and not np.allclose(other, s.plan)
    assert "equally good" in op.notes(s)[0]
    assert op.another(op.solve(KNOWN["two products in three plants"][0])) is None


def test_limits_that_never_matter():
    p = KNOWN["two products in three plants"][0]
    assert op.idle(p) == []
    more = op.Problem(p.goal, p.decisions, (*p.limits, op.Limit("far", {"x": 1, "y": 1}, L, 100), op.Limit("low", {"x": 1}, G, 0)))
    assert op.idle(more) == ["far", "low"] and "far, low can never" in op.notes(op.solve(more))[0]
    twice = op.Problem(p.goal, p.decisions, (*p.limits, op.Limit("b again", {"y": 2}, L, 12)))
    assert len(op.idle(twice)) == 1                       # one of the two is still needed


def test_which_number_matters_most():
    s = op.solve(KNOWN["two products in three plants"][0])
    t = op.weigh(s).set_index("Number")
    assert t.loc["Worth of y", "Higher"] == pytest.approx(3) and t.loc["c", "Lower"] == pytest.approx(-1.8) and t.loc["a", "Swing"] == pytest.approx(0)
    assert t.Swing.is_monotonic_decreasing


def test_likely_mistakes_are_pointed_out():
    p = model(op.MAX, {"x": 3, "free": 1}, ("hours", {"x": 1}, L, 4), ("mixed", {"x": 0.001, "free": 0}, L, 4), ("units", {"x": 0.001, "free": 60}, L, 4), ("empty", {}, L, 1))
    found = " ".join(oc.doubts(p))
    assert "units has both" in found and "empty is not used" in found
    assert "Nothing stops free" in " ".join(oc.doubts(model(op.MAX, {"free": 1, "x": 1}, ("hours", {"x": 1}, L, 4))))


@pytest.mark.parametrize("name", ol.STARTS)
def test_the_models_to_start_from_show_what_they_say(name):
    p = ol.STARTS[name]()
    s = op.solve(p)
    assert s.status == {"A limit is missing": op.UNLIMITED, "No plan is possible": op.IMPOSSIBLE}.get(name, op.BEST)
    said = " ".join(op.notes(s))
    assert ("equally good" in said) == (name == "Several plans are equally good") and ("Room in the store can never" in said) == (name == "A limit that never matters")


def test_the_mathematics_follows_the_model():
    p = ol.workshop(saw=7)
    assert r"300\,x + 500\,y" in ol.as_math(p) and r"x \le 7" in ol.as_math(p) and "s_{3} = 18" in ol.standard(p)
    w = op.solve(p).limits["Worth of one more"]
    assert r"w_{1} + 3\,w_{3} \ge 300" in ol.dual(p) and w @ [7, 12, 18] == pytest.approx(op.solve(p).total)
    odd = model(op.MIN, {"a_b": 1, "50% & more": (2, 1, 3)}, ("{x}$", {"a_b": -1}, E, 1000))
    assert r"a\_b" in ol.as_math(odd) and r"\%" in ol.as_math(odd) and r"\$" in ol.as_math(odd) and "{x}" not in ol.as_math(odd) and "1{,}000" in ol.standard(odd)
