"""Uncertain numbers in a linear model, and the choice of engine."""
import numpy as np
import pandas as pd
import pytest

from src import optimize as op
from src import optimize_cases as oc
from src import optimize_lessons as ol
from src import optimize_uncertain as un

TABLE = pd.DataFrame({"Number": ["Paint hours", "Worth of Chairs"], "Shape": [un.EVEN, un.TRIANGLE], "Low (%)": [-20, -10], "High (%)": [20, 10]})


def test_the_chance_to_break_a_limit_is_right():
    p = ol.workshop()
    s = op.solve(p)
    f = un.futures(p, s.plan, un.shapes(p, TABLE))
    b = f.broken.set_index("Limit")["Chance to break"]
    assert b["Paint hours"] == pytest.approx(0.5, abs=0.03) and b["Lathe hours"] == 0 and f.any == b["Paint hours"]
    assert f.totals.mean() == pytest.approx(s.total, rel=0.01) and f.totals.std() > 0


@pytest.mark.parametrize("sure", [0.8, 0.95])
def test_the_safe_plan_is_as_safe_as_asked(sure):
    p = ol.workshop()
    u = un.shapes(p, TABLE)
    s = op.solve(un.safe(p, u, sure))
    assert un.futures(p, s.plan, u).any == pytest.approx(1 - sure, abs=0.02)
    need = oc.energy()
    u = un.shapes(need, pd.DataFrame({"Number": ["Demand (MWh)"], "Shape": [un.BELL], "Low (%)": [-10], "High (%)": [10]}))
    s = op.solve(un.safe(need, u, sure))
    assert un.futures(need, s.plan, u).any == pytest.approx(1 - sure, abs=0.02)


def test_more_safety_never_gives_a_better_total():
    t = un.prices_of_safety(ol.workshop(), un.shapes(ol.workshop(), TABLE)).Total
    assert t.is_monotonic_decreasing and t.iloc[-1] < t.iloc[0]


def test_wrong_rows_are_told():
    p = ol.workshop()
    assert un.shapes(p, pd.DataFrame({"Number": ["gone", None], "Shape": [None] * 2, "Low (%)": [-1, None], "High (%)": [1, None]})) == {}
    for low, high, said in ((5, 10, "low must be 0"), (None, 10, "lacks how far")):
        with pytest.raises(ValueError, match=said):
            un.shapes(p, pd.DataFrame({"Number": ["Paint hours"], "Shape": [None], "Low (%)": [low], "High (%)": [high]}))
    with pytest.raises(ValueError, match="twice"):
        un.shapes(p, pd.concat([TABLE, TABLE]))


@pytest.mark.parametrize("name", [n for n in oc.CASES if n != "Workforce scheduling"])
def test_the_engines_agree(name):
    p = oc.CASES[name].make()
    totals = [op.solve(p, engine=e).total for e in op.ENGINES]
    with pytest.raises(KeyError):
        op.solve(p, engine="gone")                       # the choice reaches the solver
    assert totals == pytest.approx([totals[0]] * 3)
