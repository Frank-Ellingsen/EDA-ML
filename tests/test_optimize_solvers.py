import pandas as pd
import pytest

from src import optimize as op
from src import optimize_lessons as ol
from src import optimize_solvers as so


@pytest.mark.parametrize("hours", [(4, 12, 18), (10, 12, 18), (2, 24, 30), (6, 4, 36)])
def test_both_ways_end_in_the_best_corner(hours):
    p = ol.workshop(*hours)
    best = op.solve(p)
    edge, inner = so.along_the_edge(p), so.through_the_middle(p, 9)
    assert edge.Margin.iloc[-1] == pytest.approx(best.total) and edge.Margin.is_monotonic_increasing and edge.iloc[0, :2].sum() == 0
    assert inner.Margin.iloc[-1] == pytest.approx(best.total, rel=0.01) and inner.Margin.is_monotonic_increasing


def test_branches_find_the_best_whole_plan():
    p = ol.rounding()
    t = so.branches(p)
    assert t[t["What happened"].str.startswith("Whole")].Total.max() == pytest.approx(op.solve(p).total)
    assert pd.isna(t.From[0]) and set(t.From.dropna()) <= set(t.Node) and so.as_graph(t).count("->") == len(t) - 1
    yes = op.Problem(op.MAX, tuple(op.Decision(n, v, 0, 1, op.YES_NO) for n, v in (("a", 9), ("b", 8), ("c", 7))), (op.Limit("m", {"a": 5, "b": 4, "c": 4}, op.AT_MOST, 8),))
    t = so.branches(yes)
    assert t[t["What happened"].str.startswith("Whole")].Total.max() == 15
