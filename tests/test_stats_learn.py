"""Typed numbers give the same answers as the rows, the steps are right, and the Excel formulas say the same as the app."""
import io

import numpy as np
import openpyxl
import pandas as pd
import pytest
from scipy import stats

from src import stats_learn as sl
from src import stats_tests as t


def rows(n=60, mean=10.0, seed=1):
    return pd.Series(np.random.default_rng(seed).normal(mean, 2, n))


@pytest.mark.parametrize("tail", ["two", "greater", "less"])
def test_typed_numbers_give_the_same_as_the_rows(tail):
    a, b = rows(), rows(45, 11, 2)
    for one, two in ((t.mean_test(a, 9.5, tail), sl.mean_from(a.mean(), a.std(), len(a), 9.5, tail)), (t.two_means(a, b, tail=tail), sl.two_means_from(a.mean(), a.std(), len(a), b.mean(), b.std(), len(b), tail=tail))):
        assert np.allclose([one.stat, one.p, one.effect[1]], [two.stat, two.p, two.effect[1]]) and np.allclose([one.low, one.high], [two.low, two.high])


def test_impossible_numbers_give_a_message():
    for call in (lambda: sl.mean_from(1, 0, 10), lambda: sl.mean_from(1, 1, 1), lambda: sl.two_means_from(1, 1, 5, 1, -1, 5)):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("tail", ["two", "greater", "less"])
def test_the_critical_value_agrees_with_the_p_value(tail):
    for mean in (8.9, 9.6, 10.0, 10.4, 11.1):
        r = sl.mean_from(mean, 2, 40, 10, tail)
        edge = sl.critical(r)
        assert r.found == {"two": abs(r.stat) > edge, "greater": r.stat > edge, "less": r.stat < -edge}[tail]


@pytest.mark.parametrize("tail,move", [("two", 1.0), ("greater", 1.0), ("less", -1.0)])
def test_the_chance_of_missing_a_difference_is_what_happens(tail, move):
    r = sl.mean_from(0, 2, 25, 0, tail)
    draws = np.random.default_rng(0).normal(move, 2, (20_000, 25))
    value = draws.mean(axis=1) / (draws.std(axis=1, ddof=1) / 5)
    found = {"two": abs(value) > sl.critical(r), "greater": value > sl.critical(r), "less": value < -sl.critical(r)}[tail].mean()
    assert abs(sl.missed(r, 1.0) - (1 - found)) < 0.015
    z = t.share_test(55, 100, 0.5, tail)
    assert 0 < sl.missed(z, 0.2) < sl.missed(z, 0.05) < 1


def test_about_95_of_100_intervals_hit():
    got = sl.coverage(rows(500), 40, 0.95, 2000)
    assert abs(got.Hit.mean() - 0.95) < 0.02 and sl.coverage(rows(500), 40, 0.8, 2000).Hit.mean() < 0.85
    with pytest.raises(ValueError):
        sl.coverage(pd.Series([1.0, 1, 1, 1]), 5)


def test_the_steps_end_with_the_right_conclusion():
    r = sl.mean_from(12, 2, 40, 10)
    said = dict(sl.steps(r, "The mean is 10", str))
    assert len(said) == 7 and "rejected" in said["7. Conclusion"] and f"{r.stat:.3f}" in said["4. Test value"]


def test_the_workbook_has_formulas_and_their_values():
    s = pd.Series([*rows(50), None], name="any name")
    got = sl.column_formulas(s, 8, 12)
    data = sl.workbook(got, {"any name": s})
    ws, shown = openpyxl.load_workbook(io.BytesIO(data))["Statistics"], openpyxl.load_workbook(io.BytesIO(data), data_only=True)["Statistics"]
    assert ws["A1"].value == "any name" and ws["A51"].value is not None and ws["A52"].value is None
    for i, (what, formula, value) in enumerate(got, 2):
        assert ws.cell(i, 3).value == what and ws.cell(i, 4).value.replace("_xlfn.", "") == formula and np.isclose(shown.cell(i, 4).value, value)
    assert dict((w, v) for w, _, v in got)["Mean"] == pytest.approx(s.mean())
    line = dict((w, v) for w, _, v in sl.line_formulas(pd.Series([1.0, 2, 3, 4]), pd.Series([2.0, 4, 6, 9])))
    assert line["Slope"] == pytest.approx(2.3) and line["Prediction at the mean of x"] == pytest.approx(5.25)


def _open(monkeypatch, tmp_path, tab):
    from test_app import open_app
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Statistics")
    at.session_state["part9_tab"] = tab
    at.run()
    assert not at.exception, at.exception[0].message if at.exception else ""
    return at


def test_the_calculator_page(monkeypatch, tmp_path):
    from src.ui import stats_learn_page as page
    at = _open(monkeypatch, tmp_path, "7 · Calculator")
    for what in (page.MEAN, page.PAIRED, page.MEANS, page.SHARE, page.SHARES):
        at.selectbox(key="stat_k_what").set_value(what).run()
        assert not at.exception and any("null hypothesis" in x.value for x in [*at.success, *at.info]), what
    at.number_input(key="stat_k_hits_A").set_value(900).run()
    assert not at.exception and any("more hits than rows" in x.value for x in at.info)


@pytest.mark.parametrize("tab,text", [("1 · Describe", "STDEV.S"), ("2 · Probability", "NORM.DIST"), ("4 · Interval and test", "T.DIST"), ("6 · Regression", "SLOPE")])
def test_the_excel_formulas_are_on_the_tabs(monkeypatch, tmp_path, tab, text):
    at = _open(monkeypatch, tmp_path, tab)
    assert any("Formula" in d.value and d.value.Formula.str.contains(text, regex=False).any() for d in at.dataframe)


def test_the_samples_tab_shows_the_intervals(monkeypatch, tmp_path):
    assert any("confidence level mean" in m.value for m in _open(monkeypatch, tmp_path, "3 · Samples and means").markdown)
