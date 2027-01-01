"""The visual expert: questions, files without a question, and the check of a chart. Odd column names, so names cannot decide."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import chart_finder as cf
from src import infer
from src import visual_expert as ve
from test_app import clean, open_app


@pytest.fixture(scope="module")
def data():
    r = np.random.default_rng(5)
    n = 900
    g = r.choice(["north", "south", "east", "west"], n)
    d = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=300).repeat(3), "region": g, "step": r.choice(["bad", "fair", "good"], n), "side": r.choice(["in", "out"], n),
                      "plan": r.integers(10, 90, n) * 100.0, "noise": r.normal(0, 5, n)})
    d["real"] = d["plan"] * np.where(g == "west", 1.3, 0.95) + r.normal(0, 100, n)
    return d


BUDGET = {"actual": "real", "budget": "plan"}


def ask(d, question="", budget=None, similar=None):
    return ve.suggest(d, cf.column_roles(d), budget, question, similar)


@pytest.mark.parametrize("question, purpose, first", [
    ("Which regions overspend most?", "Deviation", "Bar against a target"), ("is there a trend", "Change over time", "Line"), ("how is noise distributed", "Distribution", "Histogram"),
    ("does plan affect real", "Correlation", "Scatterplot"), ("rank the regions", "Ranking", "Ordered bar"), ("what share is each step", "Part-to-whole", "100 % stacked bar"),
    ("how do rows flow from region to step", "Flow", "Sankey"), ("compare the size of the regions", "Magnitude", "Column")])
def test_a_question_leads_to_the_right_chart(data, question, purpose, first):
    picks, avoid, found = ask(data, question, BUDGET)
    assert found[0] == purpose and picks[0].chart.name == first and avoid and 1 <= len(picks) <= 3 and all(p.why for p in picks)


def test_the_columns_come_from_the_question_then_from_the_data(data):
    pick = ask(data, "which regions overspend most?", BUDGET)[0][0]
    assert pick.columns == {"cat": "region", "num": "real", "num2": "plan"} and pick.says() == "real and plan by region"
    assert ask(data, "spread of noise by side")[0][0].columns == {"cat": "side", "num": "noise"}
    assert ve.named("sales per product category in the cities", ["ProductCategory", "City", "Sales", "Price"]) == ["Sales", "ProductCategory", "City"]


def test_every_suggestion_can_be_drawn(data):
    roles = cf.column_roles(data)
    for question in ["", *[words[0][0] for words in ve.WORDS.values()]]:
        for budget in (None, BUDGET):
            for p in ask(data, question, budget)[0]:
                assert not cf.missing_roles(p.chart, roles) and len(set(p.columns.values())) == len(p.columns)
                assert p.chart.draw(data, SimpleNamespace(**p.columns, how="sum", freq="Month")) is not None
                plt.close("all")


def test_without_a_question_the_strongest_patterns_come_first(data):
    names = [p.chart.name for p in ask(data, "", BUDGET)[0]]
    assert names[:2] == ["Bar against a target", "Line"]
    r = np.random.default_rng(1)
    g = r.choice(list("xyz"), 300)
    d = pd.DataFrame({"k": g, "q": np.where(g == "x", 90.0, 10.0) + r.normal(0, 2, 300), "w": r.normal(size=300)})
    first = ask(d)[0][0]
    assert first.chart.name == "Ordered bar" and first.columns == {"cat": "k", "num": "q"} and "explains" in first.why


def test_the_model_is_only_asked_when_no_word_is_known(data):
    asked = []
    near = lambda q: asked.append(q) or {"Distribution": 0.9, "Ranking": 0.1}
    assert ask(data, "is there a trend", similar=near)[2] == ["Change over time"] and not asked
    assert ask(data, "hvordan ligger tallene", similar=near)[2] == ["Distribution"] and asked
    picks, _, found = ask(data, "blah", similar=lambda q: {})
    assert found == [] and picks


@pytest.mark.parametrize("d", [pd.DataFrame({"a": []}), pd.DataFrame({"a": [None] * 9}), pd.DataFrame({"a": ["x", "y"] * 20}), pd.DataFrame({"a": np.arange(40) ** 1.5}), pd.DataFrame({"a": [1.0] * 30})])
def test_odd_files(d):
    for question in ("", "what is the trend", "compare"):
        picks = ask(d, question)[0]
        assert all(not cf.missing_roles(p.chart, cf.column_roles(d)) for p in picks)


def test_a_question_the_file_cannot_answer_gets_the_general_charts():
    picks, avoid, found = ask(pd.DataFrame({"a": np.arange(40) ** 1.5}), "what is the trend")
    assert found == ["Change over time"] and avoid == "" and picks[0].chart.name == "Histogram"


def test_when_nothing_is_named_the_clearest_pair_is_used():
    r = np.random.default_rng(1)
    g = r.choice(["x", "y"], 300)
    d = pd.DataFrame({"first": r.normal(size=300), "k0": r.choice(list("abc"), 300), "k": g, "q": np.where(g == "x", 90.0, 10.0) + r.normal(0, 2, 300)})
    assert ask(d, "which groups are highest")[0][0].columns == {"cat": "k", "num": "q"}


def test_a_code_that_is_both_number_and_group_is_no_problem():
    r = np.random.default_rng(1)
    d = pd.DataFrame({"code": r.choice([1100, 1200, 1300], 300), "k": r.choice(["x", "y"], 300), "q": r.normal(50, 5, 300)})
    for question in ("", "which groups are highest", "what affects code"):
        assert all(len(set(p.columns.values())) == len(p.columns) for p in ask(d, question)[0])


def chart(name):
    return next(c for c in cf.CHARTS if c.name == name)


def test_the_check_finds_the_faults(data):
    many = pd.DataFrame({"k": [f"g{i}" for i in range(30)] * 2, "v": np.r_[np.ones(59), 5000.0]})
    said = " ".join(ve.check(chart("Column"), many, {"cat": "k", "num": "v"}, "mean"))
    assert "30 groups" in said and "fewer than 5 rows" in said and "extreme values" in said
    rate = SimpleNamespace(how="mean", reason="a percentage")
    assert "should not be added up" in ve.check(chart("Column"), data, {"cat": "region", "num": "noise"}, "sum", rate)[0]
    assert "negative" in " ".join(ve.check(chart("Treemap"), data, {"cat": "region", "num": "noise"}, "sum"))
    assert "only 2 periods" in " ".join(ve.check(chart("Line"), data, {"date": "when", "num": "real"}, "sum", None, 2))
    assert ve.check(chart("Boxplot"), data, {"cat": "region", "num": "real"}, "mean") == []


def test_overspend_is_positive_and_red():
    from src import viz_style as ft
    d = pd.DataFrame({"k": ["over", "under"], "a": [120.0, 80.0], "b": [100.0, 100.0]})
    fig = cf.target_bar(d, SimpleNamespace(cat="k", num="a", num2="b", how="sum", freq="Month", versus_budget=True))
    bars = {t.get_text(): p for t, p in zip(fig.axes[0].get_yticklabels(), fig.axes[0].patches)}
    assert bars["over"].get_width() == 20 and bars["under"].get_width() == -20
    assert plt.matplotlib.colors.to_hex(bars["over"].get_facecolor()) == plt.matplotlib.colors.to_hex(ft.NEGATIVE)


def test_a_scale_keeps_its_order():
    d = pd.DataFrame({"k": ["p", "q"] * 30, "mark": [1, 2, 3, 4, 5, 5] * 10})
    assert cf._levels(d["mark"]) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="3 to 7 steps"):
        cf.diverging_stacked(d.assign(mark=1), SimpleNamespace(cat="k", cat2="mark"))


@pytest.mark.parametrize("dataset", ["financial_test_data.csv", "Social_Network_Ads.csv"])
def test_the_expert_in_the_app(monkeypatch, tmp_path, dataset):
    from src import assistant as ai
    monkeypatch.setattr(ai, "embed", lambda t: None)
    at = open_app(monkeypatch, tmp_path, dataset, "Explore data")
    at.session_state["part2_tab"] = "📐 Chart Finder"
    clean(at.run())
    for i in range(sum(str(b.key).startswith("btn_visual_") for b in at.button)):
        clean(at.button(key=f"btn_visual_{i}").click().run())
        assert at.get("image") or at.get("plotly_chart")
        assert not any("cannot be drawn" in str(x.value) for x in at.info)
    if dataset.startswith("financial"):
        clean(at.text_input(key="cf_question").set_value("Which departments overspend most?").run())
        clean(at.button(key="btn_visual_0").click().run())
        assert at.radio(key="cf_chart_Deviation").value == "Bar against a target" and at.selectbox(key="cf_cat_Bar against a target").value == "Department"
        assert at.selectbox(key="cf_num_Bar against a target").value == "Actual" and at.selectbox(key="cf_num2_Bar against a target").value == "Budget"
