import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ui import stats_page as sp

R = np.random.default_rng(3)
N = 240
MIXED = pd.DataFrame({"k1": R.lognormal(3, 1, N), "k2": R.normal(50, 9, N), "k3": R.choice(["æ", "ø", "å"], N), "k4": R.integers(0, 2, N),
                      "k5": pd.date_range("2025-01-01", periods=N), "k6": [f"id{i}" for i in range(N)], "k7": R.choice([True, False], N)})
MIXED["k8"] = MIXED.k2 + R.normal(1, 2, N)
MIXED.loc[::9, "k2"] = np.nan
FRAMES = {"mixed": MIXED, "numbers": MIXED[["k1"]], "text": MIXED[["k3", "k6"]], "tiny": MIXED.head(4), "constant": pd.DataFrame({"a": [1] * 20, "b": ["x"] * 20})}
TABS = ["1 · Describe", "2 · Probability", "3 · Samples and means", "4 · Interval and test", "5 · How many rows?", "6 · Regression"]


def page(df, tab):
    def draw():
        import streamlit as st
        from src.ui import stats_page
        stats_page.render(st.session_state["df"], "d")
    at = AppTest.from_function(draw, default_timeout=60)
    at.session_state["df"] = df
    at.session_state["part9_tab"] = tab
    return ok(at.run())


def ok(at):
    assert not at.exception, at.exception
    for kind in ("metric", "selectbox", "slider", "number_input", "select_slider", "radio", "multiselect"):
        assert all(w.proto.help for w in at.get(kind))
    return at


@pytest.mark.parametrize("name", FRAMES)
@pytest.mark.parametrize("tab", TABS)
def test_every_step_opens_on_any_data(name, tab):
    page(FRAMES[name], tab)


@pytest.mark.parametrize("ask", list(sp.METHOD))
def test_every_question(ask):
    at = page(MIXED, TABS[3])
    ok(at.selectbox(key="stat_t_ask").set_value(ask).run())
    assert any("The null hypothesis" in m.value for m in [*at.success, *at.info]) and any(m.label == "p-value" for m in at.metric)
    if ask not in (sp.MANY, sp.LINK):
        ok(at.selectbox(key="stat_t_tail").set_value("Greater than").run())
        assert any("over" in m.value or "to 100" in m.value for m in at.metric if "confidence interval" in m.label)


def test_the_paired_columns_are_suggested():
    at = page(MIXED, TABS[3])
    at.selectbox(key="stat_t_ask").set_value(sp.PAIR).run()
    a = at.selectbox(key="stat_t_pa").value
    assert {a, at.selectbox(key=f"stat_t_pb_{a}").value} == {"k2", "k8"}


def test_describe_compares_groups_and_plan_covers_every_goal():
    at = page(MIXED, TABS[0])
    at.selectbox(key="stat_d_col").set_value("k3").run()
    ok(at.selectbox(key="stat_d_col").set_value("k2").run())
    ok(at.selectbox(key="stat_d_by").set_value("k3").run())
    at = page(MIXED, TABS[4])
    for goal in at.radio(key="stat_p_goal").options:
        ok(at.radio(key="stat_p_goal").set_value(goal).run())
        assert any("Rows you need" in m.label for m in at.metric)


def test_regression_with_categories_and_a_value_outside_the_data():
    at = page(MIXED, TABS[5])
    y = at.selectbox(key="stat_r_y").value
    x = "k2" if y != "k2" else "k8"
    ok(at.multiselect(key=f"stat_r_x_{y}").set_value([x, "k3", "k7"]).run())
    ok(at.number_input(key=f"stat_r_v_{x}").set_value(9999.0).run())
    assert any("outside" in w.value for w in at.warning)
