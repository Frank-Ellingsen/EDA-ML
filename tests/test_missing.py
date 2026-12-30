"""Delete, impute or leave empty: the advice follows the values, whatever the columns are called."""
import numpy as np
import pandas as pd
import pytest

from src import missing as m
from src.glossary import find

N = 400
R = np.random.default_rng(4)


def base():
    r = np.random.default_rng(4)
    return pd.DataFrame({"q1": r.normal(50, 5, N), "q2": r.lognormal(3, 1, N), "q3": r.choice(["æ", "ø", "å"], N), "q4": r.choice(["yes", "no"], N, p=[0.95, 0.05])})


def hole(df, c, rows):
    df.loc[df.index[rows], c] = np.nan if pd.api.types.is_numeric_dtype(df[c]) else None
    return df


def of(df, c):
    return m.advise(df).set_index("Column").loc[c]


def spread(share):
    return R.choice(N, int(N * share), replace=False)


def test_nothing_missing():
    assert m.advise(base()).empty and "no missing values" in m.summary(base(), m.advise(base()))


def test_few_and_random_are_deleted():
    d = hole(base(), "q1", spread(0.02))
    assert of(d, "q1").Recommendation == m.DELETE and m.rows_deleted(d, m.advise(d)) == 8


@pytest.mark.parametrize("c, how", [("q1", "Mean"), ("q2", "Median"), ("q3", "Unknown"), ("q4", "Most common value: yes")])
def test_many_are_imputed_in_a_way_that_fits(c, how):
    a = of(hole(base(), c, spread(0.2)), c)
    assert a.Recommendation == m.IMPUTE and how in a.How and "20%" in a.Why


def test_few_in_many_columns_do_not_delete_too_much():
    d = pd.DataFrame({f"v{i}": np.random.default_rng(i).normal(5, 1, N) for i in range(8)})
    for i in range(8):
        hole(d, f"v{i}", range(i * 16, i * 16 + 16))
    a = m.advise(d)
    assert {m.DELETE, m.IMPUTE} == set(a.Recommendation) and m.rows_deleted(d, a) <= m.MOST_LOST * N


def test_a_level_that_differs_between_groups_is_filled_within_the_group():
    d = base()
    d["q1"] += d.q3.map({"æ": 0, "ø": 100, "å": 300})
    assert of(hole(d, "q1", spread(0.2)), "q1").How == "Median within each q3"


def test_values_not_reported_yet_are_left_alone():
    d = pd.DataFrame({"t": pd.date_range("2026-01-31", periods=12, freq="M"), "a": np.arange(12.0) * 7 + 3, "b": [*(np.arange(5.0) * 9 + 1), *[np.nan] * 7]})
    a = of(d, "b")
    assert a.Recommendation == m.LEAVE and "31 May 2026" in a.Why


def test_a_gap_in_a_series_is_interpolated():
    d = pd.DataFrame({"t": pd.date_range("2025-01-01", periods=N), "a": np.sin(np.arange(N) / 20)})
    assert of(hole(d, "a", spread(0.1)), "a").How == "Interpolate along t"


def test_age_is_not_interpolated_between_strangers():
    d = base().assign(t=pd.date_range("2025-01-01", periods=N))
    assert "Interpolate" not in of(hole(d, "q1", spread(0.2)), "q1").How


def test_whole_numbers_are_filled_with_whole_numbers():
    assert m._fill(pd.DataFrame({"a": [20, 25, 34, 40, None]}), "a", [])[0] == "Median: 30"


def test_a_whole_group_without_values_is_not_deleted():
    d = base()
    d.loc[d.q3 == "ø", "q1"] = np.nan
    a = of(d, "q1")
    assert a.Recommendation == m.LEAVE and "q3 is ø" in a.Why


def test_missing_more_often_in_one_group_is_imputed_although_few():
    d = base()
    d["q3"] = ["æ"] * 380 + ["ø"] * 20
    a = of(hole(d, "q1", range(384, 396)), "q1")
    assert a.Missing == 12 and a.Recommendation == m.IMPUTE and "q3 is ø" in a.Why


def test_empty_columns_ids_dates_and_blank_rows():
    d = base().assign(none=None, id=[f"x{i}" for i in range(N)], when=pd.date_range("2025-01-01", periods=N))
    hole(d, "q2", spread(0.7)), hole(d, "id", spread(0.02)), hole(d, "when", spread(0.2))
    a = m.advise(d).set_index("Column").Recommendation
    assert a["none"] == m.COLUMN and a["q2"] == m.COLUMN and a["id"] == m.DELETE and a["when"] == m.LEAVE
    d = base()
    d.loc[[3, 9], :] = None
    assert m.mostly_empty(d).sum() == 2 and m.advise(d).empty and "2 rows are mostly empty" in m.summary(d, m.advise(d))


def test_small_strange_tables_do_not_crash():
    for d in (pd.DataFrame(), pd.DataFrame({"a": []}), pd.DataFrame({"a": [None]}), pd.DataFrame({"a": [1, None]}), pd.DataFrame({"a": [None, "x"], "b": [True, None]}),
              pd.DataFrame({"a": pd.Categorical(["x", None, "y"]), "b": [np.nan, np.inf, 1]})):
        m.summary(d, m.advise(d))


def test_the_question_is_recognised():
    for q in ("Should I impute or delete the missing values?", "What should I do with empty fields?", "Hva bør jeg gjøre med manglende verdier?", "Skal jeg slette tomme rader?"):
        assert m.is_asked(q)
    for q in ("How many missing values are there?", "What is imputation?", "What should I sell more of?"):
        assert not m.is_asked(q)
    assert "Imputation" in find("What is imputation?")


def test_the_page_and_the_assistant_say_the_same(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src import assistant as ai
    monkeypatch.setattr(ai, "models", lambda: [])

    def draw():
        import streamlit as st
        from src.ui import assistant_page, quality_page
        quality_page.render_missing(st.session_state["df"])
        assistant_page.render(st.session_state["df"], "f.csv")
    at = AppTest.from_function(draw, default_timeout=60)
    at.session_state["df"] = hole(hole(base(), "q1", spread(0.2)), "q3", spread(0.02))
    at.run()
    assert not at.exception and list(at.dataframe[0].value.Recommendation) == [m.IMPUTE, m.DELETE]
    at.chat_input[0].set_value("Should I impute or delete the missing values?").run()
    said = " ".join(x.value for x in at.markdown)
    assert not at.exception and "**q1** (80 missing, 20.0%): **impute**. Mean" in said and "**q3**" in said
    at.chat_input[0].set_value("Should I delete the missing values in q3?").run()
    assert "**q1**" not in at.session_state["ai_log"][-1]["answer"]
