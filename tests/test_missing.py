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


def follow(d, only=None, blank=False):
    a = m.advise(d)
    return m.carry_out(d, tuple((r.Column, r.Recommendation, r.How) for r in a.itertuples() if only is None or r.Column in only), blank)


def test_each_way_to_fill_in_gives_the_value_in_the_advice():
    d = hole(hole(hole(hole(base(), "q1", range(80)), "q2", range(80, 160)), "q3", range(160, 240)), "q4", range(240, 320))
    kept = d.copy(deep=True)
    out, done = follow(d)
    pd.testing.assert_frame_equal(d, kept)                       # the table that came in is not changed
    assert len(out) == N and not out.isna().any().any() and done == {"rows": 0, "filled": 320, "dropped": []}
    gap = d.isna()
    assert out.q1[gap.q1].to_numpy() == pytest.approx(d.q1.mean()) and out.q2[gap.q2].to_numpy() == pytest.approx(d.q2.median())
    assert set(out.q3[gap.q3]) == {"Unknown"} and set(out.q4[gap.q4]) == {"yes"}
    for c in d:                                                  # values that were there stay as they were
        assert (out[c][~gap[c]] == d[c][~gap[c]]).all()


def test_fill_within_groups_and_along_dates():
    d = base()
    d["q1"] += d.q3.map({"æ": 0, "ø": 100, "å": 300})
    out, _ = follow(hole(d, "q1", spread(0.2)))
    gap = d.q1.isna()
    assert (out.q1[gap] == d.groupby("q3").q1.transform("median")[gap]).all()
    line = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=N), "a": np.arange(N) * 2.5}).sample(frac=1, random_state=1).reset_index(drop=True)
    want = line.a.copy()
    line.loc[(want > 100) & (want < 300), "a"] = np.nan
    out, done = follow(line)
    assert done["filled"] > 0 and out.a.to_numpy() == pytest.approx(want.to_numpy())


def test_rows_and_columns_are_deleted_only_when_ticked():
    d = hole(hole(base(), "q1", spread(0.02)), "q2", spread(0.7))
    out, done = follow(d)
    assert "q2" not in out and len(out) == N - 8 == len(d) - m.rows_deleted(d, m.advise(d)) and list(out.index) == list(range(N - 8)) and done["dropped"] == ["q2"]
    out, done = follow(d, only=["q1"])
    assert "q2" in out and out.q2.isna().any() and done == {"rows": 8, "filled": 0, "dropped": []}
    assert m.carry_out(d)[0].equals(d)
    assert m.carry_out(d, (("q1", m.IMPUTE, "Mean: 1"),))[0].equals(d)       # not what the advice says now, so it is left alone


def test_mostly_empty_rows_are_left_alone_until_ticked():
    d = hole(base(), "q1", spread(0.2))
    d.loc[[3, 9], :] = None
    out, _ = follow(d)
    assert len(out) == N and out.loc[[3, 9]].isna().all().all() and out.q1.isna().sum() == 2
    out, done = follow(d, blank=True)
    assert len(out) == N - 2 and done["rows"] == 2 and not out.isna().any().any()


@pytest.mark.parametrize("dtype", ["Int64", "category", "boolean", "float"])
def test_types_survive_or_become_text(dtype):
    values = {"Int64": list(range(20)) * 20, "category": list("abcd") * 100, "boolean": [True, False] * 200, "float": [0.0, 1.0] * 200}[dtype]
    d = pd.DataFrame({"x": pd.Series(values, dtype=dtype), "y": np.random.default_rng(1).normal(0, 1, N)})
    d.loc[spread(0.2), "x"] = None
    out, _ = follow(d)
    assert not out.x.isna().any()
    if dtype in ("Int64", "category"):
        assert str(out.x.dtype) == dtype
    else:
        assert set(out.x) == ({"True", "False", "Unknown"} if dtype == "boolean" else {"0", "1", "Unknown"})


def test_strange_tables_are_never_emptied():
    for d in (pd.DataFrame(), pd.DataFrame({"a": []}), pd.DataFrame({"a": [None]}), pd.DataFrame({"a": [1, None]}), pd.DataFrame({"a": [None, "x"], "b": [True, None]}),
              pd.DataFrame({"a": pd.Categorical(["x", None, "y"]), "b": [np.nan, np.inf, 1]}), pd.DataFrame({"a": [np.inf, 1, 2, 3, None, 5]})):
        out, _ = follow(d, blank=True)
        assert out.shape[1] or not d.shape[1]


def test_the_boxes_carry_out_the_advice_and_undo_it():
    from streamlit.testing.v1 import AppTest

    def draw():
        import streamlit as st
        from src.ui import prepare_page, quality_page
        df = st.session_state["df"]
        out = prepare_page.prepared(df, "f.csv", st.sidebar)
        quality_page.render_missing(prepare_page.typed(df, "f.csv"), "f.csv")
        prepare_page.render(df, out, "f.csv")
        st.session_state["shape"] = (*out.shape, int(out.isna().sum().sum()))
    at = AppTest.from_function(draw, default_timeout=60)
    at.session_state["df"] = hole(hole(base(), "q1", spread(0.2)), "q2", spread(0.7)).rename(columns={"q1": "*a_[b]*"})
    at.run()
    assert not at.exception and at.session_state["shape"] == (N, 4, 360) and [c.value for c in at.checkbox] == [False] * 3
    at.checkbox[0].check().run()
    assert not at.exception and at.session_state["shape"] == (N, 3, 0) and all(c.value for c in at.checkbox)
    assert "80 values filled in, 1 column deleted" in at.success[0].value and len(at.sidebar.caption) == 1
    drop = next(c for c in at.checkbox if "delete the column" in c.label)
    drop.uncheck().run()
    assert not at.exception and at.session_state["shape"] == (N, 4, 280) and not at.checkbox[0].value
    next(c for c in at.checkbox if "fill in" in c.label).uncheck().run()
    assert at.session_state["shape"] == (N, 4, 360) and not at.success


def test_types_and_groups_count_the_rows_that_are_left():
    from streamlit.testing.v1 import AppTest

    def draw():
        import streamlit as st
        from src.ui import prepare_page
        df = st.session_state["df"]
        prepare_page.render(df, prepare_page.prepared(df, "f.csv", st.sidebar), "f.csv")
    d = pd.DataFrame({"who": [f"p{i % 100}" for i in range(N)], "rare": ["x"] * 3 + ["y"] * 197 + ["z"] * 200, "n": np.random.default_rng(2).normal(5, 1, N)})
    d.loc[:4, "n"] = np.nan                                      # every row with "x" goes
    a = m.advise(d).iloc[0]
    assert a.Recommendation == m.DELETE
    at = AppTest.from_function(draw, default_timeout=60)
    at.session_state["df"] = d
    at.session_state["prepared"] = {"f.csv": {"best": True, "types": {}, "groups": [], "missing": [(a.Column, a.Recommendation, a.How)], "blank": False}}
    at.run()
    assert not at.exception and "5 rows deleted. The table has 395 rows now (400 in the file)" in at.info[0].value
    next(b for b in at.selectbox if b.label == "Column").set_value("who").run()
    assert not at.exception and "All 100 categories in who" in at.warning[0].value       # a person with one row less is still there
    assert not any(b.label == "Column" and "rare" in b.options for b in at.selectbox)       # x is gone, and two values are nothing to group
