"""Types follow the values, no value is lost on the way, and rare categories can be gathered under any name."""
import numpy as np
import pandas as pd
import pytest

from src import prepare as pr
from src.data_pipeline import run_sql
from test_app import clean, open_app

N = 200
R = np.random.default_rng(2)
DF = pd.DataFrame({"z1": R.choice(["å", "b", "c"], N), "z2": [f"note number {i}" for i in range(N)], "z3": np.arange(N) * 2.0, "z4": R.normal(size=N),
                   "z5": np.where(np.arange(N) % 9, 4.0, np.nan), "z6": ["True", "False"] * (N // 2), "z7": R.permutation(np.arange(70_000, 70_000 + N)), "z8": pd.date_range("2025-01-01", periods=N)})


def test_the_best_type_follows_the_values():
    t = pr.best(DF).set_index("Column")
    assert t.Best.to_dict() == {"z1": pr.CATEGORY, "z2": pr.TEXT, "z3": pr.WHOLE, "z4": pr.DECIMAL, "z5": pr.DECIMAL, "z6": pr.YESNO, "z7": pr.WHOLE, "z8": pr.DATE}
    assert "Choose Text" in t.Why["z7"] and "missing" in t.Why["z5"]


def test_applying_changes_types_and_no_values():
    before = DF.copy(deep=True)
    out = pr.apply(DF)
    pd.testing.assert_frame_equal(DF, before)
    assert isinstance(out.z1.dtype, pd.CategoricalDtype) and out.z6.dtype == bool and out.z3.dtype == "int64" and out.z4.dtype == "float64"
    for c in DF:
        assert out[c].isna().equals(DF[c].isna()) and (out[c].dropna().astype(object).astype(str) == DF[c].dropna().astype(out[c].dtype if c == "z3" else object).astype(str)).all()
    assert out.memory_usage(deep=True).sum() < DF.memory_usage(deep=True).sum()
    assert pr.apply(DF, use_best=False).dtypes.equals(DF.dtypes)


def test_numbers_are_not_squeezed_into_types_that_overflow():
    d = pr.apply(pd.DataFrame({"a": [120, 100] * 20, "b": [16_777_217.25, 0.1] * 20}))
    assert (d.a + d.a).max() == 240 and d.b.max() == 16_777_217.25


@pytest.mark.parametrize("values, to, why", [(["1", "x"], pr.WHOLE, "not numbers"), ([1.5, 2.0], pr.WHOLE, "decimals"), ([1.0, None], pr.WHOLE, "missing"), (["yes", "maybe"], pr.YESNO, "cannot be read"),
                                             (["2025-01-01", "soon"], pr.DATE, "cannot be read"), ([1.2, 7.7], pr.DATE, "dates"), (["ja", None], pr.YESNO, "missing")])
def test_a_change_that_loses_values_is_refused(values, to, why):
    with pytest.raises(ValueError, match=why):
        pr.convert(pd.Series(values), to)
    d = pd.DataFrame({"a": values})
    assert pr.apply(d, False, (("a", to),)).a.equals(d.a)


def test_changes_the_user_can_make():
    assert pr.convert(pd.Series([10.0, 20.0, None]), pr.TEXT).tolist()[:2] == ["10", "20"] and pr.convert(pd.Series([10.0, None]), pr.TEXT).isna().tolist() == [False, True]
    assert pr.convert(pd.Series(["1 234,50", "2,00"]), pr.DECIMAL).tolist() == [1234.5, 2.0]
    assert pr.convert(pd.Series(["Ja", "nei"]), pr.YESNO).tolist() == [True, False]
    assert pr.convert(pd.Series(["31.12.2025", "01.02.2026"]), pr.DATE)[1] == pd.Timestamp("2026-02-01")
    assert pr.convert(pr.convert(pd.Series(["a", None]), pr.CATEGORY), pr.TEXT).tolist()[0] == "a"


@pytest.mark.parametrize("dtype", [object, "category"])
def test_rare_categories_get_one_name(dtype):
    s = pd.Series(["a"] * 60 + ["b"] * 30 + ["c"] * 3 + ["d"] * 2 + [None] * 5, dtype=dtype)
    assert pr.rare(s, 0.05) == ["c", "d"]
    out = pr.group(s, ["c", "d"], "Småkunder")
    assert out.value_counts().to_dict() == {"a": 60, "b": 30, "Småkunder": 5} and out.isna().sum() == 5 and pr.kind(out) == pr.kind(s)
    assert pr.group(s, ["c"], "a").value_counts()["a"] == 63            # into a category that exists


def test_groups_are_carried_out_in_order_and_old_choices_are_harmless():
    d = pd.DataFrame({"a": ["x", "y", "z", "w"] * 10})
    out = pr.apply(d, True, (("gone", pr.TEXT),), (("a", ("x", "y"), "P"), ("a", ("P", "z"), "Q"), ("gone", ("x",), "Q")))
    assert set(out.a) == {"Q", "w"}


def test_strange_tables():
    for d in (pd.DataFrame(), pd.DataFrame({"a": []}), pd.DataFrame({"a": [None, None]}), pd.DataFrame({"a": [np.inf, 1.0]}), pd.DataFrame({"a": ["x"] * 30})):
        assert len(pr.apply(d)) == len(d)


def test_sql_treats_categories_as_text():
    d = pr.apply(pd.DataFrame({"a": ["x", "y"] * 20}))
    assert run_sql(d, "SELECT COUNT(*) AS n FROM df_clean WHERE a = 'not there' OR a || '!' = 'x!'").n[0] == 20


def test_the_tab_changes_the_whole_app(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Data quality")
    at.session_state["part1_tab"] = "5️⃣ Types & Groups"
    at = clean(at.run())
    path = next(iter(at.session_state["prepared"]))
    column = at.selectbox(key=f"prepare_group_{path}").value
    values = next(m for m in at.multiselect if m.key.startswith("prepare_values_"))
    chosen = values.options[-2:]
    values.set_value(chosen).run()
    at.text_input(key=f"prepare_name_{path}").set_value("My group").run()
    at = clean(at.button(key="btn_prepare_group").click().run())
    assert any("My group" in s.value for s in at.success)
    at.session_state["part1_tab"] = "1️⃣ Preliminary Data QA"
    at = clean(at.run())
    shown = [t.value for t in at.dataframe if list(t.value.columns) == ["Column", "Value", "Rows", "Share"]][0]
    mine = shown[shown.Column == column].Value.tolist()
    assert "My group" in mine and not set(chosen) & set(mine)
    at.session_state["part1_tab"] = "5️⃣ Types & Groups"
    at = clean(at.run())
    at = clean(at.button(key="btn_prepare_remove_0").click().run())
    assert at.session_state["prepared"][path]["groups"] == []
    number = next(c for c in at.selectbox(key=f"prepare_column_{path}").options if c == "Budget")
    at.selectbox(key=f"prepare_column_{path}").set_value(number).run()
    at.selectbox(key=f"prepare_to_{path}").set_value(pr.DATE).run()
    at = clean(at.button(key="btn_prepare_type").click().run())
    assert any("was not changed" in w.value for w in at.warning)


@pytest.mark.parametrize("file", ["simulated_erp_oppvekst_2026.csv", "financial_test_data.csv"])
def test_the_app_understands_the_data_the_same_way_with_the_best_types(file):
    from src import assistant as ai, infer, missing, quality
    from src.data_pipeline import read_and_clean
    plain = read_and_clean(f"data/{file}")
    typed = pr.apply(plain)
    assert any(pr.kind(typed[c]) == pr.CATEGORY for c in typed)
    date = infer.date_columns(plain)[0]
    for look in (infer.date_columns, infer.measures, infer.text_columns, infer.budget_columns, infer.class_targets, quality.row_key, ai.describe,
                 lambda d: infer.line_columns(d, date), lambda d: quality.check(d).to_dict(), lambda d: missing.advise(d).to_dict(),
                 lambda d: [infer.measure_kind(d, date, c) for c in infer.measures(d)[:4]], lambda d: [infer.is_identifier(d[c], d) for c in d]):
        assert str(look(plain)) == str(look(typed))
