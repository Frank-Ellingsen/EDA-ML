"""The pivot gives the same numbers as pandas, loses no rows, says why a choice does not fit, and reaches the whole app."""
import numpy as np
import pandas as pd
import pytest

from src import pivot as pv
from test_app import clean, open_app

R = np.random.default_rng(5)
N = 400
DF = pd.DataFrame({"zk": R.choice(["ø", "b", "c"], N), "zg": R.choice(["x", "y"], N), "zy": R.choice([2024, 2025], N), "zv": R.normal(50, 9, N).round(2), "zq": R.integers(0, 9, N),
                   "zd": pd.date_range("2025-01-01", periods=N), "zt": R.choice(["one", "two", "three"], N), "zb": R.choice([True, False], N)})
PANDAS = {pv.SUM: "sum", pv.MEAN: "mean", pv.MEDIAN: "median", pv.MIN: "min", pv.MAX: "max", pv.COUNT: "count", pv.DISTINCT: "nunique", pv.SPREAD: "std", pv.FIRST: "first", pv.LAST: "last"}


@pytest.mark.parametrize("dtype", [object, "category"])
@pytest.mark.parametrize("how", pv.WAYS)
def test_same_numbers_as_pandas(how, dtype):
    d = DF.astype({"zk": dtype, "zg": dtype})
    got = pv.pivot(d, ["zk"], ["zg"], ["zv"], [how], totals=True).set_index("zk")
    whole = how not in (pv.FIRST, pv.LAST)      # pandas itself cannot make totals for these two
    want = DF.pivot_table(index="zk", columns="zg", values="zv", aggfunc=PANDAS[how], margins=whole, margins_name=pv.TOTAL)
    if not whole:
        want[pv.TOTAL] = DF.groupby("zk").zv.agg(PANDAS[how])
        want.loc[pv.TOTAL] = [*DF.groupby("zg").zv.agg(PANDAS[how]), DF.zv.agg(lambda s: s.iloc[0 if how == pv.FIRST else -1])]
    assert list(got.columns) == list(want.columns)
    np.testing.assert_allclose(got.loc[want.index].astype(float), want.astype(float))


def test_several_of_everything():
    got = pv.pivot(DF, ["zk", "zg"], ["zy", "zb"], ["zv", "zq"], [pv.SUM, pv.MEAN])
    want = DF.pivot_table(index=["zk", "zg"], columns=["zy", "zb"], values=["zv", "zq"], aggfunc=["sum", "mean"])
    assert got.shape == (6, 2 + 16)
    for v in ("zv", "zq"):
        for h, f in ((pv.SUM, "sum"), (pv.MEAN, "mean")):
            for y in (2024, 2025):
                for b in (True, False):
                    np.testing.assert_allclose(got[f"{v} · {h} · {y} · {b}"], want[(f, v, y, b)])


def test_nothing_is_left_out_unseen():
    d = pd.DataFrame({"a": ["p", None, "q", "p"], "b": ["m", "m", None, "n"], "v": [1.0, 2.0, 4.0, None]})
    got = pv.pivot(d, ["a"], ["b"], ["v"], [pv.SUM], totals=True).set_index("a")
    assert list(got.columns) == ["m", "n", pv.EMPTY, pv.TOTAL] and list(got.index) == ["p", "q", pv.EMPTY, pv.TOTAL]
    assert got.loc[pv.TOTAL, pv.TOTAL] == 7 and got.loc[pv.EMPTY, "m"] == 2 and pd.isna(got.loc["p", "n"])      # a missing value is not 0
    assert pv.pivot(d, ["a"], ["b"], ["v"], [pv.SUM], zero=True)["n"].tolist() == [0, 0, 0]
    assert pv.pivot(d, ["a"], ["b"], [])[["m", "n", pv.EMPTY]].to_numpy().sum() == 4


def test_the_total_of_an_average_is_the_average_of_the_rows():
    d = pd.DataFrame({"a": ["p", "p", "p", "q"], "v": [1.0, 1, 1, 9]})
    assert pv.pivot(d, ["a"], [], ["v"], [pv.MEAN], totals=True).v.tolist() == [1, 9, 3]


def test_dates_are_gathered():
    months = pv.pivot(DF, ["zk"], ["zd"], ["zq"], [pv.SUM], "Quarter")
    assert list(months.columns) == ["zk", "2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4", "2026-Q1"]
    rows = pv.pivot(DF, ["zd"], [], ["zq"], [pv.SUM], "Month")
    assert pd.api.types.is_datetime64_any_dtype(rows.zd) and rows.zd[1] == pd.Timestamp("2025-02-01") and rows.zq.sum() == DF.zq.sum()
    weeks = pv.pivot(DF, ["zk"], ["zd"], ["zq"], [pv.SUM], "Week")
    assert weeks.columns[1] == "2025-W01"
    assert len(pv.pivot(DF, ["zd"], [], ["zq"], [pv.SUM], "Each date")) == N


@pytest.mark.parametrize("args,why", [
    (([], ["zg"], ["zv"]), "at least one column"), ((["zk"], ["zk"], ["zv"]), "both rows and columns"), ((["zk"], ["zg"], ["zv"], []), "aggregation"),
    ((["zk"], ["zg"], ["zt"]), "Sum needs numbers"), ((["zk"], ["zd"], ["zv"], [pv.SUM], "Each date"), "limit is 300"), ((["gone"], [], ["zv"]), "not in the table any more")])
def test_choices_that_do_not_fit_are_explained(args, why):
    with pytest.raises(ValueError, match=why):
        pv.pivot(DF, *args)
    if why == "Sum needs numbers":
        assert pv.pivot(DF, ["zk"], ["zg"], ["zt"], [pv.DISTINCT])["x"].tolist() == [3, 3, 3]


def test_names_that_meet():
    d = pd.DataFrame({"a": ["p", "q"], "b": ["a", "Total"], "v": [1, 2]})
    out = pv.pivot(d, ["a"], ["b"], ["v"], [pv.SUM], totals=True)
    assert out.columns.is_unique and len(out.columns) == 4
    same = pd.DataFrame({"a": ["p", "p"], "b": [1, "1"], "v": [1, 2]})
    assert pv.pivot(same, ["a"], ["b"], ["v"], [pv.SUM]).iloc[0, 1:].sum() == 3


def test_the_suggestion_comes_from_the_values():
    long = pd.DataFrame({"qq": np.repeat([f"P{i}" for i in range(60)], 4), "ww": ["k", "l", "m", "n"] * 60, "ee": R.normal(9, 2, 240)})
    s = pv.suggest(long)
    assert (s["rows"], s["columns"], s["values"], s["how"]) == (["qq"], ["ww"], ["ee"], [pv.SUM])
    assert pv.suggest_way(long.assign(ee=R.random(240)), "ee") == pv.MEAN
    for odd in (long[["ee"]], long[["ww"]], long.head(1), pd.DataFrame({"x": [None, None]})):
        s = pv.suggest(odd)
        assert len(pv.pivot(odd, *(s[k] for k in ("rows", "columns", "values", "how", "period", "zero"))))


def test_the_whole_app_uses_the_pivoted_table(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Data quality")
    at.session_state["part1_tab"] = "5️⃣ Types & Groups"
    clean(at.run())
    path = next(iter(at.session_state["prepared"]))
    key = lambda k: f"prepare_pivot_{k}_{path}"
    at.multiselect(key=key("rows")).set_value(["Vendor"])
    at.multiselect(key=key("columns")).set_value(["Department"])
    at.multiselect(key=key("values")).set_value(["Actual"])
    clean(at.multiselect(key=key("how")).set_value(["Average"]).run())
    source = at.dataframe[-1].value
    assert source.columns[0] == "Vendor" and not at.session_state["prepared"][path].get("pivot_on")
    clean(at.checkbox(key=f"pivot_use_{path}").check().run())
    clean(at.toggle(key=key("totals")).set_value(True).run())
    assert at.dataframe[-1].value.Vendor.iloc[-1] == "Total"
    for page in ("Explore data", "Statistics", "Forecasting", "Business analysis", "Report"):
        at.session_state["page"] = page
        clean(at.run())
        assert any("one row per Vendor, one column per Department, average of Actual" in c.value for c in at.caption)
    at.session_state["page"] = "Data quality"
    at.session_state["part1_tab"] = "1️⃣ Preliminary Data QA"
    clean(at.run())
    assert next(m.value for m in at.metric if m.label == "Total Rows") == str(len(source))         # without the total
    at.session_state["part1_tab"] = "5️⃣ Types & Groups"
    clean(at.run())
    assert at.multiselect(key=key("how")).value == ["Average"]
    clean(at.multiselect(key=key("rows")).set_value([]).run())
    assert any("at least one column" in w.value for w in at.warning)
    clean(at.checkbox(key=f"pivot_use_{path}").uncheck().run())
    assert not any("Pivoted" in c.value for c in at.caption)
