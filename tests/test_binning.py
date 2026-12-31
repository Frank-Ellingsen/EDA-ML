"""Numbers are gathered in intervals without losing any, and the new column is there on every page."""
import numpy as np
import pandas as pd
import pytest

from src import binning as bn
from test_app import clean, open_app

R = np.random.default_rng(8)
AUTO = [bn.WIDTH, bn.ROWS, bn.NATURAL]


@pytest.mark.parametrize("way", AUTO)
@pytest.mark.parametrize("n", [2, 4, 9])
@pytest.mark.parametrize("make", [lambda: R.normal(0, 1, 500), lambda: R.integers(-3, 90, 500), lambda: R.lognormal(8, 2, 500), lambda: R.random(500) * 1e-6, lambda: R.random(500) * 1e12])
def test_every_value_is_in_the_interval_it_belongs_to(way, n, make):
    s = pd.Series(make())
    out, inner = bn.cut(s, way, n), bn.limits(s, way, n)
    assert out.notna().all() and out.cat.ordered and len(out.cat.categories) == len(inner) + 1 <= n
    edges = [-np.inf, *inner, np.inf]
    for i, part in s.groupby(out.cat.codes):
        assert part.min() >= edges[i] and part.max() < edges[i + 1]
    assert out.cat.categories.is_unique


def test_the_ways_do_what_they_say():
    even = bn.cut(pd.Series(np.arange(0, 100)), bn.WIDTH, 4)
    assert even.value_counts().tolist() == [25] * 4 and list(even.cat.categories) == ["Under 25", "25 – 49", "50 – 74", "75 and over"]
    assert bn.cut(pd.Series(R.lognormal(3, 2, 400)), bn.ROWS, 4).value_counts().between(90, 110).all()      # the limits are rounded
    two = pd.Series([1.0, 1.1, 1.2, 9.0, 9.1, 50.0, 50.2])
    assert bn.cut(two, bn.NATURAL, 3).cat.codes.tolist() == [0, 0, 0, 1, 1, 2, 2]
    assert bn.suggest(pd.Series(R.lognormal(3, 2, 400))) == bn.ROWS and bn.suggest(pd.Series(R.random(400))) == bn.WIDTH


def test_own_limits_and_names():
    s = pd.Series([-5, 10, 19.9, 20, 400, None])
    out = bn.cut(s, bn.OWN, own=(10, 20), names=("Low", "Medium", "High"))
    assert out.tolist()[:5] == ["Low", "Medium", "Medium", "High", "High"] and pd.isna(out[5]) and out.max() == "High"
    assert list(bn.cut(s, bn.OWN, own=(10, 20)).cat.categories) == ["Under 10", "10 – 20", "20 and over"]


@pytest.mark.parametrize("text,want", [("10, 20, 30", (10, 20, 30)), ("30 10 10", (10, 30)), ("1,5; 2,5", (1.5, 2.5)), ("0.5,1.5", (0.5, 1.5)), ("1 000; 2 000", (1000, 2000))])
def test_limits_can_be_written_in_several_ways(text, want):
    assert bn.limits_from_text(text) == want


def test_what_cannot_be_done_is_explained():
    s = pd.Series([1.0, 2, 3, 4])
    for text in ("", "a, b", " ; "):
        with pytest.raises(ValueError, match="limit"):
            bn.limits_from_text(text)
    with pytest.raises(ValueError, match="2 intervals and 3 names"):
        bn.cut(s, bn.WIDTH, 2, names=("a", "b", "c"))
    with pytest.raises(ValueError, match="name of its own"):
        bn.cut(s, bn.WIDTH, 2, names=("a", "a"))
    with pytest.raises(ValueError, match="two different"):
        bn.cut(pd.Series([3.0, 3, None]), bn.WIDTH, 2)


@pytest.mark.parametrize("way", AUTO)
@pytest.mark.parametrize("s", [pd.Series([0] * 95 + [1, 2, 3, 4, 5]), pd.Series([1.0, np.inf, 2, -np.inf, 3]), pd.Series([1, None, 3, 7], dtype="Int64"), pd.Series([0.1, 0.1, 0.2])])
def test_difficult_columns(way, s):
    out = bn.cut(s, way, 4)
    assert out.isna().equals(s.isna()) and out.nunique() >= 1


def test_choices_that_no_longer_fit_are_harmless():
    d = pd.DataFrame({"a": [1, 2, 3], "t": list("xyz")})
    assert list(bn.apply(d, (("gone", bn.WIDTH, 2, (), (), "n"), ("t", bn.WIDTH, 2, (), (), "m"), ("a", bn.WIDTH, 2, (), (), "t"), ("a", bn.WIDTH, 2, (), (), "b")))) == ["a", "t", "b"]
    assert list(d) == ["a", "t"]


def test_the_new_column_in_the_whole_app(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Data quality")
    at.session_state["part1_tab"] = "5️⃣ Types & Groups"
    clean(at.run())
    path = next(iter(at.session_state["prepared"]))
    key = lambda k: f"prepare_bin_{k}_{path}"
    clean(at.selectbox(key=key("column")).set_value("Actual").run())
    clean(at.selectbox(key=key("way")).set_value(bn.ROWS).run())
    clean(at.slider(key=key("n")).set_value(3).run())
    clean(at.text_input(key=key("names")).set_value("Low, High").run())
    assert any("3 intervals and 2 names" in w.value for w in at.warning) and at.button(key="btn_prepare_bin").disabled
    clean(at.text_input(key=key("names")).set_value("Low, Medium, High").run())
    clean(at.button(key="btn_prepare_bin").click().run())
    new = at.session_state["prepared"][path]["bins"][0][-1]
    assert new in at.multiselect(key=f"prepare_pivot_rows_{path}").options          # can be pivoted at once
    at.session_state["page"] = "Explore data"
    clean(at.run())
    assert new in at.multiselect(key="mselect_group_cols").options
    for page in ("Statistics", "Business analysis", "Machine learning", "Report"):
        at.session_state["page"] = page
        clean(at.run())
    at.session_state["page"] = "Data quality"
    at.session_state["part1_tab"] = "5️⃣ Types & Groups"
    clean(at.run())
    clean(at.button(key="btn_prepare_bin_remove_0").click().run())
    assert new not in at.multiselect(key=f"prepare_pivot_rows_{path}").options


def test_filled_in_values_are_gathered_too():
    from src import missing
    from src.ui import prepare_page
    import streamlit as st
    d = pd.DataFrame({"a": [1.0, None, 9.0, 4.0] * 5})
    st.session_state["prepared"] = {"f": {"best": True, "types": {}, "groups": [], "missing": [("a", missing.MEDIAN, None, None, None)], "blank": False, "ways": {}, "bins": [("a", bn.WIDTH, 2, (), (), "b")]}}
    done = prepare_page.handled(prepare_page.typed(d, "f"), "f")[0]
    out = prepare_page.binned(done, "f")
    assert out.a.notna().all() and out.b.notna().all()
