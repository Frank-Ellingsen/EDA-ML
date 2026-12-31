"""The dashboard: known answers, files with other names, and what a click does."""
import json

import numpy as np
import pandas as pd
import pytest

from src import dashboard as db
from src import viz_dashboard as viz


def sales(names=("day", "area", "item", "amount", "share")):
    r = np.random.default_rng(5)
    t = pd.date_range("2024-01-01", "2024-12-31", freq="D").repeat(3)
    n = len(t)
    d = pd.DataFrame({0: t, 1: np.tile(["North", "South", "West"], n // 3), 2: r.choice(["x", "y"], n), 3: r.gamma(1.2, 100, n).round(2), 4: r.random(n).round(3)})
    return d.set_axis(list(names), axis=1)


def opened(df, pair=None):
    r = db.roles(df, pair)
    return r, *db.ready(df, r)


@pytest.mark.parametrize("names", [("day", "area", "item", "amount", "share"), ("c1", "c2", "c3", "c4", "c5"), ("Rate", "Year", "ID", "Budget", "Date")])
def test_roles_come_from_the_values(names):
    r, d, how, _ = opened(sales(names))
    assert r["date"] == names[0] and r["measures"] == [names[3], names[4]] and set(r["groups"]) == {names[1], names[2]}
    assert how[names[4]] == db.MEAN
    assert [c["kind"] for c in db.suggest(r, how)][:3] == [db.TREND, db.GROUPS, db.SPREAD]


def test_levels_are_averaged_and_codes_are_not_measures():
    r = np.random.default_rng(1)
    d = pd.DataFrame({"a": r.normal(60, 8, 300).round(1), "b": r.gamma(1, 900, 300).round(2), "c": r.integers(1, 3, 300)})
    shop = r.integers(0, 40, 300)
    d["e"], d["f"] = 130_000 + 17 * shop, [f"shop {i}" for i in shop]
    got, _, how, _ = opened(d)
    assert got["measures"] == ["a", "b"] and how == {"a": db.MEAN, "b": db.SUM} and "c" in got["groups"]


def test_change_leaves_out_the_month_that_is_not_over():
    d = sales().query("day <= '2024-10-12'")
    r, d, how, _ = opened(d)
    m = d.groupby(d.day.dt.month).amount.sum()
    x = db.change(d, "amount", db.SUM, "Month")
    assert x["period"] == "Sep 2024" and x["diff"] == pytest.approx(m[9] - m[8]) and x["share"] == pytest.approx(m[9] / m[8] - 1)


def test_groups_add_up_to_the_total():
    d = pd.DataFrame({"g": [f"g{i:02d}" for i in range(30)] * 4, "v": np.arange(120.0)})
    t = db.by_group(d, "v", "g", db.SUM)
    assert t.Value.sum() == d.v.sum() and t.Rows.sum() == 120 and t.Group.iloc[-1] == db.OTHER and len(t) == db.MOST_BARS + 1
    m = db.by_group(d, "v", "g", db.MEAN)
    assert db.OTHER not in set(m.Group) and m.attrs["left_out"] == 18


def test_filters_and_the_chart_that_is_clicked():
    r, d, how, _ = opened(sales())
    f = {"area": ["North"], "item": ["x"]}
    assert len(db.narrow(d, f)) == ((d.area == "North") & (d.item == "x")).sum()
    assert len(db.narrow(d, f, leave_out="area")) == (d.item == "x").sum()
    assert len(db.narrow(d, {}, ("2024-03-01", "2024-03-31"))) == 93
    assert db.text(1.0) == db.text(1) == "1" and db.text(np.nan) == db.EMPTY


def ledger():
    """Year to date per month and department, with budget. Reported to August."""
    rows = [(f"2025-{m:02d}-28", dept, 100.0 * m, (110.0 if dept == "D1" else 95.0) * m if m <= 8 else np.nan) for m in range(1, 13) for dept in ("D1", "D2")]
    return pd.DataFrame(rows, columns=["p", "unit", "plan", "real"])


def test_variance_is_actual_minus_budget():
    d = ledger()
    r, d, how, notes = opened(d, {"budget": "plan", "actual": "real"})
    assert notes and db.figure(d, r, how, ("Variance", ""), "Month")["value"] == "+40"           # 8 × (110 + 95) − 8 × 200
    t = db.variance(d, r, "unit").set_index("Group")
    assert t.Variance.to_dict() == pytest.approx({"D1": 80, "D2": -40})
    fig, title = viz.variance(t.reset_index(), "unit", [])
    assert "D1" in title and "+80" in title
    fig, title = viz.budget(db.over_time(d, "real", db.SUM, "Month")[0], db.over_time(d, "plan", db.SUM, "Month")[0], ("real", "plan"))
    assert "2.5% above" in title


def test_correlations_are_coolwarm_from_minus_one_to_one():
    r, d, how, _ = opened(sales())
    h = viz.correlation(db.correlations(d, r["measures"]))[0].data[0]
    assert (h.zmin, h.zmax) == (-1, 1) and h.colorscale[0][1] == "#3b4cc0" and h.colorscale[-1][1] == "#b40426"


def test_layout_is_kept_for_files_with_the_same_columns(tmp_path):
    d = sales()
    r, _, how, _ = opened(d)
    layout = {"cards": [db.card(db.BOX, r, how, "share", "item")], "figures": [(db.MAX, "amount")], "filter_by": ["item"]}
    db.save(tmp_path, db.signature(d), layout)
    assert db.load(tmp_path, db.signature(d.iloc[::-1, ::-1]), r, how) == layout
    text = next((tmp_path / "dashboards").iterdir()).read_text(encoding="utf-8")
    assert "North" not in text
    p = tmp_path / "dashboards" / f"{db.signature(d)}.json"
    p.write_text(json.dumps({**layout, "cards": [{"kind": "Pie", "how": "Sum"}, {"kind": db.SPREAD, "measure": "gone", "how": "Sum"}]}), encoding="utf-8")
    assert [c["kind"] for c in db.load(tmp_path, db.signature(d), r, how)["cards"]] == [db.SPREAD]
    p.write_text("not json", encoding="utf-8")
    assert db.load(tmp_path, db.signature(d), r, how) is None
    db.forget(tmp_path, db.signature(d))
    assert not p.exists()


def test_html_works_without_a_network_and_is_escaped():
    r, d, how, _ = opened(sales())
    fig, _ = viz.groups(db.by_group(d, "amount", "area", db.SUM), "amount", "area", [], False, True)
    page = viz.to_html("<b>x</b>", "All rows", [{"label": "<i>", "value": "1", "note": ""}], [fig, fig])
    assert "<b>x</b>" not in page and "<i>" not in page.split("<style>")[0] and page.count('<script src="http') == 0 and page.count("Plotly.newPlot(") >= 2 and "click a bar" not in page


@pytest.mark.parametrize("df", [pd.DataFrame({"a": [1.5, 2.5, np.nan]}), pd.DataFrame({"a": ["x", "y"]}), pd.DataFrame({"a": [3.0] * 5, "b": range(5)}), pd.DataFrame({1: np.arange(40.0) ** 2, "d": pd.date_range("2024", periods=40)})])
def test_small_and_odd_tables(df):
    r, d, how, _ = opened(df)
    for w in db.figure_names(r, how):
        assert db.figure(d, r, how, w, "Month")["value"]
    assert all(c["kind"] in db.possible(r) for c in db.suggest(r, how))


# ---- The page ---------------------------------------------------------------
def page(tmp_path):
    from streamlit.testing.v1 import AppTest
    sales().to_csv(tmp_path / "s.csv", index=False)

    def app(path):
        import pandas as pd
        import streamlit as st
        from src.ui import dashboard_page
        dashboard_page.render(pd.read_csv(path, parse_dates=["day"]), "t", "s.csv")
        st.session_state["done"] = True
    at = AppTest.from_function(app, args=(str(tmp_path / "s.csv"),), default_timeout=60).run()
    assert not at.exception and not at.error
    return at


def test_page_filters_cards_and_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    at = page(tmp_path)
    s = at.session_state["dash"]["t"]
    whole = at.metric[0].value
    assert len(s["cards"]) == 6 and any("1,098 of 1,098 rows" in c.value for c in at.caption)
    next(m for m in at.multiselect if m.label == "area").select("North").run()
    assert not at.exception and at.metric[0].value != whole and any("366 of 1,098" in c.value for c in at.caption)
    at.button(key="btn_dash_clear").click().run()
    assert at.metric[0].value == whole
    at.selectbox(key="dash_new").select(db.BOX).run()
    at.button(key="btn_dash_add").click().run()
    assert len(at.session_state["dash"]["t"]["cards"]) == 7
    at.selectbox(key="dash_c_kind_1").select(db.SPREAD).run()
    at.button(key="btn_dash_remove_2").click().run()
    assert not at.exception and [c["kind"] for c in at.session_state["dash"]["t"]["cards"]][0] == db.SPREAD
    at.button(key="btn_dash_save").click().run()
    again = page(tmp_path)
    assert [c["kind"] for c in again.session_state["dash"]["t"]["cards"]] == [c["kind"] for c in at.session_state["dash"]["t"]["cards"]]
    again.button(key="btn_dash_reset").click().run()
    assert len(again.session_state["dash"]["t"]["cards"]) == 6


def test_a_click_filters_and_the_same_click_takes_it_away(monkeypatch):
    from src.ui import dashboard_page as p
    s = {"filters": {}, "filter_by": [], "turn": 0}
    click = lambda name: {"k": {"selection": {"points": [{"customdata": [name, 5]}]}}}
    monkeypatch.setattr(p.st, "session_state", click("North"))
    p._click(s, "k", "area")
    assert s["filters"] == {"area": ["North"]} and s["filter_by"] == ["area"] and s["turn"] == 1
    p._click(s, "k", "area")
    assert s["filters"] == {"area": []}
    monkeypatch.setattr(p.st, "session_state", click(db.OTHER))
    p._click(s, "k", "area")
    assert s["filters"] == {"area": []} and s["turn"] == 2


def test_small_values_are_not_shown_in_thousandths():
    assert viz._tick([0.2, 0.9]) == ",~g" and viz._tick([5000, np.nan]) == ",~s" and viz._tick([0.5], True) == ".0%" and viz._tick([]) == ",~g"
