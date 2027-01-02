"""The page: every tab, report and start opens, with and without a workbook, and keeps what was typed."""
import json

import pytest
from streamlit.testing.v1 import AppTest

from src import finmodel as fm
from src import finmodel_excel as fx
from src import finmodel_store as store
from test_app import clean

BUILD, BLOCKS, READ, REVIEW, HOW = "🏗️ Three statements", "🧱 Building blocks", "🔎 Read a company", "🧪 Review a workbook", "🎓 How it works"


def page(monkeypatch, home, tab=BUILD, path="", **state):
    def alone():
        import streamlit as st
        from src.ui import finmodel_page
        if not st.session_state.get("away"):
            finmodel_page.render(st.session_state.get("book", ""))
    monkeypatch.setenv("EDA_ML_HOME", str(home))
    at = AppTest.from_function(alone, default_timeout=120)
    for k, v in {"fm_tabs": tab, "book": path, **state}.items():
        at.session_state[k] = v
    return clean(at.run())


def text(at):
    return " ".join(m.value for m in [*at.markdown, *at.info, *at.warning, *at.success, *at.caption, *at.subheader])


def charts(at):
    return [json.loads(c.proto.spec) for c in at.get("plotly_chart")]


@pytest.mark.parametrize("start", fm.STARTS)
def test_every_start_gives_statements_that_hang_together(monkeypatch, tmp_path, start):
    at = page(monkeypatch, tmp_path)
    at = clean(at.selectbox(key="fm_b_case").select(start).run())
    assert at.metric[3].value == "Yes"
    want = fm.run(fm.STARTS[start])
    assert at.metric[2].value == f"{want.cash.min():,.0f}"
    assert ("cash runs out" in text(at)) == (want.cash.min() < 0)


def test_every_report(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path)
    for report in ("Statements", "Balances", "What-if", "Checks", "Save and export", "Overview"):
        clean(at.segmented_control(key="fm_b_report").set_value(report).run())
        if report == "Statements":
            for s in fm.STATEMENTS:
                clean(at.radio(key="fm_b_which").set_value(s).run())
            clean(at.toggle(key="fm_b_month").set_value(True).run())
            clean(at.toggle(key="fm_b_explain").set_value(True).run())
        if report == "Balances":
            for b in fm.BALANCES:
                clean(at.radio(key="fm_b_balance").set_value(b).run())
        if report == "What-if":
            pull = next(s for s in at.slider if s.label == "Price")
            clean(pull.set_value(-30).run())
            assert at.metric[4].delta.startswith("-") and len(at.get("plotly_chart")) == 2
    assert len(at.get("plotly_chart")) == 3


def test_typed_numbers_change_the_answer_and_survive_another_page(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path)
    before = at.metric[2].value
    at = clean(at.number_input(key="fm_b_dso").set_value(60.0).run())
    after = at.metric[2].value
    assert after != before
    at = clean(at.number_input(key="fm_b_years").set_value(7).run())
    assert len(at.session_state["fm_last_model"].price) == 7
    at.session_state["away"] = True
    at.run()
    at.session_state["away"] = False
    clean(at.run())
    assert at.number_input(key="fm_b_dso").value == 60.0 and len(at.session_state["fm_last_model"].price) == 7 and at.metric[2].value == after


def test_growth_instead_of_price_and_volume(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path)
    at = clean(at.radio(key="fm_b_how").set_value("Last year's sales and growth").run())
    x = at.session_state["fm_last_model"]
    assert x.volume[0] == pytest.approx(2_200_000) and set(x.price) == {1.0} and x.unit_cost == pytest.approx(0.4)


def test_save_open_and_delete(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path)
    clean(at.number_input(key="fm_b_tax").set_value(30.0).run())
    clean(at.segmented_control(key="fm_b_report").set_value("Save and export").run())
    at = clean(at.button(key="btn_fm_save").click().run())
    assert store.names() == ["Coffee shop"] and store.load("Coffee shop").tax == pytest.approx(0.3)
    clean(at.selectbox(key="fm_b_case").select("Seasonal shop").run())
    assert at.number_input(key="fm_b_tax").value == 22.0
    at = clean(at.selectbox(key="fm_b_case").select("Saved: Coffee shop").run())
    assert at.number_input(key="fm_b_tax").value == 30.0
    clean(at.button(key="btn_fm_delete").click().run())
    assert store.names() == [] and "deleted" in text(at)


@pytest.fixture
def book(tmp_path, monkeypatch):
    """A workbook in the data folder of a working folder of its own."""
    folder = tmp_path / "work" / "data"
    folder.mkdir(parents=True)
    path = folder / "plan.xlsx"
    path.write_bytes(fx.excel(fm.STARTS["Coffee shop"], "Plan"))
    monkeypatch.chdir(folder.parent)
    return str(path)


def test_a_workbook_is_read_reviewed_and_used(monkeypatch, tmp_path, book):
    at = page(monkeypatch, tmp_path, REVIEW, book)
    assert at.metric[0].value == "0" and "Nothing was found" in text(at)
    at = page(monkeypatch, tmp_path, READ, book)
    at = clean(at.radio(key="fm_r_source").set_value("A workbook with statements").run())
    assert "balances in every period" in text(at) and len(at.get("plotly_chart")) == 3
    at = page(monkeypatch, tmp_path, BUILD, book)
    clean(at.selectbox(key="fm_b_case").select("Seasonal shop").run())
    clean(at.selectbox(key="fm_b_case").select("Assumptions in a workbook").run())
    clean(at.button(key="btn_fm_use").click().run())
    x, want = at.session_state["fm_last_model"], fm.STARTS["Coffee shop"]
    assert x.price == want.price and x.volume == want.volume and dict(x.fixed) == dict(want.fixed) and x.tax == pytest.approx(want.tax)


def test_a_broken_workbook_is_explained(monkeypatch, tmp_path, book):
    open(book, "wb").write(b"this is not a workbook")
    at = page(monkeypatch, tmp_path, REVIEW, book)
    assert "could not be read" in text(at)


def test_the_model_can_be_read_as_a_company(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path, READ)
    assert "balances in every period" in text(at)
    for r in at.selectbox(key="fm_r_ratio").options:
        clean(at.selectbox(key="fm_r_ratio").select(r).run())


def test_building_blocks(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path, BLOCKS)
    for o in at.selectbox(key="fm_c_shape").options:
        clean(at.selectbox(key="fm_c_shape").select(o).run())
    clean(at.radio(key="fm_c_what").set_value("When the customers pay").run())
    assert len(at.get("plotly_chart")) == 2
    clean(at.slider(key="fm_c_now").set_value(90).run())
    assert "more than 100%" in text(at)
    clean(at.radio(key="fm_c_what").set_value("Buy equipment").run())
    assert at.metric[1].value == "5,000"


def test_every_event_keeps_the_two_sides_equal(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path, HOW)
    for i in range(1, len(fm.STORY) + 1):
        clean(at.slider(key="fm_h_step").set_value(i).run())
        side = {}
        for d in charts(at)[0]["data"]:
            y = d["y"]["bdata"] if isinstance(d["y"], dict) else d["y"][0]
            side[d["x"][0]] = side.get(d["x"][0], 0) + float(y)
        assert side["What you own"] == pytest.approx(side["Who paid for it"])
