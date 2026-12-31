"""A choice in a tab is still there, on screen too, after a visit to another tab."""
from streamlit.testing.v1 import AppTest

CHARTS, SQL = "📐 Chart Finder", "🦆 DuckDB SQL Workspace"


def page():
    import streamlit as st

    from src.ui.lazy_tabs import lazy_tabs
    charts, sql = lazy_tabs("zz", {"📐 Chart Finder": ("qq_",), "🦆 DuckDB SQL Workspace": ()}, st.session_state.get("file", "one"))
    if charts.open:
        charts.radio("Pick", ["first", "second"], key="qq_pick", help="x")


def go(at, tab):
    at.session_state["zz"] = tab
    at.run()
    assert not at.exception, at.exception


def test_the_browser_is_told_the_choice_when_the_tab_opens_again():
    at = AppTest.from_function(page)
    go(at, CHARTS)
    at.radio(key="qq_pick").set_value("second").run()
    assert not at.radio(key="qq_pick").proto.set_value         # the browser already knows
    go(at, SQL)
    go(at, CHARTS)
    pick = at.radio(key="qq_pick")
    assert pick.value == "second" and pick.proto.set_value      # without this the browser draws the first choice


def test_choices_are_dropped_with_another_file():
    at = AppTest.from_function(page)
    go(at, CHARTS)
    at.radio(key="qq_pick").set_value("second").run()
    go(at, SQL)
    at.session_state["file"] = "two"
    at.run()
    go(at, CHARTS)
    assert at.radio(key="qq_pick").value == "first"
