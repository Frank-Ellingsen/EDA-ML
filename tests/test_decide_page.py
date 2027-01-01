"""The page tells a story for each kind of file, and keeps what is decided."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import decide as de
from src import decide_store as store
from test_decide import made


def page():
    import streamlit as st
    from src.ui import decide_page
    decide_page.render(st.session_state["df"], "t", "a.csv")


def start(monkeypatch, tmp_path, df):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    monkeypatch.setattr("src.assistant.models", lambda: [])
    at = AppTest.from_function(page, default_timeout=120)
    at.session_state["df"] = df
    return ok(at.run())


def ok(at):
    assert not at.exception, at.exception
    assert not at.error
    return at


@pytest.mark.parametrize("kind", list(de.KINDS))
def test_each_kind_of_file_ends_in_an_action(monkeypatch, tmp_path, kind):
    at = start(monkeypatch, tmp_path, made()[kind])
    ok(at.selectbox(key="dec_kind_t").select(kind).run())
    if kind == de.NUMBER:
        assert any("can do something about" in i.value for i in at.info) and not at.success
        box = next(m for m in at.multiselect if m.label == "What can you change?")
        ok(box.select(box.options[0]).run())
    assert at.success and len(at.subheader) == 6 and any("rests on" in m.value for m in at.markdown)
    ok(at.toggle(key="dec_explore").set_value(True).run())


def test_a_decision_is_saved_and_followed_up(monkeypatch, tmp_path):
    at = start(monkeypatch, tmp_path, made()[de.GROUPS])
    ok(at.selectbox(key="dec_kind_t").select(de.GROUPS).run())
    save = lambda label: next(b for b in at.button if b.label == label)
    at.radio(key="dec_choice").set_value(store.REJECTED)
    ok(save("Save the decision").click().run())
    assert any("Write why" in w.value for w in at.warning) and store.log().empty
    at.radio(key="dec_choice").set_value(store.ACCEPTED)
    ok(save("Save the decision").click().run())
    assert len(store.log()) == 1 and store.log().expected.notna().all()
    at.number_input(key="dec_happened").set_value(1.0)
    ok(save("Save the result").click().run())
    assert store.log().happened[0] == 1.0


def test_nothing_to_decide_is_said(monkeypatch, tmp_path):
    at = start(monkeypatch, tmp_path, pd.DataFrame({"w": ["a", "b", "c"]}))
    assert any("nothing to decide" in i.value for i in at.info) and not at.success


def test_the_second_opinion_cannot_add_numbers(monkeypatch, tmp_path):
    monkeypatch.setattr("src.assistant.chat", lambda *a, **k: iter(["The case for: It is a clear gap. It gives 987654 more.\nThe case against: The groups may differ in other ways.\nAsk first: What does the best group do?"]))
    at = start(monkeypatch, tmp_path, made()[de.GROUPS])
    monkeypatch.setattr("src.assistant.models", lambda: [("m", 9e9)])
    monkeypatch.setattr("src.assistant.suggest_model", lambda *a: "m")
    monkeypatch.setattr("src.assistant.loaded", lambda: [])
    ok(at.run())
    ok(at.button(key="btn_decide_ai").click().run())
    said = " ".join(m.value for m in at.markdown)
    assert "The case against:" in said and "987654" not in said
