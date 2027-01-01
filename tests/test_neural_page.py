"""The neural network lessons and the comparison on the user's own file."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ui.neural_page import LESSONS, TRY
from test_app import clean


def page(monkeypatch, home, frame, what, targets=(), numbers=()):
    def alone():
        import streamlit as st
        from src.ui import neural_page
        neural_page.render(st.session_state.frame, st.session_state.targets, st.session_state.numbers, "t")
    monkeypatch.setenv("EDA_ML_HOME", str(home))
    at = AppTest.from_function(alone, default_timeout=120)
    at.session_state["frame"], at.session_state["targets"], at.session_state["numbers"], at.session_state["nn_what"] = frame, list(targets), list(numbers), what
    return at


@pytest.fixture
def frame():
    r = np.random.default_rng(0)
    d = pd.DataFrame({"qa": r.normal(size=160), "zb": r.normal(size=160), "kc": r.choice(["u", "v"], 160)})
    return d.assign(wd=np.where(d.qa + 0.3 * r.normal(size=160) > 0, "ja", "nei"), ve=3 * d.qa + r.normal(size=160))


@pytest.mark.parametrize("lesson", LESSONS)
def test_every_lesson_opens(monkeypatch, tmp_path, frame, lesson):
    at = clean(page(monkeypatch, tmp_path, frame, lesson).run())
    assert at.markdown and all(w.proto.help for k in ("slider", "select_slider", "checkbox", "radio", "metric") for w in at.get(k))


def test_the_node_can_be_set_by_hand_and_is_remembered(monkeypatch, tmp_path, frame):
    at = clean(page(monkeypatch, tmp_path, frame, LESSONS[0]).run())
    before = float(at.metric[0].value.strip("%"))
    at.slider(key="nn_w1").set_value(0.45)
    at.slider(key="nn_w2").set_value(3.0)
    at = clean(at.slider(key="nn_bias").set_value(-9.5).run())
    assert float(at.metric[0].value.strip("%")) > max(80, before)
    at = clean(at.radio(key="nn_what").set_value(LESSONS[1]).run())
    assert any("Weights:" in m.value for m in at.markdown)
    at = clean(at.radio(key="nn_what").set_value(LESSONS[0]).run())
    assert at.slider(key="nn_w1").value == 0.45


@pytest.mark.parametrize("picked", ["Category: wd", "Number: ve"])
def test_own_file_is_compared_with_simpler_models(monkeypatch, tmp_path, frame, picked):
    at = page(monkeypatch, tmp_path, frame, TRY, ["wd", "kc"], ["qa", "zb", "ve"])
    at.session_state["nn_target_t"] = picked
    at = clean(at.run())
    assert not at.subheader
    at = clean(at.button(key="btn_nn_train").click().run())
    assert at.subheader[0].value == "Is the network worth it?" and "seen" in (at.info or at.success)[0].value
    at = clean(at.select_slider(key="nn_own_nodes").set_value(8).run())
    assert not at.subheader                                         # other settings need a new press


def test_a_file_with_nothing_to_predict_says_so(monkeypatch, tmp_path):
    at = clean(page(monkeypatch, tmp_path, pd.DataFrame({"a": ["x", "y"]}), TRY).run())
    assert "no column to predict" in at.info[0].value
