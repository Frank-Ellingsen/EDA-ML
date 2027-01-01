"""The box with the best suited types of analysis on the start page."""
import os

import pytest

from src import assistant as ai
from test_app import clean, open_app


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setattr(ai, "models", list)


def need(name):
    """Some sample files are only on the machine, not in git."""
    if not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "data", name)):
        pytest.skip(f"{name} is not here")
    return name


def texts(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption])


def picker(at):
    return next(s for s in at.selectbox if str(s.key).startswith("suited_target_"))


def test_forecasting_is_named_and_opens_with_the_columns_filled_in(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, need("AirPassengers.csv"), "Home"))
    assert "1. Time series forecasting" in texts(at) and "Not suited:" in texts(at) and at.button(key="suited_0").help
    clean(at.button(key="suited_0").click().run())
    assert "Forecasting" in at.title[0].value and at.selectbox(key="ts_target_select").value == "Passengers (k)"


def test_another_column_changes_the_type_and_the_goal(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Home"))
    assert picker(at).value == "Purchased" and "1. Classification" in texts(at)
    clean(picker(at).select("Age").run())
    assert "Regression" in texts(at) and "Age is a number" in texts(at) and "Classification" not in texts(at)
    at_number = next(i for i in range(3) if f"{i + 1}. Regression" in texts(at))
    clean(at.button(key=f"suited_{at_number}").click().run())
    assert next(iter(at.session_state["goals"].values()))["target"] == "Age"


def test_another_file_gets_its_own_choice(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Home"))
    clean(picker(at).select("Age").run())
    clean(at.selectbox(key="select_dataset_sidebar").select("financial_test_data.csv").run())
    assert picker(at).value != "Age" and "1. Budget against actual" in texts(at)
    clean(at.selectbox(key="select_dataset_sidebar").select("Social_Network_Ads.csv").run())


def test_a_tiny_file_gets_a_warning(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, need("customers.csv"), "Home"))
    assert any("too few" in w.value for w in at.warning) and not [s for s in at.selectbox if str(s.key).startswith("suited_target_")]
