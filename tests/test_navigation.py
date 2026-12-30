"""The menu and the start page."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ui import home_page
from src.ui.navigation import ABOUT, NO_DATA_NEEDED, PAGES
from test_app import PARTS, clean, open_app


def test_every_page_is_in_the_menu_and_explained():
    assert len(PAGES) == len(set(PAGES)) and set(PARTS) < set(PAGES)
    assert all(20 < len(text) < 260 for _, text in ABOUT.values())


def test_the_menu_opens_pages(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Home"))
    menu = [b for b in at.button if str(b.key).startswith("menu_")]
    assert [b.label for b in menu] == PAGES and all(b.help for b in at.button)
    clean(at.button(key="menu_Glossary").click().run())
    assert "Glossary" in at.title[0].value and len(at.dataframe[0].value) > 140
    clean(at.text_input(key="ai_glossary").set_value("kryssvalidering").run())
    assert at.dataframe[0].value.Term.tolist() == ["Cross-validation"]
    clean(at.button(key="menu_Home").click().run())
    idea = next(b for b in at.button if str(b.key).startswith("idea_"))
    clean(idea.click().run())
    assert idea.label in at.title[0].value


def test_an_unknown_page_opens_home(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "PART I: gone"))
    assert at.title[0].value == "What do you want to find out?"


@pytest.mark.parametrize("page", PAGES)
def test_pages_without_a_dataset(monkeypatch, tmp_path, page):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    monkeypatch.setattr("os.listdir", lambda *a: [])
    at = AppTest.from_file("../app.py", default_timeout=120)
    at.session_state["page"] = page
    clean(at.run())
    asks = any("Dataset" in i.value for i in at.info)
    assert asks if page not in NO_DATA_NEEDED or page == "Home" else not asks


def test_suggestions_follow_the_values():
    n = 80
    r = np.random.default_rng(1)
    plain = pd.DataFrame({"x1": r.normal(50, 9, n), "x2": r.normal(5, 1, n), "x3": r.normal(9, 2, n)})
    pages = lambda df: [p for p, _ in home_page.suggestions(df)]
    assert "Forecasting" not in pages(plain) and "Machine learning" in pages(plain)
    dated = plain.assign(q=pd.date_range("2025-01-01", periods=n).astype(str))
    assert {"Forecasting", "Business analysis"} <= set(pages(dated))
    holes = plain.mask(r.random(plain.shape) < 0.1)
    assert "missing values" in dict(home_page.suggestions(holes))["Data quality"]
    words = pd.DataFrame({"k": ["a", "b", "c", "d"] * 20})
    assert not {"Forecasting", "Business analysis", "Explore data"} & set(pages(words))
    assert pages(pd.DataFrame({"a": []})) == ["Data quality"]
