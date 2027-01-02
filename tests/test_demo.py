"""The hosted demo: sample data only, nothing is saved, and no visitor can reach what another one did."""
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import courses, dashboard, decide_store, demo, optimize_store, regex_tools
from src.data_pipeline import run_sql
from src.registry import Registry
from src.ui import model_page, monitoring_page, navigation

ROOT = Path(__file__).resolve().parents[1]
ERP = "simulated_erp_oppvekst_2026.csv"
SHOWN = [p for p in navigation.PAGES if p not in demo.HIDDEN]


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("EDA_ML_DEMO", "1")
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def open_page(page, dataset=ERP, **address):
    at = AppTest.from_file("../app.py", default_timeout=120)
    at.session_state["page"] = page
    at.session_state["select_dataset_sidebar"] = dataset
    for name, value in address.items():
        at.query_params[name] = value
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at


def files():
    return {p for p in (ROOT / "data").rglob("*") if p.is_file() and p.parent != ROOT / "data/cache"}


STORY, ACTION = SimpleNamespace(kind="k", point="p", measure="m"), SimpleNamespace(name="a", rests_on="r", gain=1, low=None, high=None, cost=None)
SAVING = {
    "upload": lambda: monitoring_page.save_upload(SimpleNamespace(name="a.csv", getbuffer=lambda: b"a")),
    "joined table": lambda: model_page.save_model(pd.DataFrame({"a": [1]}), "visitor"),
    "model": lambda: Registry(),
    "decision": lambda: decide_store.save("f", STORY, ACTION, decide_store.ACCEPTED, "", date(2027, 1, 1)),
    "decision result": lambda: decide_store.follow_up(1, 1.0),
    "plan": lambda: optimize_store.save("n", "p", None, {}, {}),
    "plan deleted": lambda: optimize_store.remove("n"),
    "dashboard": lambda: dashboard.save("home", "s", {}),
    "dashboard deleted": lambda: dashboard.forget("home", "s"),
    "recipe": lambda: regex_tools.save("n", []),
    "recipe deleted": lambda: regex_tools.remove("n"),
    "course folder": lambda: courses.save_root("."),
    "course file": lambda: courses.copy_to_app("data/" + ERP, "c"),
}


@pytest.mark.parametrize("what", SAVING)
def test_nothing_can_be_saved(home, what):
    before = files()
    with pytest.raises(demo.NotInDemo):
        SAVING[what]()
    assert files() == before and not home.exists()


@pytest.mark.parametrize("page", SHOWN)
def test_every_page_opens_without_uploads_or_traces(home, page):
    before = files()
    at = open_page(page)
    assert not at.get("file_uploader")
    assert at.session_state["page"] == page
    assert files() == before and not home.exists()


@pytest.mark.parametrize("page", sorted(demo.HIDDEN))
def test_hidden_pages_open_the_start_page(home, page):
    at = open_page(page)
    assert at.title[0].value == "What do you want to find out?"
    assert not [b.key for b in at.button if b.key and b.key.endswith(f"_{page}")]


def test_an_upload_cannot_be_opened_from_the_address(home):
    folder = ROOT / "data/uploads"
    new = not folder.exists()
    folder.mkdir(exist_ok=True)
    secret = folder / "test_demo_visitor.csv"
    secret.write_text("Person,Salary\nSECRET,1\nOTHER,2\n", encoding="utf-8")
    try:
        at = AppTest.from_file("../app.py", default_timeout=120)
        at.query_params["upload"] = secret.name
        at.run()
        assert not at.exception
        assert "course_file" not in at.session_state
        assert at.selectbox(key="select_dataset_sidebar").value in demo.SAMPLES
    finally:
        secret.unlink()
        if new:
            folder.rmdir()


def test_only_the_samples_can_be_chosen(home):
    at = open_page("Home")
    assert at.selectbox(key="select_dataset_sidebar").options == list(demo.SAMPLES)
    assert all((ROOT / "data" / f).is_file() for f in demo.SAMPLES)
    assert "btn_clear_cache" not in [b.key for b in at.button]


def test_shared_report_files_are_not_offered(home):
    at = open_page("Explore data")
    at.session_state["part2_tab"] = "🧩 Interactive & Automated Reports"
    at.run()
    assert at.radio(key="radio_auto_report_choice").options == ["PyGWalker Drag-and-Drop"]


def test_a_query_that_never_ends_is_stopped(home, monkeypatch):
    df = pd.DataFrame({"a": [1, 2]})
    assert run_sql(df, "SELECT sum(a) AS s FROM df_clean").s[0] == 3
    monkeypatch.setattr(demo, "SQL_SECONDS", 1)
    start = time.time()
    with pytest.raises(demo.NotInDemo, match="stopped after 1 second"):
        run_sql(df, "SELECT sum(x.range * y.range) FROM range(10000000) x, range(10000000) y")
    assert time.time() - start < 15


def test_the_hosted_file_turns_the_demo_on(monkeypatch, tmp_path):
    for name in ("EDA_ML_DEMO", "EDA_ML_HOME", "EDA_ML_KNOWLEDGE"):
        monkeypatch.setenv(name, "")
    at = AppTest.from_file("../demo_app.py", default_timeout=120).run()
    assert not at.exception, at.exception
    assert at.selectbox(key="select_dataset_sidebar").options == list(demo.SAMPLES)
    assert any("does not save" in c.value for c in at.sidebar.caption)
