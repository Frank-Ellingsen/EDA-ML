"""Every control and figure explains itself when the pointer rests on it."""
import ast
import glob

import pytest

from src.glossary import CONTROLS, HEADINGS, TABS, TERMS, find, tip
from test_app import PARTS, clean, open_app

KINDS = ("metric", "selectbox", "radio", "slider", "multiselect", "checkbox", "number_input", "text_input", "text_area", "toggle",
         "select_slider", "pills", "file_uploader", "button", "download_button", "form_submit_button")


def test_every_control_in_the_code_has_a_text():
    missing = []
    for f in ["app.py", *glob.glob("src/ui/*.py")]:
        for n in ast.walk(ast.parse(open(f, encoding="utf-8").read())):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in KINDS:
                if not any(k.arg == "help" for k in n.keywords):
                    missing.append(f"{f}:{n.lineno}")
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "tip" and isinstance(n.args[0], ast.Constant):
                assert tip(n.args[0].value)
    assert not missing


@pytest.mark.parametrize("part", PARTS)
def test_the_text_reaches_the_screen(monkeypatch, tmp_path, part):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", part))
    shown = [w for k in KINDS if k not in ("file_uploader", "download_button", "form_submit_button") for w in at.get(k)]
    assert len(shown) >= 2 and all(w.proto.help for w in shown)


def test_texts_are_short_and_terms_are_found():
    assert all(len(t) < 260 for t in [*CONTROLS.values(), *TABS.values(), *(e for e, _ in TERMS.values())])
    assert "Recall" in find("Hva er recall?") and "Silhouette" in find("what is a silhouette score")


def test_headings_point_to_terms():
    assert set(HEADINGS.values()) <= set(TERMS)


def test_every_tab_says_what_it_is_for():
    """The tab helpers look the text up in TABS and stop when it is missing. Plain st.tabs would skip the check."""
    for f in ["app.py", *glob.glob("src/ui/*.py")]:
        if "lazy_tabs.py" not in f:
            assert "st.tabs(" not in open(f, encoding="utf-8").read(), f
