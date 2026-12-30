"""The three new pages, clicked through."""
import pandas as pd
import pytest

from src.ui import model_page
from test_app import clean, open_app
from test_data_model import shop


@pytest.fixture
def files(tmp_path):
    paths = []
    for name, t in shop().items():
        paths.append(tmp_path / f"{name}.csv")
        t.to_csv(paths[-1], index=False)
    return paths


def test_model_page(monkeypatch, tmp_path, files):
    monkeypatch.setattr(model_page, "DATA", str(tmp_path))
    at = open_app(monkeypatch, tmp_path / "h", "financial_test_data.csv", "Connect files")
    monkeypatch.setattr(model_page.monitoring_page, "UPLOADS", str(tmp_path / "u"))
    page = lambda tab: _model(monkeypatch, tmp_path, tab)
    assert any("at least one file" in i.value for i in clean(at).info)
    clean(page("1️⃣ Tables and connections"))
    at = clean(page("2️⃣ One joined table"))
    assert at.metric[0].value == "600" and at.selectbox(key="model_j_p").value == "pris"
    at = clean(page("3️⃣ SQL"))
    clean(at.button(key="btn_model_sql").click().run())
    assert "RELATED" in clean(page("4️⃣ Power BI (DAX)")).code[0].value


def _model(monkeypatch, folder, tab):
    from streamlit.testing.v1 import AppTest

    def page():
        import os
        from src.ui import model_page
        model_page.render([f for f in sorted(os.listdir(model_page.DATA)) if f.endswith(".csv")])
    at = AppTest.from_function(page, default_timeout=60)
    at.session_state["model_files"] = ["grupper.csv", "kunder.csv", "salg.csv", "varer.csv"]
    at.session_state["model_tab"] = tab
    return at.run()


def test_the_joined_table_is_saved_for_the_app(monkeypatch, tmp_path):
    monkeypatch.setattr(model_page, "DATA", str(tmp_path))
    file = model_page.save_model(pd.DataFrame({"a": [1, "x"], "b": [1, 2]}), "Mitt salg/2025")
    assert file == "model_Mitt_salg_2025.parquet" and len(pd.read_parquet(tmp_path / file)) == 2


@pytest.mark.parametrize("tab", ["1️⃣ Status", "2️⃣ What moved the number", "3️⃣ What matters most", "4️⃣ Customers", "5️⃣ Bought together", "6️⃣ Funnel"])
def test_business_tabs(monkeypatch, tmp_path, tab):
    from streamlit.testing.v1 import AppTest

    def page():
        import numpy as np
        import pandas as pd
        from src.ui import business_page
        r = np.random.default_rng(5)
        n = 900
        d = pd.DataFrame({"a": np.arange(n) // 2 + 100, "dag": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) // 2 * 1.5, unit="D"), "kunde": (np.arange(n) // 2) % 90,
                          "vare": r.choice(list("abcdefgh"), n), "antall": r.integers(1, 9, n), "salg": r.uniform(10, 99, n)})
        business_page.render(d, "x")
    at = AppTest.from_function(page, default_timeout=60)
    at.session_state["biz_tab"] = tab
    clean(at.run())


def test_report_text_can_be_changed(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Report"))
    titles = [t for t in at.text_input if str(t.key).startswith("rep_t_")]
    assert len(titles) >= 3
    clean(titles[0].set_value("Ny overskrift").run())
    assert any(t.value == "Ny overskrift" for t in at.text_input)
