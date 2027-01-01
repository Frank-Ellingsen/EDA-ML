"""Opens every part of the app and walks through train -> save -> approve."""
import pytest
from streamlit.testing.v1 import AppTest

from src.registry import Registry

PARTS = ["Data quality", "Explore data", "Machine learning", "Text analysis", "Forecasting", "Monitoring", "Kaggle", "AI assistant", "Statistics",
         "Connect files", "Business analysis", "Report", "Courses", "A/B testing", "Recommenders", "Dashboard", "Excel specialist", "Power BI specialist", "Regex tools", "Optimization", "Decide"]


def open_app(monkeypatch, home, dataset, part):
    monkeypatch.setenv("EDA_ML_HOME", str(home))
    at = AppTest.from_file("../app.py", default_timeout=120)
    at.session_state["select_dataset_sidebar"] = dataset
    at.session_state["page"] = part
    return at.run()


def clean(at):
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("dataset", ["financial_test_data.csv", "simulated_erp_oppvekst_2026.csv"])
def test_every_part_opens(monkeypatch, tmp_path, dataset, part):
    clean(open_app(monkeypatch, tmp_path, dataset, part))


def test_every_budget_chart(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path, "simulated_erp_oppvekst_2026.csv", PARTS[4])
    options = at.selectbox(key="bud_chart").options
    assert len(options) == 10
    for o in options:
        clean(at.selectbox(key="bud_chart").select(o).run())
    clean(at.button(key="btn_save_forecast").click().run())
    assert Registry(tmp_path).query("SELECT COUNT(*) AS n FROM forecast").n[0] > 0


def test_sarimax_tabs(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", PARTS[4])
    for k in "um":
        at.selectbox(key=f"ts_{k}_freq").select("Weekly (W)").run()
        clean(at.button(key=f"btn_run_{k}_sarimax").click().run())


def test_train_save_approve(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", PARTS[2])
    at.selectbox(key="ml_cls_target").select("Purchased").run()
    clean(at.button(key="btn_run_cls").click().run())
    clean(at.button(key="btn_save_cls").click().run())
    clean(at.button(key="btn_run_reg").click().run())
    clean(at.button(key="btn_save_reg").click().run())
    at.selectbox(key="select_pycaret_target").select("Purchased").run()
    clean(at.button(key="btn_run_pycaret").click().run())
    reg = Registry(tmp_path)
    assert len(reg.query("SELECT * FROM model")) == 2
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", PARTS[5]))
    at.text_input[0].input("Controller")
    at.text_input[1].input("Checked")
    next(b for b in at.button if "Approve" in b.label).click()
    clean(at.run())
    assert (reg.query("SELECT status FROM model").status == "approved").sum() == 1


@pytest.mark.parametrize("dataset,dated", [("Social_Network_Ads.csv", False), ("financial_test_data.csv", True)])
def test_time_series_tests_need_a_date(monkeypatch, tmp_path, dataset, dated):
    ran = []
    monkeypatch.setattr("src.time_series.run_adf_test", lambda s: ran.append(len(s)) or {"error": "stub"})
    at = clean(open_app(monkeypatch, tmp_path, dataset, PARTS[4]))
    assert bool(ran) == dated
    assert any("Found no date column" in i.value for i in at.info) != dated
