"""From a new file to a model, by following the app: the scan, the goal, the steps, groups as labels, and unusual rows."""
import time

import pytest

from src import assistant as ai
from src import cluster_choice as cc
from src import scan
from test_app import clean, open_app


@pytest.fixture
def no_model(monkeypatch):
    monkeypatch.setattr(ai, "models", list)


def has(elements, text):
    return any(text in str(e.value) for e in elements)


def test_the_scan_leads_to_the_workflow(monkeypatch, tmp_path, no_model):
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Home"))
    step = next(b for b in at.button if str(b.key).startswith("idea_") and b.label == "ML workflow")
    clean(step.click().run())
    assert "ML workflow" in at.title[0].value and at.session_state["goals"]
    clean(at.button(key="btn_step_1").click().run())
    assert "Data quality" in at.title[0].value and has(at.markdown, "**Step ")
    clean(at.button(key="btn_workflow").click().run())
    clean(at.button(key="btn_step_3").click().run())
    assert "Machine learning" in at.title[0].value


def test_the_workflow_follows_a_model(monkeypatch, tmp_path, no_model):
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "ML workflow"))
    assert at.button(key="btn_step_1").disabled
    target = next(s for s in at.selectbox if str(s.key).startswith("goal_target_"))
    clean(target.select("Purchased").run())
    clean(at.button(key="btn_goal").click().run())
    clean(at.button(key="btn_step_1").click().run())
    clean(at.button(key="menu_Explore data").click().run())
    clean(at.button(key="btn_workflow_next").click().run())
    assert at.selectbox(key="ml_cls_target").value == "Purchased" and at.session_state["open_ml"].endswith("Classification")
    clean(at.selectbox(key="ml_cls_algo").select("Random Forest").run())
    clean(at.multiselect(key="ml_cls_features").set_value(["Age", "EstimatedSalary"]).run())
    clean(at.button(key="btn_run_cls").click().run())
    assert has(at.markdown, "Improvements are not tested yet")           # the line at the top knows what was just done
    clean(at.button(key="btn_workflow").click().run())
    assert has(at.markdown, "the goal is reached") and has(at.markdown, "Guessing finds 50%")
    clean(at.button(key="btn_step_5").click().run())                      # the choices and the result are still there
    assert at.selectbox(key="ml_cls_algo").value == "Random Forest" and at.multiselect(key="ml_cls_features").value == ["Age", "EstimatedSalary"]
    assert any(b.key == "btn_improve_cls" for b in at.button) and not has(at.caption, "choices above have changed")


def test_groups_become_the_target_of_a_classifier(monkeypatch, tmp_path, no_model):
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Machine learning"))
    clean(at.multiselect(key="mselect_uns_feats").set_value(["Age", "EstimatedSalary"]).run())
    clean(at.button(key="btn_compare").click().run())
    use = [b for b in at.button if b.key == "btn_use_compare"]
    if use:
        clean(use[0].click().run())
    clean(at.selectbox(key="select_uns_algo").select(cc.KMEANS).run())
    clean(at.button(key="btn_run_kmeans").click().run())
    clean(at.text_input(key="label_name_cluster").set_value("Type").run())
    clean(at.button(key="btn_label_train_cluster").click().run())
    assert at.selectbox(key="ml_cls_target").value == "Type" and at.session_state["open_ml"].endswith("Classification")
    clean(at.multiselect(key="ml_cls_features").set_value(["Age", "EstimatedSalary"]).run())
    assert has(at.info, "the groups are not predicted from themselves")
    clean(at.button(key="btn_run_cls").click().run())
    assert has(at.success, "Target: Type") and has(at.warning, "proves nothing new")
    clean(at.button(key="menu_Statistics").click().run())                 # the column is there on the other pages
    assert has(at.caption, "Groups as columns: Type")
    clean(at.button(key="menu_Machine learning").click().run())
    assert at.selectbox(key="ml_cls_target").value == "Type"
    clean(at.button(key="btn_run_kmeans").click().run())
    clean(at.button(key="btn_label_remove_cluster_0").click().run())
    assert "Type" not in at.selectbox(key="ml_cls_target").options and not has(at.caption, "Groups as columns")


@pytest.mark.parametrize("dataset", ["Social_Network_Ads.csv", "financial_test_data.csv"])
def test_unusual_rows_in_the_app(monkeypatch, tmp_path, dataset):
    asked = []
    monkeypatch.setattr(ai, "models", lambda: [("good", 3_000_000_000)])
    monkeypatch.setattr(ai, "suggest_model", lambda found, free, ready=(): "good")
    monkeypatch.setattr(ai, "thinks_aloud", lambda m: False)
    monkeypatch.setattr(ai, "chat", lambda model, system, user, longest=500: asked.append(user) or iter(["What it shows: Some rows differ a lot from the rest."]))
    at = clean(open_app(monkeypatch, tmp_path, dataset, "Machine learning"))
    clean(at.selectbox(key="select_uns_algo").select("Anomaly Detection").run())
    clean(at.button(key="btn_run_anomaly").click().run())
    assert has(at.success, "marked as unusual")
    clean(at.button(key="btn_explain_anomaly").click().run())
    assert has(at.markdown, "Some rows differ") and "candidates" in asked[0]
    clean(at.button(key="btn_label_anomaly").click().run())
    assert has(at.caption, "Groups as columns: Unusual row") and has(at.success, "marked as unusual")


def test_the_assistant_reads_the_scan_without_holding_up_the_page(monkeypatch, tmp_path):
    def slow(model, system, user, longest=500):
        time.sleep(3)
        yield "Start with: Check the data first and then compare the groups."
    monkeypatch.setattr(ai, "models", lambda: [("good", 3_000_000_000)])
    monkeypatch.setattr(ai, "suggest_model", lambda found, free, ready=(): "good")
    monkeypatch.setattr(ai, "chat", slow)
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Home"))
    at.session_state["new_upload"] = True                                  # what an upload does
    clean(at.run())
    assert has(at.info, "is reading the scan")
    time.sleep(3.5)
    clean(at.run())
    assert has(at.markdown, "compare the groups") and at.button(key="btn_scan_ai").disabled


def test_every_page_in_the_workflow_opens_for_every_kind(monkeypatch, tmp_path, no_model):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "ML workflow"))
    for kind in (scan.GROUPS, scan.UNUSUAL):
        clean(next(r for r in at.radio if str(r.key).startswith("goal_kind_")).set_value(kind).run())
        clean(at.button(key="btn_goal").click().run())
        clean(at.button(key="btn_step_3").click().run())
        assert at.session_state["open_ml"].startswith("🔍") and (at.selectbox(key="select_uns_algo").value == "Anomaly Detection") == (kind == scan.UNUSUAL)
        clean(at.button(key="btn_workflow").click().run())


def test_dbscan_finds_unusual_rows_in_the_app(monkeypatch, tmp_path, no_model):
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Machine learning"))
    clean(at.selectbox(key="select_uns_algo").select("Anomaly Detection").run())
    clean(at.radio(key="anomaly_method").set_value("DBSCAN").run())
    start = at.slider(key="anomaly_eps").value
    clean(at.button(key="btn_run_anomaly").click().run())
    assert has(at.success, "marked as unusual")
    clean(at.button(key="menu_Statistics").click().run())                 # the method and the result are still there afterwards
    clean(at.button(key="menu_Machine learning").click().run())
    assert at.radio(key="anomaly_method").value == "DBSCAN" and at.slider(key="anomaly_eps").value == start and has(at.success, "marked as unusual")
    clean(at.slider(key="anomaly_eps").set_value(0.01).run())
    clean(at.button(key="btn_run_anomaly").click().run())
    assert has(at.warning, "Raise the distance") or has(at.success, "marked as unusual")
    clean(at.slider(key="anomaly_need").set_value(20).run())             # a new suggestion follows the setting
    assert at.slider(key="anomaly_eps").value > 0.01
