"""Fixes from the user test: which class the numbers are about, the address, the phone menu, methods that disagree and groups as a column."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_app import clean, open_app

from src import cluster_choice as cc
from src import machine_learning as ml
from src import service
from src.registry import Registry
from src.ui import courses_page, navigation


@pytest.fixture(scope="module")
def stays():
    """The rarer answer comes first in the alphabet, so the last class is the wrong one to report."""
    r = np.random.default_rng(3)
    x, z = r.normal(size=1500), r.normal(size=1500)
    return pd.DataFrame({"x": x, "z": z, "end": np.where(r.random(1500) < 1 / (1 + np.exp(2.6 - 1.8 * x)), "cancelled", "kept")})


def test_the_class_to_find():
    assert ml.class_to_find(["kept"] * 9 + ["cancelled"]) == "cancelled"
    assert ml.class_to_find([1] * 9 + [0]) == 1 and ml.class_to_find([True] * 9 + [False]) == True      # noqa: E712
    assert ml.class_to_find(["a", "b", "c"]) is None


@pytest.mark.parametrize("wanted", ["cancelled", "kept"])
def test_every_number_is_about_the_chosen_class(stays, wanted):
    res = ml.train_and_eval_classifier(stays[["x", "z"]], stays.end, model_name="Logistic Regression", positive=wanted)
    y, said, m = np.asarray(res["y_test"]), np.asarray(res["y_pred"]), res["metrics"]
    hit = ((y == wanted) & (said == wanted)).sum()
    assert res["positive"] == wanted
    assert m["Precision"] == pytest.approx(hit / (said == wanted).sum()) and m["Recall"] == pytest.approx(hit / (y == wanted).sum())
    assert (m["TP"], m["FN"], m["FP"]) == (hit, ((y == wanted) & (said != wanted)).sum(), ((y != wanted) & (said == wanted)).sum())
    assert m["ROC-AUC"] > 0.6
    coef = res["feature_importance"].set_index("Feature").Coefficient["x"]
    assert (coef > 0) == (wanted == "cancelled")                    # x raises the chance of a cancellation


def test_a_lower_threshold_finds_more_of_the_chosen_class_also_when_saved(stays, tmp_path):
    X, reg = stays[["x", "z"]], Registry(tmp_path / "reg")
    how = {"model_name": "Logistic Regression", "classification_mode": "Soft Classification"}
    high, low = (ml.train_and_eval_classifier(X, stays.end, threshold=t, **how) for t in (0.5, 0.2))
    assert low["positive"] == "cancelled" and low["metrics"]["Recall"] > high["metrics"]["Recall"]
    mid = service.register_result(reg, "stay", low, algorithm="Logistic Regression", target="end", is_classification=True, threshold=0.2)
    assert reg.get(mid)["classes"] == ["kept", "cancelled"]
    file = tmp_path / "new.csv"
    stays.assign(id=range(len(stays))).to_csv(file, index=False)
    out = service.score_file(reg, mid, file, "id", allow_unapproved=True)
    s = out["scored"]
    assert ((s.Probability_end >= 0.2) == (s.Predicted_end == "cancelled")).all()
    assert s.Probability_end.corr(stays.x) > 0.5                     # the probability of a cancellation
    assert out["drift"].set_index("feature").value.max() < 0.1       # the profile is about the same class
    reg.add_actuals(out["run_id"], s.row_key, stays.end)
    now, _ = service.run_performance(reg, out["run_id"])
    assert now["Recall"] == pytest.approx((s.Predicted_end[stays.end == "cancelled"] == "cancelled").mean())


def test_models_saved_before_the_choice_score_as_they_did(stays):
    res = ml.train_and_eval_classifier(stays[["x", "z"]], stays.end)
    old = ml.predict_on_unseen_data(res["model"], res["schema"], stays, "end")[0]
    assert np.allclose(old.Probability_end, res["model"].predict_proba(stays[["x", "z"]])[:, 1])
    with pytest.raises(ValueError, match="not one of the classes"):
        ml.predict_on_unseen_data(res["model"], res["schema"], stays, "end", positive="lost")


def test_the_page_names_the_class(stays, tmp_path, monkeypatch):
    stays.to_csv(tmp_path / "stays.csv", index=False)
    at = AppTest.from_file("../app.py", default_timeout=120)
    monkeypatch.setattr(courses_page, "UPLOADS", str(tmp_path))
    at.query_params["page"], at.query_params["upload"] = "Machine learning", "stays.csv"
    clean(at.run())
    at.selectbox(key="ml_cls_target").set_value("end").run()
    assert at.radio(key="ml_cls_positive").value == "cancelled"
    clean(at.button(key="btn_run_cls").click().run())
    assert any("finding **cancelled**" in m.value for m in at.markdown)
    first = next(m.value for m in at.metric if m.label == "Recall · cancelled")
    at.radio(key="ml_cls_positive").set_value("kept").run()
    clean(at.button(key="btn_run_cls").click().run())
    assert next(m.value for m in at.metric if m.label == "Recall · kept") != first


def test_the_address_brings_back_the_page_and_the_file(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Statistics")
    assert at.query_params["page"] in ("Statistics", ["Statistics"]) and "Social_Network_Ads.csv" in at.query_params["file"]
    new = AppTest.from_file("../app.py", default_timeout=120)
    new.query_params["page"], new.query_params["file"] = "Statistics", "Social_Network_Ads.csv"
    clean(new.run())
    assert new.selectbox(key="select_dataset_sidebar").value == "Social_Network_Ads.csv" and any("Statistics" in t.value for t in new.title)
    clean(new.button(key="menu_Glossary").click().run())
    assert any("Glossary" in t.value for t in new.title)             # the old address does not pull the user back


def test_an_upload_with_the_name_of_a_file_in_data_is_not_mixed_up(monkeypatch, tmp_path):
    pd.DataFrame({"mine": range(37), "other": np.arange(37) * 1.5}).to_csv(tmp_path / "Social_Network_Ads.csv", index=False)
    monkeypatch.setattr(courses_page, "UPLOADS", str(tmp_path))
    at = AppTest.from_file("../app.py", default_timeout=120)
    at.query_params["page"], at.query_params["upload"] = "Data quality", "Social_Network_Ads.csv"
    clean(at.run())
    assert any("Loaded 37 rows" in c.value for c in at.caption)
    assert "upload" in at.query_params and "file" not in at.query_params


def test_the_address_opens_only_uploads(monkeypatch, tmp_path):
    import streamlit as st
    (tmp_path / "up").mkdir()
    (tmp_path / "secret.csv").write_text("a\n1")
    (tmp_path / "up" / "mine.csv").write_text("a\n1")
    state = {}
    monkeypatch.setattr(courses_page, "UPLOADS", str(tmp_path / "up"))
    monkeypatch.setattr(st, "session_state", state)
    for name in ("../secret.csv", str(tmp_path / "secret.csv"), "missing.csv", ".."):
        courses_page.reopen(name)
        assert state == {}
    courses_page.reopen("mine.csv")
    assert state["course_file"].endswith("mine.csv")


def test_a_phone_gets_larger_targets_and_a_menu_that_closes():
    assert "max-width: 768px" in navigation.TOUCH and "48px" in navigation.TOUCH
    assert navigation.CLOSE % 1 != navigation.CLOSE % 2


def test_methods_that_disagree_are_seen():
    r = np.random.default_rng(0)
    d = pd.DataFrame(np.vstack([r.normal(0, 1, (900, 2)), r.normal(9, 0.6, (30, 2))]), columns=["p", "q"])      # 30 odd rows close to each other
    found = cc.anomalies(d, ["p", "q"], cc.LOCAL, 30 / 930)
    other, both, count = cc.second_opinion(d, ["p", "q"], found)
    assert other == cc.FOREST and count == 30 and both < 9
    assert cc.second_opinion(d, ["p", "q"], cc.anomalies(d, ["p", "q"], cc.BOTH, 0.05)) is None


def test_the_groups_can_be_added_right_after_they_are_found():
    from inspect import getsource

    from src.ui import anomaly_page, cluster_page
    for page in (anomaly_page, cluster_page):
        text = getsource(page.render)
        assert text.count("group_tools.as_labels(") == 1 and text.index("group_tools.as_labels(") < text.index("group_tools.space(")
