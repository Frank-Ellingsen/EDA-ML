"""Choosing columns, the control, training, tested improvements and the written summary, in the app."""
import numpy as np
import pandas as pd
import pytest

from src import assistant as ai
from src import reduce as rd
from src.registry import Registry
from test_app import clean, open_app


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(ai, "models", lambda: [("good", 3_000_000_000)])
    monkeypatch.setattr(ai, "suggest_model", lambda found, free, ready=(): "good")
    monkeypatch.setattr(ai, "thinks_aloud", lambda m: False)
    return clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Machine learning"))


def has(elements, text):
    return any(text in e.value for e in elements)


def test_from_columns_to_a_written_summary(app, monkeypatch, tmp_path):
    at = app
    clean(at.selectbox(key="ml_cls_target").select("Purchased").run())
    clean(at.multiselect(key="ml_cls_features").set_value(["User ID", "Gender", "Age", "EstimatedSalary"]).run())
    clean(at.button(key="btn_drop_cls").click().run())
    assert at.multiselect(key="ml_cls_features").value == ["Gender", "Age", "EstimatedSalary"]
    clean(at.button(key="btn_rank_cls").click().run())
    clean(at.button(key="btn_use_rank_cls").click().run())
    assert set(at.multiselect(key="ml_cls_features").value) == {"Age", "EstimatedSalary"}
    clean(at.selectbox(key="cls_way").select(rd.COMPONENTS).run())
    clean(at.button(key="btn_run_cls").click().run())
    assert has(at.caption, "Merged 2 prepared columns")

    asked = []
    monkeypatch.setattr(ai, "chat", lambda model, system, user, longest=500: asked.append(user) or iter(["What it shows: It finds most buyers. ", "Sales rise by 777."]))
    clean(at.button(key="btn_explain_cls").click().run())
    assert has(at.markdown, "finds most buyers") and not has(at.markdown, "777") and "Verdict" in asked[0] and has(at.caption, "1 sentence did not match")
    clean(at.button(key="btn_improve_cls").click().run())          # the result is still there, with the tests below it
    assert any("Result" in d.value for d in at.dataframe) and has(at.caption, "Merged 2 prepared columns")
    use = [b for b in at.button if b.key == "btn_apply_cls"]
    if use:
        clean(use[0].click().run())
        assert has(at.caption, "The choices above have changed")
    clean(at.button(key="btn_save_cls").click().run())
    assert "Merged" in Registry(tmp_path).query("SELECT params FROM model").params[0]

    def broken(*a, **k):
        raise RuntimeError("out of memory")
        yield
    monkeypatch.setattr(ai, "chat", broken)
    clean(at.button(key="btn_explain_cls").click().run())
    assert has(at.warning, "out of memory")


def test_a_tested_change_is_put_to_use(app):
    """Every kind of change reaches its control, also the ones that are not on the page yet."""
    from src.ui import supervised_page
    at = app
    clean(at.selectbox(key="ml_cls_target").select("Purchased").run())
    clean(at.selectbox(key="ml_cls_algo").select("Decision Tree").run())
    for key, value in {"hp_max_depth": 2, "chk_balance": True, "cls_way": rd.STRONGEST, "cls_count": 2}.items():
        at.session_state[key] = value
    clean(at.run())
    assert at.slider(key="hp_max_depth").value == 2 and at.checkbox(key="chk_balance").value and at.slider(key="cls_count").value == 2 and not at.warning
    assert set(supervised_page.CONTROL.values()) == {"chk_balance", "hp_max_depth", "hp_C", "hp_knn_k"}


def test_a_leak_stops_the_training_until_told_otherwise(monkeypatch, tmp_path):
    r = np.random.default_rng(1)
    d = pd.DataFrame({"zz": r.normal(size=300), "kk": r.normal(size=300)})
    d["ø"] = (d.zz * 5 + 2).round(6)
    folder = tmp_path / "f"
    folder.mkdir()
    d.to_csv(folder / "leak.csv", index=False)
    from streamlit.testing.v1 import AppTest
    page = f"""
import pandas as pd
from src.ui import supervised_page
supervised_page.render_regression(pd.read_csv(r"{folder / 'leak.csv'}"), ["zz", "kk", "ø"], r"{folder / 'leak.csv'}", "t", "t")
"""
    monkeypatch.setattr(ai, "models", list)
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    at = clean(AppTest.from_string(page, default_timeout=60).run())
    assert at.button(key="btn_run_reg").disabled and has(at.warning, "Not ready")
    clean(at.checkbox(key="reg_anyway").check().run())
    assert not at.button(key="btn_run_reg").disabled
    clean(at.button(key="btn_drop_reg").click().run())
    assert at.multiselect(key="ml_reg_features").value == ["kk"] and not has(at.warning, "Not ready")
    clean(at.button(key="btn_run_reg").click().run())
    assert has(at.warning, "Do not use this model") and at.button(key="btn_explain_reg").disabled
    clean(at.selectbox(key="ml_reg_target").select("kk").run())      # another target: new columns, the old result is marked
    assert "kk" not in at.multiselect(key="ml_reg_features").value and has(at.caption, "The choices above have changed")


def test_pca_stays_on_the_page(app):
    at = app
    clean(at.selectbox(key="select_uns_algo").select("PCA Dimensionality Reduction").run())
    n = len(at.multiselect(key="mselect_uns_feats").value)
    clean(at.button(key="btn_run_pca").click().run())
    assert n >= 2 and has(at.info, "keep 80%")
    clean(at.run())
    assert has(at.info, "keep 80%") and any("A high value means" in x.value for x in at.dataframe)
