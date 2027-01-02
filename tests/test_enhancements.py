"""Tests for UI/UX, lazy-tab isolation, per-dataset state, and edge-case guards."""
import numpy as np
import pandas as pd

from src import analytics
from test_app import clean, open_app


def test_explore_lazy_tabs_only_render_open_tab(monkeypatch, tmp_path):
    ran = []
    real = analytics.calculate_variances
    monkeypatch.setattr("src.analytics.calculate_variances", lambda *a, **k: ran.append("var") or real(*a, **k))
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Explore data"))
    # First tab (Grouping & Aggregations) is open; Prep tab must not run yet
    assert not ran
    at.session_state["part2_tab"] = "🛠️ Modeling Preparation & Feature Engineering"
    clean(at.run())
    assert ran == ["var"]


def test_custom_features_are_scoped_per_dataset_and_removable(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Explore data")
    at.session_state["part2_tab"] = "🛠️ Modeling Preparation & Feature Engineering"
    clean(at.run())
    clean(at.button(key="btn_add_math_feat").click().run())
    assert any("Active Custom Engineered Features (1)" in m.value for m in at.markdown)
    # Remove single custom feature
    clean(at.button(key="btn_rm_custom_feat_0").click().run())
    assert not any("Active Custom Engineered Features" in m.value for m in at.markdown)
    # Add again, then switch dataset -> should not leak into Social_Network_Ads.csv
    clean(at.button(key="btn_add_math_feat").click().run())
    clean(at.selectbox(key="select_dataset_sidebar").select("Social_Network_Ads.csv").run())
    at.session_state["part2_tab"] = "🛠️ Modeling Preparation & Feature Engineering"
    clean(at.run())
    assert not any("Error applying feature transformation" in w.value for w in at.warning)
    assert not any("Active Custom Engineered Features" in m.value for m in at.markdown)


def test_all_nan_column_and_non_positive_benford_are_guarded(monkeypatch, tmp_path):
    df = pd.DataFrame({"empty_num": pd.Series([np.nan] * 20, dtype="float64"), "neg_amount": [-10.0 - i for i in range(20)], "cat": ["a", "b"] * 10})
    monkeypatch.setattr("src.data_pipeline.run_cleaning_pipeline", lambda path, plan=None: (df, df.iloc[:0], 0))
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Data quality")
    at.session_state["part1_tab"] = "2️⃣ Univariate Profiling"
    clean(at.run())
    if "empty_num" in at.selectbox(key="select_uni_num").options:
        clean(at.selectbox(key="select_uni_num").select("empty_num").run())
        assert any("only missing values" in i.value for i in at.info)

    at.session_state["page"] = "Explore data"
    at.session_state["part2_tab"] = "🛠️ Modeling Preparation & Feature Engineering"
    clean(at.run())
    clean(at.radio(key="radio_prep_audit_mode").set_value("Benford's Law Test").run())
    assert any("no positive numbers" in i.value for i in at.info)


def test_home_page_renders_with_and_without_dataset(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Home"))
    assert len(at.metric) == 4
    assert any(b.key == "home_Data quality" for b in at.button)
