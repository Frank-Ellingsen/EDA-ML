"""The Time Profile tab and the line chart in the running app."""
import pytest

from test_app import PARTS, clean, open_app

ERP, FIN = "simulated_erp_oppvekst_2026.csv", "financial_test_data.csv"


def trend(monkeypatch, tmp_path, dataset, groups, value):
    at = open_app(monkeypatch, tmp_path, dataset, PARTS[1])
    at.multiselect(key="mselect_group_cols").set_value(groups).run()
    at.selectbox(key="select_group_target").select(value).run()
    return clean(at.radio(key="radio_chart_type").set_value("Line Trend Chart").run())


TABS = ["1️⃣ Preliminary Data QA", "2️⃣ Univariate Profiling", "3️⃣ Multivariate Profiling", "4️⃣ Time Profile", "5️⃣ Types & Groups"]


def go(at, tab):
    at.session_state["part1_tab"] = TABS[tab]
    return clean(at.run())


def test_profile_tab(monkeypatch, tmp_path):
    at = go(open_app(monkeypatch, tmp_path, FIN, PARTS[0]), 3)
    assert len(at.get("plotly_chart")) == 1
    box = next(m for m in at.multiselect if m.label == "Numeric columns")
    clean(box.set_value(["Budget", "Actual"]).run())
    clean(at.selectbox(key="tp_freq_Date_Day").select("Month").run())
    clean(at.radio(key="tp_mode").set_value("Exponential smoothing").run())
    clean(at.radio(key="tp_mode").set_value("One value per period").run())
    assert {m.label: m.value for m in at.metric}["Periods"] == "9"
    clean(at.selectbox(key="tp_freq_Date_Day").select("Day").run())
    assert {m.label: m.value for m in at.metric}["Detected granularity"] == "Day"
    assert {m.label: m.value for m in at.metric}["Last date"] == "07 Sep 2026"


def test_profile_without_dates(monkeypatch, tmp_path):
    at = go(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", PARTS[0]), 3)
    assert any("No date column" in i.value for i in at.info) and not at.get("plotly_chart")


def test_trend_options(monkeypatch, tmp_path):
    at = trend(monkeypatch, tmp_path, FIN, ["Date", "Department"], "Actual")
    assert len(at.get("plotly_chart")) == 1
    for view in at.selectbox(key="tr_view").options:
        clean(at.selectbox(key="tr_view").select(view).run())
    clean(at.number_input(key="tr_window").set_value(4).run())
    clean(at.radio(key="tr_layout").set_value("Small panels").run())
    assert len(at.get("plotly_chart")) == 1


def test_year_to_date_defaults_to_last_value(monkeypatch, tmp_path):
    at = trend(monkeypatch, tmp_path, ERP, ["Dato", "Ansvar"], "Regnskap hiå. 2026")
    assert at.selectbox(key="tr_how_Regnskap hiå. 2026").value == "last"
    assert at.multiselect(key="tr_lines").value == ["Funksjon", "Konto"]
    assert any("not reported yet" in c.value for c in at.caption)


def test_line_without_date_suggests_bars(monkeypatch, tmp_path):
    at = trend(monkeypatch, tmp_path, FIN, ["Department"], "Actual")
    assert any("**Date**" in i.value and "bar chart" in i.value for i in at.info)
    assert not at.get("plotly_chart")


@pytest.mark.parametrize("dataset", [ERP, FIN])
def test_only_the_open_tab_is_drawn(monkeypatch, tmp_path, dataset):
    at = clean(open_app(monkeypatch, tmp_path, dataset, PARTS[0]))
    for tab, heading in enumerate(["1. Preliminary", "2. Univariate", "3. Multivariate", "4. Time Profile"]):
        headings = [h.value for h in go(at, tab).subheader]
        assert len(headings) == 1 and headings[0].startswith(heading)


def test_choices_survive_a_tab_change_but_not_a_new_dataset(monkeypatch, tmp_path):
    at = go(open_app(monkeypatch, tmp_path, FIN, PARTS[0]), 3)
    clean(at.selectbox(key="tp_freq_Date_Day").select("Month").run())
    next(m for m in at.multiselect if m.label == "Numeric columns").set_value(["Actual", "Spend"]).run()
    go(at, 1)
    clean(at.selectbox(key="select_uni_num").select("Spend").run())
    go(at, 0)
    go(at, 3)
    assert at.selectbox(key="tp_freq_Date_Day").value == "Month"
    assert next(m for m in at.multiselect if m.label == "Numeric columns").value == ["Actual", "Spend"]
    assert not at.warning           # no "default value and Session State" warning
    assert go(at, 1).selectbox(key="select_uni_num").value == "Spend"
    go(at, 3)
    clean(at.selectbox(key="select_dataset_sidebar").select(ERP).run())
    # Reset to the first measure of the new file; account codes such as Ansvar come last
    assert go(at, 1).selectbox(key="select_uni_num").value == "Periodisert_Budsjett"
