"""The Time Profile tab and the line chart in the running app."""
import pytest

from test_app import PARTS, clean, open_app

ERP, FIN = "simulated_erp_oppvekst_2026.csv", "financial_test_data.csv"


def trend(monkeypatch, tmp_path, dataset, groups, value):
    at = open_app(monkeypatch, tmp_path, dataset, PARTS[1])
    at.multiselect(key="mselect_group_cols").set_value(groups).run()
    at.selectbox(key="select_group_target").select(value).run()
    return clean(at.radio(key="radio_chart_type").set_value("Line Trend Chart").run())


def test_profile_tab(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, FIN, PARTS[0]))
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
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", PARTS[0]))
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
    assert at.multiselect(key="tr_lines").value == ["Funksjon", "Prosjekt", "Aktivitet", "Konto"]
    assert any("not reported yet" in c.value for c in at.caption)


def test_line_without_date_suggests_bars(monkeypatch, tmp_path):
    at = trend(monkeypatch, tmp_path, FIN, ["Department"], "Actual")
    assert any("**Date**" in i.value and "bar chart" in i.value for i in at.info)
    assert not at.get("plotly_chart")
