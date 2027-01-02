"""Worksheets made for people and not for programs: filters above the table, names that come back, empty rows and packed text."""
import pandas as pd
import pytest

from src import reader
from src.data_pipeline import read_and_clean
from src.ui import home_page
from test_app import clean, open_app

BODY = [[f"item {i}", i * 3, i / 4] for i in range(1, 21)]
NAMES = ["zq", "wv", "kx"]


def sheet(path, rows):
    pd.DataFrame(rows).to_excel(path, header=False, index=False)
    return path


@pytest.mark.parametrize("above", [[["land", "(All)"]], [["land", "Norge"], ["type", "(All)"]], [["land", "Norge"], ["year", 2016]]])
def test_filters_above_a_pivot_table_are_passed_over(tmp_path, above):
    f = sheet(tmp_path / "a.xlsx", [*above, [None], NAMES, *BODY])
    d = read_and_clean(f)
    assert list(d) == NAMES and len(d) == 20 and d.wv.sum() == 630 and reader.layout(f).header == len(above) + 2


def test_a_small_table_above_another_is_not_taken_for_filters(tmp_path):
    f = sheet(tmp_path / "a.xlsx", [["place", "sold"], ["North", 4], ["South", 6], [None], ["p", "q"], ["a", 1], ["b", 2], ["c", 3]])
    assert reader.layout(f).header == 1


def test_a_place_for_criteria_above_the_table(tmp_path):
    f = sheet(tmp_path / "a.xlsx", [["Criteria:"], NAMES, [None], [None], NAMES, *BODY])
    d = read_and_clean(f)
    assert reader.layout(f).header == 5 and len(d) == 20 and d.wv.sum() == 630


@pytest.mark.parametrize("kind", ["xlsx", "csv"])
def test_names_that_come_back_are_left_out_and_counted(tmp_path, kind):
    rows = [NAMES, *BODY[:8], NAMES, *BODY[8:15], NAMES, *BODY[15:]]
    f = tmp_path / f"a.{kind}"
    sheet(f, rows) if kind == "xlsx" else f.write_text("\n".join(",".join(map(str, r)) for r in rows))
    plan, d = reader.layout(f), read_and_clean(f)
    assert plan.repeated == 2 and "2 rows that repeat the column names left out" in plan.notes()
    assert len(d) == 20 and d.wv.sum() == 630 and pd.api.types.is_integer_dtype(d.wv)


def test_empty_rows_are_left_out_and_counted(tmp_path):
    f = sheet(tmp_path / "a.xlsx", [NAMES, *BODY[:5], [None], *BODY[5:12], [None], [None], *BODY[12:]])
    plan, d = reader.layout(f), read_and_clean(f)
    assert plan.blank == 3 and "3 empty rows left out" in plan.notes() and len(d) == 20 and pd.api.types.is_integer_dtype(d.wv)


def test_a_csv_file_in_one_column_is_split(tmp_path):
    f = sheet(tmp_path / "a.xlsx", [["zq;wv;kx"]] + [[f'"x; {a}";{b};{c}'] for a, b, c in BODY])
    plan, d = reader.layout(f), read_and_clean(f)
    assert plan.packed == ";" and list(d) == NAMES and len(d) == 20 and d.wv.sum() == 630 and d.zq[0] == "x; item 1"


def test_sentences_in_one_column_are_not_split(tmp_path):
    f = sheet(tmp_path / "a.xlsx", [["what"]] + [[f"Good, but {'slow, and ' * (i % 4)}dear"] for i in range(20)])
    assert reader.layout(f).packed is None and read_and_clean(f).shape == (20, 1)


def test_years_as_names_have_no_decimals(tmp_path):
    f = sheet(tmp_path / "a.xlsx", [["Title", None, None], [None, 2011, 2012], *[[f"g{i}", i, i + 1.5] for i in range(6)]])
    assert list(read_and_clean(f))[1:] == ["2011", "2012"]


def test_a_file_without_a_table_says_what_to_do(monkeypatch, tmp_path):
    def nothing(*a, **k):
        raise ValueError("The sheet zz is empty.")
    monkeypatch.setattr(reader, "layout", nothing)
    import streamlit as st
    st.cache_data.clear()
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Home"))
    assert any("The sheet zz is empty." in w.value and "Dataset" in w.value for w in at.warning) and at.title
    assert not any(b.key == "btn_unreadable_reset" for b in at.button)
    monkeypatch.undo()
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    at.session_state["read_as"] = {"data\\financial_test_data.csv": {"sheet": None, "header": 1, "table": None}, "data/financial_test_data.csv": {"sheet": None, "header": 1, "table": None}}
    monkeypatch.setattr(reader, "layout", nothing)
    st.cache_data.clear()
    clean(at.run())
    assert any(b.key == "btn_unreadable_reset" for b in at.button)         # a choice that gives nothing can be undone
    st.cache_data.clear()


def test_home_shows_the_first_rows(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Home"))
    assert len(at.dataframe[0].value) == home_page.PREVIEW


def test_the_language_models_are_not_asked_for_on_every_click(monkeypatch, tmp_path):
    from src import assistant as ai
    asked = []
    monkeypatch.setattr(ai, "loaded", set)
    monkeypatch.setattr(ai, "models", lambda: asked.append(1) or [])
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Home"))
    clean(at.run())
    assert len(asked) == 2                 # it is off: look again, so that it is seen as soon as it is started
    monkeypatch.setattr(ai, "models", lambda: asked.append(1) or [("m:3b", 2_000_000_000)])
    clean(at.run())
    clean(at.run())
    assert len(asked) == 3


def test_a_date_is_shown_without_a_time_only_when_no_row_has_one():
    from src.ui.tables import dates
    d = pd.DataFrame({"a": pd.to_datetime(["2026-01-01", None]), "b": pd.to_datetime(["2026-01-01 08:30", "2026-01-02 00:00"]), "c": [1, 2], "d": pd.to_datetime([None, None])})
    assert list(dates(d)) == ["a"]


def test_the_only_grouping_column_is_the_one_that_is_measured(monkeypatch, tmp_path):
    df = pd.DataFrame({"zq": [0, 1, 2] * 20})
    monkeypatch.setattr("src.data_pipeline.run_cleaning_pipeline", lambda path, plan=None: (df, df.iloc[:0], 0))
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Statistics")
    at.session_state["part9_tab"] = "4 · Interval and test"
    clean(at.run())
    asked = at.selectbox(key="stat_t_ask")
    for question in asked.options:
        clean(at.selectbox(key="stat_t_ask").select(question).run())


def test_a_regression_where_no_row_is_complete_says_so():
    from src import stats_tests
    d = pd.DataFrame({"y": [1.0, 2.0, None, None], "x": [None, None, "a", "b"]})
    with pytest.raises(ValueError, match="No row has a value"):
        stats_tests.regression(d, "y", ["x"])


@pytest.mark.parametrize("years", [3, 4, 5])
def test_a_series_too_short_for_a_season_is_explained(monkeypatch, tmp_path, years):
    df = pd.DataFrame({"zq": pd.to_datetime([f"{2015 + i % years}-01-01" for i in range(30)]), "wv": [float(i % 7 + i) for i in range(30)]})
    monkeypatch.setattr("src.data_pipeline.run_cleaning_pipeline", lambda path, plan=None: (df, df.iloc[:0], 0))
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Forecasting"))
    assert years >= 4 or any("two full rounds" in i.value for i in at.info)


def test_a_date_that_is_the_only_number_is_not_forecast(monkeypatch, tmp_path):
    days = pd.date_range("2020-01-01", periods=60, freq="7D")
    df = pd.DataFrame({"zq": days.strftime("%Y%m%d").astype("int64"), "wv": ["a", "b", "c"] * 20})
    monkeypatch.setattr("src.data_pipeline.run_cleaning_pipeline", lambda path, plan=None: (df, df.iloc[:0], 0))
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Forecasting"))
    assert sum("no numeric column besides the date" in i.value for i in at.info) == 3
