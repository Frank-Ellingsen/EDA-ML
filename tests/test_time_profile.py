"""Calculations behind the interactive time charts."""
import numpy as np
import pandas as pd
import pytest

from src import infer
from src import time_profile as tp
from src import viz_interactive as vi
from src.data_pipeline import read_and_clean


@pytest.fixture(scope="module")
def erp():
    return read_and_clean("data/simulated_erp_oppvekst_2026.csv")


def col(df, start):
    return next(c for c in df.columns if c.lower().startswith(start))


def test_date_columns_recognises_text_and_years_but_not_codes():
    df = pd.DataFrame({"iso": ["2026-01-01", "2026-02-01"], "no": ["31.12.2025", "01.02.2026"],
                       "code": ["20110", "20120"], "version": ["1.2", "1.3"], "year": [2024, 2025],
                       "amount": [1200, 2650], "constant": ["2026-01-01"] * 2,
                       "real": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    assert set(tp.date_columns(df)) == {"iso", "no", "year", "real"}


def test_parse_dates_day_and_month_order():
    parse = lambda *v: tp.parse_dates(pd.Series(v)).dt.strftime("%Y-%m-%d").tolist()
    assert parse("04.03.2026", "2026-03-04") == ["2026-03-04", "2026-03-04"]
    assert parse("03/04/2026", "03/25/2026") == ["2026-03-04", "2026-03-25"]
    assert tp.parse_dates(pd.Series([2024, 2025], name="year")).dt.year.tolist() == [2024, 2025]


def test_missing_period_is_empty_not_zero():
    df = pd.DataFrame({"d": ["2026-01-05", "2026-03-05"], "v": [1.0, 2.0]})
    out = tp.aggregate(df, "d", "v", "Month", "sum").iloc[:, 0]
    assert len(out) == 3 and np.isnan(out.iloc[1])
    assert tp.count_gaps(out) == 1


def test_weekends_are_not_gaps_in_weekday_data():
    df = pd.DataFrame({"d": pd.bdate_range("2026-01-01", periods=30), "v": 1.0})
    assert tp.count_gaps(tp.aggregate(df, "d", "v", "Day", "sum").iloc[:, 0]) == 0


def test_year_to_date_quarters_use_last_month_per_line(erp):
    budget = col(erp, "rev.bud. hiå")
    assert infer.measure_kind(erp, "Dato", budget).how == "last"
    out = tp.aggregate(erp, "Dato", budget, "Quarter", "last", lines=infer.line_columns(erp, "Dato")).iloc[:, 0]
    dates = pd.to_datetime(erp["Dato"])
    assert out.tolist() == [erp.loc[dates.dt.month == m, budget].sum() for m in (3, 6, 9, 12)]


def test_groups_add_up_to_the_total(erp):
    budget, lines = col(erp, "rev.bud. hiå"), infer.line_columns(erp, "Dato")
    total = tp.aggregate(erp, "Dato", budget, "Month", "last", lines=lines).iloc[:, 0]
    parts = tp.aggregate(erp, "Dato", budget, "Month", "last", groups=["Ansvar"], lines=lines)
    assert parts.shape[1] == 11
    pd.testing.assert_series_equal(parts.sum(axis=1), total, check_names=False)


def test_last_value_keeps_a_line_without_a_new_row_until_year_end():
    df = pd.DataFrame({"d": ["2026-01-31", "2026-01-31", "2026-02-28", "2027-01-31"], "Konto": ["a", "b", "a", "a"],
                       "v hiå": [10, 5, 20, 1]})
    out = tp.aggregate(df, "d", "v hiå", "Month", "last", lines=["Konto"]).iloc[:, 0].dropna()
    assert out.tolist() == [15, 25, 1]


def test_unreported_actuals_are_hidden(erp):
    masked, last = tp.hide_unreported(erp, "Dato")
    actual, budget = col(erp, "regnskap hiå"), col(erp, "rev.bud. hiå")
    late = pd.to_datetime(erp["Dato"]) > "2026-08-31"
    assert set(last.values()) == {pd.Timestamp("2026-08-31")} and len(last) == 4
    assert masked.loc[late, actual].isna().all() and masked.loc[~late, actual].notna().all()
    assert masked[budget].notna().all() and erp[actual].notna().all()


def test_percent_columns_are_averaged_across_lines():
    df = pd.DataFrame({"d": ["2026-01-31"] * 2, "Konto": ["a", "b"], "Forbruks %": [50.0, 100.0]})
    assert tp.aggregate(df, "d", "Forbruks %", "Month", "last", lines=["Konto"]).iloc[0, 0] == 75


def test_index_and_change():
    w = pd.DataFrame({"a": [50.0, 75.0, np.nan, 100.0], "zero": [0.0, 1.0, 2.0, 3.0], "late": [np.nan, 10.0, 20.0, 5.0]})
    idx, skipped = tp.transform(w, "Index (start = 100)")
    assert idx["a"].dropna().tolist() == [100, 150, 200] and idx["late"].dropna().tolist() == [100, 200, 50]
    assert skipped == ["zero"] and "zero" not in idx
    chg, _ = tp.transform(w, "% change")
    assert chg["a"].iloc[1] == 50 and chg["a"].iloc[2:].isna().all()     # no change across a gap


def test_rolling_keeps_gaps():
    s = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0, 5.0]})
    assert np.isnan(tp.rolling_mean(s, 3)["a"].iloc[2])


def test_unusual_points():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(100, 2, 60))
    s.iloc[30] = 160
    flags = tp.unusual_points(s)
    assert flags.iloc[30] and flags.sum() <= 4
    flat = pd.Series([5.0] * 30)
    assert not tp.unusual_points(flat).any()
    flat.iloc[10] = 9
    assert tp.unusual_points(flat).tolist().index(True) == 10
    assert not tp.unusual_points(pd.Series(np.arange(24.0))).any()       # a steady trend is not unusual


def test_too_many_periods_is_refused():
    df = pd.DataFrame({"d": ["1900-01-01", "2026-01-01"], "v": [1, 2]})
    with pytest.raises(ValueError, match="coarser"):
        tp.aggregate(df, "d", "v", "Hour", "sum")


def test_incomplete_first_and_last_period():
    daily = pd.Series(pd.date_range("2026-01-01", "2026-09-07"))
    assert tp.incomplete_ends(daily, "Month") == (False, True)
    assert tp.incomplete_ends(daily, "Day") == (False, False)
    assert tp.incomplete_ends(pd.Series(pd.date_range("2026-01-15", "2026-03-31")), "Month") == (True, False)
    for stamp in ("MS", "M"):       # one row per month, dated first or last day
        assert tp.incomplete_ends(pd.Series(pd.date_range("2026-01-01", periods=9, freq=stamp)), "Month") == (False, False)


def test_title_ignores_incomplete_ends():
    s = pd.Series([1.0] + [100.0] * 8 + [5.0])
    assert "unchanged" in tp.movement(s, "Budget", (True, True))
    assert tp.movement(pd.Series([100.0, 120.0]), "Budget") == "Budget rose 20%: last period against the first"


def test_largest_group_is_the_total_not_the_average():
    w = pd.DataFrame({"few": [90.0, np.nan, np.nan], "steady": [50.0, 50.0, 50.0]})
    assert tp.by_size(w, "sum").columns[0] == "steady" and tp.by_size(w, "mean").columns[0] == "few"


def test_lone_points_get_a_marker_and_only_three_groups_are_coloured():
    i = pd.date_range("2026-01-01", periods=5, freq="MS")
    w = pd.DataFrame({k: [n, np.nan, n, n, n] for n, k in enumerate("abcde", start=1)}, index=i)
    fig = vi.trend_figure(tp.by_size(w), None, "t", "s", "Month")
    top = next(t for t in fig.data if t.name == "e")
    assert top.marker.size[0] > 0 and top.marker.size[3] == 0
    assert sum(t.line.color == vi.OTHER for t in fig.data) == 2


def test_panels_share_the_scale():
    i = pd.date_range("2026-01-01", periods=3, freq="MS")
    fig = vi.panels_figure(pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}, index=i), None, "t", "s", "Month")
    # Set explicitly: with a fixed x-range Plotly leaves linked axes at -1..4 and the panels look empty
    assert fig.layout.yaxis.range == fig.layout.yaxis2.range
    assert fig.layout.yaxis.range[0] < 1 and fig.layout.yaxis.range[1] > 30


@pytest.mark.parametrize("step,label", [("1min", "1 minute"), ("15min", "15 minutes"), ("60min", "Hour"), ("180min", "3 hours"),
                                        ("D", "Day"), ("B", "Day"), ("W", "Week"), ("MS", "Month"), ("QS", "Quarter"),
                                        ("YS", "Year")])
def test_detects_granularity_with_a_hole(step, label):
    t = pd.Series(pd.date_range("2020-01-01 00:59", periods=40, freq=step)).drop(20)
    assert tp.detect_granularity(t) == label


def test_uneven_times_count_as_daily():
    rng = np.random.default_rng(0)
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.uniform(0, 60 * 24 * 60, 400), unit="min")
    assert tp.detect_granularity(pd.Series(t)) == "Day"


@pytest.mark.parametrize("base,period,window", [("Hour", "Day", 24), ("Hour", "Week", 168), ("15 minutes", "Day", 96),
                                                ("Day", "Week", 7), ("Day", "Year", 365), ("Month", "Year", 12),
                                                ("Week", "Month", 4), ("Hour", "Hour", 1)])
def test_rolling_window(base, period, window):
    assert tp.rolling_window(base, period) == window


def test_weekday_data_uses_a_five_day_week():
    assert tp.rolling_window("Day", "Week", weekdays_only=True) == 5


def test_hourly_series_matches_pandas_rolling_mean():
    t = pd.date_range("2026-01-13 00:59", periods=100, freq="60min")
    df = pd.DataFrame({"time": t.strftime("%m/%d/%y %H:%M"), "temperature": np.arange(100.0)})
    parsed = tp.parse_dates(df["time"])
    assert tp.longer_periods("Hour", parsed) == ["Hour", "Day"]
    s = tp.aggregate(df, "time", "temperature", "Hour", "mean")
    got = tp.rolling_mean(s, 24).iloc[:, 0].to_numpy()
    np.testing.assert_allclose(got[23:], pd.Series(np.arange(100.0)).rolling(24).mean()[23:])


def test_exponential_smoothing_follows_a_jump_faster_and_keeps_gaps():
    s = pd.DataFrame({"a": [0.0] * 48 + [10.0] * 12})
    ewm, rolled = tp.exponential_mean(s, 24)["a"], tp.rolling_mean(s, 24)["a"]
    np.testing.assert_allclose(ewm, s["a"].ewm(alpha=2 / 25).mean())
    assert ewm.iloc[53] > rolled.iloc[53]
    s.iloc[10] = np.nan
    assert np.isnan(tp.exponential_mean(s, 24)["a"].iloc[10])


def test_daily_swing_is_not_unusual_but_a_spike_is():
    rng = np.random.default_rng(2)
    hours = np.arange(24 * 30)
    s = pd.Series(15 + 10 * np.sin(hours / 24 * 2 * np.pi) + rng.normal(0, 0.5, len(hours)),
                  index=pd.date_range("2026-01-01", periods=len(hours), freq="60min"))
    s.iloc[300] += 15
    flags = tp.unusual_points(s, tp.day_length("Hour"))
    assert flags.iloc[300] and flags.sum() <= 5


def test_quiet_nights_do_not_make_normal_days_unusual():
    rng = np.random.default_rng(3)
    hours = np.arange(24 * 60)
    sun = np.clip(np.sin((hours % 24 - 6) / 12 * np.pi), 0, None) * np.repeat(rng.uniform(700, 900, 60), 24)
    s = pd.Series(sun, index=pd.date_range("2026-01-01", periods=len(hours), freq="60min"))
    assert tp.unusual_points(s, 24).mean() < 0.01


@pytest.mark.parametrize("fmt", ["%m/%d/%Y %H:%M", "%d.%m.%Y", "%Y-%m-%d %H:%M:%S", "%m/%d/%y", "%d-%m-%Y %H:%M"])
def test_fast_and_free_date_reading_agree(fmt):
    t = pd.Series(pd.date_range("2026-01-20", periods=60, freq="D"))
    assert tp.parse_dates(t.dt.strftime(fmt)).tolist() == t.tolist()
    mixed = pd.concat([t.dt.strftime(fmt), pd.Series(["2026-05-31", None, "not a date"])], ignore_index=True)
    out = tp.parse_dates(mixed)
    assert out[60] == pd.Timestamp("2026-05-31") and out[61:].isna().all() and out[:60].tolist() == t.tolist()
