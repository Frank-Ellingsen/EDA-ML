"""Rolling backtest of the SARIMAX forecasts."""
import numpy as np
import pandas as pd
import pytest

from src import time_series as ts
from test_app import PARTS, clean, open_app


def monthly(values):
    return pd.Series(np.asarray(values, float), index=pd.date_range("2015-01-01", periods=len(values), freq="MS"))


def test_origins_fill_the_end_without_overlap_when_there_is_room():
    assert ts.backtest_origins(100, 10, 4, 20) == [60, 70, 80, 90]
    assert ts.backtest_origins(40, 12, 5, 20) == [20, 22, 24, 26, 28]
    assert ts.backtest_origins(33, 12, 5, 20) == [20, 21]      # shorter series: fewer tests
    assert ts.backtest_origins(30, 12, 5, 20) == []


def test_errors_are_actual_minus_forecast_and_match_the_series():
    y = monthly(100 + 3 * np.arange(60) + np.random.default_rng(0).normal(0, 1, 60))
    r = ts.backtest_sarimax(y, horizon=4, tests=5)
    d = r["rows"]
    assert len(d) == 20 and not r["overlap"] and not r["failed"]
    np.testing.assert_allclose(d.actual, y[d.period])
    np.testing.assert_allclose(d.error, d.actual - d.forecast)
    np.testing.assert_allclose(d.naive, y[d.trained_to])
    assert (d.trained_to < d.period).all() and r["summary"]["MAE"] < r["summary"]["Naive MAE"]


def test_a_test_never_sees_later_values(monkeypatch):
    rng = np.random.default_rng(1)
    y = monthly(rng.normal(50, 5, 60))
    x = pd.DataFrame({"x": rng.normal(0, 1, 60)}, index=y.index)
    first = ts.backtest_sarimax(y, x, "Historical mean", horizon=3, tests=3)["rows"]
    start = first.trained_to.min()
    y2, x2 = y.copy(), x.copy()
    y2[y2.index > start] += 1000
    x2[x2.index > start] += 1000
    second = ts.backtest_sarimax(y2, x2, "Historical mean", horizon=3, tests=3)["rows"]
    pick = lambda d: d[d.trained_to == start].forecast
    np.testing.assert_allclose(pick(first), pick(second))


def test_season_hint_comes_from_the_values():
    t = np.arange(72)
    assert ts.season_hint(monthly(t + 20 * np.sin(2 * np.pi * t / 12)), "MS") == 12
    assert ts.season_hint(monthly(np.random.default_rng(2).normal(size=72)), "MS") == 0
    assert ts.season_hint(monthly(5.0 * t), "MS") == 0


def test_gaps_short_series_and_failed_dates(monkeypatch):
    y = monthly(np.arange(40.0))
    y.iloc[-2] = np.nan
    assert len(ts.backtest_sarimax(y, horizon=4, tests=2)["rows"]) == 7      # empty period is not scored
    with pytest.raises(ValueError, match="too short"):
        ts.backtest_sarimax(y.iloc[:14], horizon=6)
    fit, calls = ts._fit, []

    def sometimes(train, *a):
        calls.append(len(train))
        if len(calls) == 1:
            raise np.linalg.LinAlgError
        return fit(train, *a)
    monkeypatch.setattr(ts, "_fit", sometimes)
    r = ts.backtest_sarimax(y, horizon=4, tests=3)
    assert len(r["failed"]) == 1 and r["summary"]["Tests"] == 2


@pytest.mark.parametrize("k", ["u", "m"])
def test_backtest_in_the_app(monkeypatch, tmp_path, k):
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", PARTS[4])
    at.selectbox(key=f"ts_{k}_freq").select("Weekly (W)").run()
    clean(at.button(key=f"btn_run_{k}_sarimax").click().run())
    clean(at.button(key=f"btn_run_{k}_backtest").click().run())
    labels = [m.label for m in at.metric]
    assert "Mean error (MAE)" in labels and "Error on test periods (MAE)" in labels      # both results stay
    at.slider(key=f"ts_{k}_horizon").set_value(1).run()
    assert "Mean error (MAE)" not in [m.label for m in clean(at).metric]                # other settings: old result is gone
