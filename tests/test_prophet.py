"""Prophet next to SARIMAX: same inputs, same test dates, same table."""
import numpy as np
import pandas as pd
import pytest

from src import prophet_model as pm
from src import time_series as ts
from test_app import PARTS, clean, open_app

pytestmark = pytest.mark.skipif(not pm.available(), reason="prophet is not installed")
T = np.arange(72)


def monthly(values, freq="MS"):
    return pd.Series(np.asarray(values, float), index=pd.date_range("2018-01-01", periods=len(values), freq=freq))


SEASONAL = monthly(200 + 2 * T + 30 * np.sin(2 * np.pi * T / 12) + np.random.default_rng(0).normal(0, 2, 72))


def test_finds_trend_and_season_and_repeats_itself():
    train, test = SEASONAL.iloc[:-12], SEASONAL.iloc[-12:]
    state = np.random.get_state()[1].copy()
    a, b = (pm.predictor()(train, None, None, 12) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    assert (np.random.get_state()[1] == state).all()        # other random numbers in the app are left alone
    assert (a.index == test.index).all() and (a.lower_ci < a.forecast).all() and (a.forecast < a.upper_ci).all()
    assert (a.forecast - test).abs().mean() < 6
    assert {"trend", "yearly"} <= set(pm.components(train, steps=12))


def test_factors_are_used_and_gaps_are_allowed():
    x = pd.DataFrame({"trend": np.random.default_rng(1).normal(0, 1, 72)}, index=SEASONAL.index)    # a name Prophet reserves
    y = monthly(50 + 20 * x.trend.to_numpy())
    y.iloc[10] = np.nan
    ahead = pd.DataFrame({"trend": [0.0, 3.0]})
    out = pm.predictor()(y, x, ahead, 2).forecast
    assert out.iloc[1] - out.iloc[0] == pytest.approx(60, abs=6)


@pytest.mark.parametrize("freq,yearly,weekly", [("MS", 6, False), ("QS", 2, False), ("YS", False, False), ("D", False, True)])
def test_seasons_follow_the_data(freq, yearly, weekly):
    s = pm._seasons(monthly(np.arange(40), freq).index)
    assert (s["yearly_seasonality"], s["weekly_seasonality"]) == (yearly, weekly)


def test_both_models_are_tested_on_the_same_dates():
    kw = {"horizon": 6, "tests": 3, "min_train": 24}
    a = ts.backtest(SEASONAL, pm.predictor(), **kw)
    b = ts.backtest(SEASONAL, ts.sarimax_predictor((1, 1, 1), (0, 0, 0, 0)), **kw)
    assert a["folds"].trained_to.tolist() == b["folds"].trained_to.tolist() and not a["failed"]
    np.testing.assert_allclose(a["rows"].naive, b["rows"].naive)
    assert a["summary"]["MAE"] < b["summary"]["MAE"]


@pytest.mark.parametrize("k", ["u", "m"])
def test_both_models_in_the_app(monkeypatch, tmp_path, k):
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", PARTS[4])
    at.selectbox(key=f"ts_{k}_freq").select("Ukentlig (W)").run()
    clean(at.pills(key=f"ts_{k}_model").set_value(["SARIMAX", "Prophet"]).run())
    clean(at.button(key=f"btn_run_{k}_sarimax").click().run())
    clean(at.button(key=f"btn_run_{k}_backtest").click().run())
    assert [m.label for m in at.metric].count("Snittfeil (MAE)") == 2
    assert any("Modell" in d.value.columns and len(d.value) == 3 for d in at.dataframe)


def test_works_without_the_package(monkeypatch, tmp_path):
    monkeypatch.setattr(pm, "available", lambda: False)
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", PARTS[4]))
    assert any("ikke installert" in c.value for c in at.caption)


def test_parts_chart_for_daily_data_with_holidays_and_growing_season():
    from src import viz_time as vt
    days = pd.date_range("2023-01-01", periods=800)
    y = pd.Series(100 + days.dayofweek * 5.0, index=days)
    y[days.strftime("%m-%d") == "05-17"] = 20
    parts = pm.components(y, steps=30, mode="multiplicative", country="NO")
    assert list(parts) == ["trend", "yearly", "weekly", "holidays"]
    assert parts.holidays["2023-05-17"] < -0.1 and abs(parts.holidays["2023-05-19"]) < 0.01
    assert len(vt.forecast_parts(parts, days[-1], pm.PARTS, True, "x").axes) == 4
