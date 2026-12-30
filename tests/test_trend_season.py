"""Regression with trend and season, and the suggestions read from the values."""
import os

import numpy as np
import pandas as pd
import pytest

from src import time_series as ts
from src import trend_season as tr
from test_app import PARTS, clean, open_app


def series(values, freq="MS", start="2018-01-01"):
    return pd.Series(np.asarray(values, float), index=pd.date_range(start, periods=len(values), freq=freq))


def noise(n, size=1.0, seed=0):
    return np.random.default_rng(seed).normal(0, size, n)


T = np.arange(72)
WAVE = np.sin(2 * np.pi * T / 12)


def test_recovers_known_trend_and_season():
    y = series(100 + 2 * T + 10 * (T % 12 == 11) + noise(72, 0.1))
    r = tr.explain(y, seasons=["month"])
    assert r["trend"] == pytest.approx(2, abs=0.02)
    assert r["seasons"]["month"][12] - r["seasons"]["month"][1] == pytest.approx(10, abs=0.3)
    assert r["seasons"]["month"].sum() == pytest.approx(0, abs=1e-6)
    out = tr.predictor(["month"])(y, None, None, 12)
    assert out.index[0] == pd.Timestamp("2024-01-01") and out.forecast.iloc[-1] == pytest.approx(100 + 2 * 83 + 10, abs=0.5)
    assert (out.lower_ci < out.forecast).all() and (out.forecast < out.upper_ci).all()


def test_multiplicative_is_growth_in_per_cent():
    y = series(100 * 1.02 ** T * np.exp(0.2 * WAVE + noise(72, 0.01)))
    assert tr.suggest(y) == (["month"], "multiplicative")
    assert tr.explain(y, seasons=["month"], mode="multiplicative")["trend"] == pytest.approx(0.02, abs=0.001)
    assert tr.predictor(["month"], "multiplicative")(y, None, None, 6).lower_ci.gt(0).all()
    with pytest.raises(ValueError, match="above 0"):
        tr.predictor([], "multiplicative")(y - 150, None, None, 6)


def test_seasons_are_suggested_only_when_the_values_have_them():
    assert tr.suggest(series(500 + 20 * WAVE + noise(72)))[0] == ["month"]
    assert tr.suggest(series(500 + noise(72)))[0] == []
    hours = np.arange(24 * 28)
    y = series(50 + 5 * np.sin(2 * np.pi * hours / 24) + 4 * (hours // 24 % 7 > 4) + noise(len(hours)), "H")
    assert tr.suggest(y)[0] == ["hour", "weekday"]
    drift = np.cumsum(noise(364, 3))        # a short season is found although slow swings are much larger
    assert "weekday" in tr.suggest(series(500 + drift + 6 * (np.arange(364) % 7 == 0), "D"))[0]
    assert tr.suggest(series(500 + np.cumsum(noise(364, 3, 1)), "D"))[0] == []


def test_a_season_needs_two_rounds():
    assert tr.seasons_in(series(T[:24]).index) == ["month"] and tr.seasons_in(series(T[:23]).index) == []
    assert tr.seasons_in(series(range(40), "D").index) == ["weekday"]
    assert tr.seasons_in(series(range(10), "YS").index) == []
    short = tr.predictor(["month"])(series(3.0 * T[:20]), None, None, 2)       # left out instead of failing
    np.testing.assert_allclose(short.forecast, [60, 63])


def test_gaps_and_days_never_seen():
    y = series(10.0 + noise(100, 0.1), "D")
    y[y.index.dayofweek > 4] = np.nan
    out = tr.predictor(["weekday"])(y, None, None, 14).forecast
    assert np.isfinite(out).all() and out.between(9.5, 10.5).all()


def test_factors_and_same_test_dates_as_the_other_models():
    x = pd.DataFrame({"a": noise(72, 1, 3)}, index=series(T).index)
    y = series(20 + T + 7 * x.a.to_numpy() + noise(72, 0.1))
    assert tr.explain(y, x)["factors"].Coefficient[0] == pytest.approx(7, abs=0.1)
    assert ts.holdout_metrics(y, x, tr.predictor(), 6)["MAE"] < 0.3
    kw = {"horizon": 6, "tests": 3, "min_train": 24}
    a, b = ts.backtest(y, tr.predictor(), **kw), ts.backtest(y, ts.sarimax_predictor((1, 1, 1), (0, 0, 0, 0)), **kw)
    assert a["folds"].trained_to.tolist() == b["folds"].trained_to.tolist()


def test_training_window_uses_only_the_last_periods():
    y = series(np.r_[np.full(36, 1000.0), 5.0 * np.arange(36)])
    out = ts.recent(tr.predictor(), 30)(y, None, None, 1)
    assert out.forecast.iloc[0] == pytest.approx(180)


@pytest.mark.parametrize("n,period", [(240, 12), (24 * 20, 24), (90, 7)])
def test_season_length_comes_from_the_values(n, period):
    t = np.arange(n)
    assert ts.season_length(pd.Series(0.5 * t + 10 * np.sin(2 * np.pi * t / period) + noise(n))) == period


def test_no_season_length_in_noise_lines_or_constants():
    assert all(ts.season_length(pd.Series(noise(n, 1, s))) == 0 for s in range(10) for n in (30, 72, 300))
    assert ts.season_length(pd.Series(0.1 * T)) == ts.season_length(pd.Series(np.ones(50))) == ts.season_length(pd.Series([1.0, 2])) == 0


def test_season_type_follows_the_swings():
    level = 100 + 5.0 * T
    assert ts.season_type(series(level * (1 + 0.2 * WAVE) + noise(72)), 12) == "multiplicative"
    assert ts.season_type(series(level + 30 * WAVE + noise(72)), 12) == "additive"
    assert ts.season_type(series(level * (1 + 0.2 * WAVE) - 200), 12) == "additive"        # not possible below 0


def test_mape():
    a = pd.Series([100.0, 200, np.nan])
    assert ts.mape(a, pd.Series([110.0, 180, 5])) == pytest.approx(10)
    assert np.isnan(ts.mape(pd.Series([0.0, 1]), pd.Series([1.0, 1])))


def test_hours_are_offered_only_for_data_within_the_day():
    f = lambda **kw: ts.frequency_choices(pd.Series(pd.date_range("2024-01-01", **kw)))
    names, best = f(periods=2000, freq="10min")
    assert names[0] == best == "Hourly (H)"
    assert f(periods=36, freq="MS") == (list(ts.FREQUENCIES)[1:], "Monthly (MS)")


@pytest.mark.parametrize("k", ["u", "m"])
def test_all_models_in_the_app_on_hourly_data_with_unknown_names(monkeypatch, tmp_path, k):
    t = np.arange(24 * 21)
    path = tmp_path / "zz.csv"
    pd.DataFrame({"c1": pd.date_range("2024-01-01", periods=len(t), freq="h"), "c2": 50 + 8 * np.sin(2 * np.pi * t / 24) + noise(len(t)),
                  "c3": noise(len(t), 1, 1)}).to_csv(path, index=False)
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda p=".": [*listdir(p), str(path)] if p == "data" else listdir(p))
    at = clean(open_app(monkeypatch, tmp_path, str(path), PARTS[4]))
    assert at.selectbox(key=f"ts_{k}_freq").value == "Hourly (H)"
    from src.ui.sarimax_page import MODELS
    from src import prophet_model as pm
    models = MODELS if pm.available() else MODELS[:2]
    clean(at.pills(key=f"ts_{k}_model").set_value(models).run())
    assert [m.value for m in at.multiselect if m.label == "Seasons"] == [["hour"]]
    clean(at.button(key=f"btn_run_{k}_sarimax").click().run())
    clean(at.button(key=f"btn_run_{k}_backtest").click().run())
    assert [m.label for m in at.metric].count("Mean error (MAE)") == len(models)
    assert any("Model" in d.value.columns and len(d.value) == len(models) + 1 for d in at.dataframe)
    assert [s.value for s in at.slider if s.label == "Season length (period)"] == [24]


def test_time_units_are_known_in_old_and_new_pandas():
    from src import infer, prophet_model, viz_time
    for spelled, unit in {"H": "H", "h": "H", "D": "D", "B": "B", "W-MON": "W", "MS": "M", "ME": "M", "M": "M", "QS-OCT": "Q", "QE-DEC": "Q", "YS-JAN": "Y", "AS-JAN": "Y", "A-DEC": "Y", "min": "T", "T": "T"}.items():
        assert infer.time_unit(spelled) == unit
    hours = pd.date_range("2025-01-01", periods=24 * 30, freq=pd.Timedelta(hours=1))
    assert infer.time_unit(hours.freqstr) == "H" and prophet_model._seasons(hours)["daily_seasonality"] and prophet_model._seasons(hours)["weekly_seasonality"]
    assert viz_time.when(hours[5], hours.freqstr) == "01 Jan 2025 05:00"
