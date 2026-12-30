"""Autocorrelation is calculated after the trend is removed."""
import numpy as np
import pandas as pd
import pytest

from src.time_series import compute_acf_pacf
from test_app import PARTS, clean, open_app

T = np.arange(120)


def test_the_trend_is_removed_and_the_season_stays():
    s = pd.Series(5.0 * T + 10 * np.sin(2 * np.pi * T / 12) + np.random.default_rng(0).normal(0, 1, 120))
    raw, plain = compute_acf_pacf(s, 24, diff=0)[1], compute_acf_pacf(s, 24)[1]
    assert (raw[1:13] > 0.6).all()                          # the trend makes every lag look important
    assert plain[12] > 0.6 and plain[6] < -0.6              # the season is what is left
    np.testing.assert_allclose(plain, compute_acf_pacf(s.diff().dropna(), 24, diff=0)[1])


def test_a_straight_line_has_nothing_left():
    with pytest.raises(ValueError, match="the trend is removed"):
        compute_acf_pacf(pd.Series(0.1 * T))


def test_choice_in_the_app(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr("src.time_series.compute_acf_pacf", lambda s, nlags, diff: seen.append(diff) or compute_acf_pacf(s, nlags, diff))
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", PARTS[4]))
    clean(at.selectbox(key="ts_acf_diff").select(0).run())
    assert seen[0] == 1 and seen[-1] == 0


def test_values_are_correlations_also_for_a_perfectly_regular_series():
    s = pd.Series(np.tile([0, 0, 3, 0, 4, 5, -1, 8, -7, -3, -1, -1], 20).cumsum().astype(float))
    _, a, p = compute_acf_pacf(s, 24)
    assert np.abs(a).max() <= 1 + 1e-9 and np.abs(p).max() <= 1 + 1e-9
