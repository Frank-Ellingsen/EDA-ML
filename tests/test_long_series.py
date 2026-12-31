"""The stationarity test and the autocorrelation are quick on long series, and give the same numbers as statsmodels."""
import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller, pacf

from src import time_series as ts

R = np.random.default_rng(3)
T = np.arange(600)
SERIES = {
    "ten values": R.normal(size=10),
    "random walk": R.normal(size=400).cumsum(),
    "noise": R.normal(size=1500),
    "season": 50 + 10 * np.sin(2 * np.pi * T / 24) + R.normal(size=600),
    "large amounts": 1e9 + 1e6 * R.normal(size=300).cumsum(),
    "whole numbers": R.integers(0, 4, 500).astype(float),
    "one step": np.r_[np.zeros(60), np.ones(60)],
    "regular": np.tile([0.0, 3, 1, 5], 50),
}


@pytest.fixture(autouse=True)
def forget():
    ts._adf.cache_clear()
    ts._correlations.cache_clear()


@pytest.mark.parametrize("name", SERIES)
def test_same_stationarity_result_as_statsmodels(name):
    want, got = adfuller(SERIES[name]), ts.run_adf_test(pd.Series(SERIES[name]))
    assert (got["lags_used"], got["n_obs"]) == (want[2], want[3])
    np.testing.assert_allclose([got["adf_statistic"], got["p_value"]], want[:2], rtol=1e-9)
    assert got["critical_values"] == pytest.approx(want[4])


@pytest.mark.parametrize("name", SERIES)
def test_same_partial_autocorrelation_as_statsmodels(name):
    s = SERIES[name]
    lags = min(48, len(s) // 2 - 1)
    np.testing.assert_allclose(ts.compute_acf_pacf(pd.Series(s), lags, diff=0)[2], pacf(s, nlags=lags, method="ywm"), atol=1e-8)


def test_the_number_of_lags_is_not_found_by_one_regression_per_lag(monkeypatch):
    asked = []
    monkeypatch.setattr(ts, "adfuller", lambda *a, **k: asked.append(k) or adfuller(*a, **k))
    ts.run_adf_test(pd.Series(SERIES["season"]))
    assert [k["autolag"] for k in asked] == [None]


def test_the_same_series_is_calculated_once(monkeypatch):
    asked = []
    monkeypatch.setattr(ts, "adfuller", lambda *a, **k: asked.append(1) or adfuller(*a, **k))
    s = pd.Series(SERIES["season"])
    first = ts.run_adf_test(s)
    first["critical_values"].clear()                        # what one caller does to the answer must not reach the next
    assert ts.run_adf_test(s.copy())["critical_values"] and len(asked) == 1
    values = ts.compute_acf_pacf(s, 24)[2]
    kept = values.copy()
    values[:] = 0
    np.testing.assert_array_equal(ts.compute_acf_pacf(s, 24)[2], kept)
    assert ts._correlations.cache_info().misses == 1


def test_one_changed_value_in_a_long_series_gives_a_new_answer():
    """Streamlit's own cache looks at a sample of tables above 50,000 rows and would miss this."""
    s = pd.Series(R.normal(size=60_000))
    changed = s.copy()
    changed.iloc[12_345] = 500.0
    assert ts.run_adf_test(s)["adf_statistic"] != ts.run_adf_test(changed)["adf_statistic"]
    assert ts.compute_acf_pacf(s, 5)[2][1] != ts.compute_acf_pacf(changed, 5)[2][1]
