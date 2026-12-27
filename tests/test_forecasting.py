import numpy as np
import pandas as pd
import pytest

from src import forecasting as fc
from src.cli import main
from src.time_series import build_dated_series, fit_sarimax

ERP = "data/simulated_erp_oppvekst_2026.csv"


@pytest.fixture(scope="module")
def erp():
    df = pd.read_csv(ERP, sep=";", encoding="utf-8-sig")
    c = fc.detect_columns(df)
    m = fc.monthly_budget_actual(df, c["date"], c["budget"], c["actual"], c["units"], True, df[c["through"]].max())
    return m, c["units"]


def test_cumulative_becomes_monthly(erp):
    m, _ = erp
    assert m.actual.sum() == 105_401_654 and m.budget.sum() == 151_975_000
    by_month = m.groupby("period").actual.apply(lambda s: s.notna().sum())
    assert (by_month.iloc[:8] > 0).all() and (by_month.iloc[8:] == 0).all()


@pytest.mark.parametrize("method", [None, *fc.METHODS])
def test_units_add_up_and_overspend_is_positive(erp, method):
    r = fc.forecast_year(*erp, method)
    t = r["total"]
    assert np.isclose(r["summary"].forecast_year.sum(), t.forecast_year)
    assert np.isclose(r["path"].forecast.iloc[-1], t.forecast_year)
    parts = r["rows"].query("unit != @fc.TOTAL").value.sum()
    assert np.isclose(parts + t.actual_ytd, t.forecast_year)
    assert np.isclose(t.variance_ytd, 105_401_654 - 101_316_650) and t.variance_ytd > 0
    assert t.lower < t.forecast_year < t.upper


def test_known_answers():
    m = pd.DataFrame({"u": "a", "period": pd.date_range("2026-01-01", periods=12, freq="MS"),
                      "budget": 100.0, "actual": [110.0] * 6 + [np.nan] * 6})
    for method, expected in (("remaining_budget", 1260), ("run_rate", 1320), ("spend_ratio", 1320)):
        assert np.isclose(fc.forecast_year(m, ["u"], method)["total"].forecast_year, expected)


def test_forecast_command(tmp_path):
    assert main(["--home", str(tmp_path), "forecast", ERP, "--out", str(tmp_path / "f.csv")]) == 0
    assert (pd.read_csv(tmp_path / "f.csv").unit.nunique()) > 11


def test_dated_series_and_sarimax():
    days = pd.date_range("2026-01-01", periods=60)
    df = pd.DataFrame({"d": days[::-1], "y": np.arange(60.0)[::-1], "x": 1.0}).drop(index=5)
    s = build_dated_series(df, "d", ["y"], "D")
    assert s.index.is_monotonic_increasing and s.y.isna().sum() == 1    # gap stays empty, not 0
    _, table, _, metrics, _ = fit_sarimax(s.y, forecast_steps=5)
    assert table.index[0] == pd.Timestamp("2026-03-02")
    assert metrics["MAE"] < metrics["Naive MAE"] and abs(table.forecast.iloc[0] - 60) < 2
