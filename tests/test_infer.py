"""Columns are recognised from their values: the same answers must come back when every column is renamed."""
import numpy as np
import pandas as pd
import pytest

from src import forecasting as fc
from src import infer
from src.data_pipeline import read_and_clean

ERP = "data/simulated_erp_oppvekst_2026.csv"
MONTHS = pd.date_range("2025-01-31", periods=12, freq="M")


def renamed(df):
    names = {c: f"c{i:02d}" for i, c in enumerate(df.columns)}
    return df.rename(columns=names), names


@pytest.fixture(scope="module")
def erp():
    return read_and_clean(ERP)


@pytest.fixture(scope="module")
def ledger():
    """A made-up extract with other names, another currency layout, two years and negative income."""
    rng = np.random.default_rng(3)
    rows = []
    for year in (2024, 2025):
        for shop in ("Oslo", "Bergen", "Molde"):
            for post, size in (("Wages", 900), ("Rent", 300), ("Sales", -1500)):
                plan = np.full(12, size * 100)
                real = np.round(plan * rng.normal(1.02, 0.08, 12))
                for m in range(12):
                    rows.append((pd.Timestamp(year, m + 1, 1) + pd.offsets.MonthEnd(0), shop, post, plan[m], plan[:m + 1].sum(),
                                 real[m], real[:m + 1].sum(), plan[m] * 12))
    return pd.DataFrame(rows, columns=["when", "shop", "post", "p", "p_sum", "r", "r_sum", "p_year"])


def test_budget_file_is_understood_without_names(erp):
    df, names = renamed(erp)
    found, before = infer.budget_columns(df), infer.budget_columns(erp)
    assert before["cumulative"] and before["through"] == pd.Timestamp("2026-08-31")
    assert found == {**before, **{k: names[before[k]] for k in ("date", "budget", "actual")},
                     "units": [names[c] for c in before["units"]]}
    m = fc.monthly_budget_actual(df, found["date"], found["budget"], found["actual"], found["units"], True, found["through"])
    assert m.actual.sum() == 105_401_654 and m.budget.sum() == 151_975_000


def test_measure_kinds_do_not_depend_on_names(erp, ledger):
    for data, date in ((erp, "Dato"), (ledger, "when")):
        df, names = renamed(data)
        for c in infer.measures(data):
            assert infer.measure_kind(df, names[date], names[c]).how == infer.measure_kind(data, date, c).how, c


def test_running_totals_instalments_and_annual_amounts(ledger):
    kinds = {c: infer.measure_kind(ledger, "when", c).how for c in ("p", "p_sum", "r", "r_sum", "p_year")}
    assert kinds == {"p": "sum", "p_sum": "last", "r": "sum", "r_sum": "last", "p_year": "last"}
    assert infer.line_columns(ledger, "when") == ["shop", "post"]


def test_growth_is_not_a_running_total():
    df = pd.DataFrame({"d": MONTHS, "x": np.linspace(100, 160, 12)})
    assert infer.measure_kind(df, "d", "x").how == "sum"


def test_shares_quotients_and_readings_are_averaged():
    rng = np.random.default_rng(0)
    n = 24 * 60
    a, b = rng.uniform(50, 150, n), rng.uniform(80, 120, n)
    t = pd.date_range("2025-01-01", periods=n, freq="h")
    df = pd.DataFrame({"t": t, "a": a, "b": b, "q": np.round(100 * a / b, 1), "share": rng.uniform(0, 1, n),
                       "level": 15 + 8 * np.sin(np.arange(n) / 24 * 2 * np.pi) + rng.normal(0, 0.5, n),
                       "rain": np.where(rng.uniform(size=n) < 0.05, rng.exponential(2, n), 0)})
    kinds = {c: infer.measure_kind(df, "t", c).how for c in ("q", "share", "level", "rain")}
    assert kinds == {"q": "mean", "share": "mean", "level": "mean", "rain": "sum"}
    assert "divided by" in infer.measure_kind(df, "t", "q").reason


def test_quantity_is_not_a_ratio():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"t": pd.date_range("2025-01-01", periods=300).repeat(2), "x": rng.integers(1, 9, 600)})
    df["unit"] = rng.uniform(5, 50, 600).round(2)
    df["total"] = df.x * df.unit
    assert infer.measure_kind(df, "t", "x").how == "sum"


def test_dry_days_at_the_end_are_not_unreported():
    rng = np.random.default_rng(1)
    rain = rng.exponential(1, 60) * (rng.uniform(size=60) < 0.4)
    rain[-5:] = 0
    df = pd.DataFrame({"d": pd.date_range("2025-01-01", periods=60), "rain": rain, "other": rng.normal(10, 1, 60)})
    assert infer.unreported(df, "d") == {}


def test_day_and_month_order():
    parse = lambda *v: infer.parse_dates(pd.Series(v)).dt.strftime("%Y-%m-%d").tolist()
    assert parse("1/1/10", "2/1/10", "3/1/10") == ["2010-01-01", "2010-02-01", "2010-03-01"]
    assert parse("01/01/2010", "01/02/2010", "01/03/2010") == ["2010-01-01", "2010-02-01", "2010-03-01"]
    assert parse("03-25-2026", "04-01-2026") == ["2026-03-25", "2026-04-01"]
    assert parse("1. mai 2025", "3. oktober 2025") == ["2025-05-01", "2025-10-03"]
    assert parse("Jan 5, 2025", "Dec 6, 2025") == ["2025-01-05", "2025-12-06"]


def test_date_columns_without_names():
    df = pd.DataFrame({"a": [20250131, 20250228, 20250331], "b": [202501, 202502, 202503], "c": [2023, 2024, 2025],
                       "d": ["1 Jan 2025", "2 Feb 2025", "3 Mar 2025"], "e": [20110, 20120, 20130], "f": [1200, 1950, 2040],
                       "g": ["may be", "march on", "x"]})
    assert set(infer.date_columns(df)) == {"a", "b", "c", "d"}
    assert infer.parse_dates(df.b).dt.month.tolist() == [1, 2, 3]


@pytest.mark.parametrize("text,numbers", [
    (["1.234,50", "2,5"], [1234.5, 2.5]), (["$1,234", "$56"], [1234, 56]), (["1,234.5", "7.25"], [1234.5, 7.25]),
    (["12 %", "7,5 %"], [12, 7.5]), (["1 234 kr", "-5 kr"], [1234, -5]), (["(1,000)", "20"], [-1000, 20]),
    (["0301", "1103"], None), (["12", "n/a"], None), (["2025-01-01", "2025-01-02"], None), (["1.2.3", "1.2.4"], None),
    (["1.234.567", "1.000"], [1234567, 1000])])
def test_numbers_stored_as_text(text, numbers):
    out = infer.parse_numbers(pd.Series(text))
    assert out is None if numbers is None else out.tolist() == numbers


def test_identifiers():
    rng = np.random.default_rng(0)
    n = 600
    who = rng.integers(0, 80, n)
    df = pd.DataFrame({"row": np.arange(n) + 7, "who": 5000 + 13 * who, "town": [f"t{w % 9}" for w in who],
                       "plan": [f"p{w % 7}" for w in who], "amount": rng.integers(-9000, 90000, n),
                       "count": rng.integers(0, 90, n), "code": [f"K{i:05d}" for i in range(n)]})
    assert [c for c in df if infer.is_identifier(df[c], df)] == ["row", "who", "code"]
    assert infer.measures(df)[0] == "amount"


def test_class_targets_skip_measures_and_names():
    n = 200
    df = pd.DataFrame({"name": [f"n{i}" for i in range(n)], "income": np.arange(n) * 7.5, "kind": ["a", "b", "c", "d"] * 50,
                       "bought": [0, 1] * 100})
    assert infer.class_targets(df) == ["bought", "kind"]
