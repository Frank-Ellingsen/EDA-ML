"""The Chart Finder on data it has never seen."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import chart_finder as cf
from test_app import PARTS, clean, open_app

FINDER = "📐 Chart Finder"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    n = 900
    return pd.DataFrame({"aa": pd.date_range("2024-01-01", periods=300).repeat(3), "bb": rng.choice(list("wxyz"), n),
                         "cc": rng.choice(["north", "south", "east"], n), "dd": rng.choice(["in", "out"], n),
                         "ee": rng.gamma(3, 40, n), "ff": rng.gamma(4, 30, n), "gg": rng.normal(0, 5, n)})


def choices(roles, chart):
    used, out = [], {}
    if "pair" in chart.needs:
        used.append(roles["pair"][0])
    for r in chart.needs:
        out[r] = roles[r][0] if r in ("pair", "date") else next(c for c in roles[r] if c not in used)
        used.append(out[r])
    return SimpleNamespace(**out, how="sum", freq="Month")


@pytest.mark.parametrize("chart", cf.CHARTS, ids=lambda c: c.name)
def test_every_chart_draws(data, chart):
    roles = cf.column_roles(data)
    assert not cf.missing_roles(chart, roles)
    assert chart.draw(data, choices(roles, chart)) is not None
    plt.close("all")


def test_missing_columns_are_explained():
    roles = cf.column_roles(pd.DataFrame({"a": np.arange(30.0) ** 1.5}))
    line = next(c for c in cf.CHARTS if "date" in c.needs)
    assert any("date" in m for m in cf.missing_roles(line, roles))


@pytest.mark.parametrize("dataset", ["financial_test_data.csv", "simulated_erp_oppvekst_2026.csv", "Social_Network_Ads.csv"])
def test_every_purpose_in_the_app(monkeypatch, tmp_path, dataset):
    at = open_app(monkeypatch, tmp_path, dataset, PARTS[1])
    at.session_state["part2_tab"] = FINDER
    clean(at.run())
    for purpose in cf.PURPOSES:
        clean(at.radio(key="cf_purpose").set_value(purpose).run())
        # A file without a date column has no chart over time: the page must say so instead of staying empty
        explained = any(i.value.startswith("None of the charts for this purpose fit") for i in at.info)
        drawn = bool(at.get("image") or at.get("plotly_chart"))
        assert drawn != explained, purpose
        assert explained == (dataset == "Social_Network_Ads.csv" and purpose == "Change over time"), purpose


def test_overspend_is_red_and_only_reported_months_are_compared(monkeypatch, tmp_path):
    from src import viz_style as ft
    seen = []
    monkeypatch.setattr(ft, "surplus_deficit_lines", lambda *a, **k: seen.append((a, k)) or plt.figure())
    at = open_app(monkeypatch, tmp_path, "simulated_erp_oppvekst_2026.csv", PARTS[1])
    at.session_state["part2_tab"] = FINDER
    at.run()
    clean(at.radio(key="cf_chart_Deviation").set_value("Surplus / deficit line").run())
    assert seen[-1][1]["positive_is_good"] is False and "red = above budget" in seen[-1][0][6]
    at.radio(key="cf_purpose").set_value("Magnitude").run()
    clean(at.radio(key="cf_chart_Magnitude").set_value("Bullet").run())
    assert any("running total" in c.value and "31 Aug 2026" in c.value for c in at.caption)


def test_partial_month_is_left_out():
    df = pd.DataFrame({"d": pd.date_range("2026-01-01", "2026-06-07"), "v": 1.0})
    kept, cut = cf.drop_incomplete(df, "d", "Month")
    assert cut == ["2026-06"] and kept.d.max() == pd.Timestamp("2026-05-31")
