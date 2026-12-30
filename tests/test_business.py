"""The parts must add up to the whole, and the roles must be found under unfamiliar names."""
import io
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import business as b
from src import report as rp


@pytest.fixture(scope="module")
def df():
    r = np.random.default_rng(3)
    n = 1500
    o = pd.DataFrame({"o": np.arange(n) + 7000, "k": r.integers(1, 200, n) + 500, "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(r.integers(0, 731, n), unit="D")})
    d = o.loc[o.index.repeat(r.integers(1, 5, n))].reset_index(drop=True)
    d["p"] = r.integers(0, 12, len(d))
    d["s"] = r.integers(1, 6, len(d))
    d["sum_kr"] = (d.s * (10 + d.p * 3) * r.uniform(0.9, 1.1, len(d))).round(2)
    d["region"] = np.where(d.k % 3 == 0, "Nord", "Sør")
    d["p"] = "Vare " + d.p.astype(str)
    return d


@pytest.fixture(scope="module")
def roles():
    return b.Roles("t", "sum_kr", "s", "k", "o", "p")


def test_roles_are_suggested_from_values(df):
    got = b.suggest_roles(df.rename(columns={"o": "c1", "k": "c2", "t": "c3", "sum_kr": "c4", "s": "c5"}))
    assert (got.date, got.amount, got.order) == ("c3", "c4", "c1")


def test_a_fact_about_the_shop_is_not_an_amount(df):
    d = df.assign(total_sqft=df.region.map({"Nord": 2000.5, "Sør": 3100.5}), total_children=df.k % 7)
    assert b.suggest_roles(d).amount == "sum_kr"


def test_every_split_adds_up_to_the_change(df, roles):
    d = b.prepare(df, roles)
    periods, incomplete = b.by_period(d, "Month")
    a, z = pd.Period("2025-04"), pd.Period("2025-05")
    diff = periods.Sum[z] - periods.Sum[a]
    assert periods.Sum.sum() == pytest.approx(df.sum_kr.sum())
    for got in (b.contributions(d, df.region, a, z).Change.sum(), b.driver_tree(d, a, z).Contribution.sum(), b.price_volume_mix(d, a, z).sum(),
                b.driver_tree(b.prepare(df, replace(roles, order=None, customer=None)), a, z).Contribution.sum()):
        assert got == pytest.approx(diff)


def test_price_volume_mix_separates_the_three():
    t = pd.to_datetime(["2025-01-10", "2025-01-10", "2025-02-10", "2025-02-10"])
    split = lambda q, amount: b.price_volume_mix(pd.DataFrame({"t": t, "product": list("abab"), "quantity": q, "amount": amount}, dtype=None), pd.Period("2025-01"), pd.Period("2025-02")).round(6)
    price, volume, mix = split([10., 10, 10, 10], [100., 200, 120, 200]), split([10., 10, 20, 20], [100., 200, 200, 400]), split([10., 10, 5, 15], [100., 200, 50, 300])
    assert price["Price"] == 20 and price.sum() == 20
    assert volume["Volume"] == 300 and volume.sum() == 300
    assert mix["Mix"] == 50 and mix.sum() == 50


def test_incomplete_period_is_not_compared(df, roles):
    d = b.prepare(df[df.t < "2025-06-10"], roles)
    periods, incomplete = b.by_period(d, "Month")
    s = b.status(periods, incomplete)
    assert incomplete == [pd.Period("2025-06")] and s.period == pd.Period("2025-05")
    assert s.last_year.Sum == periods.Sum[pd.Period("2024-05")]
    assert s.ytd == pytest.approx(periods.Sum["2025-01":"2025-05"].sum()) and s.ytd_last_year == pytest.approx(periods.Sum["2024-01":"2024-05"].sum())


def test_running_totals_become_amounts_per_period():
    months = pd.date_range("2024-01-31", periods=24, freq="M")
    rows = [(m, u, u * 10.5 * m.month) for u in (1, 2, 3) for m in months]
    d = pd.DataFrame(rows, columns=["dag", "enhet", "sum_hittil"])
    flow, note = b.to_flow(d, "dag", "sum_hittil")
    assert "year to date" in note and flow.groupby(d.dag).sum().round(6).eq(63).all()


def test_abc_and_customers(df, roles):
    d = b.prepare(df, roles)
    t = b.abc(d, df.p)
    assert t.Share.sum() == pytest.approx(1) and t.Class.iloc[0] == "A" and t["Running share"][t.Class == "A"].iloc[-1] >= 0.8
    r = b.rfm(d)
    assert len(r) == df.k.nunique() and r.Sum.sum() == pytest.approx(df.sum_kr.sum()) and set(r.Segment) <= set(b.SEGMENTS)
    share, size = b.cohorts(d)
    assert size.sum() == df.k.nunique() and (share[0] == 1).all()
    months = df.assign(m=df.t.dt.to_period("M"))
    first = months.groupby("k").m.min()
    group = first.index[first == size.index[0]]
    again = months[months.k.isin(group) & (months.m == size.index[0] + 1)].k.nunique()
    assert share[1].iloc[0] == pytest.approx(again / len(group))


def test_pairs_and_funnel():
    rows = [(i, p) for i in range(40) for p in (("brød", "smør") if i < 20 else ("melk",))]
    d = pd.DataFrame(rows, columns=["order", "product"])
    t = b.pairs(d, least=5)
    assert len(t) == 1 and t.Lift[0] == 2 and t["Share that take both"][0] == 1 and t["Share of all purchases"][0] == 0.5
    steps = pd.DataFrame([(i, s) for i in range(100) for s in ["hjem", "kurv", "betalt"][:1 + (i < 50) + (i < 10)]], columns=["c", "s"])
    assert b.suggest_steps(steps.c, steps.s) == ["hjem", "kurv", "betalt"]
    assert list(b.funnel(steps.c, steps.s, ["hjem", "kurv", "betalt"]).Count) == [100, 50, 10]


def test_report_exports(df, roles):
    from pptx import Presentation
    d = b.prepare(df, roles)
    periods, inc = b.by_period(d, "Month")
    s = b.status(periods, inc)
    found = rp.findings(df, d, roles, "Salg", periods, inc, s, b.dimensions(df, roles))
    assert {f.key for f in found} >= {"trend", "group", "driver", "abc", "customers"} and all(f.image for f in found)
    figures = rp.key_figures("Salg", s, False, s.now.Sum - 100)
    budget = next(f for f in figures if "budget" in f[0])
    assert budget[1] == "+100" and budget[3] == rp.BAD          # overspend is positive and red
    r = rp.Report("<b>Tittel</b>", rp.headline("Salg", s), "Hvorfor?", "Ledelsen", figures, found, ["Merknad"],
                  pd.DataFrame({"Actions": ["Ring", None], "Ansvarlig": ["Salgssjef", None], "Deadline": [pd.Timestamp("2026-02-01"), pd.NaT]}))
    html = rp.to_html(r)
    assert "&lt;b&gt;Tittel" in html and "<b>Tittel" not in html and "http" not in re.sub(r"base64,[^\"]+", "", html) and "01 Feb 2026" in html
    deck = Presentation(io.BytesIO(rp.to_pptx(r)))
    assert len(deck.slides) == len(found) + 3 and all(x.shapes.title.text for x in deck.slides)


def test_a_single_period_and_empty_groups_do_not_crash():
    d = pd.DataFrame({"t": pd.date_range("2025-01-01", periods=31), "v": 1.5, "g": [None] * 31})
    r = b.Roles("t", "v")
    x = b.prepare(d, r)
    p, inc = b.by_period(x, "Month")
    s = b.status(p, inc)
    assert s.before is None and s.ytd == 46.5
    assert rp.findings(d, x, r, "V", p, inc, s, [])[0].key == "trend"
