"""Every seaborn chart is there, draws on data it has never seen, and comes with code that runs."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns

from src import chart_finder as cf
from src import seaborn_gallery as sg
from test_app import PARTS, clean, open_app

TAB = "🌊 Seaborn charts"
NOT_CHARTS = {"palplot", "dogplot", "distplot"}            # a colour strip, a joke, and one that seaborn has retired


@pytest.fixture(scope="module")
def data():
    r = np.random.default_rng(3)
    n = 1500
    d = pd.DataFrame({"q1": pd.date_range("2023-01-01", periods=300).repeat(5), "q2": r.choice([f"g{i}" for i in range(20)], n), "q3": r.choice(["a", "b", "c"], n),
                      "q4": r.gamma(3, 4e4, n), "q5": r.normal(0, 5, n), "q6": r.normal(3, 1, n)})
    d.loc[::50, "q4"] = np.nan
    return d


def choose(data, plot):
    roles, out = cf.column_roles(data), {}
    for need in plot.needs:
        out[need] = next(c for c in roles[need] if c not in out.values())
    return {**out, "nums": roles["num"]}


def test_no_seaborn_chart_is_missing():
    have = {n for n in dir(sns) if n.endswith(("plot", "map")) and callable(getattr(sns, n))} - NOT_CHARTS
    assert have == {p.func for p in sg.PLOTS} and {p.group for p in sg.PLOTS} == set(sg.GROUPS)


@pytest.mark.parametrize("hue", [None, "q3", "q2"])
@pytest.mark.parametrize("plot", sg.PLOTS, ids=lambda p: p.func)
def test_every_chart_draws(data, plot, hue):
    if hue and not plot.hue:
        pytest.skip("has no colours to choose")
    assert not sg.missing(plot, cf.column_roles(data))
    d, args, _ = sg.prepare(data, plot, choose(data, plot), hue)
    fig = sg.draw(plot, d, args)
    assert any(a.has_data() for a in fig.axes) and not plt.get_fignums()


@pytest.mark.parametrize("plot", sg.PLOTS, ids=lambda p: p.func)
def test_the_code_runs(data, plot, monkeypatch):
    matplotlib.use("Agg")
    chosen = choose(data, plot)
    d, args, _ = sg.prepare(data, plot, chosen, "q3" if plot.hue else None)
    small = data.dropna().head(400)
    monkeypatch.setattr(plt, "show", lambda: None)
    small = small.astype({c: str for c in ("q2", "q3")})
    for k in ("order", "col_order"):                     # the code names the values in the app, where the rest are called Other
        args.pop(k, None)
    exec(sg.code(plot, args, d, chosen), {"df": small})
    assert plt.get_fignums()
    plt.close("all")


def test_the_numbers_in_the_bars_are_the_means(data):
    plot = next(p for p in sg.PLOTS if p.func == "barplot")
    d, args, notes = sg.prepare(data, plot, {"cat": "q3", "num": "q4"})
    fig = sg.draw(plot, d, args)
    want = data.groupby("q3").q4.mean()
    assert np.allclose([b.get_width() for b in fig.axes[0].patches], [want[c] for c in args["order"]])
    assert notes == ["30 rows without a value are left out"]


def test_other_is_counted_and_empty_data_says_why(data):
    plot = next(p for p in sg.PLOTS if p.func == "countplot")
    d, args, notes = sg.prepare(data, plot, {"cat": "q2"})
    assert len(d) == len(data) and len(args["order"]) == sg.GROUPS_SHOWN and "Other" in args["order"] and notes
    box = next(p for p in sg.PLOTS if p.func == "boxplot")
    with pytest.raises(ValueError, match="No row"):
        sg.prepare(data.assign(q4=np.nan), box, {"cat": "q3", "num": "q4"})
    with pytest.raises(ValueError, match="same value"):
        sg.prepare(data.assign(q4=1.0), box, {"cat": "q3", "num": "q4"})


@pytest.mark.parametrize("dataset", ["financial_test_data.csv", "Social_Network_Ads.csv"])
def test_in_the_app(monkeypatch, tmp_path, dataset):
    at = open_app(monkeypatch, tmp_path, dataset, PARTS[1])
    at.session_state["part2_tab"] = TAB
    clean(at.run())
    for g in sg.GROUPS:
        clean(at.radio(key="sb_group").set_value(g).run())
        for name in next(r for r in at.radio if r.key == f"sb_chart_{g}").options:
            clean(at.radio(key=f"sb_chart_{g}").set_value(name).run())
            assert len(at.get("image")) == 1, name
