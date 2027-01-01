"""The types of analysis that suit a file. Generated data with odd names, so nothing can rest on what the columns are called."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from src import infer, scan, suited

R = np.random.default_rng


def look(d, target=None):
    dates, numbers, targets, texts = infer.date_columns(d), infer.measures(d), infer.class_targets(d), infer.text_columns(d)
    budget = infer.budget_columns(d) if dates else None
    return suited.rank(d, scan.scan(d, numbers, targets, dates, budget, texts), targets, numbers, dates, budget, texts, target)


def level(advice, kind):
    return next((f.level for f in advice.fits if f.kind == kind), None)


def monthly(n=96):
    t = np.arange(n)
    return pd.DataFrame({"zz": pd.date_range("2015-01-01", periods=n, freq="MS"), "q1": 100 + t + 20 * np.sin(t * np.pi / 6) + R(1).normal(0, 2, n)})


def test_a_series_is_for_forecasting():
    got = look(monthly())
    best = got.fits[0]
    assert (best.kind, best.level, best.page) == (suited.FORECAST, suited.STRONG, "Forecasting") and best.goal == {"date": "zz", "value": "q1"}
    assert "one per month" in best.why and "month" in best.why.split("season")[1] and "season" in best.start
    assert {suited.CLASSIFY, suited.REGRESS}.isdisjoint(f.kind for f in got.fits) and suited.TEXT in got.unsuited and suited.RECOMMEND in got.unsuited


def test_a_short_series_is_enough_when_the_file_is_small():
    got = look(monthly(40))
    assert got.fits[0].kind == suited.FORECAST and "Only 40 rows" in got.warning


def test_several_rows_per_date_are_combined():
    d = pd.concat([monthly().assign(w=k) for k in ("n", "s", "e")], ignore_index=True)
    fit = next(f for f in look(d).fits if f.kind == suited.FORECAST)
    assert fit.level == suited.STRONG and "96 periods" in fit.why


def test_scattered_dates_are_not_a_series():
    when = pd.Timestamp("1950-01-01") + pd.to_timedelta(R(1).integers(0, 25_000, 15), unit="D")
    got = look(pd.DataFrame({"a": np.repeat(when, 6), "b": R(2).normal(size=90)}))
    assert suited.FORECAST in got.unsuited


def table(n=400):
    r = R(3)
    a, b, g = r.normal(size=n), r.normal(size=n), r.choice(list("xyz"), n)
    return pd.DataFrame({"k1": a, "k2": b, "k3": g, "num": 5 * a + 3 * b + r.normal(0, .5, n), "cat": np.where(a + b + r.normal(0, .3, n) > 0, "u", "v")})


def test_the_column_decides_between_regression_and_classification():
    d = table()
    number, category = look(d, "num"), look(d, "cat")
    assert level(number, suited.REGRESS) == suited.STRONG and level(number, suited.CLASSIFY) is None and number.target == "num"
    assert level(category, suited.CLASSIFY) == suited.STRONG and level(category, suited.REGRESS) is None
    assert next(f for f in number.fits if f.kind == suited.REGRESS).start == "Linear regression"
    assert {"num", "cat"} <= set(number.choices)


def test_a_bent_relation_starts_with_a_forest():
    r = R(4)
    d = pd.DataFrame({"a": r.uniform(-3, 3, 600), "b": r.uniform(-3, 3, 600)})
    d["y"] = d.a ** 2 * np.sign(d.b) + r.normal(0, .3, 600)
    assert next(f for f in look(d, "y").fits if f.kind == suited.REGRESS).start.startswith("Random forest")


def test_noise_has_no_strong_fit():
    r = R(5)
    d = pd.DataFrame({"a": r.normal(size=600), "b": r.normal(size=600), "c": r.normal(size=600), "k": r.choice(list("xyz"), 600)})
    got = look(d)
    assert all(f.level != suited.STRONG for f in got.fits) and {suited.CLUSTER, suited.COMPARE} <= set(got.unsuited)


def test_a_column_that_gives_the_answer_away_is_left_out():
    d = table()[["k1", "k2", "k3"]].assign(y=R(6).normal(size=400))
    d["same"] = d.y * 2
    assert level(look(d, "y"), suited.REGRESS) in (None, suited.WEAK)


def test_gaps_and_rare_classes_do_not_stop_it():
    d = table()
    d.loc[:150, "num"] = np.nan
    d["cat"] = d["cat"].astype(object)
    d.loc[[200, 201], "cat"] = "rare"
    d.loc[300:310, "cat"] = None
    d.loc[::3, "k1"] = np.nan
    assert level(look(d, "num"), suited.REGRESS) and level(look(d, "cat"), suited.CLASSIFY)


def test_clear_groups():
    x = make_blobs(500, centers=[(0, 0, 0), (19, 0, 5), (0, 19, 9)], random_state=1)[0]
    assert level(look(pd.DataFrame(x, columns=["p", "q", "r"])), suited.CLUSTER) == suited.STRONG


def test_people_and_items():
    r = R(7)
    d = pd.DataFrame([(f"n{i}", f"m{j}", r.integers(1, 6)) for i in range(60) for j in r.choice(40, 12, replace=False)], columns=["a", "b", "c"])
    assert (look(d).fits[0].kind, look(d).fits[0].level) == (suited.RECOMMEND, suited.STRONG)


def test_sentences():
    words = np.array("the service was slow but friendly and food came cold while we waited near window with good view".split())
    d = pd.DataFrame({"a": [" ".join(R(i).choice(words, 12)) for i in range(200)]})
    assert (look(d).fits[0].kind, look(d).fits[0].level) == (suited.TEXT, suited.STRONG)


def test_a_trial_is_never_more_than_possible():
    r = R(8)
    g = np.array(["p", "q"] * 1000)
    d = pd.DataFrame({"g": g, "hit": (r.random(2000) < np.where(g == "p", .1, .2)).astype(int)})
    got = look(d)
    fit = next(f for f in got.fits if f.kind == suited.AB)
    assert fit.level == suited.POSSIBLE and fit in got.shown() and "Only you know" in fit.why and fit.goal == {"group": "g"}


def test_the_type_that_was_asked_about_is_shown():
    fits = [suited.Fit(k, suited.POSSIBLE, "w", "s", "p") for k in "abcde"]
    a = suited.Advice(fits, {}, None, None, [])
    assert [f.kind for f in a.shown()] == list("abc") and [f.kind for f in a.shown("e")] == list("abe")


@pytest.mark.parametrize("d", [pd.DataFrame({"a": []}), pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [None] * 60}), pd.DataFrame({"a": ["x"] * 60, "b": [1.0] * 60}),
                               pd.DataFrame({"a": range(60), "b": range(60)}), pd.DataFrame({"a": [1.0, np.nan] * 40, "b": [np.nan, 1.0] * 40}),
                               pd.DataFrame({"a": pd.date_range("2020", periods=60), "b": [None] * 60})])
def test_odd_files(d):
    got = look(d)
    assert bool(got.warning) == (len(d) < 50) and suited.facts(got) and all(f.why and f.start for f in got.fits)


def test_names_do_not_matter():
    d = table()
    other = d.rename(columns={"k1": "Date", "k2": "Budget", "k3": "text", "num": "ID", "cat": "Actual"})
    assert [(f.kind, f.level) for f in look(d).fits] == [(f.kind, f.level) for f in look(other).fits]


def test_the_rhythm_of_the_day_is_found():
    t = pd.date_range("2023-01-01", periods=12_000, freq="10min")
    d = pd.DataFrame({"a": t, "b": 50 + 10 * np.sin(t.hour * np.pi / 12) + R(1).normal(0, 1, len(t))})
    fit = look(d).fits[0]
    assert (fit.kind, fit.level) == (suited.FORECAST, suited.STRONG) and "hour" in fit.why


def test_everyone_in_every_group_is_no_trial():
    d = pd.DataFrame([(f"n{i}", k, R(i).uniform(0, 9)) for i in range(150) for k in ("x", "y")], columns=["a", "b", "c"])
    assert suited.AB in look(d).unsuited


def test_a_perfect_score_comes_with_a_warning():
    d = table()
    d["cat"] = np.where(d.k1 > 0, "u", "v")
    assert "too good" in next(f for f in look(d, "cat").fits if f.kind == suited.CLASSIFY).why


def test_the_model_hears_about_it_too():
    got = look(monthly())
    assert suited.facts(got).startswith("Best suited for: Time series forecasting (strong fit)")
    assert suited.facts(got) in scan.facts([], 96, ["zz"], suited.facts(got))
