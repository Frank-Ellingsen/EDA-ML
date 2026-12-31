"""A/B tests and recommenders, checked on made-up data where the right answer is known. The column names say nothing on purpose."""
import numpy as np
import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src import ab_test as ab
from src import assistant as ai
from src import recommend as rc
from src import scan
from test_app import clean

YES = ab.Metric("yes", ab.YES_NO, "y", 1)
SUM = ab.Metric("sum", ab.AMOUNT, "y")


def trial(n=4000, base=0.2, lift=0.05, seed=1):
    """One row per person in a test with a known effect. `old` is from before the test, `seg` has nothing to do with it."""
    r = np.random.default_rng(seed)
    two = r.random(n) < 0.5
    old = r.normal(50, 10, n)
    return pd.DataFrame({"kk": np.where(two, "ny", "gml"), "hh": (r.random(n) < base + lift * two).astype(int), "mm": old + r.normal(0, 4, n) + 1.0 * two, "old": old, "seg": r.choice(["p", "q", "s"], n),
                         "dd": pd.Timestamp("2025-03-03") + pd.to_timedelta(np.sort(r.integers(0, 21, n)), "D")})


def tastes(people=150, items=30, seed=1):
    """Two kinds of people: each likes its own half of the items."""
    r = np.random.default_rng(seed)
    rows = [(f"p{p}", f"ting {i}", int(np.clip(round((4.4 if (p % 2) == (i % 2) else 1.8) + r.normal(0, 0.5)), 1, 5))) for p in range(people) for i in r.choice(items, 14, replace=False)]
    return pd.DataFrame(rows, columns=["aa", "bb", "cc"])


# --------------------------------------------------------------------- A/B
def test_the_planned_size_finds_the_change():
    n = ab.rows_needed(0.10, 0.02)
    assert n["control"] == n["variant"] and 3800 < n["control"] < 3900
    r = np.random.default_rng(1)
    a, b = r.binomial(n["control"], 0.10, 4000) / n["control"], r.binomial(n["variant"], 0.12, 4000) / n["variant"]
    z = (b - a) / np.sqrt((a * (1 - a) + b * (1 - b)) / n["control"])
    assert abs((abs(z) > 1.96).mean() - 0.8) < 0.03
    assert ab.rows_needed(100, 5, 30, variants=3)["control"] > ab.rows_needed(100, 5, 30)["control"]
    assert abs(ab.visible_change(100, 500, 500, 30) - 5.3) < 0.1 and ab.days_needed(1000, 100) == 14
    for wrong in ((0.99, 0.05), (0.1, 0.0)):
        with pytest.raises(ValueError):
            ab.rows_needed(*wrong)


@pytest.mark.parametrize("kind", ["share", "amount", "ratio"])
def test_the_interval_holds_and_chance_is_not_a_finding(kind):
    r, hold, false = np.random.default_rng(3), 0, 0
    g, two = np.repeat(["a", "b"], 300), np.repeat([0, 1], 300)
    for _ in range(200):
        if kind == "ratio":
            under = r.poisson(5, 600) + 1.0
            d, m, true = pd.DataFrame({"_group": g, "u0": under, "m0": r.binomial(under.astype(int), r.beta(4, 16, 600)).astype(float)}), ab.Metric("r", ab.RATIO, "y", under="x"), 0.0
        else:
            true = 0.0
            d, m = pd.DataFrame({"_group": g, "m0": (r.random(600) < 0.2).astype(float) if kind == "share" else r.gamma(2, 10, 600)}), YES if kind == "share" else SUM
        e = ab.effect(d, 0, m, "b", "a")
        hold += e.low <= true <= e.high
        false += e.p < 0.05
    assert 0.90 <= hold / 200 <= 0.99 and 0.005 <= false / 200 <= 0.10


def test_an_earlier_number_makes_the_answer_sharper_and_not_different():
    d = trial(1000)
    m = ab.Metric("mm", ab.AMOUNT, "mm")
    t = ab.per_row(d, "kk", [m], ["old"])
    plain, sharp = ab.effect(t, 0, m, "ny", "gml"), ab.effect(t, 0, m, "ny", "gml", before="old")
    assert sharp.saved > 0.7 and sharp.se < 0.6 * plain.se and abs(sharp.diff - 1.0) < 3 * sharp.se and sharp.found is (sharp.p_adj < 0.05)


def test_uneven_groups_stop_the_conclusion():
    assert ab.split_check({"a": 5000, "b": 5100})[0] == ab.OK and ab.split_check({"a": 5000, "b": 5500})[0] == ab.BAD
    assert ab.split_check({"a": 9000, "b": 1000}, {"a": 0.9, "b": 0.1})[0] == ab.OK
    e = ab.typed("x", (500, 5000), (700, 5000))
    assert ab.verdict(e, 0.05)[0] == ab.WIN and ab.verdict(e, 0.05, trusted=False)[0] == ab.BROKEN


def test_the_verdict_follows_size_direction_and_certainty():
    say = lambda c, v, matters=0.05, **k: ab.verdict(ab.typed("x", c, v, **k), matters)[0]
    assert say((5000, 50_000), (5600, 50_000)) == ab.WIN and say((5000, 50_000), (5600, 50_000), 0.5) == ab.SMALL
    assert say((5600, 50_000), (5000, 50_000)) == ab.LOSS and say((5600, 50_000), (5000, 50_000), better=ab.DOWN) == ab.WIN
    assert say((50_000, 500_000), (50_050, 500_000)) == ab.SAME and say((100, 1000), (105, 1000)) == ab.OPEN
    e = ab.typed("x", (100, 1000), (105, 1000))
    assert abs(e.rel - 0.05) < 1e-9 and e.rel_low < 0.05 < e.rel_high and 0.5 < e.better < 0.8 and e.risk > 0
    assert ab.rows_more(e, 0.005) > 50_000
    with pytest.raises(ValueError):
        ab.typed("x", (20, 10), (5, 10))


def test_rows_from_the_same_person_are_added_up_first():
    r = np.random.default_rng(5)
    who = pd.DataFrame({"id": np.repeat(np.arange(300), 6), "g": np.repeat(r.choice(["a", "b"], 300), 6), "y": np.repeat(r.normal(10, 2, 300), 6)})
    who.loc[0, "g"] = "b" if who.g[1] == "a" else "a"
    d, mixed = ab.per_unit(who, "g", "id", [SUM])
    assert len(d) == 299 and mixed == 1 and d.m0.iloc[0] == pytest.approx(6 * who.y[6])
    assert ab.effect(d, 0, SUM, "b", "a").se > ab.effect(ab.per_row(who, "g", [SUM]), 0, SUM, "b", "a").se


def test_daily_looks_fool_the_ordinary_interval_and_not_the_safe_one():
    r, plain, safe = np.random.default_rng(7), 0, 0
    for _ in range(60):
        d = pd.DataFrame({"_group": np.where(r.random(2000) < 0.5, "b", "a"), "m0": (r.random(2000) < 0.2).astype(float)})
        day = pd.Series(pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(r.integers(0, 20, 2000)), "D"))
        looks = ab.over_time(d, 0, YES, day, "b", "a", 0.1)
        stop = ab.early_stop(looks)
        plain, safe = plain + (stop["plain"] is not None), safe + (stop["safe"] is not None)
    assert plain / 60 > 0.10 and safe / 60 <= 0.05 and ab.looks_risk(20) > 0.2 and abs(ab.looks_risk(1) - 0.05) < 0.015
    e = ab.effect(d, 0, YES, "b", "a")
    assert looks.Change.iloc[-1] == pytest.approx(e.diff) and (looks["Safe high"] - looks.High).dropna().min() > 0


def test_segments_that_differ_are_found():
    d = trial(9000)
    flat = ab.segments(ab.per_row(d, "kk", [ab.Metric("hh", ab.YES_NO, "hh", 1)], ["seg"]), 0, YES, "seg", "ny", "gml")
    d.loc[(d.seg == "p") & (d.kk == "ny"), "hh"] = 0
    bent = ab.segments(ab.per_row(d, "kk", [ab.Metric("hh", ab.YES_NO, "hh", 1)], ["seg"]), 0, YES, "seg", "ny", "gml")
    assert len(flat[0]) == 3 and flat[1] > 0.01 and bent[1] < 0.001 and bent[0].set_index("Segment").Change["p"] < 0


def test_groups_and_measures_are_found_from_the_values():
    d = trial()
    assert ab.group_columns(d)[0] in ("kk", "hh", "seg") and "kk" in ab.group_columns(d) and "old" not in ab.group_columns(d)
    assert {"hh", "mm", "old"} <= set(ab.metric_columns(d, "kk")) and ab.yes_no(d.hh) == 1 and ab.yes_no(d.old) is None
    same = ab.balance(ab.per_row(d, "kk", [YES.__class__("hh", ab.YES_NO, "hh", 1)], ["old", "seg"]), ["old", "seg"], "gml")
    assert (same.Status == ab.OK).all()
    d.loc[d.kk == "ny", "old"] += 5
    assert ab.balance(ab.per_row(d, "kk", [YES.__class__("hh", ab.YES_NO, "hh", 1)], ["old"]), ["old"], "gml").Status[0] == ab.WATCH


# --------------------------------------------------------------- recommenders
def test_the_control_is_the_version_in_use_when_the_names_say_so():
    assert ab.likely_control(["new page", "old page"]) == ("old page", True)
    assert ab.likely_control([0, 1]) == (0, True)
    assert ab.likely_control(["B", "A"]) == ("A", True)
    assert ab.likely_control(["treatment", "control_group"]) == ("control_group", True)
    assert ab.likely_control(["blue", "green"]) == ("blue", False)


def test_number_segments_come_in_order():
    r = np.random.default_rng(1)
    d = pd.DataFrame({"g": r.choice(["x", "y"], 4000), "m": r.integers(0, 2, 4000), "z": r.gamma(2, 100, 4000)})
    m = ab.Metric("m", ab.YES_NO, "m", 1)
    out, _ = ab.segments(ab.per_row(d, "g", [m], ["z"]), 0, m, "z", "y", "x")
    low = [float(s.split(" to ")[0].replace(",", "")) for s in out.Segment]
    assert len(low) == 4 and low == sorted(low)


def test_people_items_and_ratings_are_found_from_the_values():
    d = tastes()
    assert rc.suggest(d) == {"person": "aa", "item": "bb", "rating": "cc"} and rc.suggest(d[["aa", "bb"]])["rating"] is None
    assert rc.suggest(trial()) is None
    r = np.random.default_rng(1)
    assert rc.suggest(pd.DataFrame({"age": r.integers(18, 70, 500), "pay": r.integers(20, 90, 500), "mark": r.integers(1, 6, 500)})) is None
    path = scan.scan(d, [], [], [], None, [])
    assert any(s.page == "Recommenders" for s in path)


@pytest.mark.parametrize("rated", [True, False])
def test_taste_is_learned_and_beats_averages(rated):
    d = tastes()
    d = d if rated else d[d.cc >= 4]
    t = rc.table(d, "aa", "bb", "cc" if rated else None)
    tested = rc.compare(t)
    use = rc.best(tested)
    assert use != rc.AVERAGE and "works best" in rc.summary(t, tested)
    model, near = rc.fit(t.R, t.rated, use), rc.fit(t.R, t.rated, rc.NEIGHBOURS)
    got = rc.recommend(t, model, near, "p4", most=5)
    assert all(int(i.split()[1]) % 2 == 0 for i in got.Item) and not set(got.Item) & set(d.bb[d.aa == "p4"]) and got.Why.str.contains("also").all()
    new = rc.recommend(t, model, near, None, ["ting 1", "ting 3"], most=3)
    assert all(int(i.split()[1]) % 2 == 1 for i in new.Item)
    assert all(int(i.split()[1]) % 2 == 0 for i in rc.alike(t, near, "ting 2", 4).Item)
    every = rc.for_everyone(t, model, 3)
    assert set(every.Person) == set(d.aa) and every.groupby("Person").size().max() == 3
    assert every[every.Person == "p4"].Item.tolist() == got.Item.tolist()[:3]


def test_ratings_without_taste_are_called_that():
    r = np.random.default_rng(2)
    d = tastes()
    d["cc"] = r.integers(1, 6, len(d))
    t = rc.table(d, "aa", "bb", "cc")
    tested = rc.compare(t)
    assert rc.best(tested) == rc.AVERAGE and "No method beats" in rc.summary(t, tested)


def test_a_rating_of_zero_is_a_rating_and_gaps_are_not():
    wide = pd.DataFrame(np.random.default_rng(1).integers(0, 6, (40, 6)).astype(float), columns=list("qwerty"))
    wide.iloc[::3, 0] = np.nan
    long = rc.to_long(wide, None, list("qwerty"))
    t = rc.table(long, "Person", "Item", "Rating")
    assert t.R.nnz == len(long) == 240 - 14 and (long.Rating == 0).any()
    with pytest.raises(ValueError):
        rc.table(long, "Person", "Person", "Rating")
    with pytest.raises(ValueError, match="at least 5 people"):
        rc.table(long.head(8), "Person", "Item", "Rating")


def test_items_are_compared_on_numbers_lists_and_words():
    d = pd.DataFrame({"nn": [f"ting {i}" for i in range(12)], "liste": ["krim, drama", "krim, drama", "komedie, barn"] * 4, "tall": [1.0, 1.1, 9.0] * 4, "nr": range(12)})
    assert rc.name_column(d) == "nn" and rc.traits(d, "nn") == ["liste", "tall"]
    X, words, names, _ = rc.describe(d, "nn", ["liste", "tall"])
    assert {w for _, w in words} == {"krim", "drama", "komedie", "barn", None}
    got = rc.similar(X, words, names, ["ting 2"], 3)
    assert set(got.Item) == {"ting 5", "ting 8", "ting 11"} and "liste: barn" in got["In common"][0] and got.Likeness.max() <= 1.0001


# --------------------------------------------------------------- in the app
def page(module, d, tmp_path):
    d.to_parquet(tmp_path / "d.parquet")
    return AppTest.from_string(f'import pandas as pd\nfrom src.ui import {module}\n{module}.render(pd.read_parquet(r"{tmp_path / "d.parquet"}"), "t")\n', default_timeout=90)


@pytest.fixture
def no_model(monkeypatch, tmp_path):
    monkeypatch.setattr(ai, "models", list)
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))


def said(at) -> str:
    return " ".join(e.value for kind in (at.success, at.warning, at.info, at.caption, at.markdown) for e in kind)


def test_the_ab_page(tmp_path, no_model):
    d = trial(9000)
    at = page("ab_page", d, tmp_path)
    clean(at.run())
    assert at.metric[0].label == "People per group"
    at.session_state["ab_group"] = "kk"
    at.session_state["ab_tab"] = "2 · Result"
    clean(at.run())
    clean(at.selectbox(key="ab_main_kk").select("hh").run())
    clean(at.multiselect(key="ab_others_hh").select("mm").run())
    assert "ny against gml: Better" in said(at) and any("trusted" in e.label for e in at.expander) and all(w.proto.help for k in ("selectbox", "multiselect", "number_input", "metric", "button") for w in at.get(k))
    for tab, text in (("3 · Over time", "looks"), ("4 · Segments", "No sign that the change depends"), ("1 · Plan the test", "Filled in from hh")):
        at.session_state["ab_tab"] = tab
        clean(at.run())
        assert text in said(at), tab
    at.session_state["ab_tab"] = "5 · Type the numbers"
    clean(at.run())
    clean(at.number_input(key="ab_n_n1").set_value(6000).run())
    assert ab.BROKEN in said(at)


def test_the_ab_page_without_a_test_in_the_file(tmp_path, no_model):
    at = page("ab_page", pd.DataFrame({"x": np.random.default_rng(1).normal(size=50)}), tmp_path)
    clean(at.run())
    assert at.metric[0].label == "People per group"
    at.session_state["ab_tab"] = "2 · Result"
    clean(at.run())
    assert "type the numbers yourself" in said(at)


def test_the_recommender_page(tmp_path, no_model):
    at = page("recommend_page", tastes(), tmp_path)
    clean(at.run())
    assert at.selectbox(key="rec_c_person").value == "aa" and at.selectbox(key="rec_c_item_aa").value == "bb"
    clean(at.button(key="btn_rec_learn").click().run())
    assert "works best" in said(at) and any("Expected rating" in f.value for f in at.dataframe)
    clean(at.radio(key="rec_c_who").set_value("Someone new").run())
    assert at.multiselect(key="rec_c_likes").value
    at.session_state["rec_tab"] = "🧩 From what the items are like"
    clean(at.run())


def test_similar_items_in_the_app(tmp_path, no_model):
    d = pd.DataFrame({"nn": [f"ting {i}" for i in range(12)], "liste": ["krim, drama", "krim, drama", "komedie, barn"] * 4, "tall": [1.0, 1.1, 9.0] * 4})
    at = page("recommend_page", d, tmp_path)
    at.session_state["rec_tab"] = "🧩 From what the items are like"
    clean(at.run())
    assert at.dataframe[0].value.Item.tolist()[0] == "ting 3"          # the same list and the same number
