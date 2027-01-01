"""Actions are checked on made-up data where the right answer is known. Names carry no meaning: the files are also tried with new column names."""
import numpy as np
import pandas as pd
import pytest

from src import decide as de

R = np.random.default_rng


def customers(n=1500, seed=0):
    r = R(seed)
    x, noise = r.uniform(0, 1, n), r.normal(size=n)
    return pd.DataFrame({"x": x, "noise": noise, "k": r.choice(["a", "b"], n), "y": np.where(r.random(n) < 0.05 + 0.6 * (x > 0.7), "yes", "no")})


# ---- Who to act on first ------------------------------------------------------
def test_outcome_stops_where_the_next_contact_costs_more_than_it_gives():
    s = de.outcome(customers(), "y", "yes", value=100, cost=30)
    a = s.actions[0]
    assert a.rests_on == de.MODEL and (a.table["Chance"] >= 0.3).all() and a.table.x.mean() > 0.8
    assert a.gain > 0 and a.low <= a.gain <= a.high
    assert a.gain == pytest.approx(100 * (a.table.y == "yes").sum() - 30 * len(a.table))
    assert a.gain > s.data["everyone"] and a.gain > s.data["random"]


def test_nobody_is_contacted_when_it_never_pays():
    s = de.outcome(customers(), "y", "yes", value=1, cost=5)
    assert "nobody" in s.point.lower() and all(a.table is None or a.table.empty for a in s.actions)


def test_the_number_of_contacts_is_respected():
    a = de.outcome(customers(), "y", "yes", value=100, cost=1, most=50).actions[0]
    assert len(a.table) == 50 and a.table.Chance.is_monotonic_decreasing


def test_a_column_without_signal_is_no_better_than_chance_and_says_so():
    d = customers(600)
    d["y"] = R(5).permutation(d.y)
    s = de.outcome(d, "y", "yes", value=100, cost=10)
    assert "no better than" in s.unexplained and not any(a.rests_on == de.MODEL for a in s.actions)


def test_a_hit_worth_far_more_than_it_costs_means_everyone():
    s = de.outcome(customers(), "y", "yes", value=1000, cost=1)
    assert s.point.startswith("Act on everyone") and s.actions[0].table is None


def test_a_ranking_is_never_worse_than_a_random_pick():
    for seed in range(6):
        d = customers(120, seed).drop(columns="x")                # nothing left that decides it
        s = de.outcome(d, "y", "yes", value=100, cost=10)
        a = s.actions[0]
        assert a.rests_on != de.MODEL or a.gain > s.data["random"]


def test_the_answer_is_an_outcome_and_the_hit_is_the_yes():
    d = customers(400).assign(kind=lambda t: t.k.map({"a": "left", "b": "right"}))
    d["y"] = (d.x > 0.3).astype(int)                              # the yes is the common one
    found = dict(de.offered(d))[de.OUTCOME]
    assert found == {"target": "y", "hit": 1}
    only = de.offered(d.drop(columns="y"))
    assert not only or only[-1][0] == de.OUTCOME or de.OUTCOME not in dict(only)


def test_the_number_that_the_others_explain_is_suggested():
    d = prices()
    assert dict(de.offered(d))[de.NUMBER] == {"target": "y"} and "a" in de.changeable(d, "y")
    with pytest.raises(ValueError, match="can change"):
        de.number(d, "y", [])


# ---- What a change gives --------------------------------------------------------
def prices(n=800, seed=1):
    r = R(seed)
    a, b = r.normal(50, 10, n), r.normal(5, 1, n)
    return pd.DataFrame({"a": a, "b": b, "still": 1.0, "nothing": r.normal(size=n), "y": 3 * a - 2 * b + r.normal(0, 5, n)})


def test_a_known_effect_is_found():
    d = prices()
    s = de.number(d, "y", ["a", "b", "nothing"])
    best = s.actions[0]
    step = d.a.quantile(0.75) - d.a.median()
    assert "a" in best.name.split() and best.low <= 3 * step <= best.high and best.gain == pytest.approx(3 * step, rel=0.1)
    assert not any("nothing" in a.name for a in s.actions) and "nothing" in s.unexplained
    down = next(a for a in s.actions if " b " in a.name)
    assert "Lower" in down.name and down.gain > 0
    assert all(a.rests_on == de.PATTERN and "try" in a.risk.lower() for a in s.actions if a.gain)


def test_the_step_stays_within_what_is_seen_and_a_constant_is_left_out():
    d = prices()
    s = de.number(d, "y", ["a", "still"])
    assert d.a.min() <= s.data["steps"][0]["to"] <= d.a.max() and "still" in s.unexplained and not any("still" in a.name for a in s.actions)


def test_lower_is_better_turns_the_advice():
    assert de.number(prices(), "y", ["a"], higher_is_better=False).actions[0].name.startswith("Lower")


def test_gaps_and_categories_can_be_used():
    r = R(3)
    d = prices()
    d["way"] = r.choice(["one", "two", "three"], len(d), p=[0.6, 0.2, 0.2])
    d["y"] += 40 * (d.way == "three")
    d.loc[::7, "a"] = np.nan
    s = de.number(d, "y", ["way"])
    assert "three" in s.actions[0].name and s.actions[0].low <= 40 <= s.actions[0].high


# ---- Groups --------------------------------------------------------------------
def test_lifting_groups_to_the_median():
    r = R(2)
    d = pd.concat([pd.DataFrame({"g": g, "v": r.normal(m, 1, 100)}) for g, m in (("p", 10), ("q", 10.1), ("r", 10.2), ("s", 5))])
    d = pd.concat([d, pd.DataFrame({"g": "tiny", "v": [1.0, 1.0]})], ignore_index=True)
    s = de.groups(d, "v", "g")
    a = s.actions[0]
    means = d[d.g != "tiny"].groupby("g").v.mean()
    assert "s" in a.name.split() and a.rests_on == de.TESTED and a.gain == pytest.approx((means.median() - means["s"]) * 100 / 402)
    assert not any("tiny" in x.name for x in s.actions)


def test_groups_that_do_not_differ_are_left_alone():
    d = pd.DataFrame({"g": np.repeat(list("pqrs"), 60), "v": R(4).normal(10, 2, 240)})
    s = de.groups(d, "v", "g")
    assert not any(a.gain for a in s.actions) and "chance" in s.point


# ---- Budget --------------------------------------------------------------------
def year(months=8, over=1.2, last=12):
    return pd.DataFrame([{"d": f"2026-{m:02d}-15", "u": u, "plan": b, "real": b * (over if u == "A" else 1.0) * (1 + 0.01 * (m % 3)) if m <= months else np.nan}
                         for m in range(1, last + 1) for u, b in (("A", 100.0), ("B", 200.0), ("C", 50.0))])


def test_cuts_bring_the_year_to_budget():
    s = de.budget(year(), "d", "plan", "real", "u")
    cuts = s.actions[0].table
    over = s.data["forecast"]["total"]["variance_year"]
    assert over > 0 and "over" in s.point and cuts.Cut.sum() == pytest.approx(over, rel=1e-6) and s.actions[0].rests_on == de.CALCULATED
    share = cuts.Cut / cuts["Planned for the rest"]
    assert share.max() - share.min() < 1e-6


def test_protected_units_are_not_cut():
    cuts = de.budget(year(), "d", "plan", "real", "u", protect=["A"]).actions[0].table.set_index("Unit")
    assert cuts.Cut.get("A", 0) == 0 and cuts.Cut.sum() > 0


def test_cuts_that_are_not_enough_say_what_is_missing():
    s = de.budget(year(11, 1.5), "d", "plan", "real", "u", most_cut=0.1)
    assert "not enough" in s.actions[0].effect and s.data["missing"] > 0


def test_no_cuts_when_the_year_is_complete():
    s = de.budget(year(12), "d", "plan", "real", "u")
    assert all(a.table is None or "Cut" not in a.table for a in s.actions) and "complete" in s.ahead


def test_an_underspend_is_not_cut():
    s = de.budget(year(8, 0.7), "d", "plan", "real", "u")
    assert "under" in s.point and all(a.table is None or "Cut" not in a.table for a in s.actions)


# ---- Time ----------------------------------------------------------------------
def line(n=36, slope=2.0, noise=0.0):
    return pd.Series(10 + slope * np.arange(n) + R(0).normal(0, noise, n) if noise else 10 + slope * np.arange(n, dtype=float), index=pd.date_range("2023-01-01", periods=n, freq="MS"), name="v")


def test_goal_date_on_a_straight_line():
    s = de.series(line(), goal=90)               # 10 + 2 * 40: 40 months after the start
    assert s.data["passed"] == pd.Timestamp("2026-05-01") and "May 2026" in s.ahead


def test_a_goal_that_is_never_reached():
    s = de.series(line(), goal=10_000)
    assert s.data["passed"] is None and "not" in s.ahead and any(a.gain for a in s.actions)
    assert de.series(line(slope=-1.0), goal=50).data["passed"] is None


def test_a_goal_already_passed():
    assert "already" in de.series(line(), goal=20).ahead
    assert "already" in de.series(line(slope=-0.1), goal=20, higher_is_better=False).ahead


def test_a_season_is_repeated_and_no_goal_is_needed():
    y = line(60, 0.0)
    y += 20 * np.sin(np.arange(60) * 2 * np.pi / 12) + R(1).normal(0, 1, 60)
    s = de.series(y, goal=None)
    f = s.data["forecast"]
    assert np.abs(f["value"].to_numpy() - (10 + 20 * np.sin(np.arange(60, 72) * 2 * np.pi / 12))).mean() < 3
    assert (f.low <= f.value).all() and (f.value <= f.high).all() and s.actions


# ---- Themes and what is offered --------------------------------------------------
def reviews(n=300, seed=0):
    r = R(seed)
    bad, good = "the delivery was late and the package arrived broken again", "lovely soft fabric and a beautiful colour that fits well"
    other = "the price seems fair compared with similar shops around here"
    which = r.integers(0, 3, n)
    return pd.DataFrame({"t": [f"{[bad, good, other][w]} number {i}" for i, w in enumerate(which)], "s": np.array([1, 5, 4])[which] + r.integers(0, 2, n) * (which > 0) * -1})


def test_the_theme_that_pulls_the_rating_down_comes_first():
    a = de.themes(reviews(), "t", "s").actions[0]
    assert any(w in a.name for w in ("delivery", "late", "package", "broken", "arrived")) and a.gain > 0


def made() -> dict:
    r = R(7)
    day = pd.date_range("2020-01-01", periods=48, freq="MS")
    plan = pd.DataFrame([{"d": f"2026-{m:02d}-15", "u": u, "budget": 100 * r.integers(5, 40), "x": 0} for m in range(1, 13) for u in ("A", "B", "C", "D")])
    plan["actual"] = (plan.budget * r.normal(1.1, 0.08, 48)).round(2).where(plan.d < "2026-09")
    return {
        de.BUDGET: plan.drop(columns="x"), de.OUTCOME: customers(400), de.NUMBER: prices(300), de.THEMES: reviews(),
        de.SERIES: pd.DataFrame({"d": day, "v": 100 + 3 * np.arange(48) + r.normal(0, 4, 48)}),
        de.GROUPS: pd.DataFrame({"g": np.repeat(list("pqrst"), 40), "v": r.normal(np.repeat([10, 11, 12, 10, 4], 40), 1)}),
    }


def story(d, kind, chosen):
    return de.tell(d, kind, chosen, **({"can_change": de.changeable(d, chosen["target"])} if kind == de.NUMBER else {}))


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("kind", [de.BUDGET, de.OUTCOME, de.NUMBER, de.SERIES, de.GROUPS, de.THEMES])
def test_what_is_offered_follows_the_values(kind, renamed):
    d = made()[kind]
    if renamed:
        if kind == de.BUDGET:
            pytest.skip("without names and with empty months, which one is the budget is a guess and is tested in test_infer")
        d = d.rename(columns={c: f"col_{i}" for i, c in enumerate(d.columns)})
    found = dict(de.offered(d))
    assert kind in found
    s = story(d, kind, found[kind])
    assert s.actions and s.point and all(a.rests_on in de.RESTS for a in s.actions) and "nan" not in s.facts().lower()


def test_nothing_is_offered_for_a_few_rows():
    assert de.offered(customers(8)) == [] and de.offered(pd.DataFrame({"t": ["some words here", "more words there"] * 3})) == []


def test_large_numbers_are_readable():
    d = prices().assign(y=lambda t: t.y * 1e5)
    assert "e+" not in de.number(d, "y", ["a"]).facts() and de._sign(-0.0457) == "-0.0457" and de._sign(12361) == "+12,361"


def test_lists_that_come_back_are_not_reviews():
    lists = ["car loan, home loan, and student loan", "home loan, payday loan, and debt loan", "car loan, credit loan, and payday loan"] * 400
    d = pd.DataFrame({"what": lists, "m": np.arange(1200) % 8 + 1})
    assert de.THEMES not in dict(de.offered(d))


def test_the_ranking_is_not_told_as_accuracy():
    """A local model read “89% of the time. 50% is guessing” as an accuracy of 89% and a 50% chance of guessing."""
    r = np.random.default_rng(1)
    d = pd.DataFrame({"zq": r.normal(50, 12, 400)})
    d["ut"] = np.where(r.random(400) < 1 / (1 + np.exp(-(d.zq - 55) / 5)), "yes", "no")
    said = de.tell(d, de.OUTCOME, {"target": "ut", "hit": "yes"}).facts()
    assert "out of 100 such pairs" in said and "50%" not in said and "not the share of right answers" in said
