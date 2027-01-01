"""The engine: known answers, every possibility tried, and limits whose value is checked by solving again."""
import itertools

import numpy as np
import pandas as pd
import pytest

from src import optimize as op


def factory(kind=op.NUMBER, **amounts):
    a = {"Saw": 4, "Lathe": 12, "Paint": 18} | amounts
    return op.Problem(op.MAX, (op.Decision("chairs", 3, kind=kind), op.Decision("tables", 5, kind=kind)), (op.Limit("Saw", {"chairs": 1}, op.AT_MOST, a["Saw"]), op.Limit("Lathe", {"tables": 2}, op.AT_MOST, a["Lathe"]), op.Limit("Paint", {"chairs": 3, "tables": 2}, op.AT_MOST, a["Paint"])), "Margin")


def test_a_known_answer_with_shadow_prices_and_ranges():
    s = op.solve(factory())
    assert s.total == pytest.approx(36) and s.plan.to_dict() == pytest.approx({"chairs": 2, "tables": 6})
    assert s.limits["Worth of one more"].tolist() == pytest.approx([0, 1.5, 1]) and s.limits.Bottleneck.tolist() == [False, True, True] and s.limits.Left.tolist() == pytest.approx([2, 0, 0])
    r = op.worth_ranges(s).set_index("Decision")
    assert r.loc["chairs", ["From", "To"]].tolist() == pytest.approx([0, 7.5]) and r.loc["tables", "From"] == pytest.approx(2) and r.loc["tables", "To"] == np.inf
    b = op.limit_ranges(s).set_index("Limit")
    assert b.loc["Lathe", ["From", "To"]].tolist() == pytest.approx([6, 18], abs=1e-4) and b.loc["Paint", ["From", "To"]].tolist() == pytest.approx([12, 24], abs=1e-4) and b.loc["Saw", "From"] == pytest.approx(2, abs=1e-4) and b.loc["Saw", "To"] == np.inf


def test_lowest_cost_with_at_least_and_exactly():
    p = op.Problem(op.MIN, (op.Decision("a", 2), op.Decision("b", 3)), (op.Limit("need", {"a": 1, "b": 2}, op.AT_LEAST, 10), op.Limit("mix", {"a": 1, "b": -1}, op.EXACTLY, 1)), "Cost")
    s = op.solve(p)
    assert s.plan.to_dict() == pytest.approx({"a": 4, "b": 3}) and s.total == pytest.approx(17)
    for name in ("need", "mix"):
        amount = next(x.amount for x in p.limits if x.name == name)
        more = op.solve(p.with_amounts({name: amount + 0.01})).total
        assert s.limits.set_index("Limit").loc[name, "Worth of one more"] == pytest.approx((more - s.total) / 0.01)


@pytest.mark.parametrize("seed", range(12))
def test_whole_numbers_against_every_possibility(seed):
    r = np.random.default_rng(seed)
    n, kind, top = 4, op.YES_NO if seed % 2 else op.WHOLE, 1 if seed % 2 else 4
    worth, use, room = r.integers(1, 20, n), r.integers(1, 9, (2, n)), r.integers(5, 25, 2)
    goal = op.MAX if seed % 3 else op.MIN
    sense = op.AT_MOST if goal == op.MAX else op.AT_LEAST
    room = np.minimum(room, use.sum(axis=1) * top)
    p = op.Problem(goal, tuple(op.Decision(f"d{i}", float(worth[i]), 0, top, kind) for i in range(n)), tuple(op.Limit(f"l{k}", {f"d{i}": float(use[k, i]) for i in range(n)}, sense, float(room[k])) for k in range(2)))
    keeps = lambda x: all(use @ x <= room) if goal == op.MAX else all(use @ x >= room)
    every = [worth @ np.array(x) for x in itertools.product(range(top + 1), repeat=n) if keeps(np.array(x))]
    s = op.solve(p)
    assert s.total == pytest.approx(max(every) if goal == op.MAX else min(every)) and (s.plan % 1 == 0).all()


@pytest.mark.parametrize("seed", range(8))
def test_the_value_of_a_limit_is_what_solving_again_gives(seed):
    r = np.random.default_rng(seed)
    p = op.Problem(op.MAX, tuple(op.Decision(f"d{i}", float(r.uniform(1, 9))) for i in range(5)), tuple(op.Limit(f"l{k}", {f"d{i}": float(r.uniform(0.5, 5)) for i in range(5)}, op.AT_MOST, float(r.uniform(20, 90))) for k in range(3)))
    s = op.solve(p)
    for row in s.limits.to_dict("records"):
        more = op.solve(p.with_amounts({row["Limit"]: row["Available"] + 1e-3})).total
        assert row["Worth of one more"] == pytest.approx((more - s.total) / 1e-3, abs=1e-4)


def test_the_value_of_a_limit_with_whole_numbers():
    s = op.solve(factory(op.WHOLE, Lathe=11))
    worth = s.limits.set_index("Limit")["Worth of one more"]
    for name, value in worth.items():
        amount = next(x.amount for x in s.problem.limits if x.name == name)
        assert value == pytest.approx(op.solve(s.problem.with_amounts({name: amount + 1})).total - s.total)


def test_models_without_an_answer_say_why():
    p = op.Problem(op.MAX, (op.Decision("x", 1),), (op.Limit("need", {"x": 1}, op.AT_LEAST, 10), op.Limit("room", {"x": 1}, op.AT_MOST, 6)))
    s = op.solve(p)
    assert s.status == op.IMPOSSIBLE and not s.solved and len(s.conflict) == 1
    fix = s.conflict.iloc[0]
    assert op.solve(p.with_amounts({fix.Limit: fix.Needed})).solved and "No plan" in op.words(s)[0]
    for kind in (op.NUMBER, op.WHOLE):
        free = op.solve(op.Problem(op.MAX, (op.Decision("x", 1, kind=kind),), (op.Limit("need", {"x": 1}, op.AT_LEAST, 1),)))
        assert free.status == op.UNLIMITED and "limit is missing" in op.words(free)[0]


@pytest.mark.parametrize("change,text", [(dict(decisions=()), "at least one"), (dict(decisions=(op.Decision("a", float("nan")),)), "worth"), (dict(decisions=(op.Decision("a", 1), op.Decision("a", 1))), "twice"), (dict(decisions=(op.Decision("a", 1, 5, 2),)), "above its highest"),
                                         (dict(limits=(op.Limit("l", {"zz": 1}, op.AT_MOST, 1),)), "not a decision"), (dict(limits=(op.Limit("l", {"a": 1}, op.AT_MOST, float("nan")),)), "amount"), (dict(limits=(op.Limit("l", {"a": 1}, "<", 1),)), "rule")])
def test_missing_and_impossible_numbers_stop_it(change, text):
    with pytest.raises(ValueError, match=text):
        op.solve(op.Problem(**({"goal": op.MAX, "decisions": (op.Decision("a", 1),), "limits": ()} | change)))


def test_scenarios_and_steps():
    table, found = op.compare(factory(), {"More paint": {"Paint": 24}, "No lathe": {"Lathe": 0}})
    assert table.Margin.tolist() == pytest.approx([36, 42, 12]) and table.Change.tolist() == pytest.approx([0, 6, -24]) and set(found) == set(table.Scenario)
    steps = op.sweep(factory(), "Paint", [12, 18, 24, 40])
    assert steps.Total.tolist() == pytest.approx([30, 36, 42, 42])
    with pytest.raises(ValueError, match="no limit"):
        op.compare(factory(), {"x": {"Nothing": 1}})


@pytest.mark.parametrize("p", [factory(), factory(op.WHOLE, Lathe=11), op.Problem(op.MIN, (op.Decision("a 'b'\n", 2, 1, 9),), ())])
def test_the_code_runs_and_gives_the_same(p):
    space = {}
    exec(op.code(p), space)
    assert space["total"] == pytest.approx(op.solve(p).total)


def test_the_words_name_the_plan_and_the_bottleneck():
    text = " ".join(op.words(op.solve(factory())))
    assert "36" in text and "tables 6" in text and "Lathe holds the result back" in text and "Saw (2 left)" in text
    nothing = op.solve(op.Problem(op.MAX, (op.Decision("a", -1),), (op.Limit("l", {"a": 1}, op.AT_MOST, 5),)))
    assert "do nothing" in " ".join(op.words(nothing))
