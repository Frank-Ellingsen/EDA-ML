"""Simulation against answers that can be calculated by hand."""
import numpy as np
import pandas as pd
import pytest

from src import simulate as sim


def test_dice_and_ways():
    two = sim.dice_exact(2)
    assert two[7] == pytest.approx(6 / 36) and two[2] == pytest.approx(1 / 36) and two.sum() == pytest.approx(1)
    rolls = sim.dice_rolls(2, 40_000)
    assert np.mean(rolls == 7) == pytest.approx(1 / 6, abs=0.01) and rolls.mean() == pytest.approx(7, abs=0.05)
    assert sim.ways(10, 3) == {"order": 720, "set": 120}


@pytest.mark.parametrize("shape,mean", [(sim.Shape(sim.EVEN, 10, 0, 20), 15), (sim.Shape(sim.BELL, 10, 0, 20), 15), (sim.Shape(sim.TRIANGLE, 0, 3, 9), 4), (sim.Shape(sim.TAIL, 2, 5, 0), 5), (sim.Shape(sim.FIXED, 0, 7, 0), 7)])
def test_shapes_have_the_right_average_and_width(shape, mean):
    v = shape.at(np.random.default_rng(0).random(50_000))
    assert shape.mean == pytest.approx(mean) == pytest.approx(v.mean(), rel=0.01)
    if shape.kind == sim.BELL:
        assert np.mean((v > 10) & (v < 20)) == pytest.approx(0.9, abs=0.01)


def test_the_shape_behind_the_numbers_is_found():
    r = np.random.default_rng(4)
    for kind, v in ((sim.EVEN, r.uniform(3, 9, 3000)), (sim.BELL, r.normal(50, 6, 3000)), (sim.TAIL, r.exponential(4, 3000)), (sim.TRIANGLE, r.triangular(0, 2, 9, 3000))):
        assert sim.fits(v).Shape[0] == kind
    with pytest.raises(ValueError, match="20 numbers"):
        sim.fits([1] * 50)


def day(**more):
    return sim.Day(**{"customers": sim.Shape(sim.TRIANGLE, 80, 140, 260), "spend": sim.Shape(sim.BELL, 60, 75, 90), "cost": sim.Shape(sim.EVEN, 20, 25, 30), "fixed": 5000, **more})


def test_a_day_is_right_on_average_and_the_limit_lowers_the_average():
    got = sim.simulate(day(), 60_000)
    assert sim.summary(got.Profit)["mean"] == pytest.approx(160 * 50 - 5000, rel=0.02)
    models = {n: sim.summary(sim.simulate(d, 40_000).Profit)["mean"] for n, d in sim.steps(day(room=170, bad=0.2, fewer=0.5)).items()}
    values = list(models.values())
    assert values[0] > values[1] + 50                    # the plan for the average day is too good when there is a limit
    free = [sim.summary(sim.simulate(d, 60_000).Profit)["mean"] for d in sim.steps(day(bad=0.2, fewer=0.5)).values()]
    assert max(free) - min(free) < 0.04 * 8000             # without a limit, all four have the same average


def test_two_plans_meet_the_same_luck():
    a, b = sim.simulate(day(room=150)), sim.simulate(day(room=200))
    assert (a.Customers == b.Customers).all() and (b.Profit >= a.Profit - 1e-6).mean() > 0.99
    assert sim.simulate(day(fixed=6000)).Profit.to_numpy() == pytest.approx(sim.simulate(day()).Profit.to_numpy() - 1000)


def test_what_moves_the_profit_and_numbers_in_the_wrong_order():
    t = sim.drivers(day())
    assert t.Number[0] == "Customers" and (t["Profit from"] - t["Profit to"]).abs().is_monotonic_decreasing
    with pytest.raises(ValueError, match="in that order"):
        sim.simulate(day(spend=sim.Shape(sim.TRIANGLE, 9, 5, 7)))


def test_the_line_follows_the_known_formulas():
    q = sim.queue_theory(3, 12, 1)                       # 3 an hour, 5 can be served: 0.9 in line and 18 minutes
    assert q["line"] == pytest.approx(0.9) and q["wait"] == pytest.approx(18) and q["empty"] == pytest.approx(0.4)
    q = sim.queue_theory(10, 4, 2)                       # 10 an hour, two that serve 15 each
    assert q["empty"] == pytest.approx(0.5) and q["line"] == pytest.approx(1 / 12) and q["wait"] == pytest.approx(0.5)
    assert sim.queue_theory(10, 6, 1)["wait"] == np.inf
    assert 0 < sim.queue_theory(1900, 6, 200)["wait"] < 6


@pytest.mark.parametrize("servers", [1, 2, 3])
def test_the_simulated_line_agrees_with_the_formula(servers):
    rate = 0.8 * servers * 10
    waits = [sim.queue(rate, 6, servers, 60_000, seed).Waited.iloc[3000:].mean() for seed in range(4)]
    assert np.mean(waits) == pytest.approx(sim.queue_theory(rate, 6, servers)["wait"], rel=0.08)


def test_even_service_halves_the_wait_and_measured_times_are_used():
    wait = lambda **k: np.mean([sim.queue(8, 6, 1, 60_000, s, **k).Waited.mean() for s in range(3)])
    assert wait(same=True) == pytest.approx(wait() / 2, rel=0.1)
    got = sim.queue(8, 99, 1, 500, own=[2.0, 4.0])
    assert set((got.Left - got.Started).round(6)) == {2.0, 4.0}


def test_nobody_is_served_twice_at_once_and_the_line_ends_empty():
    d = sim.queue(20, 6, 2, hours=8)
    assert d.Came.max() <= 480 and (d.Waited >= 0).all()
    for _, g in d.groupby("Server"):
        assert (g.Started.to_numpy()[1:] >= g.Left.to_numpy()[:-1] - 1e-9).all()
    line = sim.line_length(d)
    assert line.Waiting.min() == 0 and line.Waiting.iloc[-1] == 0 and line.Minute.is_monotonic_increasing


def test_the_cheapest_number_of_servers():
    t = sim.staffing(20, 6, 250, 300)
    assert t.Servers[0] == 3 and t.Total.idxmin() not in (len(t) - 1,) and (t.Total == t.Pay + t["Cost of waiting"]).all()
    assert sim.staffing(20, 6, 250, 30_000).Total.idxmin() > sim.staffing(20, 6, 250, 1).Total.idxmin()
