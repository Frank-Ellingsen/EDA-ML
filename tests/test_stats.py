import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import stats_tests as t

R = np.random.default_rng(1)
A, B = pd.Series(R.normal(10, 2, 40)), pd.Series(R.normal(11.5, 3, 55))


@pytest.mark.parametrize("tail,alt", [("two", "two-sided"), ("greater", "greater"), ("less", "less")])
def test_means_match_scipy(tail, alt):
    for mine, ref in ((t.two_means(A, B, tail=tail), stats.ttest_ind(A, B, equal_var=False, alternative=alt)),
                      (t.mean_test(A, 9.5, tail), stats.ttest_1samp(A, 9.5, alternative=alt)),
                      (t.paired_test(A, B[:40], tail=tail), stats.ttest_rel(A, B[:40], alternative=alt))):
        span = ref.confidence_interval(0.95)
        assert (mine.stat, mine.p, mine.low, mine.high) == pytest.approx((ref.statistic, ref.pvalue, span.low, span.high))
        assert mine.found == (not mine.low <= mine.null <= mine.high)


@pytest.mark.parametrize("tail", ["two", "greater", "less"])
@pytest.mark.parametrize("level", [0.9, 0.95, 0.99])
def test_the_interval_and_the_decision_agree_for_shares(tail, level):
    for k in range(30, 71):
        a = t.share_test(k, 100, 0.5, tail, level)
        assert a.found == (not a.low <= 0.5 <= a.high)
        b = t.two_shares(k, 100, 50, 100, tail=tail, level=level)
        assert b.found == (not b.low <= 0 <= b.high)


def test_few_rows_give_exact_p_values():
    assert t.share_test(3, 12).p == pytest.approx(stats.binomtest(3, 12).pvalue)
    assert t.two_shares(1, 9, 6, 9).p == pytest.approx(stats.fisher_exact([[1, 8], [6, 3]])[1])
    assert t.share_test(0, 20).low == 0 and t.share_test(0, 20).high > 0.1        # none found is not proof of none


def test_false_alarms_and_coverage_are_as_promised():
    p, hit = [], 0
    for i in range(1500):
        x = pd.Series(R.normal(5, 2, 12))
        r = t._t("x", x.mean(), x.std() / np.sqrt(12), 11, 5, "two", 0.95, "")
        p.append(r.p)
        hit += r.low <= 5 <= r.high
    assert 0.035 < np.mean(np.array(p) < 0.05) < 0.065 and 0.935 < hit / 1500 < 0.965


def test_warnings_for_skewed_and_dependent_rows():
    status = lambda x: [c for c in t.mean_test(pd.Series(x)).checks if c[1] == t.WATCH]
    assert not status(R.normal(1, 1, 200))
    assert any("Enough rows" in c[0] for c in status(R.lognormal(0, 1.5, 60)))
    assert any("Independent" in c[0] for c in status(np.cumsum(R.normal(size=300))))


def test_many_groups():
    d = pd.DataFrame({"g": np.repeat(list("abcd"), 50), "v": np.r_[R.normal(0, 1, 100), R.normal(0, 1, 50), R.normal(2, 3, 50)]})
    m = t.many_means(d, "g", "v")
    assert m["found"] and m["groups"].Group[0] == "d" and m["pairs"][m["pairs"]["Stands out"]].Par.str.contains("d").all()
    assert (m["pairs"]["p adjusted"] >= m["pairs"].p).all()
    two = d[d.g.isin(["a", "d"])]
    assert t.many_means(two, "g", "v")["p"] == pytest.approx(stats.ttest_ind(two.v[two.g == "a"], two.v[two.g == "d"], equal_var=False).pvalue)


def test_association():
    a = pd.Series(R.choice(["x", "y"], 600))
    linked = pd.Series(np.where(R.random(600) < 0.8, a, "z"))
    r = t.association(a, linked)
    assert r["found"] and r["word"] == "large" and r["more"].loc["x", "x"] > 5 and r["p"] == pytest.approx(stats.chi2_contingency(r["seen"], correction=False)[1])
    assert not t.association(pd.Series(["x", "y"] * 300), pd.Series(np.repeat(["u", "v"], 300)))["found"]
    with pytest.raises(ValueError):
        t.association(a, pd.Series(["same"] * 600))


def test_rows_needed():
    assert t.rows_for_margin(0.05, 0.95, share=0.5) == 385 and t.rows_for_margin(0.05, 0.95, share=0.5, population=500) == 218
    assert t.rows_for_difference(0.5, 1) == 64 and t.rows_for_difference(0.5, 1, groups=1) == 34
    n = t.rows_for_margin(1, 0.95, sd=3)
    assert stats.t.ppf(0.975, n - 1) * 3 / np.sqrt(n) <= 1 < stats.t.ppf(0.975, n - 2) * 3 / np.sqrt(n - 1)
    assert t.rows_for_difference(0.0001, 1) > 1e9                      # no endless search
    assert t.power_curve(0.5, 1, [64])[0] == pytest.approx(0.80, abs=0.01)


def test_description_and_frequency():
    d = t.describe(pd.Series([1, 2, 2, 3, 100, None]))
    assert (d["mean"], d["median"], d["mode"], d["missing"], d["outliers"], d["range"]) == (21.6, 2, 2, 1, 1, 99)
    assert t.describe(pd.Series([-5, 5, 6.0]))["cv"] is None            # relative spread has no meaning across zero
    f = t.frequency(A, 6)
    assert f.Count.sum() == 40 and len(f) == 6 and f.Cumulative.iloc[-1] == pytest.approx(1)
    assert t.frequency(pd.Series(list("aab"))).Value.tolist() == ["a", "b"]


def test_normal_curve_and_sample_means():
    good, bad = pd.Series(R.normal(50, 5, 3000)), pd.Series(R.exponential(5, 3000))
    assert t.normal_fit(good)["fits"] and not t.normal_fit(bad)["fits"]
    curve, seen = t.share_between(good, 45, 55)
    assert curve == pytest.approx(0.683, abs=0.02) and seen == pytest.approx(curve, abs=0.02)
    assert t.share_between(good, None, None) == (1, 1)
    means = t.sample_means(bad, 100)
    assert len(means) == 2000 and means.std() == pytest.approx(bad.std() / 10, rel=0.1) and abs(stats.skew(means)) < 0.5


def test_regression_and_prediction():
    n = 300
    d = pd.DataFrame({"x": R.normal(100, 10, n), "g": R.choice(["a", "b", "b"], n), "k": 1})
    d["y"] = 5 + 2 * d.x + 30 * (d.g == "a") + R.normal(0, 4, n)
    r = t.regression(d, "y", ["x", "g", "k"])
    c = r["table"].set_index("Term")
    assert c.Coefficient["x"] == pytest.approx(2, abs=0.1) and c.Coefficient["g = a"] == pytest.approx(30, abs=2) and r["base"]["g"] == "b"
    p = t.predict(r, {"x": 100, "g": "a", "k": 1})
    assert p["value"] == pytest.approx(235, abs=2) and p["row"][0] < p["mean"][0] < p["mean"][1] < p["row"][1] and not p["outside"]
    assert t.predict(r, {"x": 300, "g": "b"})["outside"] == ["x"]
    assert t.regression(d.assign(z=d.x * 2), "y", ["x", "z"])["dropped"] == ["z"]
    one = t.regression(d, "y", ["x"])
    assert one["r2"] == pytest.approx(one["r"] ** 2) and one["r2_new"] < one["r2"] and "× x" in t.equation(one)
    noise = R.normal(size=n)
    assert t.regression(d.assign(y=d.x + (d.x - 60) * noise), "y", ["x"])["robust"]


def test_the_pair_measured_twice_is_found():
    x = R.normal(100, 10, 200)
    d = pd.DataFrame({"k7": R.normal(0, 1, 200), "k1": x, "k9": x * 50, "k3": x + R.normal(0, 3, 200)})
    assert set(t.similar_pair(d, list(d))) == {"k1", "k3"}


@pytest.mark.parametrize("call", [lambda: t.mean_test(pd.Series([1, 1, 1, 1])), lambda: t.mean_test(pd.Series([1.0])), lambda: t.two_shares(0, 9, 0, 9),
                                  lambda: t.regression(pd.DataFrame({"a": [1] * 9, "b": range(9)}), "a", ["b"]), lambda: t.rows_for_margin(0, 0.95, sd=1)])
def test_data_without_an_answer_is_explained(call):
    with pytest.raises(ValueError, match="[a-z]{3}"):
        call()
