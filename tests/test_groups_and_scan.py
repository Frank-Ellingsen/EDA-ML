"""The method that fits the data, unusual rows, the scan of a new file, and the steps of the workflow. Nothing depends on column names."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs, make_moons

from src import cluster_choice as cc
from src import cluster_names as cn
from src import infer, interpret, scan, viz_3d
from src import workflow as wf


def look(d):
    dates = infer.date_columns(d)
    return scan.scan(d, infer.measures(d), infer.class_targets(d), dates, infer.budget_columns(d) if dates else None, infer.text_columns(d))


@pytest.mark.parametrize("names", [("a", "b"), ("Ø 1", "id")])
def test_the_method_follows_the_shape_of_the_groups(names):
    blobs = pd.DataFrame(make_blobs(500, centers=[(0, 0), (9, 0), (0, 9)], random_state=1)[0], columns=names)
    moons = pd.DataFrame(make_moons(600, noise=0.05, random_state=1)[0], columns=names)
    cloud = pd.DataFrame(np.random.default_rng(1).normal(size=(500, 5)), columns=list("qwert"))
    a, b, c = (cc.compare(d, list(d)) for d in (blobs, moons, cloud))
    assert a["best"] in (cc.KMEANS, cc.TREE) and a["settings"] == {"k": 3}
    assert b["best"] == cc.DENSITY and b["table"].set_index("Method").Groups[cc.DENSITY] == 2 and 0.05 <= b["settings"]["eps"] < 1
    assert c["best"] is None and "one cloud" in c["why"]
    from src.machine_learning import run_dbscan_clustering
    assert run_dbscan_clustering(moons, **b["settings"])["n_clusters"] == 2          # the settings also work on the page


@pytest.mark.parametrize("seed", [0, 5, 7])
def test_round_groups_that_touch_are_not_merged(seed):
    """DBSCAN joins groups that touch. That is not a better answer when they are round."""
    d = pd.DataFrame(make_blobs(900, centers=[(0, 0), (4.6, 0), (2.3, 4)], random_state=seed)[0], columns=["v1", "v2"])
    found = cc.compare(d, ["v1", "v2"])
    assert found["best"] in (cc.KMEANS, cc.TREE) and found["settings"] == {"k": 3}


def test_a_few_outliers_are_not_a_group():
    d = pd.DataFrame(make_blobs(400, centers=[(0, 0), (6, 6)], random_state=2)[0], columns=["x", "y"])
    d.loc[len(d)] = [90, 90]
    d.loc[len(d)] = [91, 90]
    found = cc.compare(d, ["x", "y"])
    got = found["tries"][cc.KMEANS]["labels"]
    assert (got == -1).sum() == 2 and len(set(got)) == 3 and "far away" in found["why"]


def test_logs_are_offered_for_long_tails_only():
    r = np.random.default_rng(1)
    d = pd.DataFrame({"tail": r.lognormal(3, 1.5, 500), "even": r.normal(9, 1, 500), "minus": -r.lognormal(3, 1.5, 500), "same": 1.0})
    assert cc.skewed(d, list(d)) == ["tail"] and abs(cc.with_logs(d, ["tail"])["tail"].skew()) < 1 and d["tail"].max() > 100


@pytest.mark.parametrize("method", [cc.FOREST, cc.LOCAL, cc.BOTH, cc.SPARSE])
def test_unusual_rows_are_found_and_explained(method):
    r = np.random.default_rng(1)
    x = r.normal(size=500)
    d = pd.DataFrame({"zz": x, "kk": x + r.normal(0, .1, 500), "other": "t"}, index=np.arange(500) + 1000)
    d.loc[1007, ["zz", "kk"]] = 50, 50
    d.loc[1008, ["zz", "kk"]] = 2.0, -2.0             # each value is normal, the combination is not
    found = cc.anomalies(d, ["zz", "kk"], method, 0.02, eps=cc.suggest_eps(d, ["zz", "kk"], 5)[0], need=5)
    want = {1007} if method == cc.FOREST else {1007, 1008}            # a forest cuts one column at a time, and can miss a rare combination
    assert want <= set(found["top"].index[:6]) and found["count"] <= (25 if method == cc.SPARSE else 10) and "zz is high (50" in found["top"].Why[1007]
    assert (1008 not in found["top"].index or "combination" in found["top"].Why[1008]) and (pd.Series(found["labels"]) == cc.UNUSUAL).sum() == found["count"]
    text = interpret.anomalies(found, ["zz", "kk"])
    assert "candidates" in text and "marked" in text
    for draw in (cc.score_plot, cc.anomaly_map):
        assert draw(found).axes


def test_the_method_for_unusual_rows_follows_the_data():
    blobs = pd.DataFrame(make_blobs(500, centers=[(0, 0), (19, 0), (0, 19)], random_state=1)[0], columns=["a", "b"])
    assert cc.suits(blobs, ["a", "b"])[0] == cc.LOCAL
    assert cc.suits(pd.DataFrame(np.random.default_rng(1).normal(size=(500, 5)), columns=list("qwert")), list("qwert"))[0] == cc.FOREST


def test_the_cloud_keeps_all_the_unusual_rows():
    p = pd.DataFrame(np.random.default_rng(1).lognormal(size=(9000, 3)), columns=["a", "b", "<c>"])
    labels = pd.Series(np.where(p.index < 40, cc.UNUSUAL, cc.NORMAL))
    fig = viz_3d.cloud(p, labels, "T", "S", ["a"])
    assert {t.name: len(t.x) for t in fig.data} == {cc.NORMAL: 3960, cc.UNUSUAL: 40}
    assert fig.layout.scene.xaxis.type == "log" and fig.layout.scene.yaxis.type == "linear" and "<c>" not in fig.layout.scene.zaxis.title.text


def test_facts_about_groups_have_no_rows_and_no_praise_when_unclear():
    d = pd.DataFrame(np.random.default_rng(1).normal(size=(90, 2)), columns=["a", "b"])
    p = cn.profile(d, np.arange(90) % 3 - 1)
    text, good = interpret.clusters("DBSCAN", p, {**cn.from_numbers(p), "-1": cn.NOISE}, 0.1)
    assert not good and "2 groups" in text and "fit in no group" in text and "hardly stand apart" in text
    assert interpret.clusters("K-Means", p, {}, 0.7)[1]


# ------------------------------------------------------------------ the scan
def test_the_scan_finds_what_was_put_in():
    r = np.random.default_rng(2)
    n = 400
    g = r.choice(["p", "q"], n)
    d = pd.DataFrame({"no": np.arange(n) + 5000, "Ω": g, "v1": np.where(g == "p", 100, 20) + r.normal(0, 5, n), "v2": r.normal(size=n)})
    d["v3"] = d.v2 * 2 + r.normal(0, .5, n)
    d.loc[:39, "v2"] = np.nan
    path = look(d)
    said = {s.title: s.found for s in path}
    assert "v2 (10%)" in path[0].found and path[0].page == "Data quality"
    assert "Ω explains 9" in said["Look into the largest difference"] and "“p”" in said["Look into the largest difference"]
    assert "v2 and v3" in said["See what follows what"]
    target = next(s for s in path if s.goal.get("kind") == scan.PREDICT)
    assert target.goal["target"] == "v1" and all("no" not in s.goal.get("features", []) for s in path)
    assert all(s.found and s.learn for s in path) and "5000" not in scan.facts(path, n, list(d))


def test_the_scan_does_not_invent_patterns_in_noise():
    r = np.random.default_rng(3)
    d = pd.DataFrame({"a": r.normal(size=600), "b": r.normal(size=600), "c": r.normal(size=600), "k": r.choice(list("xyz"), 600)})
    titles = [s.title for s in look(d)]
    assert not {"Look into the largest difference", "See what follows what", "Find types of rows", "Explain the change over time"} & set(titles)


def test_long_tables_get_a_pivot_and_time_gets_a_trend():
    r = np.random.default_rng(3)
    long = pd.DataFrame([(f"person {i}", k, r.uniform(0, 9)) for i in range(50) for k in ("x", "y", "z")], columns=["who", "what", "h"])
    assert "Turn the table around" in [s.title for s in look(long)]
    dated = pd.DataFrame({"when": pd.date_range("2021-01-01", periods=730), "h": np.arange(730) + r.normal(0, 30, 730)})
    assert "h rises along when" in next(s.found for s in look(dated) if s.title == "Explain the change over time")


@pytest.mark.parametrize("d", [pd.DataFrame({"a": []}), pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [None] * 60}), pd.DataFrame({"a": ["x"] * 60, "b": [1.0] * 60}),
                               pd.DataFrame({"a": range(60), "b": range(60)}), pd.DataFrame({"a": [1.0, np.nan] * 40, "b": [np.nan, 1.0] * 40})])
def test_odd_files_can_be_scanned(d):
    assert look(d)[0].page == "Data quality"


# -------------------------------------------------------------- the workflow
def names(steps):
    return {s.name: s.status for s in steps}


def test_the_steps_follow_what_is_done():
    first = wf.stages(None, set(), {"rows": 10})
    assert len(first) == 8 and wf.current(first) == 0
    goal = {"kind": scan.PREDICT, "target": "x", "classification": True, "measure": "F1", "limit": 0.7}
    facts = {"rows": 10, "gaps": 2}
    steps = wf.stages(goal, set(), facts)
    assert steps[wf.current(steps)].name == "Check the data" and sum(s.status == wf.NOW for s in steps) == 1
    seen = {"Data quality", "Explore data"}
    steps = wf.stages(goal, seen, facts | {"checked": True, "bad": ["enough rows"]})
    assert steps[wf.current(steps)].name == "Prepare the columns" and "enough rows" in steps[3].said
    done = facts | {"checked": True, "result": {"F1-Score": 0.6}, "algorithm": "A", "tried": True, "verdict": "V.", "baseline": "B"}
    steps = wf.stages(goal, seen, done)
    assert names(steps)["Evaluate and interpret"] == wf.FIX and "not reached" in steps[6].said
    steps = wf.stages(goal | {"limit": 0.5}, seen, done)
    assert steps[wf.current(steps)].name == "Use, monitor, retrain" and "reached" in steps[6].said
    done |= {"saved": True, "approved": True, "scored": True, "drift": "ok"}
    assert wf.current(wf.stages(goal | {"limit": 0.5}, seen, done)) is None
    assert "Train again" in wf.stages(goal | {"limit": 0.5}, seen, done | {"drift": "alert"})[7].said


def test_errors_should_be_low_and_shares_high():
    goal = {"kind": scan.PREDICT, "target": "x", "classification": False, "measure": "MAE", "limit": 5}
    assert wf.reached(goal, {"MAE": 4}) and not wf.reached(goal, {"MAE": 6}) and wf.reached(goal, {}) is None


@pytest.mark.parametrize("kind", [scan.GROUPS, scan.UNUSUAL])
def test_steps_without_an_answer_to_learn_from(kind):
    steps = wf.stages({"kind": kind}, {"Data quality", "Statistics"}, {"rows": 9})
    assert len(steps) == 8 and steps[wf.current(steps)].name == "Prepare the columns" and not {"Split and baseline"} & set(names(steps))
    facts = {"rows": 9, "groups": 3, "silhouette": 0.6, "explained": True, "label": "G"} if kind == scan.GROUPS else {"rows": 9, "marked": 12, "judged": (10, 4), "label": "G"}
    assert wf.current(wf.stages({"kind": kind}, {"Data quality", "Statistics"}, facts)) is None


def test_long_names_are_readable_in_the_group_chart():
    from types import SimpleNamespace
    d = pd.DataFrame([[1.0, 2.0], [0.0, -1.0]], columns=["Detergents_Paper", "b"])
    fig = cc.profile_plot(SimpleNamespace(distance=d), {0: "High Detergents_Paper, high Grocery"})
    ax = fig.axes[0]
    assert ax.get_yticklabels()[0].get_text().replace("\n", " ") == "High Detergents_Paper, high Grocery"
    assert ax.get_xticklabels()[0].get_rotation() == 30
    cc.plt.close(fig)


def test_the_answer_keeps_to_the_facts_and_stops_after_three_paragraphs():
    from src import interpret
    facts = "1. Milk has a few very large values."
    answer = ("What the file is about: Purchases of food.\n\nMost promising: Large values suggest that Milk is the most profitable product. Milk has some unusual rows.\n\n"
              "Start with:\nCheck the large values.\n- First Milk.\n\nFindings that can give the most insight: Milk.\n- Again.")
    said, removed = interpret.read(answer, facts, True)
    assert removed == 1 and "profitable" not in said and "unusual rows" in said and "Check the large" in said and "First Milk" in said
    assert "Findings" not in said and "Again" not in said
    assert "profitable" in interpret.read("Large values do not show that Milk is profitable.", facts, True)[0]
    assert "leads to" in interpret.read("Price leads to fewer sales in this table.", "Question: what leads to sales?", True)[0]


def test_codes_and_row_numbers_do_not_decide_the_groups():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"a": np.arange(300) + 1000, "b": rng.integers(1, 4, 300), "c": rng.normal(50, 9, 300), "d": rng.normal(5, 1, 300)})
    assert scan.amounts(d, list(d.columns), 2) == ["c", "d"]
    assert scan.amounts(d, ["b", "c"], 2) == []


def test_dbscan_marks_the_same_rows_as_the_original():
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler
    d = pd.DataFrame(make_moons(600, noise=0.12, random_state=2)[0], columns=["m", "n"])
    for eps, need in ((0.15, 5), (0.25, 12), (0.4, 4)):
        noise = DBSCAN(eps=eps, min_samples=need).fit_predict(StandardScaler().fit_transform(d)) == -1
        assert (cc.anomalies(d, ["m", "n"], cc.SPARSE, eps=eps, need=need)["marked"].to_numpy() == noise).all()


def test_dbscan_copes_with_the_edges():
    d = pd.DataFrame(np.random.default_rng(3).normal(size=(300, 2)), columns=["m", "n"])
    with pytest.raises(ValueError, match="Raise the distance"):
        cc.anomalies(d, ["m", "n"], cc.SPARSE, eps=0.0001, need=10)
    none = cc.anomalies(d, ["m", "n"], cc.SPARSE, eps=50, need=5)
    assert none["count"] == 0 and none["top"].empty
    same = pd.DataFrame({"m": [1.0] * 290 + list(range(10)), "n": [2.0] * 290 + list(range(10, 20))})
    eps, most = cc.suggest_eps(same, ["m", "n"], 5)
    assert 0 < eps <= most and 0 < cc.anomalies(same, ["m", "n"], cc.SPARSE, eps=eps, need=5)["count"] <= 10


def test_dbscan_is_suggested_for_uneven_shapes():
    for seed in range(1, 4):
        d = pd.DataFrame(make_moons(600, noise=0.03, random_state=seed)[0], columns=["m", "n"])
        assert cc.suits(d, ["m", "n"])[0] == cc.SPARSE
