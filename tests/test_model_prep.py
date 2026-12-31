"""Fewer columns, the control before training, and advice afterwards: judged from the values, whatever the columns are called."""
import numpy as np
import pandas as pd
import pytest

from src import interpret
from src import model_advice as advice
from src import readiness as ready
from src import reduce as rd
from src.machine_learning import predict_on_unseen_data, run_pca_decomposition, train_and_eval_classifier, train_and_eval_regressor


def table(n=600, names=("a", "b", "both1", "both2", "noise", "kind", "no"), seed=1):
    """a counts, b repeats a, both1 and both2 only help together, kind is a category that counts, the rest is noise and row numbers."""
    r = np.random.default_rng(seed)
    a, x, z = r.normal(size=n), r.normal(size=n), r.normal(size=n)
    kind = r.choice(list("pqr"), n)
    d = pd.DataFrame({0: a, 1: a * 3 + r.normal(0, .3, n), 2: x, 3: z, 4: r.normal(size=n), 5: kind, 6: np.arange(n) + 7000})
    d.columns = names
    y = pd.Series(3 * a + 4 * x * z + 3 * (kind == "p") + r.normal(0, .3, n))
    return d, y


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize("names", [("a", "b", "both1", "both2", "noise", "kind", "no"), ("Ø 1", "kind_p", "x_y", "x", "ID", "kind", "zz")])
def test_the_ranking_finds_what_counts(names, classification):
    X, y = table(names=names)
    order = rd.rank(X, y > y.median() if classification else y, classification).set_index("Column")
    assert order.Keep[[names[2], names[3], names[5]]].all()             # also the two that say nothing alone
    assert order.Keep[[names[0], names[1]]].sum() == 1 and "Says nearly the same" in " ".join(order.Why)
    assert not order.Keep[names[4]] and not order.Keep[names[6]] and "Identifies" in order.Why[names[6]]
    assert order.Strength.max() == 100 and (order.Strength[~order.Keep] == 0).all()


def test_nothing_is_suggested_when_nothing_counts():
    X, y = table()
    order = rd.rank(X, pd.Series(np.random.default_rng(5).normal(size=len(X))), False)
    assert order.Keep.sum() <= 1 and len(order) == X.shape[1]


def test_columns_that_cannot_be_used_are_explained():
    X, y = table(200)
    X = X.assign(empty=np.nan, same=1, text=[f"sentence number {i} {i * 7}" for i in range(200)])
    order = rd.rank(X, y, False).set_index("Column")
    assert "empty" in order.Why["empty"] and "same value" in order.Why["same"] and not order.Keep[["empty", "same", "text"]].any()
    only = rd.rank(X[["empty", "same"]], y, False)
    assert len(only) == 2 and not only.Keep.any()


@pytest.mark.parametrize("train,model", [(train_and_eval_classifier, m) for m in ("Logistic Regression", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes", "Gradient Boosting", "Voting Classifier (Soft Ensemble)")]
                         + [(train_and_eval_regressor, m) for m in ("Linear Regression (OLS)", "Lasso Regression (L1)", "Random Forest", "Gradient Boosting")])
@pytest.mark.parametrize("reduce", [{"way": rd.STRONGEST, "count": 3}, {"way": rd.COMPONENTS, "share": 0.8}])
def test_every_model_can_use_fewer_columns_and_score_new_rows(train, model, reduce):
    X, y = table(200)
    X.loc[3:20, "a"] = np.nan
    y = (y > y.median()).map({True: "yes", False: "no"}) if train is train_and_eval_classifier else y
    res = train(X.drop(columns="no"), y, model_name=model, reduce=reduce)
    assert [n for n, _ in res["model"].steps] == ["prep", "reduce", "model"] and res["fewer"]
    new = X.head(5).assign(kind=["p", "q", "never seen", None, "r"])
    scored, _ = predict_on_unseen_data(res["model"], res["schema"], new, "y", train is train_and_eval_classifier)
    assert len(scored) == 5 and scored.Predicted_y.notna().all()
    alone = predict_on_unseen_data(res["model"], res["schema"], new.head(1), "y", train is train_and_eval_classifier)[0].Predicted_y.iloc[0]
    assert scored.Predicted_y.iloc[0] == (pytest.approx(alone) if train is train_and_eval_regressor else alone)


def test_the_reduction_never_sees_the_test_rows():
    X, y = table(300)
    X = X.drop(columns="no")
    parts = X.iloc[:200], X.iloc[200:], y.iloc[:200], y.iloc[200:]
    odd = X.iloc[200:].assign(noise=1e6), pd.Series(1e6, index=y.index[200:]) + y.iloc[200:]
    for reduce in ({"way": rd.STRONGEST, "count": 2}, {"way": rd.COMPONENTS, "share": 0.8}):
        one = train_and_eval_regressor(*parts, reduce=reduce)["model"]
        two = train_and_eval_regressor(parts[0], odd[0], parts[2], odd[1], reduce=reduce)["model"]
        assert np.allclose(one.predict(X.head(20)), two.predict(X.head(20)))


def test_the_parts_of_a_category_stay_together():
    X, y = table()
    X = X.rename(columns={"noise": "kind_x"})                # looks like a part of “kind”
    model = train_and_eval_regressor(X.drop(columns="no"), y, reduce={"way": rd.STRONGEST, "count": 4})["model"]
    assert set(model["reduce"].columns_) >= {"kind_p", "kind_q", "kind_r"} and "kind_x" not in model["reduce"].columns_


def test_grid_search_with_fewer_columns():
    X, y = table(200)
    res = train_and_eval_classifier(X.drop(columns="no"), y > 0, model_name="Decision Tree", grid_search=True, cv_folds=3, reduce={"way": rd.STRONGEST, "count": 3})
    assert "Kept 3" in res["best_params"]["Fewer columns"] and "max_depth" in res["best_params"]


def test_pca_says_how_many_components_are_needed():
    r = np.random.default_rng(2)
    base = r.normal(size=(300, 2))
    d = pd.DataFrame(np.hstack([base + r.normal(0, .05, (300, 2)) for _ in range(4)]), columns=[f"c{i}" for i in range(8)])
    assert run_pca_decomposition(d, n_components=2)["needed"] == {0.8: 2, 0.9: 2, 0.95: 2}


# --------------------------------------------------------------------- before
def find(found, check):
    return next((f for f in found if f.check == check), None)


def test_a_good_table_is_ready():
    X, y = table()
    found = ready.check(X.assign(t=y), "t", ["a", "both1", "both2", "noise", "kind"], False)
    assert {f.status for f in found} == {ready.OK} and ready.leave_out(found, list(X)) == []


@pytest.mark.parametrize("classification", [True, False])
def test_a_column_that_gives_the_answer_away(classification):
    X, y = table()
    y = (y > 0).map({True: "yes", False: "no"}) if classification else y
    X["æ"] = y.map({"yes": 7, "no": 3}) if classification else y * 1.25 + 4
    order = y.sort_values().index                              # also when the file is sorted
    d = X.assign(t=y).loc[order]
    f = find(ready.check(d, "t", ["a", "æ", "kind"], classification), "No column gives the answer away")
    assert f.status == ready.BAD and f.leave_out == ["æ"]


def test_a_total_and_its_parts():
    X, y = table()
    d = X.assign(t=X.a + 2 * X.both1 + X.both2)
    f = find(ready.check(d, "t", ["a", "both1", "both2", "noise"], False), "The target is not a sum of the columns")
    assert f.status == ready.BAD and "both2" in f.measured and "noise" not in f.measured
    assert find(ready.check(X.assign(t=y), "t", ["a", "both1", "noise"], False), "The target is not a sum of the columns") is None


def test_useless_and_repeated_columns_are_left_out():
    X, y = table()
    d = X.assign(t=y, same=1, holes=X.a.where(np.arange(len(X)) % 5 == 0), copy=X.both1 * 2 + 1)
    chosen = [c for c in d if c != "t"]
    out = ready.leave_out(ready.check(d, "t", chosen, False), chosen)
    assert {"no", "same", "holes"} <= set(out) and len({"both1", "copy"} & set(out)) == 1 and not {"both2", "noise", "kind"} & set(out)
    assert ready.leave_out(ready.check(d, "t", ["same"], False), ["same"]) == []       # never everything


@pytest.mark.parametrize("y,classification,check", [
    ([1.0] * 300, False, "Target"), (["one"] * 300, True, "Target"), (list(range(300)), True, "Target"),
    (["x"] * 299 + ["rare"], True, "Balance between the classes")])
def test_targets_that_cannot_work(y, classification, check):
    X, _ = table(300)
    assert find(ready.check(X.assign(t=y), "t", ["a", "kind"], classification), check).status == ready.BAD


def test_few_rows_and_missing_answers():
    X, y = table(40)
    found = ready.check(X.assign(t=y.where(np.arange(40) > 15)), "t", ["a", "both1"], False)
    assert find(found, "Enough rows").status == ready.BAD and find(found, "Rows without an answer").measured.startswith("16")
    assert ready.check(X.assign(t=np.nan), "t", ["a"], False)[0].status == ready.BAD


def test_rows_that_belong_together_and_order_in_time():
    r = np.random.default_rng(3)
    who = np.repeat(r.permutation(np.arange(4000, 4200)), 5)
    d = pd.DataFrame({"zz": who, "p": who % 7 * 1.5, "q": who % 11 * 2.5, "s": who % 13 * 1.1, "x": r.normal(size=1000)})
    d["when"] = pd.date_range("2020-01-01", periods=1000)
    d["t"] = np.cumsum(r.normal(size=1000))
    found = ready.check(d, "t", ["p", "q", "x"], False)
    assert find(found, "Rows that belong together").together == "zz" and find(found, "Order in time").status == ready.WATCH
    assert find(ready.check(d, "t", ["p", "q", "x"], False, "zz"), "Rows that belong together") is None
    assert find(ready.check(d.assign(t=r.normal(size=1000)), "t", ["p"], False), "Order in time") is None


# --------------------------------------------------------------------- after
def trained(noise=False, **settings):
    X, y = table(500)
    X = X.drop(columns=["no", "b"])
    y = pd.Series(np.random.default_rng(8).random(500) < 0.5) if noise else y > y.quantile(0.8)
    s = {"model_name": "Random Forest", **settings}
    res = train_and_eval_classifier(X, y, **s)
    return X, y, s, res, advice.review(res, True, s)


def test_a_model_without_skill_is_called_that():
    *_, found = trained(noise=True)
    assert "hardly better than guessing" in advice.verdict(found) and found[0].status == advice.BAD


def test_overfitting_is_seen_in_both_kinds():
    X, y = table(300)
    s = {"model_name": "Random Forest"}
    found = advice.review(train_and_eval_regressor(X[["noise", "both1", "both2"]], y, **s), False, s)
    assert find(found, "Not overfitted").status != advice.OK
    X, y, s, res, found = trained(noise=True, model_name="Decision Tree", max_depth=20)
    assert find(found, "Not overfitted").status == advice.BAD and dict(advice.ideas(found, True, s, 5))["Shallower trees"] == {"max_depth": 10}


def test_improvements_are_measured_and_the_test_rows_are_left_alone():
    X, y, s, res, found = trained(model_name="Logistic Regression")
    tests = advice.ideas(found, True, s, X.shape[1])
    seen = []
    tried = advice.try_out(X, y, True, s, tests, progress=lambda share, label: seen.append(share))
    assert len(tried) == len(tests) + 1 == len(seen) and tried.Result.iloc[0] == "In use now" and tried.Gain.iloc[0] == 0
    assert "model_name" in tests[advice.best(tried)][1]            # the two columns that work together need trees
    from src.model_pipeline import split_data
    _, X_te, _, _ = split_data(X, y, stratify=True)
    changed = X.copy()
    changed.loc[X_te.index, "noise"] = 1e9
    pd.testing.assert_frame_equal(tried, advice.try_out(changed, y, True, s, tests))


def test_no_change_is_better_than_chance_on_noise():
    X, y, s, res, found = trained(noise=True, model_name="Logistic Regression")
    tried = advice.try_out(X, y, True, s, advice.ideas(found, True, s, 5))
    assert (tried.Result == "Better").sum() <= 1


def test_groups_and_rare_classes_can_be_tested():
    X, y = table(200)
    y = pd.Series(np.where(y > y.quantile(0.6), "many", "most"))
    y.iloc[:3] = "rare"
    tried = advice.try_out(X[["a", "both1"]], y, True, {"model_name": "Decision Tree"}, [("x", {"balanced": True})], groups=pd.Series(np.arange(200) // 4))
    assert tried.iloc[:, 1].notna().all()


def test_the_model_only_gets_results_and_cannot_add_numbers():
    X, y, s, res, found = trained()
    facts = advice.question(found, None, s, "target", True)
    assert advice.verdict(found) in facts and len(facts) < 3500 and str(round(X.a.iloc[0], 4)) not in facts
    assert "What the model leans on" in advice.question(found, None, s, "target", True, res["feature_importance"])
    facts = "R² 0.42. Accuracy 81%. RMSE 1,234.56"
    answer = "What it shows: R² is 0.42. It explains 42% of it. The profit rises by 17 percent. This is an excellent model.\nDo next:\n1. Get new columns. The error is 1,235."
    text, removed = interpret.read(answer, facts, False)
    assert removed == 2 and "17" not in text and "excellent" not in text and "42%" in text and "1,235" in text and text.startswith("**What it shows:**")
    assert interpret.read("Accuracy is 99%.", facts, False) == ("", 1)
    assert "not reliable" in interpret.read("The model is not reliable enough for daily use.", facts, False)[0]


def test_the_error_analysis_finds_where_the_model_is_wrong():
    r = np.random.default_rng(1)
    X = pd.DataFrame({"zz": r.choice(["north", "south"], 600), "q": r.normal(size=600)})
    y = r.normal(0, 1, 600)
    res = {"y_test": y, "y_pred": np.where(X.zz == "north", y + 5, y + .1)}
    weak = advice.weak_spots(X, res, False)
    assert weak.Where.iloc[0] == "zz = north" and len(weak) == 1
    assert advice.weak_spots(X, {"y_test": y, "y_pred": y + r.normal(size=600)}, False).empty


def test_groups_as_labels_are_not_called_a_leak():
    X, y = table()
    X["t"] = np.where(X.a > 0, "one", "two")
    found = ready.check(X, "t", ["a", "noise"], True, None, ("a",))
    assert not [f for f in found if f.status == ready.BAD] and find(found, "The groups are not predicted from themselves").measured == "a"
    assert find(ready.check(X, "t", ["a", "noise"], True), "No column gives the answer away").status == ready.BAD


def test_groups_predicted_from_their_own_columns_are_not_praised():
    X, y, s, res, _ = trained()
    found = advice.review(res, True, {**s, "own": ["both1"]})
    line = advice.verdict(found)
    assert "proves nothing new" in line and find(found, advice.ITSELF).status == advice.WATCH
    assert line in advice.question(found, None, s, "Group", True)
    assert not any(f.check == advice.ITSELF for f in advice.review(res, True, {**s, "own": []}))
    assert "proves nothing" not in advice.verdict([advice.Finding("Better than guessing", advice.BAD, "", ""), *found])


def test_coefficients_make_sense_when_a_category_is_among_the_columns():
    r = np.random.default_rng(3)
    X = pd.DataFrame({"q": r.normal(50, 10, 600), "w": r.choice(["on", "off"], 600), "e": r.choice(list("abcd"), 600)})
    X["q again"] = X.q
    y = 3 * X.q + 200 * (X.w == "on") + r.normal(0, 2, 600)
    s = {"model_name": "Linear Regression (OLS)"}
    res = train_and_eval_regressor(X, y, **s)
    c = res["feature_importance"].set_index("Feature").Coefficient
    assert c.abs().max() < 1000 and abs(c["w_on"] - c["w_off"] - 200) < 2 and c["w_on"] > 0 > c["w_off"]
    assert res["metrics"]["R-squared (R2)"] > 0.99


def test_errors_that_are_not_normal_do_not_make_the_predictions_useless():
    r = np.random.default_rng(4)
    X = pd.DataFrame({"q": r.normal(size=900)})
    y = 5 * X.q + r.exponential(1.5, 900) ** 1.5
    s = {"model_name": "Linear Regression (OLS)"}
    found = advice.review(train_and_eval_regressor(X, y, **s), False, s)
    assert find(found, "Normally distributed errors").status == advice.WATCH and "with care" in advice.verdict(found)


def test_the_categories_of_a_column_count_as_one_in_the_facts():
    schema = {"w": {"kind": "category", "categories": ["on", "off"]}, "w_x": {"kind": "number"}, "q": {"kind": "number"}, "w_a": {"kind": "category", "categories": ["on"]}}
    trees = pd.DataFrame({"Feature": ["w_on", "q", "w_off", "w_x"], "Importance": [0.4, 0.3, 0.2, 0.1]})
    assert interpret.drivers(trees, "t", schema) == ["w (60% of the importance)", "q (30% of the importance)", "w_x (10% of the importance)"]
    line = pd.DataFrame({"Feature": ["w_on", "w_off", "q", "w_a_on"], "Coefficient": [9.0, -9.0, 3.0, -1.0]})
    assert interpret.drivers(line, "t", schema) == ["w: “on” raises t and “off” lowers t", "q raises t", "w_a: “on” lowers t"]
    assert interpret.drivers(pd.DataFrame({"Feature": ["PC1"], "Importance": [1.0]}), "t", schema) == ["PC1 (100% of the importance)"]


def test_a_check_that_is_fine_is_named_without_its_figure():
    found = [advice.Finding("Better than guessing", advice.OK, "R² 0.88", ""), advice.Finding("Neither too high nor too low", advice.OK, "lean 289", ""), advice.Finding("Even spread", advice.WATCH, "corr 0.53", "Be careful")]
    weak = pd.DataFrame({"Where": ["w = on"], "Measured": ["off by 8, against off by 3 elsewhere"]})
    facts = advice.question(found, None, {"model_name": "m"}, "t", False, None, weak)
    assert "R² 0.88" in facts and "289" not in facts and "neither too high nor too low" in facts and "corr 0.53" in facts and "not bias" in facts


def test_a_heading_stays_when_its_first_sentence_is_removed():
    answer = "What it shows: R² is 0.42.\nHow far to trust it: The model is excellent. Look at the large errors first.\nDo next: The error is 77."
    text, removed = interpret.read(answer, "R² 0.42", False)
    assert text == "**What it shows:** R² is 0.42.\n\n**How far to trust it:** Look at the large errors first." and removed == 2
