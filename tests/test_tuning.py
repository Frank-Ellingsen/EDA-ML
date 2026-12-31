"""Grid search: finds known answers, is honest about chance, and works for every model that has settings."""
import numpy as np
import pandas as pd
import pytest

from src import model_advice as advice
from src import tuning
from src.machine_learning import estimator, run_automl_experiment, train_and_eval_classifier, train_and_eval_regressor

CLASSIFIERS = ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes", "Gradient Boosting"]
REGRESSORS = ["Ridge Regression (L2)", "Lasso Regression (L1)", "ElasticNet Regression", "Random Forest", "Gradient Boosting"]


@pytest.fixture(scope="module")
def table():
    r = np.random.default_rng(3)
    X = pd.DataFrame({"q1": r.normal(size=240), "q2": r.normal(size=240), "q3": r.choice(["a", "b", "c"], 240)})
    corner = (X.q1 > 0) ^ (X.q2 > 0)
    return X, corner.map({True: "yes", False: "no"}), 5000 * X.q1 + 1000 * (X.q3 == "a") + r.normal(size=240) * 500


def test_finds_the_depth_that_is_needed(table):
    X, _, _ = table
    y = X.q1.abs().gt(0.7).map({True: "outside", False: "inside"})        # one cut is not enough
    s = tuning.search([], estimator("Decision Tree", True, max_depth=1), "Decision Tree", X[["q1", "q2"]], y, classification=True, own={"max_depth": [1, 4]})
    assert s["best"] == {"max_depth": 4} and s["better"] and s["standard"] == {"max_depth": 1} and s["score"] > s["standard_score"] + 0.2
    assert "more than chance" in tuning.in_words(s)


def test_noise_is_not_called_better(table):
    X, _, _ = table
    wrong = 0
    for seed in range(6):
        y = pd.Series(np.random.default_rng(seed).choice(["a", "b"], len(X)))
        wrong += tuning.search([], estimator("Decision Tree", True), "Decision Tree", X[["q1", "q2"]], y, classification=True)["better"]
    assert wrong <= 1


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_every_classifier(table, name):
    X, y, _ = table
    r = train_and_eval_classifier(X, y, model_name=name, grid_search=True, cv_folds=3)
    s = r["search"]
    assert r["best_params"].items() >= s["best"].items() and s["table"].Standard.sum() == 1 and len(s["table"]) == s["tried"]
    model = r["model"]["model"].get_params()
    assert all(model[k] == v for k, v in s["best"].items())
    assert s["table"][s["measure"]].iloc[0] == s["table"][s["measure"]].max()


@pytest.mark.parametrize("name", REGRESSORS)
def test_every_regressor(table, name):
    X, _, y = table
    r = train_and_eval_regressor(X, y, model_name=name, grid_search=True, cv_folds=3, search_score="RMSE")
    s = r["search"]
    assert s["lower_is_better"] and s["score"] <= s["standard_score"] and s["table"].RMSE.iloc[0] == s["table"].RMSE.min() and s["score"] > 0
    assert all(r["model"]["model"].get_params()[k] == v for k, v in s["best"].items())


@pytest.mark.parametrize("name", ["Lasso Regression (L1)", "ElasticNet Regression"])
@pytest.mark.parametrize("unit", [0.001, 1.0, 1e6])
def test_the_range_follows_the_unit_of_the_target(table, name, unit):
    X, _, y = table
    s = tuning.search([], estimator(name, False), name, X[["q1", "q2"]], y / 5000 * unit, classification=False)
    assert s["score"] > 0.95, s["best"]


def test_models_without_settings_are_trained_as_they_are(table):
    X, y, n = table
    assert train_and_eval_regressor(X, n, model_name="Linear Regression (OLS)", grid_search=True)["search"] is None
    assert train_and_eval_classifier(X, y, model_name="Voting Classifier (Soft Ensemble)", grid_search=True)["search"] is None


def test_rows_that_belong_together_are_not_split(table):
    X, y, _ = table
    who = pd.Series(np.repeat(range(60), 4), index=X.index)
    noise = pd.Series(np.repeat(np.random.default_rng(1).choice(["a", "b"], 60), 4), index=X.index)
    same = pd.DataFrame({"w": np.repeat(np.random.default_rng(2).normal(size=60), 4)}, index=X.index)      # tells who it is, and nothing else
    find = lambda g: tuning.search([], estimator("K-Nearest Neighbors (KNN)", True), "K-Nearest Neighbors (KNN)", same, noise, classification=True, groups=g)["score"]
    assert find(None) > 0.9 and find(who) < 0.75


def test_a_class_with_few_rows_and_a_short_table(table):
    X, y, _ = table
    y = y.copy()
    y.iloc[0] = "once"
    y.iloc[1:4] = "rare"
    assert tuning.search([], estimator("Decision Tree", True), "Decision Tree", X[["q1", "q2"]], y, classification=True)["folds"] == 3
    with pytest.raises(ValueError, match="too few rows"):
        tuning.search([], estimator("Decision Tree", True), "Decision Tree", X[["q1"]].head(4), y.tail(4), classification=True)


def test_large_tables_are_sampled_and_say_so():
    r = np.random.default_rng(0)
    X = pd.DataFrame({"z": r.normal(size=30_000)})
    s = tuning.search([], estimator("Ridge Regression (L2)", False), "Ridge Regression (L2)", X, X.z * 3, classification=False)
    assert s["rows"] == tuning.ROWS and "30,000" in tuning.in_words(s)


def test_the_tested_improvements_start_from_the_tuned_model(table):
    X, _, y = table
    settings = {"model_name": "Random Forest", "alpha": 1.0, "l1_ratio": 0.5, "extra": {"max_depth": 2, "min_samples_leaf": 5}}
    tuned = advice.try_out(X, y, False, settings, [], folds=3)
    plain = advice.try_out(X, y, False, {**settings, "extra": {}}, [], folds=3)
    assert tuned["R²"].iloc[0] != plain["R²"].iloc[0]


def test_automl_tunes_the_winner(table):
    X, y, _ = table
    d = X.assign(out=y)
    r = run_automl_experiment(d, "out", fold=3, tune=True)
    assert (r["search"] is not None) == tuning.can_tune(r["best_model_name"])
    assert run_automl_experiment(d[["q1", "out"]], "out", fold=3)["search"] is None


@pytest.mark.parametrize("name", CLASSIFIERS + REGRESSORS)
def test_thorough_tries_more_and_fits_small_tables(name):
    classification = name in CLASSIFIERS
    assert tuning.combinations(name, classification, tuning.WIDE, 1000) > tuning.combinations(name, classification, tuning.QUICK, 1000)
    small = tuning.grid(name, classification, tuning.WIDE, 20)
    assert max(small.get("min_samples_leaf", [1])) <= 5 and max(small.get("n_neighbors", [1])) <= 10


@pytest.mark.parametrize("algorithm, said", [("tree", "Grid search: "), ("ols", "no settings to search")])
def test_command_line(table, tmp_path, capsys, algorithm, said):
    from src.cli import ALGORITHMS, main
    names = {"tree": "Decision Tree", "ols": "Linear Regression (OLS)"}
    key = next(k for k, (n, _) in ALGORITHMS.items() if n == names[algorithm])
    X, y, n = table
    X.assign(out=y if algorithm == "tree" else n).to_csv(tmp_path / "t.csv", index=False)
    assert main(["--home", str(tmp_path / "home"), "train", str(tmp_path / "t.csv"), "--target", "out", "--name", "m", "--algorithm", key, "--tune"]) == 0
    assert said in capsys.readouterr().out
