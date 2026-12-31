import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import read_and_clean, run_cleaning_pipeline
from src.machine_learning import (predict_on_unseen_data, run_automl_experiment, train_and_eval_classifier,
                                  train_and_eval_regressor)
from src.model_pipeline import InputError, split_data, suggest_features


@pytest.fixture(scope="module")
def data():
    return pd.read_csv("data/income_model_ready.csv").sample(4000, random_state=0).reset_index(drop=True)


@pytest.fixture(scope="module")
def trained(data):
    return train_and_eval_classifier(data.drop(columns="salstat"), data.salstat)


def predict(res, df):
    return predict_on_unseen_data(res["model"], res["schema"], df, "salstat")


def test_score_does_not_depend_on_other_rows(data, trained):
    rows = data.sample(100, random_state=1)
    full = predict(trained, data)[0].loc[rows.index]
    single = pd.concat([predict(trained, rows.loc[[i]])[0] for i in rows.index])
    np.testing.assert_allclose(full.Probability_salstat, single.Probability_salstat)
    assert (full.Predicted_salstat == single.Predicted_salstat).all()


def test_bad_input_stops_and_odd_input_warns(data, trained):
    with pytest.raises(InputError, match="age"):
        predict(trained, data.drop(columns="age"))
    with pytest.raises(InputError, match="data type"):
        predict(trained, data.head(3).assign(age=["x", "30", "40"]))
    odd = data.head(3).assign(jobtype=["Astronaut", None, "Private"], age=[500, 30, None])
    scored, warnings = predict(trained, odd)
    assert scored.Probability_salstat.notna().all()
    assert {(w["feature"], w["issue"]) for w in warnings} == {
        ("jobtype", "unseen category"), ("age", "outside training range")}


@pytest.mark.parametrize("name", ["Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes",
                                  "Voting Classifier (Soft Ensemble)"])
def test_every_classifier_trains_and_scores(data, name):
    d = data.head(600)
    res = train_and_eval_classifier(d.drop(columns="salstat"), d.salstat, model_name=name)
    assert len(predict(res, d.head(5))[0]) == 5
    assert (res["fig_feat"] is None) == ("KNN" in name or "Bayes" in name)
    plt.close("all")


def test_grid_search_and_text_classes(data):
    d = data.head(800)
    y = d.salstat.map({0: "low", 1: "high"})
    res = train_and_eval_classifier(d.drop(columns="salstat"), y, model_name="Decision Tree", grid_search=True, cv_folds=3)
    assert "max_depth" in res["best_params"] and res["search"]["tried"] > 4
    assert set(predict(res, d.head(50))[0].Predicted_salstat) <= {"low", "high"}


def test_regression_with_categories(data):
    d = data.head(600)
    res = train_and_eval_regressor(d[["age", "jobtype"]], d.hoursperweek, model_name="Ridge Regression (L2)")
    scored, _ = predict_on_unseen_data(res["model"], res["schema"], d.head(4), "h", is_classification=False)
    assert scored.Predicted_h.between(0, 100).all()


def test_groups_stay_together():
    X = pd.DataFrame({"a": range(100)})
    g = pd.Series(np.repeat(range(20), 5))
    tr, te, _, _ = split_data(X, X.a, g)
    assert not set(g[tr.index]) & set(g[te.index])


@pytest.mark.parametrize("task,target", [("Classification", "salstat"), ("Regression", "hoursperweek")])
def test_automl_ranks_by_cross_validation(data, task, target):
    res = run_automl_experiment(data.head(600), target, task, fold=3)
    assert res["leaderboard"].iloc[0]["Model"] == res["best_model_name"]
    assert predict_on_unseen_data(res["model"], res["schema"], data.head(3), target, task == "Classification")


def test_automl_explains_unusable_target(data):
    with pytest.raises(ValueError, match="Pick another target"):
        run_automl_experiment(data.head(100).assign(key=range(100)), "key")


def test_identifiers_are_not_suggested():
    d = pd.read_csv("data/credit_train_clean.csv", nrows=2000)
    # Made-up identifiers: the published file has no names or SSNs
    d["Name"] = [f"Person {i // 8}" for i in range(len(d))]
    d["SSN"] = [f"000-00-{i // 8:04d}" for i in range(len(d))]
    picked = suggest_features(d, "Credit_Score", 30)
    assert not {"ID", "Customer_ID", "Name", "SSN"} & set(picked) and "Annual_Income" in picked


def test_cache_follows_content_and_scoring_keeps_duplicates(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("x;y\n1;a\n1;a\n2;b\n")
    for _ in range(2):      # second time from cache
        clean, dup, n = run_cleaning_pipeline(str(f))
        assert (len(clean), len(dup), n) == (3, 1, 1)      # repeats are counted, not removed
    f.write_text("x;y\n9;z\n8;z\n")
    assert run_cleaning_pipeline(str(f))[0].x.tolist() == [9, 8]
    assert len(list((tmp_path / "cache").iterdir())) == 2
    f.write_text("x;y\n1.234,50;a\n1.234,50;a\n")
    assert read_and_clean(f).x.tolist() == [1234.5, 1234.5]
