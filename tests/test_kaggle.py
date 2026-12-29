import numpy as np
import pandas as pd
import pytest

from src import kaggle as kg
from src.model_pipeline import split_data
from test_app import PARTS, clean, open_app

KAGGLE = "PART VII: Kaggle Competitions"


def files(n=400, classes=False, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"zid": np.arange(1000, 1000 + n), "f1": r.normal(size=n), "f2": r.choice(["u", "v"], n)})
    y = 3 * d.f1 + (d.f2 == "u") * 2 + r.normal(0, 0.3, n)
    d["ans"] = np.where(y > 1, "yes", "no") if classes else 200 + 10 * y
    test = d.iloc[300:].drop(columns="ans")
    return d.iloc[:300], test, pd.DataFrame({"zid": test.zid[::-1].to_numpy(), "ans": 0}), d.iloc[300:].ans


def test_roles_come_from_comparing_the_files():
    train, test, sample, _ = files()
    assert kg.roles(train, test, sample) == {"target": "ans", "options": ["ans"], "id": "zid"}
    assert kg.roles(train, test)["id"] == "zid"
    leaky = train.assign(casual=1)         # a column that is missing in test, but is not the answer
    assert kg.roles(leaky[["zid", "casual", "f1", "f2", "ans"]], test, sample)["target"] == "ans"
    assert kg.roles(test, test)["target"] is None
    assert kg.is_classes(pd.Series(["a", "b"])) and kg.is_classes(pd.Series([0, 1] * 20)) and not kg.is_classes(pd.Series(np.arange(50.0)))


@pytest.mark.parametrize("metric", ["RMSE", "RMSLE", "MAE", "R²"])
def test_validation_score_matches_the_hidden_answer(metric):
    train, test, sample, answer = files()
    r = kg.compete(train, test, "ans", ["f1", "f2"], metric, 4)
    own, real = r["table"][metric][0], kg._score(metric, answer, r["out"][r["best"]], [])
    assert (own > r["baseline"]) == r["higher"] and real == pytest.approx(own, rel=0.5)
    sub = kg.submission(r, r["best"], test, "zid", sample)
    assert kg.problems(sub, sample) == [] and sub.zid.tolist() == sample.zid.tolist()
    by_id = dict(zip(test.zid, r["out"][r["best"]]))
    assert sub.ans.iloc[0] == by_id[sub.zid.iloc[0]]            # the row order changed, the answers followed


@pytest.mark.parametrize("metric", list(kg.CLASSES))
def test_classes_and_probabilities(metric):
    train, test, sample, answer = files(classes=True)
    r = kg.compete(train, test, "ans", ["f1", "f2"], metric, 3)
    assert (r["table"][metric][0] > r["baseline"]) == r["higher"] and r["labels"] == ["no", "yes"]
    assert set(kg.submission(r, r["best"], test, "zid", sample).ans) == {"yes", "no"}
    p = kg.submission(r, r["best"], test, "zid", sample, True).ans
    assert p.between(0, 1).all() and p[answer.to_numpy()[::-1] == "yes"].mean() > 0.7


def test_three_classes_with_one_column_each():
    train, test, _, _ = files()
    train = train.assign(ans=pd.cut(train.f1, 3, labels=["a", "b", "c"]).astype(str))
    r = kg.compete(train, test, "ans", ["f1", "f2"], "Log loss", 3)
    sub = kg.submission(r, r["best"], test, "zid", None, True)
    assert list(sub) == ["zid", "a", "b", "c"] and np.allclose(sub[["a", "b", "c"]].sum(axis=1), 1)


def test_wrong_files_are_reported():
    train, test, sample, _ = files()
    r = kg.compete(train, test, "ans", ["f1"], "RMSE", 3, ("Enkel (lineær)",))
    assert "rader" in kg.problems(kg.submission(r, r["best"], test, "zid").head(5), sample)[-1]
    with pytest.raises(ValueError, match="Finnes ikke i test"):
        kg.compete(train.assign(q=1), test, "ans", ["q"], "RMSE")
    moved = kg.shift(train, test.assign(f1=test.f1 + 5, f2="new"), ["f1", "f2"])
    assert moved.Kolonne.tolist() == ["f1", "f2"] and kg.shift(train, test, ["f1", "f2"]).empty


def test_groups_stay_together():
    train, test, _, _ = files()
    r = kg.compete(train.assign(cust=np.arange(300) // 30), test, "ans", ["f1", "f2"], "RMSE", 5, ("Enkel (lineær)",), group="cust")
    assert r["folds"] == 5


def test_practice_in_the_app(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "insurance.csv" if __import__("os").path.exists("data/insurance.csv") else "financial_test_data.csv", KAGGLE))
    clean(at.radio(key="kg_source").set_value("Øv på datasettet i sidemenyen").run())
    clean(at.multiselect(key="kg_models").set_value(["Enkel (lineær)"]).run())
    clean(at.button(key="btn_run_kaggle").click().run())
    assert any("gjemte radene" in m.label for m in at.metric)
    clean(at.slider(key="kg_folds").set_value(4).run())
    assert not any("gjemte radene" in m.label for m in at.metric)       # other settings: the old result is gone
