import numpy as np
import pandas as pd
import pytest

from src import quality as q
from src import text_models as tm
from src.model_checks import regression_checks, vif
from src.machine_learning import (run_hierarchical_clustering, run_kmeans_clustering, run_tsne, train_and_eval_classifier,
                                  train_and_eval_regressor)

R = np.random.default_rng(0)


def findings(df):
    return set(q.check(df)[["Column", "Finding"]].itertuples(index=False, name=None))


def test_planted_problems_are_found_and_clean_data_is_quiet():
    n = 400
    clean = pd.DataFrame({"a": R.normal(50, 5, n).clip(37, 63), "b": R.choice(["north", "south"], n)})
    assert q.check(clean).empty or findings(clean) <= {("a", "Possible censored measurement")}
    bad = pd.DataFrame({"cap": np.minimum(R.normal(50, 10, n), 55), "gap": np.where(np.arange(n) % 2, np.nan, 1.5 + np.arange(n)),
                        "txt": ["North", "north ", "South", "Marketing"] * 99 + ["Marketting"] * 4, "same": 1})
    bad.loc[3, "gap"] = 1e6
    got = findings(bad)
    assert {("cap", "Possible censored measurement"), ("gap", "Missing values"), ("gap", "Outliers"), ("txt", "Inconsistent spelling"),
            ("same", "Same value in every row")} <= got
    assert q.check(bad).Severity[0] == "Should be fixed"


def test_different_codes_are_not_typos():
    assert q.spelling_variants(pd.Series(["Room 101"] * 50 + ["Room 102"] * 2)) == []
    assert q.spelling_variants(pd.Series(["Marketing"] * 50 + ["Marketting"])) == [["Marketing", "Marketting"]]


def test_row_key():
    d = pd.DataFrame({"m": list("aabb"), "y": [1, 2, 1, 2], "v": [1.0, 2, 3, 4]})
    assert q.row_key(d) == ["m", "y"] and q.row_key(d.assign(k=list("wxyz"))) == ["k"] and q.row_key(pd.concat([d, d])) == []


def test_vif_and_assumptions():
    x = pd.DataFrame({"a": R.normal(size=500), "b": R.normal(size=500)})
    x["c"] = x.a + R.normal(0, 0.1, 500)
    v = vif(x)
    assert v["b"] < 1.1 and v["a"] > 50 and np.isinf(vif(x.assign(d=x.a * 2))["d"])
    y = 3 * x.a + R.normal(size=500)
    status = lambda y, fit, X=x[["a", "b"]]: regression_checks(X, y, fit, 0.9, list(X))["table"].set_index("Assumption").Status
    assert status(y, 3 * x.a).str.startswith("✅").all()
    assert status(x.a ** 2 + 3 * x.a + R.normal(0, .3, 500), 3 * x.a + 1)["Straight line"].startswith("❌")
    assert status(3 * x.a + np.cumsum(R.normal(size=500)), 3 * x.a)["Independent errors"].startswith("❌")
    wide = pd.DataFrame({"a": np.r_[R.normal(size=99), 50]})
    assert status(np.r_[R.normal(size=99), 80], wide.a, wide)["No single row decides"].startswith("❌")


@pytest.mark.parametrize("model", ["Linear Regression (OLS)", "Random Forest", "Gradient Boosting"])
def test_regressors(model):
    X = pd.DataFrame({"a": R.normal(size=300), "g": R.choice(list("xyz"), 300)})
    r = train_and_eval_regressor(X, 5 * X.a + (X.g == "x") * 3 + R.normal(0, .2, 300), model_name=model)
    assert r["metrics"]["R-squared (R2)"] > 0.85 and (r["checks"] is None) == (model != "Linear Regression (OLS)")


def test_rare_classes_and_baseline():
    x = R.normal(size=2000)
    X, y = pd.DataFrame({"x": x}), pd.Series((x + R.normal(size=2000) > 2.6).astype(int))
    plain, weighted = (train_and_eval_classifier(X, y, model_name="Logistic Regression", balanced=b) for b in (False, True))
    assert weighted["metrics"]["Recall"] > plain["metrics"]["Recall"] + 0.2
    assert plain["baseline_accuracy"] > 0.9 and plain["fig_calibration"] is not None
    assert train_and_eval_classifier(X, y, model_name="Gradient Boosting")["fig_feat"] is not None


def test_groups_are_found():
    d = pd.DataFrame(np.vstack([R.normal(c, 0.3, (60, 2)) for c in ((0, 0), (5, 5), (0, 5), (5, 0))]), columns=["a", "b"])
    assert run_kmeans_clustering(d, ["a", "b"], k=3)["best_k"] == 4
    h = run_hierarchical_clustering(d, ["a", "b"], k=4)
    assert pd.Series(h["labels"]).value_counts().tolist() == [60] * 4 and h["silhouette_score"] > 0.8
    assert run_tsne(d, ["a", "b"])["sampled"] == 240


def test_text_labels_and_similar_texts():
    d = pd.DataFrame({"t": [f"{w} {i}" for i in range(40) for w in ("great tasty snack crunchy", "late parcel broken delivery")], "l": ["food", "post"] * 40})
    assert tm.label_columns(d, "t") == ["l"]
    for m in tm.MODELS:
        r = tm.classify(d, "t", "l", m)
        assert r["accuracy"] == 1 and "parcel" in r["words"].set_index("Class").iloc[:, 0]["post"]
    assert tm.similar(d.t, "broken parcel").Text.str.contains("parcel").all()
    assert tm.similar(d.t, "zzz").empty


def test_every_category_is_counted_with_its_name():
    df = pd.DataFrame({"k1": ["å", "å", "b", None, " "], "k2": pd.Categorical(["x"] * 5, categories=["x", "unused"]), "k3": [0, 1, 1, 1, 0]})
    t = q.categories(df, ["k1", "k2", "k3"])
    assert list(t[["Column", "Value", "Rows"]].itertuples(index=False, name=None)) == [
        ("k1", "å", 2), ("k1", "b", 1), ("k1", "(blank text)", 1), ("k1", "(missing)", 1), ("k2", "x", 5), ("k3", "1", 3), ("k3", "0", 2)]
    assert (t.groupby("Column").Rows.sum() == len(df)).all() and (t.groupby("Column").Share.sum().round(9) == 1).all()
    assert q.categories(df, []).empty and q.categories(df.head(0), ["k1"]).empty


def test_the_categories_are_on_the_page():
    from streamlit.testing.v1 import AppTest

    def draw():
        import pandas as pd
        from src.ui import quality_page
        df = pd.DataFrame({"who": ["Ann", "Bo", "Bo", None], "what": ["film", "film", "book", "game"]})
        quality_page.render_categories(df, ["who", "what"], "f")
        quality_page.render_categories(df, [], "g")
    at = AppTest.from_function(draw).run()
    assert not at.exception and at.metric[0].value == "5" and len(at.dataframe[1].value) == 6
    at.selectbox[0].set_value("who").run()
    assert not at.exception and list(at.dataframe[1].value.Value) == ["Bo", "Ann", "(missing)"]
