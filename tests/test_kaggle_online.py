"""Kaggle with a made-up server, and the models, tuning, explanation and log that were added with it. Nothing goes to the internet."""
import os
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as Box

import numpy as np
import pandas as pd
import pytest
import requests

from src import kaggle as kg
from src import kaggle_api as api
from src import kaggle_log as log
from test_app import clean, open_app

REF = "house-things"


def frames(n=240, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"row": np.arange(n) + 7000, "amt": rng.normal(50, 20, n), "area": rng.choice(["nord", "sør", "vest"], n), "noise": rng.normal(size=n)})
    d["answer"] = np.round(3 * d.amt + d.area.map({"nord": 0, "sør": 60, "vest": -40}) + rng.normal(0, 4, n), 2)
    test = d.iloc[180:].drop(columns="answer")
    return d.iloc[:180], test, pd.DataFrame({"row": test.row, "answer": 0.0})


class Fake:
    """Answers like Kaggle's own client."""
    def __init__(self):
        self.calls, self.fail, self.size = [], None, 5000

    def _seen(self, *what):
        self.calls.append(what)
        if self.fail:
            raise self.fail

    def competitions_list(self, search=None, category=None):
        self._seen("search", search, category)
        c = Box(title="House things", ref=f"https://www.kaggle.com/competitions/{REF}", evaluation_metric="Mean Absolute Error", team_count=900, deadline=datetime(2030, 1, 1), user_has_entered=True,
                is_kernels_submissions_only=False, user_rank=42)
        return Box(competitions=[c])

    def dataset_list(self, search=None, file_type=None):
        self._seen("datasets", search)
        return [Box(title="Churn", ref="someone/churn", total_bytes=10 ** 6, vote_count=5, license_name="CC0", last_updated=datetime(2026, 1, 1))]

    def competition_list_files(self, ref, page_size=20):
        self._seen("files", ref)
        return Box(files=[Box(name="train.csv", total_bytes=self.size)], next_page_token="")

    dataset_list_files = competition_list_files

    def competition_download_files(self, ref, path=None, force=False, quiet=True, unzip=False):
        self._seen("download", ref)
        train, test, sample = frames()
        train.to_csv(Path(path) / "train.csv", index=False)
        sample.to_csv(Path(path) / "sample_submission.csv", index=False)
        test.to_csv(Path(path) / "t.csv", index=False)
        with zipfile.ZipFile(Path(path) / "test.csv.zip", "w") as z:
            z.write(Path(path) / "t.csv", "test.csv")
        os.remove(Path(path) / "t.csv")
        (Path(path) / "readme.txt").write_text("x")

    def dataset_download_files(self, ref, path=None, force=False, quiet=True, unzip=False):
        self._seen("download", ref)
        frames()[0].to_csv(Path(path) / "churn.csv", index=False)

    def competition_submit(self, file, message, ref, quiet=True):
        self._seen("submit", ref, message, Path(file).read_text())
        return Box(message="Successfully submitted to House things")

    def competition_submissions(self, ref):
        self._seen("scores", ref)
        return [Box(date=datetime(2027, 1, 2), description="first", status=Box(name="COMPLETE"), public_score="4.25", private_score="", error_description=None)]


@pytest.fixture
def server(monkeypatch):
    fake = Fake()
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_" + "0" * 32)
    monkeypatch.setattr(api, "_client", lambda: fake)
    return fake


def refused(code):
    return requests.HTTPError("secret address", response=Box(status_code=code))


def test_names_are_read_from_addresses():
    assert api.name_of(f" https://www.kaggle.com/competitions/{REF}/data?x=1 ") == api.name_of(f"https://www.kaggle.com/c/{REF}") == REF
    assert api.name_of("https://www.kaggle.com/datasets/a-b/c_d/") == "a-b/c_d" and api.name_of("credit card") == "credit card"


@pytest.mark.parametrize("ref", ["../../x", "..", "a/../../b", "C:\\x"])
def test_downloads_stay_in_their_folder(tmp_path, ref):
    try:
        where = api.folder(tmp_path, ref)
    except api.KaggleError:
        return
    assert where.resolve().parent == (tmp_path / "kaggle").resolve()


def test_download_unpacks_and_keeps_only_tables(server, tmp_path):
    got = api.download(api.COMPETITION, REF, tmp_path)
    assert {p.name for p in got} == {"train.csv", "test.csv", "sample_submission.csv"}
    assert sorted(p.name for p in (tmp_path / "kaggle").iterdir()) == [REF]
    server.fail = refused(403)
    with pytest.raises(api.KaggleError, match=f"{REF}/rules"):
        api.download(api.COMPETITION, REF, tmp_path)
    assert len(api.tables(tmp_path / "kaggle" / REF)) == 3                    # what was there is still there


def test_too_large_is_not_started(server, tmp_path):
    server.size = 5 * 10 ** 9
    with pytest.raises(api.KaggleError, match="5.0 GB"):
        api.download(api.DATASET, "a/b", tmp_path)
    assert not any(c[0] == "download" for c in server.calls)


@pytest.mark.parametrize("code, says", [(401, "did not accept"), (404, "did not find"), (429, "Too many"), (500, "500")])
def test_errors_can_be_read(server, code, says):
    server.fail = refused(code)
    with pytest.raises(api.KaggleError, match=says) as e:
        api.search(api.COMPETITION, "x")
    assert "secret" not in str(e.value)
    server.fail = requests.ConnectionError("no net")
    with pytest.raises(api.KaggleError, match="No contact"):
        api.scores(REF)


def test_a_refused_submission_is_not_called_sent(server, monkeypatch):
    monkeypatch.setattr(Fake, "competition_submit", lambda *a, **k: Box(message="Could not submit to competition"))
    with pytest.raises(api.KaggleError, match="did not take"):
        api.submit(REF, b"a\n1\n", "m")


def test_the_key_is_handed_over_and_not_left_behind(monkeypatch, tmp_path):
    """KAGGLE_API_KEY in .env is a name Kaggle's own client does not know."""
    def offline(*_, **__):
        raise requests.ConnectionError("no internet in the tests")
    monkeypatch.setattr(requests.Session, "request", offline)                 # the package tries to sign in when it is imported
    from kaggle.api.kaggle_api_extended import KaggleApi
    token = "KGAT_" + "a" * 32
    (tmp_path / ".env").write_text(f"KAGGLE_API_KEY={token}\n")
    monkeypatch.setenv("EDA_ML_ENV", str(tmp_path / ".env"))
    monkeypatch.setattr(api, "_kept", {})
    seen = []
    monkeypatch.setattr(KaggleApi, "authenticate", lambda self: seen.append(os.environ.get("KAGGLE_API_TOKEN")))
    api._client()
    api._client()
    assert seen[-1] == token and len([s for s in seen if s == token]) <= 2 and "KAGGLE_API_TOKEN" not in os.environ
    assert token not in api.found()


@pytest.mark.parametrize("metric", ["RMSE", "RMSLE", "ROC-AUC", "Average precision", "Log loss"])
def test_the_boosted_models_work_with_any_kind_of_answer(metric):
    train, test, _ = frames()
    if metric in kg.CLASSES:
        train = train.assign(answer=np.where(train.answer > train.answer.median(), "yes", "no"))
    else:
        train = train.assign(answer=train.answer.clip(lower=0))
    r = kg.compete(train, test, "answer", ["amt", "area", "noise"], metric, 3, ("LightGBM", "XGBoost"))
    assert (r["table"][metric][0] > r["baseline"]) == r["higher"]
    if metric in kg.CLASSES:
        sure = kg.submission(r, "XGBoost", test, "row", None, False)
        assert set(sure.answer) <= {"yes", "no"} and test.amt[(sure.answer == "yes").to_numpy()].mean() > test.amt.mean()


def test_tuning_keeps_the_standard_when_nothing_is_better(monkeypatch):
    train, *_ = frames()
    got = kg.tune(train, "answer", ["amt", "area"], "RMSE", "LightGBM", 3, seconds=8, tries=6)
    assert got["after"] <= got["before"] and len(got["history"]) == got["tries"] + 1
    r = kg.compete(train, train.drop(columns="answer"), "answer", ["amt", "area"], "RMSE", 3, ("LightGBM",), settings={"LightGBM": got["settings"]})
    assert r["table"].RMSE[0] == pytest.approx(got["after"], rel=1e-6)        # the same folds, so the same score
    monkeypatch.setitem(kg.SPACE, "LightGBM", {"n_estimators": (1, 2, False)})
    assert kg.tune(train, "answer", ["amt", "area"], "RMSE", "LightGBM", 3, seconds=5, tries=2)["settings"] == {}


@pytest.mark.parametrize("model", list(kg.MODELS))
@pytest.mark.parametrize("kind", ["amount", "two", "three"])
def test_the_explanation_finds_what_decides(model, kind):
    train, *_ = frames()
    if kind != "amount":
        train = train.assign(answer=pd.qcut(train.answer, 2 if kind == "two" else 3, labels=["a", "b", "c"][:2 if kind == "two" else 3]).astype(str))
    got = kg.explain(train, "answer", ["noise", "area", "amt"], "RMSE" if kind == "amount" else "Log loss", model, rows=60)
    t = got["table"].set_index("Feature")
    assert t.index[0] == "amt" and t.index[-1] == "noise"
    if kind != "three":
        assert t.Direction["amt"] == "Higher values pull up" and t.Direction["area"] == "sør pulls up most"


def test_a_part_of_a_large_file_keeps_the_rare_class():
    d = pd.DataFrame({"x": range(50_000), "hit": [1] * 60 + [0] * 49_940})
    t = kg.thin(d, "hit", 5000)
    assert abs(len(t) - 5000) < 20 and t.hit.sum() == 10 and kg.thin(d, "hit", 10 ** 6) is d


@pytest.mark.parametrize("text, app", [("Root Mean Squared Logarithmic Error", "RMSLE"), ("Root Mean Squared Error", "RMSE"), ("RMSE", "RMSE"), ("Mean Absolute Error", "MAE"), ("Area Under Receiver Operating Characteristic Curve", "ROC-AUC"),
                                       ("Roc Auc Score", "ROC-AUC"), ("Categorization Accuracy", "Accuracy"), ("Accuracy Score", "Accuracy"), ("Multiclass Loss", None), ("Log Loss", "Log loss"), ("", None), ("Mean Columnwise Something", None)])
def test_kaggles_names_for_the_metrics(text, app):
    assert kg.same_metric(text, list(kg.CLASSES | kg.REGRESSION)) == app


def test_the_log_says_what_helped(monkeypatch, tmp_path):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    for score, change in ((10.0, "first"), (8.0, "month"), (9.0, "fewer")):
        log.add("t", "RMSE", False, "m", score, 3, 100, change)
    log.add("other", "RMSE", False, "m", 1.0, 3, 100)
    t = log.read("t", "RMSE")
    assert t["What was different"].tolist() == ["fewer", "month", "first"]
    assert t["Better than the best before"].tolist()[:2] == [-1.0, 2.0] and np.isnan(t["Better than the best before"][2])
    log.forget("t")
    assert log.read("t", "RMSE").empty and len(log.read("other", "RMSE")) == 1


# ---- On the page --------------------------------------------------------------
def button(at, key):
    return next(b for b in at.button if b.key == key)


def test_from_search_to_submission(server, monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path / "home", "financial_test_data.csv", "Kaggle"))
    monkeypatch.setattr("src.ui.kaggle_page.DATA", str(tmp_path / "data"))
    assert not server.calls
    clean(at.radio(key="kg_source").set_value("Get it from Kaggle").run())
    assert not server.calls                                                   # nothing is asked before the button
    at.text_input(key="kg_search").set_value("house")
    clean(button(at, "btn_kg_search").click().run())
    clean(button(at, "btn_kg_get").click().run())
    assert ("download", REF) in server.calls
    metric = next(s for s in at.selectbox if s.label == "Competition metric")
    assert metric.value == "MAE"                                              # as Kaggle says
    clean(at.multiselect(key="kg_models").set_value(["Simple (linear)"]).run())
    at.text_input(key="kg_change").set_value("only the simple one")
    clean(button(at, "btn_run_kaggle").click().run())
    assert button(at, "btn_kg_submit").disabled and not any(c[0] == "submit" for c in server.calls)
    clean(next(c for c in at.checkbox if str(c.key).startswith("kg_sure_")).check().run())
    clean(button(at, "btn_kg_submit").click().run())
    _, ref, message, sent = next(c for c in server.calls if c[0] == "submit")
    assert ref == REF and "Simple (linear)" in message and sent.splitlines()[0] == "row,answer" and len(sent.splitlines()) == 61
    clean(button(at, "btn_kg_scores").click().run())
    assert any("42 of 900" in m.value for m in at.metric)
    assert any("only the simple one" in d.value.to_string() for d in at.dataframe)
    clean(button(at, "btn_kg_shap").click().run())
    assert any("Higher values pull up" in d.value.to_string() for d in at.dataframe)


def test_without_a_key_the_page_says_what_to_do(monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "none"))
    at = clean(open_app(monkeypatch, tmp_path / "home", "financial_test_data.csv", "Kaggle"))
    clean(at.radio(key="kg_source").set_value("Get it from Kaggle").run())
    assert any("KAGGLE_API_TOKEN" in i.value for i in at.info)
