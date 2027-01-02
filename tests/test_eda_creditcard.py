"""The first analysis of a file with a rare outcome. All data is made up, and the columns are renamed so nothing depends on their names."""
import json

import numpy as np
import pandas as pd
import pytest

from src import eda_creditcard as eda


def made(n=6000, hits=60, seed=5):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, int)
    y[rng.choice(n, hits, replace=False)] = 1
    return pd.DataFrame({"tick": np.sort(rng.integers(0, 30 * 3600, n)), "k1": rng.normal(size=n) - 4 * y, "k2": rng.normal(size=n), "k3": rng.normal(size=n) + 2 * y,
                         "sum": np.round(rng.lognormal(3, 1.3, n), 2), "svar": np.where(y == 1, "ja", "nei")})


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    where = tmp_path_factory.mktemp("eda")
    d = made()
    d = pd.concat([d, d[d.svar == "ja"].head(5), d.head(20)]).sort_values("tick", ignore_index=True)
    d.to_csv(where / "x.csv", index=False)
    before = (where / "x.csv").read_bytes()
    facts = eda.run(where / "x.csv", where / "out")
    assert (where / "x.csv").read_bytes() == before
    return d, facts, where / "out"


def test_roles_are_read_from_the_values():
    r = eda.roles(made())
    assert (r.target, r.hit, r.time, r.amount) == ("svar", "ja", "tick", "sum") and r.features == ("k1", "k2", "k3", "sum")
    assert eda.roles(made().sample(frac=1, random_state=1)).time is None       # not in order, so not a clock


@pytest.mark.parametrize("given, says", [({"target": "nope"}, "no column called nope"), ({"target": "k1"}, "must have two")])
def test_wrong_roles_are_explained(given, says):
    with pytest.raises(ValueError, match=says):
        eda.roles(made(), **given)


def test_the_split_is_fair_and_repeatable(done):
    d, facts, out = done
    r = eda.roles(d)
    part = eda.split(d, r)
    assert part.equals(eda.split(d, r))
    share = (d.svar == "ja").groupby(part).mean()
    assert abs(share["train"] - share["test"]) < 0.004 and 0.15 < (part == "test").mean() < 0.25
    assert d.assign(part=part).groupby(list(d.columns)).part.nunique().max() == 1          # identical rows are together
    assert pd.read_parquet(out / "split.parquet").Part.tolist() == part.tolist()


def test_repeated_rows_are_counted_and_kept(done):
    d, facts, _ = done
    assert facts["rows"] == len(d) == 6025 and facts["repeated"] == int(d.duplicated().sum()) >= 20 and facts["repeated_hits"] >= 5


def test_the_measures_are_right_and_use_only_training_rows(done):
    d, _, out = done
    s = pd.read_csv(out / "separation.csv").set_index("Column")
    assert s.index[0] == "k1" and s["Hits are"]["k1"] == "lower" and s["Hits are"]["k3"] == "higher" and s.Separation["k2"] < 0.65
    part = eda.split(d, eda.roles(d))
    t = pd.read_csv(out / "statistics.csv").query("Outcome == 'Hit' and Column == 'k1'")
    assert t.Mean.iloc[0] == pytest.approx(d.k1[(part == "train") & (d.svar == "ja")].mean())
    for name in ("rate_by_amount", "by_hour"):
        r = pd.read_csv(out / f"{name}.csv")
        assert r.Rows.sum() == (part == "train").sum() and ((r.Low <= r.Rate + 1e-12) & (r.Rate <= r.High + 1e-12)).all()


def test_everything_is_written(done):
    _, facts, out = done
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "ja" in html and "accuracy says nothing" in html and html.count("data:image/png") == 6 and "http" not in html
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["hits"] == facts["hits"]


def test_a_file_without_time_or_amount_and_with_faults(tmp_path):
    d = made().drop(columns=["tick", "sum"]).assign(town="<b>x</b>")
    d.loc[:9, "k2"] = np.nan
    d.loc[10, "k2"] = np.inf
    d.to_parquet(tmp_path / "y.parquet")
    f = eda.run(tmp_path / "y.parquet", tmp_path / "out")
    assert f["missing"] == 10 and f["infinite"] == 1 and f["time"] is None and f["amount"] is None and f["text_columns"][0] == "town"
    assert not (tmp_path / "out" / "by_hour.csv").exists()


def test_the_command_says_what_is_wrong(tmp_path, caplog):
    assert eda.main([str(tmp_path / "none.csv"), "--out", str(tmp_path)]) == 1 and "was not found" in caplog.text
    (tmp_path / "z.csv").write_text("a,b\n1,2\n2,3\n3,4\n")
    assert eda.main([str(tmp_path / "z.csv"), "--out", str(tmp_path)]) == 1 and "two values" in caplog.text


def test_principal_components_are_recognised_whatever_they_are_called():
    d = made()
    raw = np.random.default_rng(1).normal(size=(len(d), 4)) @ np.random.default_rng(2).normal(size=(4, 4))
    raw -= raw.mean(axis=0)
    d[["a", "b", "c", "d"]] = raw @ np.linalg.svd(raw, full_matrices=False)[2].T
    r = eda.roles(d)
    hidden = eda.components(d, r)
    assert hidden == ["a", "b", "c", "d"] and eda.components(made(), eda.roles(made())) == []
    t = eda.meaning(d, r, hidden).set_index("Column")
    assert "must not be explained" in t["How to treat it"]["a to d (4 columns)"] and "Never an input" in t["How to treat it"]["svar"]


def test_the_tests_find_what_is_there_and_not_what_is_not(done):
    s = pd.read_csv(done[2] / "separation.csv").set_index("Column")["p (Holm)"]
    assert s["k1"] < 1e-6 and s["k3"] < 1e-6 and s["k2"] > 0.05
    same = pd.DataFrame({"Rows": [1000] * 6, "Hits": [5, 6, 4, 5, 5, 6]})
    assert eda.varies(same) > 0.5 and eda.varies(same.assign(Hits=[30, 0, 0, 1, 0, 0])) < 0.001


def test_the_report_answers_the_five_questions(done):
    html = (done[2] / "report.html").read_text(encoding="utf-8")
    for q in ("Is the data reliable?", "How rare are the hits?", "Are the amounts of hits different?", "Does the rate vary over time?", "Which columns tell hits from the rest?"):
        assert f"<h3>{q}</h3>" in html


def test_the_split_by_time_has_the_last_rows_as_the_test(done):
    d, facts, out = done
    part = pd.read_parquet(out / "split.parquet")["Part by time"]
    assert d.tick[part == "train"].max() < d.tick[part == "test"].min() and 0.15 < (part == "test").mean() < 0.25
    assert facts["time_test_hits"] == int((d.svar[part == "test"] == "ja").sum())


def test_correlation_with_the_outcome_has_the_right_sign_and_size(done):
    d, _, out = done
    train = d[eda.split(d, eda.roles(d)) == "train"]
    c = pd.read_csv(out / "separation.csv").set_index("Column").Correlation
    assert c["k1"] == pytest.approx(train.k1.corr((train.svar == "ja").astype(float))) and c["k1"] < 0 < c["k3"]
