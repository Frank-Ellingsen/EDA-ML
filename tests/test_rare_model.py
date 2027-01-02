"""Baseline models for a rare outcome, and the made-up invoices. All data is made up and the columns have names nothing depends on."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src import eda_creditcard as eda
from src import rare_model as rm
from src import simulate_invoices as si

COSTS = rm.Costs()


def made(n=3000, hits=90, seed=4):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, int)
    y[rng.choice(n, hits, replace=False)] = 1
    d = pd.DataFrame({"ref": [f"R{i}" for i in rng.permutation(n)], "day": pd.Timestamp("2026-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 180, n)), "D"), "q1": rng.normal(size=n) - 3 * y, "q2": rng.normal(size=n),
                      "place": np.where(y & (rng.random(n) < 0.7), "øst", rng.choice(["nord", "vest"], n)), "code": rng.choice([4100, 4200, 4300], n), "sum": np.round(rng.lognormal(3, 1.3, n), 2), "svar": np.where(y == 1, "ja", "nei")})
    d.loc[rng.choice(n, 100, replace=False), "q2"] = np.nan
    d.loc[rng.choice(n, 50, replace=False), "place"] = None
    return d


@pytest.fixture(scope="module")
def result():
    d = made()
    part = eda.split(d, eda.roles(d))
    return d, part, rm.compete(d, "svar", "ja", part, COSTS)


# ---- Cost ---------------------------------------------------------------------------
def test_the_cost_of_the_mistakes():
    assert COSTS.total(9930, 20, 30, 20) == 7900 and COSTS.total(9850, 100, 10, 40) == 4200
    assert COSTS.limit() == pytest.approx(15 / 260) and rm.Costs(tp=0).limit() == pytest.approx(15 / 265) and rm.Costs(fn=5, tp=5).limit() == 1


def test_every_limit_is_tried_and_the_cheapest_is_found():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.1).astype(int)
    p = np.round(np.clip(0.3 * y + rng.random(400) * 0.6, 0, 1), 2) / 100          # many ties, and all far below 1%
    t = rm.curve(y, p, COSTS)
    assert len(t) == len(np.unique(p)) + 1
    for _, row in t.iterrows():
        assert rm.at(y, p, row.Limit, COSTS)["Cost"] == row.Cost
    assert rm.best(t).Cost == min(rm.at(y, p, v, COSTS)["Cost"] for v in [*np.unique(p), np.inf])


def test_no_alarms_is_chosen_when_alarms_do_not_pay():
    y, p = np.array([0, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])
    assert rm.best(rm.curve(y, p, rm.Costs(fp=100, fn=10, tp=0))).Alarms == 0


# ---- The columns -----------------------------------------------------------------------
def test_columns_are_understood_from_their_values():
    x, kinds, out = rm.inputs(made(), "svar")
    assert kinds == {"day (weekday)": "number", "day (day)": "number", "q1": "number", "q2": "number", "place": "category", "code": "category", "sum": "amount"}
    assert [a for a, _ in out] == ["ref"] and "svar" not in x


@pytest.mark.parametrize("values, yes", [([4100, 4200, 4300] * 20, True), ([5, 50, 500] * 20, False), ([2024, 2025, 2026] * 20, False), ([1, 2, 3] * 20, False), (list(range(100, 160)), False), ([10.5, 20.5] * 20, False)])
def test_codes(values, yes):
    assert rm.is_code(pd.Series(values)) is yes


def test_an_outcome_that_only_follows_a_date_is_refused():
    d = made()
    assert rm.given_away(d, "svar") is None
    assert rm.given_away(d.assign(svar=np.where(d.day > "2026-05-01", "open", "closed")), "svar") == "day"


# ---- The models --------------------------------------------------------------------------
def test_the_models_learn_and_are_compared_fairly(result):
    d, part, r = result
    t = r["table"].set_index("Model")
    assert set(t.index) == {*rm.MODELS, "q1 alone"} and r["chosen"] == next(m for m in t.index if m in rm.MODELS)
    assert t.loc[r["chosen"], "Average precision"] > 0.6 and t.loc[r["chosen"], "Cost"] < r["nothing"] == 250 * r["y"].sum()
    assert (t[["TP", "FP", "FN", "TN"]].sum(axis=1) == (part == "test").sum()).all()
    for what in ("Average precision", "Recall", "Cost"):
        assert (t[f"{what} from"] <= t[what] + 1e-9).all() and (t[what] <= t[f"{what} to"] + 1e-9).all()


def test_the_test_rows_do_not_affect_what_is_chosen(result):
    d, part, r = result
    other = d.copy()
    rows = other.index[part == "test"]
    other.loc[rows, "q1"] = np.random.default_rng(9).normal(50, 9, len(rows))
    again = rm.compete(other, "svar", "ja", part, COSTS, explain=False)
    assert again["limits"] == r["limits"] and again["chosen"] == r["chosen"]
    assert again["table"]["Average precision (validation)"].tolist() == r["table"]["Average precision (validation)"].tolist()


def test_probabilities_close_to_one_are_still_ranked():
    x = pd.DataFrame({"v": np.linspace(-1, 3, 400)})
    m = rm.model(rm.LINEAR, {"v": "number"}).fit(x, (x.v > 1).astype(int))
    m[-1].coef_[:] = 8.0
    assert len(np.unique(rm._chance(m, pd.DataFrame({"v": np.linspace(4.5, 5.2, 50)})))) == 50


def test_equal_rows_are_validated_together():
    d = made(600, 40)
    d = pd.concat([d, d.head(200)], ignore_index=True)
    y = (d.svar == "ja").to_numpy().astype(int)
    parts = rm.folds(d, "svar", y)
    at = np.empty(len(d))
    for i, (a, b) in enumerate(parts):
        assert not set(a) & set(b)
        at[b] = i
    assert (at[:200] == at[600:]).all()


def test_the_quick_average_precision_is_the_same_as_sklearns():
    rng = np.random.default_rng(2)
    y, p, w = (rng.random(500) < 0.1).astype(int), np.round(rng.random(500), 2), rng.integers(0, 4, 500).astype(float)
    assert rm._sorted(y, p)(w) == pytest.approx(average_precision_score(y, p, sample_weight=w))


def test_the_importance_finds_what_matters(result):
    i = result[2]["importance"].set_index("Column")["Fall in average precision"]
    assert i.index[0] == "q1" and i["q1"] > 0.2 and i["place"] > abs(i["q2"])


def test_too_few_hits_gives_advice():
    d = made(1000, 12)
    with pytest.raises(ValueError, match="rules that need no training"):
        rm.compete(d, "svar", "ja", eda.split(d, eda.roles(d)), COSTS)


# ---- The report ----------------------------------------------------------------------------
def test_the_report_is_written_for_a_file_with_dates(tmp_path):
    made(1500, 60).to_csv(tmp_path / "x.csv", index=False, sep=";", encoding="cp1252")
    runs = rm.run(tmp_path / "x.csv", tmp_path / "out", names=(rm.LINEAR, rm.WEIGHTED))
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert list(runs) == ["Random test rows", "The last part of the period as the test"] and "Does it hold for later rows?" in html
    assert html.count("data:image/png") == 4 and "http" not in html and "illustrations" in html and "ref: Nearly every row" in html
    s = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert s["costs"]["fn"] == 250 and s["chosen"] in (rm.LINEAR, rm.WEIGHTED)


def test_a_file_without_time_and_amount(tmp_path):
    made(900, 60)[["q1", "q2", "svar"]].to_parquet(tmp_path / "y.parquet")
    assert list(rm.run(tmp_path / "y.parquet", tmp_path / "out", names=(rm.LINEAR,))) == ["Random test rows"]


def test_the_ledger_is_refused_with_a_reason(caplog, tmp_path):
    assert rm.main([str(rm.ROOT / "data" / "simulated_erp_oppvekst_2026.csv"), "--out", str(tmp_path)]) == 1 and "nothing to predict" in caplog.text


# ---- Invoices --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ledger():
    return rm.load(rm.ROOT / "data" / "simulated_erp_oppvekst_2026.csv")


def test_the_correct_invoices_add_up_to_the_ledger(ledger):
    lines = si.monthly(ledger, ["120000", "135000"])
    codes = [c for c in lines if c not in ("Date", "Amount")]
    actual = next(c for c in ledger if str(c).startswith("Regnskap") and pd.api.types.is_numeric_dtype(ledger[c]))
    some = ledger[ledger[codes].astype(str).isin(["120000", "135000"]).any(axis=1)]
    assert lines.Amount.sum() == some.groupby(codes)[actual].max().sum()                          # so far this year: the last month is the total
    d, key = si.invoices(lines)
    good = d[d.Error == "no"]
    assert good.Amount.sum() == lines.Amount.sum() and len(key) == (d.Error == "yes").sum() == 120
    assert good.groupby([good.Date.dt.to_period("M"), *codes]).Amount.sum().tolist() == lines.groupby([lines.Date.dt.to_period("M"), *codes]).Amount.sum().tolist()
    assert "Kind" not in d and d.Invoice.is_unique and set(key.Kind) == set(si.KINDS)
    assert d.equals(si.invoices(lines)[0])


def test_a_ledger_with_other_names_that_is_not_cumulative():
    rng = np.random.default_rng(1)
    d = pd.DataFrame([(m, a, k, int(rng.integers(20_000, 90_000))) for m in pd.date_range("2025-01-31", periods=8, freq="ME") for a in (310, 320, 330) for k in (6100, 6200)], columns=["Period", "Unit", "Gl", "Actual spend"])
    lines = si.monthly(d)
    assert lines.Amount.sum() == d["Actual spend"].sum() and {"Unit", "Gl"} < set(lines)


def test_the_rules_find_invoices_paid_twice(ledger):
    d, key = si.invoices(si.monthly(ledger, ["120000", "135000"]))
    found = si.rules(d)
    kind = d.Invoice.map(key.set_index("Invoice").Kind)
    assert found[kind == "Paid twice"].mean() > 0.95 and found[kind == "Just under the limit"].all() and found[kind.isna()].mean() < 0.02
