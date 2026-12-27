import sqlite3

import pandas as pd
import pytest

from src import service
from src.cli import main
from src.registry import Registry


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    """One full command-line round: train, approve, score, outcomes."""
    tmp = tmp_path_factory.mktemp("mlops")
    home = str(tmp / "home")
    data = pd.read_csv("data/income_model_ready.csv").sample(6000, random_state=0).reset_index(drop=True)
    data["rowid"] = [f"r{i}" for i in range(len(data))]
    train, new = data.iloc[:5000], data.iloc[5000:]
    train.drop(columns="rowid").to_csv(tmp / "train.csv", index=False)
    new.drop(columns="salstat").to_csv(tmp / "new.csv", index=False)
    new.assign(age=new.age + 30, hoursperweek=10).drop(columns="salstat").to_csv(tmp / "shifted.csv", index=False)
    new[["rowid", "salstat"]].to_csv(tmp / "outcome.csv", index=False)
    run = lambda *a: main(["--home", home, *map(str, a)])
    assert run("train", tmp / "train.csv", "--target", "salstat", "--name", "income") == 0
    reg = Registry(home)
    return run, reg, tmp, reg.query("SELECT model_id FROM model").model_id[0]


def test_full_flow(flow, capsys):
    run, reg, tmp, mid = flow
    assert run("score", tmp / "new.csv", "--model", "income") == 1      # not approved yet
    assert run("approve", mid, "--by", "Controller", "--comment", " ") == 1
    assert run("approve", mid, "--by", "Controller", "--comment", "Checked") == 0
    assert run("score", tmp / "new.csv", "--model", "income", "--key", "rowid", "--out", tmp / "out.csv") == 0
    assert len(pd.read_csv(tmp / "out.csv")) == 1000
    rid = reg.query("SELECT run_id FROM run WHERE kind = 'scoring' AND status = 'ok'").run_id[0]
    assert run("add-actuals", rid, tmp / "outcome.csv", "--key", "rowid", "--value", "salstat") == 0
    now, comparison = service.run_performance(reg, rid)
    assert now["n"] == 1000 and abs(now["Accuracy"] - reg.get(mid)["metrics"]["Accuracy"]) < 0.05
    assert "ROC-AUC" in set(comparison.metric)
    assert run("monitor", "--model", "income") == 0
    assert run("score", tmp / "shifted.csv", "--model", "income") == 2
    assert run("monitor", "--model", "income") == 2
    assert run("verify-audit") == 0


def test_failed_run_is_logged(flow):
    run, reg, tmp, mid = flow
    pd.read_csv(tmp / "new.csv").drop(columns="age").to_csv(tmp / "broken.csv", index=False)
    with pytest.raises(ValueError, match="age"):
        service.score_file(reg, mid, tmp / "broken.csv", allow_unapproved=True)
    last = reg.query("SELECT status, message FROM run ORDER BY rowid DESC LIMIT 1").iloc[0]
    assert last.status == "failed" and "age" in last.message


def test_new_version_replaces_approved(flow):
    run, reg, tmp, _ = flow
    assert run("train", tmp / "train.csv", "--target", "salstat", "--name", "v", "--algorithm", "tree") == 0
    assert run("train", tmp / "train.csv", "--target", "salstat", "--name", "v", "--algorithm", "bayes") == 0
    ids = reg.query("SELECT model_id FROM model WHERE name = 'v' ORDER BY version").model_id
    for i in ids:
        reg.set_status(i, "approved", "Controller", "ok")
    assert [reg.get(i)["status"] for i in ids] == ["retired", "approved"]


def test_tampering_is_blocked_or_found(flow):
    run, reg, _, mid = flow
    _, _, head = reg.verify_audit()
    db = reg.home / "registry.db"
    con = sqlite3.connect(db)
    for sql in ("UPDATE audit_event SET actor = 'x'", "DELETE FROM audit_event"):
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            con.execute(sql)
        con.rollback()
    path = reg.models / f"{mid}.joblib"
    original = path.read_bytes()
    path.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="changed"):
        reg.load(mid)
    path.write_bytes(original)

    con.execute("DROP TRIGGER audit_no_update")
    con.execute("DROP TRIGGER audit_no_delete")
    last = con.execute("SELECT MAX(seq) FROM audit_event").fetchone()[0]
    con.execute("DELETE FROM audit_event WHERE seq >= ?", (last - 1,))     # cut the end off
    con.commit()
    assert reg.verify_audit()[0]                    # the chain alone cannot see this
    assert not reg.verify_audit(head)[0]            # the noted hash can
    con.execute("UPDATE audit_event SET actor = 'x' WHERE seq = 1")
    con.commit()
    con.close()
    assert run("verify-audit") == 1
