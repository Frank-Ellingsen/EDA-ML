"""Assumptions, limits, scenarios and results of optimization models, kept in DuckDB so they can be queried and used again."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from src import demo
from src import optimize as op

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "model": "name VARCHAR, page VARCHAR, goal VARCHAR, measure VARCHAR, saved_at TIMESTAMP",
    "decision": "model VARCHAR, position INTEGER, name VARCHAR, worth DOUBLE, low DOUBLE, high DOUBLE, kind VARCHAR",
    "model_limit": "model VARCHAR, position INTEGER, name VARCHAR, sense VARCHAR, amount DOUBLE, firm BOOLEAN",
    "term": "model VARCHAR, limit_name VARCHAR, decision VARCHAR, uses DOUBLE",
    "scenario": "model VARCHAR, scenario VARCHAR, limit_name VARCHAR, amount DOUBLE",
    "result": "model VARCHAR, scenario VARCHAR, status VARCHAR, total DOUBLE, decision VARCHAR, amount DOUBLE",
    "assumption": "model VARCHAR, name VARCHAR, content VARCHAR",
}


def path() -> Path:
    return Path(os.environ.get("EDA_ML_HOME") or ROOT / "mlops") / "optimize.duckdb"


def _open():
    path().parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path()))
    for name, columns in TABLES.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {name} ({columns})")
    return con


def _clear(con, name: str) -> None:
    for t in TABLES:
        con.execute(f"DELETE FROM {t} WHERE {'name' if t == 'model' else 'model'} = ?", [name])


def save(name: str, page: str, p: op.Problem, scenarios: dict, found: dict, typed: dict | None = None) -> None:
    """Replaces what was saved under the same name. All of it is saved, or nothing. `typed` is the tables and numbers on the page."""
    demo.no_saving()
    name = name.strip()
    if not name:
        raise ValueError("Give the model a name.")
    op.check(p)
    rows = {
        "model": [(name, page, p.goal, p.measure, datetime.now())],
        "decision": [(name, i, d.name, d.worth, d.low, d.high, d.kind) for i, d in enumerate(p.decisions)],
        "model_limit": [(name, i, x.name, x.sense, x.amount, x.firm) for i, x in enumerate(p.limits)],
        "term": [(name, x.name, k, float(v)) for x in p.limits for k, v in x.terms.items()],
        "scenario": [(name, s, k, float(v)) for s, amounts in scenarios.items() for k, v in amounts.items()],
        "result": [(name, s, r.status, r.total, d, float(v)) for s, r in found.items() if r.solved for d, v in r.plan.items()],
        "assumption": [(name, k, json.dumps(_plain(v))) for k, v in (typed or {}).items()],
    }
    with _open() as con:
        con.execute("BEGIN")
        try:
            _clear(con, name)
            for t, values in rows.items():
                if values:
                    con.executemany(f"INSERT INTO {t} VALUES ({', '.join('?' * len(values[0]))})", values)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise


def names(page: str) -> list:
    if not path().exists():
        return []
    with _open() as con:
        return [n for n, in con.execute("SELECT name FROM model WHERE page = ? ORDER BY saved_at DESC", [page]).fetchall()]


def load(name: str) -> tuple[op.Problem, dict]:
    """(the model, its scenarios)."""
    with _open() as con:
        head = con.execute("SELECT goal, measure FROM model WHERE name = ?", [name]).fetchone()
        if head is None:
            raise ValueError(f"There is no saved model called {name}.")
        decisions = con.execute("SELECT name, worth, low, high, kind FROM decision WHERE model = ? ORDER BY position", [name]).fetchall()
        limits = con.execute("SELECT name, sense, amount, firm FROM model_limit WHERE model = ? ORDER BY position", [name]).fetchall()
        terms, scenarios = {}, {}
        for limit, decision, uses in con.execute("SELECT limit_name, decision, uses FROM term WHERE model = ?", [name]).fetchall():
            terms.setdefault(limit, {})[decision] = uses
        for s, limit, amount in con.execute("SELECT scenario, limit_name, amount FROM scenario WHERE model = ?", [name]).fetchall():
            scenarios.setdefault(s, {})[limit] = amount
    return op.Problem(head[0], tuple(op.Decision(*d) for d in decisions), tuple(op.Limit(n, terms.get(n, {}), s, a, firm) for n, s, a, firm in limits), head[1]), scenarios


def _plain(v):
    """A table as columns, types and rows. Anything else must already fit in JSON."""
    if isinstance(v, pd.DataFrame):
        rows = v.astype(object).where(v.notna(), None).values.tolist()
        return {"columns": [str(c) for c in v.columns], "types": [str(t) for t in v.dtypes], "rows": [[x.item() if hasattr(x, "item") else x for x in r] for r in rows]}
    return v.item() if hasattr(v, "item") else v


def typed(name: str) -> dict:
    """The tables and numbers that were on the page when the model was saved."""
    out = {}
    for k, text in query("SELECT name, content FROM assumption WHERE model = ?", [name]).itertuples(index=False):
        v = json.loads(text)
        out[k] = pd.DataFrame(v["rows"], columns=v["columns"]).astype(dict(zip(v["columns"], v["types"]))) if isinstance(v, dict) and "types" in v else v
    return out


def remove(name: str) -> None:
    demo.no_saving()
    with _open() as con:
        _clear(con, name)


def query(sql: str, values: list = ()) -> pd.DataFrame:
    with _open() as con:
        return con.execute(sql, list(values)).df()
