"""Saved financial models: the assumptions as JSON in SQLite. The results are calculated again when a model is opened."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from src import finmodel as fm

ROOT = Path(__file__).resolve().parents[1]


def path() -> Path:
    return Path(os.environ.get("EDA_ML_HOME") or ROOT / "mlops") / "finmodel.db"


def _open() -> sqlite3.Connection:
    path().parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path())
    con.execute("CREATE TABLE IF NOT EXISTS model (name TEXT PRIMARY KEY, inputs TEXT NOT NULL, saved_at TEXT NOT NULL)")
    return con


def save(name: str, x: fm.Inputs) -> None:
    """Replaces what was saved under the same name."""
    if not (name := name.strip()):
        raise ValueError("Give the model a name.")
    fm.check(x)
    with closing(_open()) as con, con:
        con.execute("INSERT OR REPLACE INTO model VALUES (?, ?, ?)", (name, json.dumps(fm.describe(x)), datetime.now().isoformat(timespec="seconds")))


def names() -> list:
    if not path().exists():
        return []
    with closing(_open()) as con:
        return [n for n, in con.execute("SELECT name FROM model ORDER BY saved_at DESC, name")]


def load(name: str) -> fm.Inputs:
    with closing(_open()) as con:
        row = con.execute("SELECT inputs FROM model WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise ValueError(f"There is no saved model called {name}.")
    return fm.rebuild(json.loads(row[0]))


def remove(name: str) -> None:
    with closing(_open()) as con, con:
        con.execute("DELETE FROM model WHERE name = ?", (name,))
