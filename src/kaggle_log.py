"""What was tried in a competition, and what helped. Kept in SQLite on this machine."""
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = """CREATE TABLE IF NOT EXISTS attempt (id INTEGER PRIMARY KEY, at TEXT NOT NULL, task TEXT NOT NULL, metric TEXT NOT NULL, higher INTEGER NOT NULL,
           model TEXT NOT NULL, score REAL NOT NULL, features INTEGER NOT NULL, rows INTEGER NOT NULL, change TEXT NOT NULL)"""


def _open():
    home = Path(os.environ.get("EDA_ML_HOME") or ROOT / "mlops")
    home.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(home / "kaggle.sqlite", timeout=10)
    con.execute(TABLE)
    return con


def add(task: str, metric: str, higher: bool, model: str, score: float, features: int, rows: int, change: str = "") -> None:
    with closing(_open()) as con, con:
        con.execute("INSERT INTO attempt (at, task, metric, higher, model, score, features, rows, change) VALUES (?,?,?,?,?,?,?,?,?)",
                    (datetime.now().isoformat(timespec="seconds"), task, metric, int(higher), model, score, features, rows, change.strip()[:300]))


def read(task: str, metric: str) -> pd.DataFrame:
    """Newest first. Better is how much each attempt improved on the best before it, and negative when it did not."""
    with closing(_open()) as con:
        t = pd.read_sql("SELECT at, change, model, score, features, rows, higher FROM attempt WHERE task = ? AND metric = ? ORDER BY id", con, params=(task, metric))
    way = 1 if t.empty or t.higher.iloc[0] else -1
    better = (t.score * way) - (t.score * way).cummax().shift()
    out = pd.DataFrame({"When": pd.to_datetime(t["at"]), "What was different": t.change, "Best model": t.model, metric: t.score, "Better than the best before": better, "Features": t.features, "Rows": t.rows})
    return out.iloc[::-1].reset_index(drop=True)


def forget(task: str) -> None:
    with closing(_open()) as con, con:
        con.execute("DELETE FROM attempt WHERE task = ?", (task,))
