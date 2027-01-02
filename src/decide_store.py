"""The decision log: what was recommended, what was decided and why, and what happened later. Kept in DuckDB, so it can be queried."""
from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd

from src import demo

ROOT = Path(__file__).resolve().parents[1]
ACCEPTED, CHANGED, REJECTED = "Do it", "Do it, with a change", "Do not do it"
CHOICES = [ACCEPTED, CHANGED, REJECTED]
TABLE = """CREATE TABLE IF NOT EXISTS decision (id INTEGER, decided_at TIMESTAMP, file VARCHAR, question VARCHAR, finding VARCHAR, action VARCHAR, rests_on VARCHAR, measure VARCHAR,
 expected DOUBLE, low DOUBLE, high DOUBLE, cost DOUBLE, choice VARCHAR, reason VARCHAR, follow_up DATE, happened DOUBLE, note VARCHAR, checked_at TIMESTAMP)"""


def path() -> Path:
    return Path(os.environ.get("EDA_ML_HOME") or ROOT / "mlops") / "decisions.duckdb"


def _open():
    path().parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path()))
    con.execute(TABLE)
    return con


def save(file: str, story, action, choice: str, reason: str = "", follow_up: date | None = None) -> int:
    demo.no_saving()
    if choice not in CHOICES:
        raise ValueError(f"Unknown choice: {choice}.")
    reason = reason.strip()
    if choice != ACCEPTED and not reason:
        raise ValueError("Write why. A change or a no needs a reason, so that others can follow it later.")
    with _open() as con:
        new = con.execute("SELECT coalesce(max(id), 0) + 1 FROM decision").fetchone()[0]
        con.execute(f"INSERT INTO decision VALUES ({', '.join('?' * 18)})", [new, datetime.now(), file, story.kind, story.point, action.name, action.rests_on, story.measure,
                    *(None if v is None else float(v) for v in (action.gain, action.low, action.high, action.cost)), choice, reason, follow_up, None, None, None])
    return new


def follow_up(number: int, happened: float | None, note: str = "") -> None:
    """What came of it."""
    demo.no_saving()
    if happened is None and not note.strip():
        raise ValueError("Write what happened, as a number or in words.")
    with _open() as con:
        if not con.execute("SELECT 1 FROM decision WHERE id = ?", [number]).fetchone():
            raise ValueError(f"There is no decision number {number}.")
        con.execute("UPDATE decision SET happened = ?, note = ?, checked_at = ? WHERE id = ?", [happened, note.strip(), datetime.now(), number])


def log() -> pd.DataFrame:
    """All decisions, the newest first. `hit` says whether what happened lies within the likely range."""
    if not path().exists():
        return pd.DataFrame()
    with _open() as con:
        d = con.execute("SELECT * FROM decision ORDER BY id DESC").df()
    inside = (d.happened >= d.low) & (d.happened <= d.high)
    return d.assign(hit=inside.where(d.happened.notna() & d.low.notna()).map({True: "As expected", False: "Outside the range"}))


def due(today: date | None = None) -> pd.DataFrame:
    """Decisions that should be checked by now."""
    d = log()
    return d if d.empty else d[d.follow_up.notna() & (pd.to_datetime(d.follow_up) <= pd.Timestamp(today or date.today())) & d.checked_at.isna()]
