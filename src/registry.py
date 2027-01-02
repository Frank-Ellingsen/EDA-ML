"""
Model registry, run log and audit trail in SQLite (mlops/registry.db).

The audit table is append-only (triggers) and hash-chained, so later changes are
detectable. Someone with write access to the file could rebuild the whole chain:
store the latest hash somewhere else and pass it to verify_audit to rule that out.
"""
from __future__ import annotations

import getpass
import hashlib
import io
import json
import os
import platform
import sqlite3
import subprocess
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import demo
from src.log_setup import get_logger

ROOT = Path(__file__).resolve().parents[1]
GENESIS = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS model (
    model_id TEXT PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL, algorithm TEXT NOT NULL,
    target TEXT NOT NULL, is_classification INTEGER NOT NULL, threshold REAL, params TEXT, features TEXT,
    metrics TEXT, classes TEXT, data_name TEXT, data_hash TEXT, code_commit TEXT, packages TEXT,
    file_hash TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('candidate','approved','retired')),
    created_at TEXT NOT NULL, created_by TEXT NOT NULL, UNIQUE (name, version));
CREATE UNIQUE INDEX IF NOT EXISTS one_approved ON model(name) WHERE status = 'approved';
CREATE TABLE IF NOT EXISTS run (
    run_id TEXT PRIMARY KEY, kind TEXT NOT NULL, model_id TEXT REFERENCES model(model_id), started_at TEXT NOT NULL,
    os_user TEXT NOT NULL, input_name TEXT, input_hash TEXT, row_count INTEGER, seconds REAL,
    status TEXT NOT NULL, drift_level TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS prediction (
    run_id TEXT NOT NULL REFERENCES run(run_id), row_key TEXT NOT NULL, prediction TEXT, probability REAL,
    PRIMARY KEY (run_id, row_key)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS actual (
    run_id TEXT NOT NULL REFERENCES run(run_id), row_key TEXT NOT NULL, value TEXT NOT NULL, added_at TEXT NOT NULL,
    PRIMARY KEY (run_id, row_key)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS drift_metric (
    run_id TEXT NOT NULL REFERENCES run(run_id), feature TEXT NOT NULL, measure TEXT NOT NULL, value REAL,
    level TEXT NOT NULL, PRIMARY KEY (run_id, feature, measure));
CREATE TABLE IF NOT EXISTS forecast (
    run_id TEXT NOT NULL REFERENCES run(run_id), origin TEXT NOT NULL, period TEXT NOT NULL, unit TEXT NOT NULL,
    method TEXT NOT NULL, value REAL, lower REAL, upper REAL, PRIMARY KEY (run_id, unit, period));
CREATE TABLE IF NOT EXISTS audit_event (
    seq INTEGER PRIMARY KEY, at TEXT NOT NULL, actor TEXT NOT NULL, event TEXT NOT NULL, object TEXT NOT NULL,
    details TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_event
    BEGIN SELECT RAISE(ABORT, 'audit_event is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_event
    BEGIN SELECT RAISE(ABORT, 'audit_event is append-only'); END;
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json(obj) -> str:
    def plain(o):
        if isinstance(o, np.generic):
            return o.item()
        return o.tolist() if isinstance(o, np.ndarray) else str(o)
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=plain)


def _event_hash(seq, at, actor, event, obj, details, prev) -> str:
    return hashlib.sha256(json.dumps([seq, at, actor, event, obj, details, prev], ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def _commit() -> str | None:
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        head = run("rev-parse", "--short", "HEAD")
        return (head + ("+changes" if run("status", "--porcelain", "--", "src", "app.py") else "")) or None
    except (OSError, subprocess.SubprocessError):
        return None


class Registry:
    def __init__(self, home=None):
        demo.no_saving()
        self.home = Path(home or os.environ.get("EDA_ML_HOME") or ROOT / "mlops")
        self.models = self.home / "models"
        self.models.mkdir(parents=True, exist_ok=True)
        self.log = get_logger(self.home)
        self.user = getpass.getuser()
        with self._db() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _db(self):
        """One transaction per block: everything is saved, or nothing."""
        con = sqlite3.connect(self.home / "registry.db", timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            if con.in_transaction:
                con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def query(self, sql: str, args=()) -> pd.DataFrame:
        with self._db() as con:
            cur = con.execute(sql, args)
            return pd.DataFrame([tuple(r) for r in cur.fetchall()], columns=[d[0] for d in cur.description])

    # -- audit ----------------------------------------------------------------
    def _audit(self, con, event: str, obj: str, details: dict, actor: str | None = None):
        last = con.execute("SELECT seq, hash FROM audit_event ORDER BY seq DESC LIMIT 1").fetchone()
        seq, prev = (last["seq"] + 1, last["hash"]) if last else (1, GENESIS)
        row = (seq, now(), actor or self.user, event, obj, _json(details), prev)
        con.execute("INSERT INTO audit_event VALUES (?,?,?,?,?,?,?,?)", (*row, _event_hash(*row)))

    def verify_audit(self, expected_hash: str | None = None) -> tuple[bool, str, str]:
        """Returns (ok, message, latest hash). expected_hash is a hash noted earlier outside this database."""
        prev, seen = GENESIS, {GENESIS}
        with self._db() as con:
            rows = con.execute("SELECT * FROM audit_event ORDER BY seq").fetchall()
        for i, r in enumerate(rows, 1):
            body = (r["seq"], r["at"], r["actor"], r["event"], r["object"], r["details"], r["prev_hash"])
            if r["seq"] != i or r["prev_hash"] != prev or r["hash"] != _event_hash(*body):
                return False, f"The audit trail is broken at event {i}.", prev
            prev = r["hash"]
            seen.add(prev)
        if expected_hash and expected_hash not in seen:
            return False, "The noted hash is not in the audit trail: events were removed or rewritten.", prev
        return True, f"{len(rows)} events verified.", prev

    # -- models ---------------------------------------------------------------
    def register(self, name: str, artifact: dict, *, algorithm: str, target: str, is_classification: bool,
                 threshold: float = 0.5, params=None, metrics=None, data_name=None, data_hash=None, positive=None) -> str:
        """artifact = {pipeline, schema, profile, prediction_profile}. New models start as 'candidate'. `positive`, the class to find, is saved as the last of two classes."""
        name = name.strip()
        if not name:
            raise ValueError("The model needs a name.")
        model_id = uuid.uuid4().hex[:12]
        buf = io.BytesIO()
        joblib.dump(artifact, buf, compress=3)
        data = buf.getvalue()
        path = self.models / f"{model_id}.joblib"
        path.write_bytes(data)
        file_hash = hashlib.sha256(data).hexdigest()
        classes = [str(c) for c in getattr(artifact["pipeline"], "classes_", [])] if is_classification else []
        if len(classes) == 2 and str(positive) == classes[0]:
            classes.reverse()
        packages = {"python": platform.python_version(), **{p: version(p) for p in ("scikit-learn", "pandas", "numpy")}}
        try:
            with self._db() as con:
                ver = con.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM model WHERE name = ?", (name,)).fetchone()[0]
                con.execute("INSERT INTO model VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    model_id, name, ver, algorithm, target, int(is_classification), threshold, _json(params or {}),
                    _json(list(artifact["schema"])), _json(metrics or {}), _json(classes), data_name, data_hash,
                    _commit(), _json(packages), file_hash, "candidate", now(), self.user))
                self._audit(con, "model_registered", model_id, {"name": name, "version": ver, "algorithm": algorithm,
                                                                "file_hash": file_hash, "data_hash": data_hash})
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self.log.info("model %s registered as %s v%s", model_id, name, ver)
        return model_id

    def get(self, model_id: str) -> dict:
        df = self.query("SELECT * FROM model WHERE model_id = ?", (model_id,))
        if df.empty:
            raise ValueError(f"Unknown model: {model_id}")
        m = df.iloc[0].to_dict()
        for k in ("params", "features", "metrics", "classes", "packages"):
            m[k] = json.loads(m[k])
        m["is_classification"] = bool(m["is_classification"])
        return m

    def approved(self, name: str) -> dict:
        df = self.query("SELECT model_id FROM model WHERE name = ? AND status = 'approved'", (name,))
        if df.empty:
            raise ValueError(f"No approved model named '{name}'.")
        return self.get(df.model_id[0])

    def _set_status(self, con, m, status, actor, comment):
        con.execute("UPDATE model SET status = ? WHERE model_id = ?", (status, m["model_id"]))
        self._audit(con, f"model_{status}", m["model_id"],
                    {"name": m["name"], "version": m["version"], "before": m["status"], "after": status,
                     "comment": comment, "os_user": self.user}, actor)

    def set_status(self, model_id: str, status: str, actor: str, comment: str):
        """Approve or retire. Approving retires the version that was approved before."""
        if status not in ("approved", "retired"):
            raise ValueError("Status must be 'approved' or 'retired'.")
        if not actor.strip() or not comment.strip():
            raise ValueError("Name and comment are required.")
        with self._db() as con:
            m = con.execute("SELECT * FROM model WHERE model_id = ?", (model_id,)).fetchone()
            if m is None:
                raise ValueError(f"Unknown model: {model_id}")
            if m["status"] == status:
                raise ValueError(f"The model is already {status}.")
            if status == "approved":
                old = con.execute("SELECT * FROM model WHERE name = ? AND status = 'approved'", (m["name"],)).fetchone()
                if old:
                    self._set_status(con, old, "retired", actor.strip(), f"Replaced by version {m['version']}")
            self._set_status(con, m, status, actor.strip(), comment.strip())

    def load(self, model_id: str) -> dict:
        """Joblib files can run code when opened, so the hash is checked on the same bytes that are loaded."""
        m = self.get(model_id)
        data = (self.models / f"{model_id}.joblib").read_bytes()
        if hashlib.sha256(data).hexdigest() != m["file_hash"]:
            with self._db() as con:
                self._audit(con, "model_file_mismatch", model_id, {"expected": m["file_hash"]})
            raise ValueError("The model file has changed since it was registered and was not opened.")
        return joblib.load(io.BytesIO(data))

    # -- runs -----------------------------------------------------------------
    @contextmanager
    def run(self, kind: str, model_id=None, input_name=None, input_hash=None):
        """Logs the run whether it succeeds or fails. Put row_count, drift_level and message in the yielded dict."""
        info, start = {"run_id": uuid.uuid4().hex[:12]}, time.perf_counter()
        rid = info["run_id"]
        with self._db() as con:
            con.execute("INSERT INTO run (run_id, kind, model_id, started_at, os_user, input_name, input_hash, status) "
                        "VALUES (?,?,?,?,?,?,?,'running')", (rid, kind, model_id, now(), self.user, input_name, input_hash))

        def finish(status, message):
            with self._db() as con:
                con.execute("UPDATE run SET status=?, message=?, row_count=?, drift_level=?, seconds=? WHERE run_id=?",
                            (status, message, info.get("row_count"), info.get("drift_level"),
                             round(time.perf_counter() - start, 2), rid))
                self._audit(con, f"{kind}_{status}", rid, {"model_id": model_id, "input_hash": input_hash,
                                                           "rows": info.get("row_count"), "drift": info.get("drift_level")})
        try:
            yield info
        except BaseException as e:
            self.log.exception("run %s (%s) failed", rid, kind)
            finish("failed", f"{type(e).__name__}: {e}"[:500])
            raise
        finish("ok", info.get("message"))
        self.log.info("run %s (%s) ok, %s rows, drift %s", rid, kind, info.get("row_count"), info.get("drift_level"))

    def save_scoring(self, run_id: str, keys, predictions, probabilities, drift: pd.DataFrame):
        proba = [None] * len(keys) if probabilities is None else [float(p) for p in probabilities]
        with self._db() as con:
            con.executemany("INSERT INTO prediction VALUES (?,?,?,?)",
                            zip([run_id] * len(keys), keys, [str(p) for p in predictions], proba))
            con.executemany("INSERT INTO drift_metric VALUES (?,?,?,?,?)",
                            [(run_id, r.feature, r.measure, r.value, r.level) for r in drift.itertuples()])

    def save_forecast(self, run_id: str, rows: pd.DataFrame):
        cols = ["origin", "period", "unit", "method", "value", "lower", "upper"]
        with self._db() as con:
            con.executemany("INSERT INTO forecast VALUES (?,?,?,?,?,?,?,?)",
                            [(run_id, *r) for r in rows[cols].astype(object).itertuples(index=False, name=None)])

    def add_actuals(self, run_id: str, keys, values) -> dict:
        """Stores outcomes for rows that were scored in the run. A changed outcome is recorded in the audit trail."""
        new = {str(k): str(v) for k, v in zip(keys, values) if pd.notna(v)}
        with self._db() as con:
            known = {r[0] for r in con.execute("SELECT row_key FROM prediction WHERE run_id = ?", (run_id,))}
            if not known:
                raise ValueError(f"Run {run_id} has no predictions.")
            old = dict(con.execute("SELECT row_key, value FROM actual WHERE run_id = ?", (run_id,)).fetchall())
            use = {k: v for k, v in new.items() if k in known}
            changed = {k: [old[k], v] for k, v in use.items() if k in old and old[k] != v}
            con.executemany("INSERT INTO actual VALUES (?,?,?,?) ON CONFLICT (run_id, row_key) "
                            "DO UPDATE SET value = excluded.value, added_at = excluded.added_at",
                            [(run_id, k, v, now()) for k, v in use.items()])
            out = {"matched": len(use), "unmatched": len(new) - len(use), "changed": len(changed)}
            self._audit(con, "actuals_added", run_id, {**out, "changes": dict(list(changed.items())[:100])})
        return out
