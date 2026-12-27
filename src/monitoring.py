"""
Drift and performance monitoring.

New data is compared with a stored profile of the training rows (bins and shares,
never raw rows) using PSI, the population stability index.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score)

OK, WATCH, ALERT, UNRELIABLE = "ok", "watch", "alert", "unreliable"
PSI_WATCH, PSI_ALERT = 0.10, 0.25
UNSEEN_WATCH, UNSEEN_ALERT = 0.01, 0.05     # share of rows with a category not seen in training
MIN_ROWS = 200                              # below this PSI is mostly noise
TOP_CATEGORIES = 30
PREDICTION = "(prediction)"


def level(value: float, watch: float, alert: float) -> str:
    return ALERT if value > alert else WATCH if value > watch else OK


def worst(levels) -> str:
    levels = list(levels)
    return next((x for x in (ALERT, WATCH, UNRELIABLE) if x in levels), OK)


# -----------------------------------------------------------------------------
# Profile and PSI
# -----------------------------------------------------------------------------
def _numeric_shares(v: pd.Series, edges: list) -> list:
    filled = v.dropna().to_numpy(float)
    counts = np.bincount(np.searchsorted(edges, filled, side="left"), minlength=len(edges) + 1)
    return ((np.append(counts, v.isna().sum())) / max(len(v), 1)).tolist()


def _category_shares(v: pd.Series, top: list) -> list:
    counts = v.value_counts()
    known = counts.reindex(top).fillna(0).to_numpy(float)
    return (np.append(known, [counts.sum() - known.sum(), v.isna().sum()]) / max(len(v), 1)).tolist()


def _profile_column(v: pd.Series, kind: str) -> dict:
    if kind == "category":
        top = v.value_counts().index[:TOP_CATEGORIES].tolist()
        return {"kind": kind, "top": top, "shares": _category_shares(v, top)}
    filled = v.dropna()
    edges = np.unique(np.quantile(filled, np.linspace(0.1, 0.9, 9))).tolist() if len(filled) else []
    return {"kind": kind, "edges": edges, "shares": _numeric_shares(v, edges)}


def build_profile(X: pd.DataFrame, schema: dict) -> dict:
    return {c: _profile_column(X[c], i["kind"]) for c, i in schema.items()}


def prediction_profile(values) -> dict:
    s = pd.Series(np.asarray(values))
    if pd.api.types.is_numeric_dtype(s):
        return _profile_column(s.astype(float), "numeric")
    return _profile_column(s.astype(str), "category")


def psi(expected, actual, eps: float = 1e-4) -> float:
    e, a = np.clip(np.asarray(expected, float), eps, None), np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _column_psi(v: pd.Series, ref: dict) -> float:
    now = _category_shares(v, ref["top"]) if ref["kind"] == "category" else _numeric_shares(v, ref["edges"])
    return psi(ref["shares"], now)


def drift_report(X: pd.DataFrame, schema: dict, profile: dict, predictions=None, pred_profile: dict | None = None,
                 watch: float = PSI_WATCH, alert: float = PSI_ALERT) -> pd.DataFrame:
    """One row per feature and measure: feature, measure, value, level. X comes from validate_input."""
    small, n, rows = len(X) < MIN_ROWS, max(len(X), 1), []

    def add(feature, measure, value, lvl):
        rows.append({"feature": feature, "measure": measure, "value": float(value),
                     "level": UNRELIABLE if small else lvl})

    for col, ref in profile.items():
        v = X[col]
        p = _column_psi(v, ref)
        add(col, "psi", p, level(p, watch, alert))
        add(col, "missing_share_change", v.isna().mean() - ref["shares"][-1], OK)  # already part of PSI
        if ref["kind"] == "category":
            unseen = float((v.notna() & ~v.isin(schema[col]["categories"])).sum() / n)
            add(col, "unseen_share", unseen, level(unseen, UNSEEN_WATCH, UNSEEN_ALERT))
    if predictions is not None and pred_profile:
        s = pd.Series(np.asarray(predictions))
        p = _column_psi(s.astype(float) if pred_profile["kind"] != "category" else s.astype(str), pred_profile)
        add(PREDICTION, "psi", p, level(p, watch, alert))
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Performance once outcomes are known
# -----------------------------------------------------------------------------
def _text(v) -> str:
    """'1', 1 and 1.0 are the same class."""
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v).strip()


def performance(actual, predicted, probability=None, classes=None, is_classification=True) -> dict:
    if not is_classification:
        a, p = np.asarray(actual, float), np.asarray(predicted, float)
        return {"n": len(a), "MAE": float(mean_absolute_error(a, p)),
                "RMSE": float(np.sqrt(mean_squared_error(a, p)))}
    a, p = pd.Series(actual).map(_text), pd.Series(predicted).map(_text)
    out = {"n": len(a), "Accuracy": float(accuracy_score(a, p))}
    if classes and len(classes) == 2:
        pos = _text(classes[1])
        out["Precision"] = float(precision_score(a == pos, p == pos, zero_division=0))
        out["Recall"] = float(recall_score(a == pos, p == pos, zero_division=0))
        if probability is not None and a.nunique() == 2:
            out["ROC-AUC"] = float(roc_auc_score(a == pos, np.asarray(probability, float)))
    else:   # weighted, as in training
        out["Precision"] = float(precision_score(a, p, average="weighted", zero_division=0))
        out["Recall"] = float(recall_score(a, p, average="weighted", zero_division=0))
    return out


def compare_performance(now: dict, trained: dict) -> pd.DataFrame:
    """Scores: watch at 5 and alert at 10 points lower. Errors: watch at 10 % and alert at 25 % higher."""
    rows = []
    for k, v in now.items():
        ref = trained.get(k)
        if k == "n" or ref is None:
            continue
        if k in ("MAE", "RMSE"):
            lvl = level(v / ref - 1 if ref else 0.0, 0.10, 0.25)
        else:
            lvl = level(ref - v, 0.05, 0.10)
        rows.append({"metric": k, "training": float(ref), "now": v, "change": v - float(ref),
                     "level": UNRELIABLE if now["n"] < MIN_ROWS else lvl})
    return pd.DataFrame(rows, columns=["metric", "training", "now", "change", "level"])
