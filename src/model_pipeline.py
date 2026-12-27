"""
Preprocessing and input control shared by training and scoring.

Encoding, imputation and scaling are learned from the training rows and stored
with the model, so a row gets the same score whatever other rows are in the file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING = "(missing)"
MAX_CATEGORIES = 50       # rarer categories are pooled; caps memory for wide text columns
ID_NAMES = {"id", "ssn", "name", "navn", "fnr", "personnummer", "email", "epost", "phone", "telefon"}


class InputError(ValueError):
    """The new data cannot be scored safely with this model."""


# -----------------------------------------------------------------------------
# Schema: what the model was trained on
# -----------------------------------------------------------------------------
def _kind(s: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if pd.api.types.is_numeric_dtype(s):   # includes bool
        return "numeric"
    return "category"


def _as_text(v):
    """1, 1.0 and '1' are the same category, whichever type the file reader chose."""
    if pd.isna(v):
        return np.nan
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        v = int(v)
    return str(v).strip()


def _coerce_column(s: pd.Series, kind: str) -> tuple[pd.Series, int]:
    """Returns the converted column and how many filled values could not be converted."""
    if kind == "category":
        return s.astype(object).map(_as_text).astype(object), 0
    if kind == "date":
        d = pd.to_datetime(s, errors="coerce")
        out = (d - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    else:
        out = pd.to_numeric(s, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    return out.astype(float), int((out.isna() & s.notna()).sum())


def build_schema(X: pd.DataFrame) -> dict:
    schema = {}
    for col in X.columns:
        kind = _kind(X[col])
        values, _ = _coerce_column(X[col], kind)
        info = {"kind": kind}
        if kind == "category":
            info["categories"] = sorted(values.dropna().unique().tolist())
        elif values.notna().any():
            info["min"], info["max"] = float(values.min()), float(values.max())
        schema[str(col)] = info
    return schema


def coerce_frame(X: pd.DataFrame, schema: dict) -> pd.DataFrame:
    return pd.DataFrame({c: _coerce_column(X[c], i["kind"])[0] for c, i in schema.items()}, index=X.index)


def validate_input(df: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, list[dict]]:
    """
    Checks new data against the training schema.
    Raises InputError for missing columns or wrong types; returns warnings for
    unseen categories and values outside the training range.
    """
    if df.empty:
        raise InputError("The file has no rows.")
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise InputError(f"Missing columns the model needs: {', '.join(missing)}")

    out, warnings, bad = {}, [], []
    for col, info in schema.items():
        values, failed = _coerce_column(df[col], info["kind"])
        if failed:
            bad.append(f"{col} ({failed} values are not {info['kind']})")
        elif info["kind"] == "category":
            unseen = values.notna() & ~values.isin(info["categories"])
            if unseen.any():
                warnings.append({"feature": col, "issue": "unseen category", "rows": int(unseen.sum()),
                                 "detail": f"{values[unseen].nunique()} new value(s)"})
        elif "min" in info:
            outside = (values < info["min"]) | (values > info["max"])
            if outside.any():
                warnings.append({"feature": col, "issue": "outside training range", "rows": int(outside.sum()),
                                 "detail": f"trained on {info['min']:g} to {info['max']:g}"})
        out[col] = values
    if bad:
        raise InputError("Wrong data type: " + "; ".join(bad))
    return pd.DataFrame(out, index=df.index), warnings


# -----------------------------------------------------------------------------
# Pipeline and split
# -----------------------------------------------------------------------------
def build_preprocessor(schema: dict) -> ColumnTransformer:
    num = [c for c, i in schema.items() if i["kind"] != "category"]
    cat = [c for c, i in schema.items() if i["kind"] == "category"]
    steps = []
    if num:
        steps.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler())]), num))
    if cat:
        steps.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING, keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=MAX_CATEGORIES,
                                     sparse_output=False))]), cat))
    return ColumnTransformer(steps, verbose_feature_names_out=False).set_output(transform="pandas")


def split_data(X, y, groups=None, stratify=False, test_size=0.2, seed=42):
    """80/20 split. With groups, all rows of a group land on the same side."""
    if groups is not None:
        g = pd.Series(np.asarray(groups), index=X.index).astype(object).where(lambda s: s.notna(), MISSING).astype(str)
        if g.nunique() < 2:
            raise ValueError("The group column needs at least two different values.")
        tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(X, y, g))
        return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    counts = pd.Series(y).value_counts()
    can = stratify and counts.min() >= 2 and int(len(y) * test_size) >= len(counts)
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y if can else None)


def suggest_features(df: pd.DataFrame, target: str, limit: int = 8) -> list[str]:
    """Default features: skips identifiers, free text, constants and empty columns."""
    picked = []
    for col in df.columns:
        if col == target:
            continue
        words = str(col).lower().replace("-", "_").replace(" ", "_").split("_")
        s, n = df[col], df[col].nunique()
        integer_key = pd.api.types.is_integer_dtype(s) and n > 0.95 * len(s) and len(s) > 50
        wide_text = _kind(s) == "category" and n > MAX_CATEGORIES
        if ID_NAMES & set(words) or integer_key or wide_text or n < 2:
            continue
        picked.append(col)
        if len(picked) == limit:
            break
    return picked
