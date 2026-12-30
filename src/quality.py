"""Quality checks for any table: what is wrong or worth knowing before the numbers are used. Works from the values only."""
from __future__ import annotations

from difflib import SequenceMatcher
from itertools import combinations

import numpy as np
import pandas as pd

from src.infer import is_identifier

ORDER = {"Should be fixed": 0, "Consider": 1, "For information": 2}
COLUMNS = ["Severity", "Column", "Finding", "Details", "What you can do"]


def row_key(df: pd.DataFrame) -> list:
    """The one or two columns that tell the rows apart, i.e. what one row stands for. [] when there are none."""
    full = [c for c in df if df[c].notna().all() and not pd.api.types.is_float_dtype(df[c])]
    for c in full:
        if df[c].nunique() == len(df):
            return [c]
    wide = sorted(full, key=lambda c: -df[c].nunique())[:8]
    for a, b in combinations(wide, 2):
        if df[a].nunique() * df[b].nunique() >= len(df) and not df.duplicated([a, b]).any():
            return [a, b]
    return []


def spelling_variants(s: pd.Series, most: int = 200) -> list:
    """Groups of values that look like the same thing: other case, spaces or punctuation, or a likely typo."""
    counts = s.dropna().astype(str).value_counts()
    if not 2 <= len(counts) <= most:
        return []
    same = {}
    for v in counts.index:
        key = "".join(ch for ch in v.casefold() if ch.isalnum()) or v
        same.setdefault(key, []).append(v)
    groups = [g for g in same.values() if len(g) > 1]
    # A typo is rare, long enough to recognise, and close to a common value. Numbers differ on purpose.
    keys = [k for k in same if len(k) >= 5 and not any(ch.isdigit() for ch in k)]
    size = {k: sum(counts[v] for v in same[k]) for k in keys}
    for a, b in combinations(keys, 2):
        few, many = sorted((a, b), key=size.get)
        if size[few] <= 0.1 * size[many] and few[0] == many[0] and SequenceMatcher(None, a, b).ratio() >= 0.88:
            groups.append([same[many][0], same[few][0]])
    return groups


def _limit(v: pd.Series) -> tuple | None:
    """(value, side, share) when many rows sit exactly on the lowest or highest value of a varied column."""
    if v.nunique() <= 20:
        return None
    counts = v.value_counts()
    usual = counts.median()
    for value, side in ((v.max(), "highest"), (v.min(), "lowest")):
        if counts[value] >= max(0.03 * len(v), 5 * usual, 10):
            return value, side, counts[value] / len(v)
    return None


def outliers(v: pd.Series) -> tuple[int, int]:
    """(outside 1.5 x the middle half, more than 3 standard deviations from the mean)."""
    q1, q3 = v.quantile([0.25, 0.75])
    reach = 1.5 * (q3 - q1)
    return int(((v < q1 - reach) | (v > q3 + reach)).sum()) if reach else 0, int(((v - v.mean()).abs() > 3 * v.std()).sum())


def check(df: pd.DataFrame) -> pd.DataFrame:
    """One row per finding, most serious first."""
    rows = []
    add = lambda *r: rows.append(dict(zip(COLUMNS, r)))
    n = max(1, len(df))
    for c in df.columns:
        s = df[c]
        v = s.dropna()
        empty = 1 - len(v) / n
        if empty:
            add("Should be fixed" if empty > 0.3 else "Consider", c, "Missing values", f"{len(df) - len(v):,} rows ({empty:.1%})",
                "Find out why they are missing. See “Delete or Impute?” above for advice.")
        if v.nunique() == 1:
            add("Consider", c, "Same value in every row", str(v.iloc[0])[:40], "Gives no information. Leave it out of models.")
            continue
        if len(v) and is_identifier(s, df):
            add("For information", c, "Looks like an ID", f"{v.nunique():,} different values", "Do not average it, and do not use it as a feature.")
            continue
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s):
            v = v.astype(float)
            v = v[np.isfinite(v)]
            if len(v) < 10:
                continue
            if hit := _limit(v):
                add("Consider", c, "Possible censored measurement", f"{hit[2]:.1%} of the rows have the {hit[1]} value, {hit[0]:g}",
                    "May be a limit in the source. True values can lie beyond it.")
            wide, far = outliers(v)
            if v.nunique() > 10 and far:
                add("Consider", c, "Outliers", f"{far:,} more than 3 standard deviations from the mean, {wide:,} outside 1.5 × IQR",
                    "Check whether they are errors or real. Use the median if they are real.")
        else:
            for g in spelling_variants(s)[:5]:
                add("Should be fixed", c, "Inconsistent spelling", " / ".join(map(str, g[:4])), "Merge them if they mean the same.")
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out.sort_values("Severity", key=lambda a: a.map(ORDER), kind="stable").reset_index(drop=True)


TOP = 3                  # values named in a column summary. The rest are added together
FEW = 4                  # up to this many different values are all named, also for numbers
SPREAD = 0.10            # the most common values cover less than this: naming them says little
BINS = 20


def share_text(part: int, whole: int) -> str:
    """A share in whole per cent. Few is not none, and nearly all is not all: <1% and >99%."""
    p = 100 * part / max(whole, 1)
    return "<1%" if 0 < p < 1 else ">99%" if 99 < p < 100 else f"{p:.0f}%"


def _number(v: float) -> str:
    """Thousands separators from 10,000, so that years are still written as years."""
    return f"{v:.6g}" if abs(v) < 1e4 else f"{v:,.2f}".rstrip("0").rstrip(".")


def _histogram(s: pd.Series) -> dict | None:
    """Bins with number of rows, and the lowest and highest value. None when there is nothing to draw."""
    dates = pd.api.types.is_datetime64_any_dtype(s)
    if dates:
        v = (s.dt.tz_localize(None) if s.dt.tz is not None else s).dropna().astype("datetime64[ns]").astype("int64").to_numpy(float)
    else:
        v = pd.to_numeric(s, errors="coerce").to_numpy(float, na_value=np.nan)
        v = v[np.isfinite(v)]
    if not len(v) or v.min() == v.max():
        return None
    try:
        rows, edges = np.histogram(v, bins=BINS)
    except ValueError:                   # the values are too close together, or too far apart, to be split
        return None
    if dates:
        clock = (s.dropna().dt.normalize() != s.dropna()).any()
        def label(x):
            return pd.Timestamp(int(x)).strftime("%Y-%m-%d %H:%M" if clock else "%Y-%m-%d")
        low, high = (pd.Timestamp(x).strftime("%Y-%m-%d %H:%M" if clock else "%Y-%m-%d") for x in (s.min(), s.max()))
    else:
        label, low, high = _number, _number(v.min()), _number(v.max())
    names = [f"{label(a)} to {label(b)}" for a, b in zip(edges, edges[1:])]
    return {"bins": pd.DataFrame({"Bin": range(len(rows)), "Range": names, "Rows": rows}), "min": low, "max": high}


def column_summary(s: pd.Series) -> dict:
    """
    One column at a glance: missing, distinct, and either `bins` with min and max (numbers and dates), or `top` with the
    most common values. `top` is None when the values are so spread out that only the number of them says anything.
    """
    rows, missing, distinct = len(s), int(s.isna().sum()), int(s.nunique())
    out = {"missing": f"{missing:,} ({share_text(missing, rows)})", "distinct": f"{distinct:,} ({share_text(distinct, rows)})",
           "unique": distinct, "bins": None, "top": None}
    kind = pd.api.types
    if distinct > FEW and (kind.is_datetime64_any_dtype(s) or kind.is_numeric_dtype(s) and not kind.is_bool_dtype(s) and not kind.is_complex_dtype(s)):
        if drawn := _histogram(s):
            return {**out, **drawn}
    n = s.value_counts()
    n = n[n > 0]
    if n.empty or distinct > FEW and n.head(TOP).sum() < SPREAD * rows:
        return out
    named = n if distinct <= FEW else n.head(TOP)
    top = pd.DataFrame({"Value": [str(v) if str(v).strip() else "(blank text)" for v in named.index], "Rows": named.to_numpy()})
    if distinct > len(named):
        top.loc[len(top)] = [f"{distinct - len(named):,} other values", int(n.iloc[len(named):].sum())]
    return {**out, "top": top.assign(Share=[share_text(r, rows) for r in top.Rows])}


def categories(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """One row per value in each column: column, value, rows and share of all rows. The most common first, missing values last."""
    parts = []
    for c in columns:
        n = df[c].value_counts()
        n = n[n > 0]                     # category columns also list values that are not in use
        names = [str(v) if str(v).strip() else "(blank text)" for v in n.index]
        parts.append(pd.DataFrame({"Column": str(c), "Value": names, "Rows": n.to_numpy()}))
        if missing := int(df[c].isna().sum()):
            parts.append(pd.DataFrame({"Column": [str(c)], "Value": ["(missing)"], "Rows": [missing]}))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"Column": [], "Value": [], "Rows": []})
    return out.assign(Share=out.Rows / max(len(df), 1))
