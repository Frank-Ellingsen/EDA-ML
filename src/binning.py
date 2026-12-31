"""Continuous numbers gathered in a few intervals. No value falls outside: the first and last interval are open where needed."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

WIDTH, ROWS, NATURAL, OWN = "Equal width", "Equal number of rows", "Natural breaks", "My own limits"
WAYS = [ROWS, WIDTH, NATURAL, OWN]
MOST = 20
NAMES = {2: ["Low", "High"], 3: ["Low", "Medium", "High"], 4: ["Low", "Medium low", "Medium high", "High"], 5: ["Very low", "Low", "Medium", "High", "Very high"]}


def columns(df: pd.DataFrame) -> list:
    """Number columns with enough different values to gather."""
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and df[c].nunique() > 2]


def _values(s: pd.Series) -> np.ndarray:
    v = pd.to_numeric(s).astype(float).to_numpy(dtype=float, na_value=np.nan)
    return v[np.isfinite(v)]


def suggest(s: pd.Series) -> str:
    """Equal width when the values are spread evenly, equal rows when a few large ones would leave the rest in one interval."""
    return ROWS if len(v := _values(s)) and abs(pd.Series(v).skew()) > 1 else WIDTH


def limits_from_text(text: str) -> tuple:
    """“10, 20,5; 30” -> numbers. Semicolon or line break separates when a comma is used as the decimal mark."""
    parts = re.split(r"[;\n]" if re.search(r"[;\n]", text) else r",\s*|\s+", text.strip())
    try:
        found = sorted({float(re.sub(r"\s", "", p).replace(",", ".")) for p in parts if p.strip()})
    except ValueError:
        raise ValueError("The limits must be numbers, such as 10, 20, 30.") from None
    if not found or not all(map(math.isfinite, found)):
        raise ValueError("Write at least one limit, such as 10, 20, 30.")
    if len(found) >= MOST:
        raise ValueError(f"Use fewer than {MOST} limits.")
    return tuple(found)


def names_from_text(text: str) -> tuple:
    return tuple(p.strip() for p in re.split(r"[;,\n]", text) if p.strip())


def _breaks(v: np.ndarray, n: int) -> list:
    """Limits in the gaps between the groups the numbers form by themselves."""
    from sklearn.cluster import KMeans
    values, count = np.unique(v, return_counts=True)
    if len(values) > 5_000:
        values = np.unique(np.quantile(v, np.linspace(0, 1, 5_000)))
        count = np.histogram(v, [*values, np.inf])[0]
    group = KMeans(min(n, len(values)), random_state=42, n_init=10).fit_predict(values.reshape(-1, 1), sample_weight=count)
    turn = np.flatnonzero(np.diff(group))
    return list((values[turn] + values[turn + 1]) / 2)


def limits(s: pd.Series, way: str, n: int = 4, own: tuple = ()) -> list:
    """The inner limits. A value on a limit belongs to the interval above it. Fewer than n - 1 when values repeat a lot."""
    v = _values(s)
    if len(np.unique(v)) < 2:
        raise ValueError("The column needs at least two different numbers.")
    if way == OWN:
        return list(own)
    low, high = v.min(), v.max()
    inner = {WIDTH: lambda: np.linspace(low, high, n + 1)[1:-1], ROWS: lambda: np.quantile(v, np.linspace(0, 1, n + 1)[1:-1]), NATURAL: lambda: _breaks(v, n)}[way]()
    if (v % 1 == 0).all():                 # for whole numbers, 2.4 and 3 are the same limit
        inner = np.ceil(inner)
    else:                                  # the limit that is shown is the limit that is used
        digits = max(0, 2 - math.floor(math.log10((high - low) / n)))
        inner = np.round(inner, min(digits, 12))
    return [float(x) for x in np.unique(inner) if low < x <= high]


def _text(x: float) -> str:
    return f"{x:,.10g}" if abs(x) < 1e10 else f"{x:.6g}"


def ranges(s: pd.Series, inner: list) -> list:
    """The intervals in words, the lowest first."""
    v = _values(s)
    if not inner:
        return [f"{_text(v.min())} – {_text(v.max())}"]
    whole = (v % 1 == 0).all() and all(x % 1 == 0 for x in inner)
    below = f"Under {_text(inner[0])}"
    middle = [(_text(a) if whole and b - a == 1 else f"{_text(a)} – {_text(b - 1)}") if whole else f"{_text(a)} – {_text(b)}" for a, b in zip(inner, inner[1:])]
    return [below, *middle, f"{_text(inner[-1])} and over"]


def cut(s: pd.Series, way: str, n: int = 4, own: tuple = (), names: tuple = ()) -> pd.Series:
    """The column as an ordered category. Missing values stay missing. Raises ValueError, in plain words, when it cannot be done."""
    inner = limits(s, way, n, own)
    labels = ranges(s, inner)
    if names:
        if len(names) != len(labels):
            raise ValueError(f"There are {len(labels)} intervals and {len(names)} names. Write one name for each, the lowest first.")
        if len(set(names)) != len(names):
            raise ValueError("Each interval needs a name of its own.")
        labels = list(names)
    v = pd.to_numeric(s).astype(float).to_numpy(dtype=float, na_value=np.nan)
    code = np.where(np.isnan(v), -1, np.searchsorted(np.asarray(inner, float), v, side="right"))
    return pd.Series(pd.Categorical.from_codes(code, labels, ordered=True), index=s.index)


def apply(df: pd.DataFrame, bins: tuple) -> pd.DataFrame:
    """A new table with a column for each (column, way, n, own limits, names, name of the new column). Those that no longer fit are left out."""
    out = df.copy(deep=False)
    for column, way, n, own, names, new in bins:
        if column in df.columns and new not in out.columns and pd.api.types.is_numeric_dtype(df[column]):
            try:
                out[new] = cut(df[column], way, n, own, names)
            except ValueError:
                continue
    return out
