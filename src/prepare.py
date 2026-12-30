"""
The best data type for each column, and small categories gathered under one name.

"Best" is what the column means, not what takes the least memory: numbers are not squeezed into small types, because
sums and products can then overflow or lose decimals without any warning. A change that would lose a value is refused.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import infer
from src.model_pipeline import _as_text

CATEGORY, TEXT, WHOLE, DECIMAL, DATE, YESNO = "Category", "Text", "Whole number", "Decimal number", "Date", "Yes/no"
KINDS = [CATEGORY, TEXT, WHOLE, DECIMAL, DATE, YESNO]
BOOL = {"true": True, "yes": True, "y": True, "ja": True, "1": True, "false": False, "no": False, "n": False, "nei": False, "0": False}
MOST = 5_000          # different values in a category column
MISSING_NAME = "Other"


def kind(s: pd.Series) -> str:
    """The type the column has now."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        return CATEGORY
    if pd.api.types.is_bool_dtype(s):
        return YESNO
    if pd.api.types.is_datetime64_any_dtype(s):
        return DATE
    if pd.api.types.is_integer_dtype(s):
        return WHOLE
    return DECIMAL if pd.api.types.is_numeric_dtype(s) else TEXT


def best(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: the type now, the best type, and why."""
    rows = []
    for c in df.columns:
        s, now = df[c], kind(df[c])
        v = s.dropna()
        to, why = now, "Fits the values."
        if v.empty:
            why = "The column is empty."
        elif now == TEXT:
            n, words = v.nunique(), set(v.astype(str).str.casefold().unique()) if v.nunique() <= 2 else set()
            if words == {"true", "false"} and s.notna().all():
                to, why = YESNO, "Only true and false."
            elif n <= 0.5 * len(v) and n <= MOST and len(v) >= 10:
                to, why = CATEGORY, f"{n:,} different {'value is' if n == 1 else 'values are'} repeated over {len(v):,} rows."
            else:
                why = "Most values are different, so there is nothing to group by."
        elif now == DECIMAL:
            x = v.astype(float)
            if np.isfinite(x).all() and (x % 1 == 0).all() and x.abs().max() < 2 ** 53:
                if s.notna().all():
                    to, why = WHOLE, "No value has decimals."
                else:
                    why = "Whole numbers, but some are missing. Decimal keeps the empty fields empty."
            else:
                why = "Has decimals. Kept at full precision, so sums are right."
        elif now == WHOLE and not infer.is_year(s) and v.nunique() > 2 and infer.is_identifier(s, df):
            why = "Looks like an ID or a code. Choose Text if it should never be added up."
        rows.append((c, now, to, why))
    return pd.DataFrame(rows, columns=["Column", "Now", "Best", "Why"])


def convert(s: pd.Series, to: str) -> pd.Series:
    """The column as another type. Raises ValueError, in plain words, when a value would be lost."""
    if kind(s) == to:
        return s
    plain = s.astype(object) if isinstance(s.dtype, pd.CategoricalDtype) else s
    if to in (TEXT, CATEGORY):
        out = plain if plain.dtype == object else plain.astype(object).map(_as_text)
        out = out.astype(object).where(s.notna(), None if out.isna().all() else np.nan)
        return out.astype("category") if to == CATEGORY else out
    if to == YESNO:
        if s.isna().any():
            raise ValueError("Some values are missing, and a yes/no column cannot be empty. Use Category instead.")
        out = plain.map(_as_text).astype(str).str.casefold().map(BOOL)
    elif to == DATE:
        if pd.api.types.is_numeric_dtype(plain) and not infer.date_columns(plain.to_frame()):
            raise ValueError("The numbers do not look like dates.")
        out = infer.parse_dates(plain)
    else:
        if pd.api.types.is_datetime64_any_dtype(plain):
            raise ValueError("Dates cannot be read as numbers.")
        out = infer.parse_numbers(plain) if plain.dtype == object else plain
        if out is None:
            raise ValueError("Some values are not numbers.")
        out = pd.to_numeric(out).astype(float) if to == DECIMAL or pd.api.types.is_float_dtype(out) else out
        if to == WHOLE:
            if out.isna().any():
                raise ValueError("Some values are missing, and a whole-number column cannot be empty. Use Decimal number instead.")
            if (out % 1 != 0).any() or not np.isfinite(out.astype(float)).all():
                raise ValueError("Some values have decimals, which would be lost.")
            out = out.astype("int64")
    lost = out.isna() & s.notna()
    if lost.any():
        raise ValueError(f"{int(lost.sum()):,} values cannot be read as {to.lower()}, for example “{str(s[lost].iloc[0])[:40]}”.")
    return out.astype(bool) if to == YESNO else out


def rare(s: pd.Series, share: float) -> list:
    """Values with a smaller share of the rows than `share`, the most common first."""
    n = s.astype(object).value_counts(dropna=False)
    return [str(v) for v, k in n.items() if pd.notna(v) and k / max(len(s), 1) < share]


def group(s: pd.Series, values, name: str) -> pd.Series:
    """The column with `values` replaced by `name`. Missing values stay missing."""
    plain = s.astype(object)
    out = plain.where(~plain.astype(str).isin(set(values)) | s.isna(), name)
    return out.astype("category") if isinstance(s.dtype, pd.CategoricalDtype) else out


def apply(df: pd.DataFrame, use_best: bool = True, types: tuple = (), groups: tuple = ()) -> pd.DataFrame:
    """
    A new table with the types and groups in place; `df` is not changed.
    types: (column, type). groups: (column, values, name), carried out in order. Choices that no longer fit the file are skipped.
    """
    out = df.copy(deep=False)
    want = {r.Column: r.Best for r in best(df).itertuples()} if use_best else {}
    want.update({c: t for c, t in types if c in df.columns})
    for c, t in want.items():
        try:
            out[c] = convert(df[c], t)
        except (ValueError, TypeError, OverflowError):
            continue
    for c, values, name in groups:
        if c in out.columns and kind(out[c]) in (CATEGORY, TEXT):
            out[c] = group(out[c], values, name)
    return out
