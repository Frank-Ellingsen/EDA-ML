"""Turns a table around: one row per value in some columns, one column per value in others, and the numbers combined."""
from __future__ import annotations

import pandas as pd

from src import infer
from src.model_pipeline import _as_text

SUM, MEAN, MEDIAN, MIN, MAX, COUNT, DISTINCT, SPREAD, FIRST, LAST = (
    "Sum", "Average", "Median", "Minimum", "Maximum", "Count", "Count distinct", "Standard deviation", "First", "Last")
WAYS = {SUM: lambda g: g.sum(min_count=1), MEAN: lambda g: g.mean(), MEDIAN: lambda g: g.median(), MIN: lambda g: g.min(), MAX: lambda g: g.max(),
        COUNT: lambda g: g.count(), DISTINCT: lambda g: g.nunique(), SPREAD: lambda g: g.std(), FIRST: lambda g: g.first(), LAST: lambda g: g.last()}
ANY_TYPE = (COUNT, DISTINCT, FIRST, LAST)          # the rest need numbers, and minimum and maximum also take dates
PERIODS = {"Each date": None, "Week": "W", "Month": "M", "Quarter": "Q", "Year": "Y"}
EMPTY, TOTAL = "(empty)", "Total"
MOST_COLUMNS = 300


def _number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)


def _date(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def allowed(s: pd.Series, how: str) -> bool:
    return how in ANY_TYPE or _number(s) or (_date(s) and how in (MIN, MAX))


def suggest(df: pd.DataFrame) -> dict:
    """A pivot that is likely to be useful, from the values. Everything can be changed."""
    numbers = infer.measures(df)
    n = {c: df[c].nunique() for c in df.columns if c not in numbers and not _date(df[c])}
    repeated = [c for c in n if 2 <= n[c] <= max(2, 0.5 * len(df))]
    columns = min((c for c in repeated if n[c] <= 30), key=n.get, default=None) if len(repeated) > 1 or infer.date_columns(df) else None
    rows = max((c for c in repeated if c != columns), key=n.get, default=None) or next(
        (c for c in [*infer.date_columns(df), *df.columns] if c != columns), None)
    values = [c for c in numbers if c not in (rows, columns)][:1]
    return {"rows": [rows] if rows is not None else [], "columns": [columns] if columns is not None else [], "values": values,
            "how": [suggest_way(df, values[0]) if values else COUNT], "period": "Month", "zero": False}


def suggest_way(df: pd.DataFrame, value) -> str:
    """Average for rates and shares, last for running totals, otherwise the sum."""
    if dates := infer.date_columns(df):
        return {"sum": SUM, "mean": MEAN, "last": LAST}[infer.measure_kind(df, dates[0], value).how]
    v = df[value].dropna()
    share = _number(v) and len(v) and v.between(0, 1).all() and v.nunique() > 10
    return MEAN if share or infer._RATE_HINT.search(infer._name(value)) else SUM


def _key(s: pd.Series, period: str | None) -> pd.Series:
    """The values to group by. Dates become the first day of their period."""
    if _date(s) and PERIODS.get(period):
        s = s.dt.to_period(PERIODS[period]).dt.start_time
    return s.astype(object) if isinstance(s.dtype, pd.CategoricalDtype) else s


def _title(v, period: str | None) -> str:
    if pd.isna(v):
        return EMPTY
    if isinstance(v, pd.Timestamp) and PERIODS.get(period):
        return {"W": f"{v:%G-W%V}", "M": f"{v:%Y-%m}", "Q": f"{v.year}-Q{v.quarter}", "Y": f"{v.year}"}[PERIODS[period]]
    return _as_text(v)


def cells(df: pd.DataFrame, rows, columns, period=None) -> tuple[int, int]:
    """(most source rows in one cell, number of cells with something in them)"""
    n = pd.DataFrame({i: _key(df[c], period).to_numpy() for i, c in enumerate([*rows, *columns])}).groupby(list(range(len(rows) + len(columns))), dropna=False).size()
    return (int(n.max()), len(n)) if len(n) else (0, 0)


def pivot(df: pd.DataFrame, rows, columns=(), values=(), how=(SUM,), period: str | None = None, zero: bool = False, totals: bool = False) -> pd.DataFrame:
    """
    One row per value in `rows`, one column per value in `columns`, and `values` combined by each way in `how`. Without
    `values` the rows are counted. Rows with an empty key are kept as a group of their own, so nothing is left out unseen.
    `zero` puts 0 in the empty cells. `totals` adds a row and a column worked out from the source rows, so the
    total of an average is the average of all rows. Raises ValueError, in plain words, when the choices do not fit.
    """
    rows, columns, values, how = list(rows), list(columns), list(values), list(how)
    if gone := [c for c in [*rows, *columns, *values] if c not in df.columns]:
        raise ValueError(f"These columns are not in the table any more: {', '.join(map(str, gone))}.")
    if not rows:
        raise ValueError("Choose at least one column for the rows.")
    if both := [c for c in rows if c in columns]:
        raise ValueError(f"{', '.join(map(str, both))} cannot be both rows and columns.")
    if not how:
        raise ValueError("Choose at least one aggregation.")
    if df.empty:
        raise ValueError("The table has no rows.")
    for h in how if values else []:
        if wrong := [str(c) for c in values if not allowed(df[c], h)]:
            raise ValueError(f"{h} needs numbers, and {', '.join(wrong)} {'does' if len(wrong) == 1 else 'do'} not have them. Use Count, Count distinct, First or Last.")
    across = df[columns].apply(_key, period=period).drop_duplicates() if columns else None
    wide = (len(across) if columns else 1) * max(1, len(values)) * (len(how) if values else 1)
    if wide > MOST_COLUMNS:
        raise ValueError(f"This would give {wide:,} columns, and the limit is {MOST_COLUMNS}. Use a column with fewer different values, or swap rows and columns.")

    r, c = [f"r{i}" for i in range(len(rows))], [f"c{i}" for i in range(len(columns))]
    work = pd.DataFrame({k: _key(df[x], period).to_numpy() for k, x in zip([*r, *c], [*rows, *columns])})
    for i, x in enumerate(values):
        s = df[x].astype(object) if isinstance(df[x].dtype, pd.CategoricalDtype) else df[x]
        work[f"v{i}"] = (s.astype(float) if pd.api.types.is_bool_dtype(s) and s.notna().all() else s).to_numpy()
    if not values:
        work["v0"], values, how = 1, [None], [COUNT]
    parts = [(f"v{i}", x, h) for i, x in enumerate(values) for h in how]
    name = lambda x, h: "Rows" if x is None else str(x) if len(how) == 1 else f"{x} · {h}"

    def combine(by) -> pd.DataFrame:
        g = work.groupby(by, dropna=False, sort=True)
        return pd.concat([WAYS[h](g[v]) for v, _, h in parts], axis=1, keys=range(len(parts)))

    counts = {i for i, (_, _, h) in enumerate(parts) if h in (COUNT, DISTINCT)}
    fill = lambda s, i: s.fillna(0).astype("int64") if i in counts else s.fillna(0) if zero and _number(s) else s
    found = combine([*r, *c] if len(r) + len(c) > 1 else r[0])
    index = combine(r if len(r) > 1 else r[0])
    out, titles = [], []
    if columns:
        flat = found.reset_index()
        spots = pd.Series(pd.MultiIndex.from_frame(flat[c]).factorize()[0]) if len(c) > 1 else pd.Series(pd.factorize(flat[c[0]], use_na_sentinel=False)[0])
        keys = flat[c].loc[~spots.duplicated()].set_axis(spots[~spots.duplicated()])
        order = keys.sort_values(c, key=lambda s: s if s.map(type).nunique() <= 1 or _number(s) or _date(s) else s.map(lambda v: "\uffff" if pd.isna(v) else _as_text(v))).index
        where = index.index.get_indexer(pd.MultiIndex.from_frame(flat[r]) if len(r) > 1 else pd.Index(flat[r[0]]))
        for i, (_, x, h) in enumerate(parts):
            for k in order:
                here = (spots == k).to_numpy()
                s = pd.Series(flat.loc[here, i].to_numpy(), index=where[here]).reindex(range(len(index)))
                out.append(fill(s, i))
                titles.append(" · ".join([*([name(x, h)] if len(parts) > 1 else []), *(_title(v, period) for v in keys.loc[k])]))
    if totals and columns or not columns:
        for i, (_, x, h) in enumerate(parts):
            out.append(fill(index[i].reset_index(drop=True), i))
            titles.append((f"{TOTAL} · {name(x, h)}" if len(parts) > 1 else TOTAL) if columns else name(x, h))
    left = index.index.to_frame(index=False)
    left.columns = list(map(str, rows))
    used, unique = set(left.columns), []
    for t in titles:                       # a category can be named like a column
        new, n = t, 1
        while new in used:
            n += 1
            new = f"{t} ({n})"
        used.add(new)
        unique.append(new)
    table = pd.concat([left, pd.concat(out, axis=1).set_axis(unique, axis=1)], axis=1)
    return _with_total(table, work, parts, c, len(rows), order if columns else None, keys if columns else None, fill) if totals else table


def _with_total(table, work, parts, c, n_rows, order, keys, fill):
    """The table with a last row for all rows, worked out from the source rows."""
    def one(d):
        return [WAYS[h](d.assign(all=0).groupby("all")[v]).iloc[0] if len(d) else None for v, _, h in parts]
    whole, last = one(work), []
    if order is not None:
        per = {k: one(work[_same(work, c, keys.loc[k])]) for k in order}
        last = [per[k][i] for i in range(len(parts)) for k in order]
    last += whole
    top = table.copy()
    for col in top.columns[:n_rows]:
        top[col] = [_title(v, "Each date") if not pd.isna(v) else EMPTY for v in top[col]]
    row = pd.DataFrame([[TOTAL, *[""] * (n_rows - 1), *last]], columns=top.columns)
    return pd.concat([top, row.astype({k: top[k].dtype for k in top.columns[n_rows:] if _number(top[k]) and row[k].notna().all() and top[k].dtype.kind != "O"})], ignore_index=True)


def _same(work, c, key):
    here = pd.Series(True, index=work.index)
    for k, v in zip(c, key):
        here &= work[k].isna() if pd.isna(v) else work[k] == v
    return here
