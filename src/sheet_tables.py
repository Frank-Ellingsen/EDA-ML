"""
Several tables on one sheet. A worksheet often has data on the left and notes, results or other tables beside it. Read as one table,
most cells are empty and most columns lack a name. Here each table is found from where the filled cells are.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FULL = 0.7            # a table has at least this share of its cells filled
ALIKE = 0.4           # tables side by side are only joined when the shorter has at least this share of the rows
LEAST = 4             # rows below the names
MOST_CELLS = 3_000_000


@dataclass(frozen=True)
class Table:
    header: int                     # row number of the names, counted from 1. 0: none
    first: int                      # the first and last row with data, counted from 0
    last: int
    columns: tuple                  # positions on the sheet
    names: tuple
    cells: int

    @property
    def label(self) -> str:
        shown = ", ".join(self.names[:3]) + (" …" if len(self.names) > 3 else "")
        return f"{shown} ({self.last - self.first + 1:,} rows)"


def _runs(on) -> list:
    """(first, last) for each stretch of True."""
    edge = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
    return [(a, b - 1) for a, b in zip(edge[::2], edge[1::2])]


def _filled(v) -> bool:
    return v is not None and v == v and (not isinstance(v, str) or not v.isspace() and v != "")


def _number(v, tools) -> bool:
    """A number or a date. The reader looks closer at text that has a digit in it."""
    return not isinstance(v, (str, bool)) or isinstance(v, str) and any(c.isdigit() for c in v) and tools._sort(v) != "text"


def _labels(rows: list) -> bool:
    """A list of figures with their names in front, such as “Mean: 80.2”, is a result and not data."""
    words = [str(r[0]).strip() for r in rows if r and isinstance(r[0], str) and r[0].strip()]
    return bool(words) and sum(w.endswith(":") for w in words) >= 0.5 * len(rows)


def find(rows: list, tools) -> list:
    """The tables on the sheet, the largest first. Empty when the sheet holds one ordinary table. `tools` is the reader, for names and headers."""
    width = max(map(len, rows), default=0)
    if width < 3 or len(rows) < LEAST + 1 or width * len(rows) > MOST_CELLS:
        return []
    grid = [list(r) + [None] * (width - len(r)) for r in rows]
    on = np.array([[_filled(v) for v in r] for r in grid])
    head = tools._find_header(rows[:tools.SAMPLE])
    body = on[head:] if head else on
    used = body.any(axis=0)
    inner = _runs(used)
    if len(inner) < 2:
        return []
    share = body[body.any(axis=1)][:, used].mean()
    unnamed = head and (used & ~on[head - 1]).any()
    names = [str(v).strip() for v in grid[head - 1] if _filled(v)] if head else []
    repeated = len(names) > len(set(names))              # the same name twice: two tables beside each other
    if share >= FULL and not unnamed and not repeated:
        return []
    parts = []
    for left, right in _runs(on[1:].any(axis=0)):
        block = on[:, left:right + 1]
        for top, bottom in _runs(block.any(axis=1)):
            if t := _table(grid, on, top, bottom, left, right, tools):
                parts.append(t)
    if not parts:
        return []
    out = sorted(_joined(parts, grid), key=lambda t: -t.cells)
    best = out[0]
    if len(out) == 1 and len(best.columns) == used.sum() and best.header == head:
        return []                            # one table that only lacks a name or two
    inside = on[best.first:best.last + 1][:, list(best.columns)].mean()
    return out if inside >= min(0.95, share + 0.1) or share < FULL else []


def _table(grid, on, top, bottom, left, right, tools) -> Table | None:
    here = [r[left:right + 1] for r in grid[top:bottom + 1]]
    at = tools._find_header(here[:tools.SAMPLE])
    first = top + (at or 0)
    data = on[first:bottom + 1, left:right + 1]
    if len(data) < LEAST or data.mean() < FULL or _labels(here[at:]):
        return None
    keep = [left + i for i in np.flatnonzero(data.any(axis=0))]
    if len(keep) < 2:
        some = [grid[r][keep[0]] for r in range(first, min(bottom + 1, first + 20)) if on[r, keep[0]]]
        if sum(_number(v, tools) for v in some) < 0.8 * len(some):
            return None                      # one column of text is a note
    names = tuple(tools._named([int(v) if isinstance(v, float) and v == v and v % 1 == 0 else v for v in (grid[top + at - 1][c] for c in keep)] if at else [], len(keep)))
    return Table(top + at if at else 0, first, bottom, tuple(keep), names, int(data.sum()))


def _joined(parts: list, grid) -> list:
    """Tables side by side with their names on the same row are one table, unless a name comes back with other values."""
    out = []
    for t in parts:
        for i, o in enumerate(out):
            if not t.header or o.header != t.header or o.first != t.first:
                continue
            if min(t.last, o.last) - t.first + 1 < ALIKE * (max(t.last, o.last) - t.first + 1):
                continue
            same = [c for c, n in zip(t.columns, t.names) if n in o.names]
            twin = {n: c for c, n in zip(o.columns, o.names)}
            last = max(t.last, o.last)
            if same and (t.last != o.last or any(grid[r][c] != grid[r][twin[n]] for c, n in zip(t.columns, t.names) if c in same for r in range(t.first, last + 1))):
                continue
            new = [(c, n) for c, n in zip(t.columns, t.names) if c not in same]
            out[i] = Table(t.header, t.first, last, o.columns + tuple(c for c, _ in new), o.names + tuple(n for _, n in new), o.cells + t.cells)
            break
        else:
            out.append(t)
    return out


def cut(rows: list, t: Table) -> pd.DataFrame:
    """The table alone, without rows where everything is empty."""
    d = pd.DataFrame([[r[c] if c < len(r) else None for c in t.columns] for r in rows[t.first:t.last + 1]], columns=list(t.names), dtype=object)
    empty = d.isna() | d.map(lambda v: isinstance(v, str) and not v.strip())
    return d[~empty.all(axis=1)].reset_index(drop=True)
