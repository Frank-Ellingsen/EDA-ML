"""
Several files, sheets or database tables made into one model: equal tables are stacked, relationships are found from the
values, and the tables are joined around one fact table without changing its number of rows.
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src import infer
from src.data_pipeline import clean_frame, read_and_clean
from src.quality import row_key

SOURCE = "Source file"
TYPES = ("csv", "xlsx", "xlsm", "parquet", "db", "sqlite")


# ---------------------------------------------------------------- reading

def _header(raw: pd.DataFrame) -> pd.DataFrame:
    """Uses the first full row of labels as header, so titles and blank rows above a table are skipped."""
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    if raw.empty:
        return raw
    filled = raw.notna().sum(axis=1)
    top = raw.head(25)
    good = [i for i in top.index if filled[i] >= max(1, 0.8 * filled.median()) and top.loc[i].dropna().map(lambda v: isinstance(v, str)).mean() >= 0.5
            and top.loc[i].dropna().is_unique]
    if not good:
        return raw.set_axis([f"Column {i + 1}" for i in range(raw.shape[1])], axis=1).reset_index(drop=True)
    names = [str(v).strip() if pd.notna(v) else f"Column {i + 1}" for i, v in enumerate(raw.loc[good[0]])]
    out = raw.loc[raw.index > good[0]].set_axis(names, axis=1)
    return out.dropna(axis=1, how="all").infer_objects().reset_index(drop=True)


def _as_date(name) -> pd.Timestamp | None:
    """The date in a column name like 2026-07-06, Jul 2026, Wk 06-Jul-26 or 2024."""
    if isinstance(name, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(name)
    text = re.sub(r"^[^\W\d]+\.?\s+(?=\d+\D)", "", str(name).strip())        # Wk 06-Jul-26
    text = re.sub(r"[^\W\d]+", lambda m: infer._NORWEGIAN.get(m[0].lower(), m[0]), text)
    if re.fullmatch(r"(19|20)\d\d", text):
        return pd.Timestamp(int(text), 1, 1)
    if not re.search(r"\d", text) or re.fullmatch(r"[\d.,]+", text):
        return None
    for form in ("%d-%b-%y", "%d-%b-%Y", "%d %b %Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%b %Y", "%b-%y", "%B %Y", "%d.%m.%Y", "%m/%d/%Y", "%Y-%m", "%Y/%m"):
        try:
            return pd.to_datetime(text, format=form)
        except ValueError:
            continue
    return None


def unpivot(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Turns one column per period into one row per period. Returns the table and how many columns were turned."""
    dates = {c: d for c in df.columns if (d := _as_date(c)) is not None and pd.api.types.is_numeric_dtype(df[c])}
    if len(dates) < 3 or len(dates) < 0.5 * df.shape[1]:
        return df, 0
    keep = [c for c in df.columns if c not in dates]
    out = df.melt(keep, list(dates), "Period", "Value").dropna(subset=["Value"])
    out["Period"] = pd.to_datetime(out.Period.map(dates))
    return out.reset_index(drop=True), len(dates)


def _table_name(text: str, used) -> str:
    name = re.sub(r"\W+", "_", text).strip("_") or "table"
    name = f"t_{name}" if name[0].isdigit() else name
    out, i = name, 2
    while out.casefold() in {u.casefold() for u in used}:
        out, i = f"{name}_{i}", i + 1
    return out


def read_tables(paths: list) -> tuple[dict, list]:
    """({name: table}, notes). Every sheet in a workbook and every table in a SQLite file becomes a table."""
    tables, notes = {}, []
    for path in map(Path, paths):
        ext, found = path.suffix.lower(), {}
        try:
            if ext in (".xlsx", ".xlsm"):
                sheets = pd.read_excel(path, sheet_name=None, header=None)
                for sheet, raw in sheets.items():
                    found[path.stem if len(sheets) == 1 else sheet] = clean_frame(_header(raw))
            elif ext in (".db", ".sqlite"):
                with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
                    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
                        quoted = t.replace('"', '""')
                        found[t] = clean_frame(pd.read_sql_query(f'SELECT * FROM "{quoted}"', con))
            else:
                found[path.stem] = read_and_clean(path)
        except Exception as e:
            notes.append(f"{path.name} could not be read: {e}")
            continue
        for name, df in found.items():
            if df.empty or not df.shape[1]:
                notes.append(f"{name} is empty and left out.")
                continue
            df.columns = [str(c) for c in df.columns]
            if not df.columns.is_unique:
                seen: dict = {}
                df.columns = [c if (seen.__setitem__(c, seen.get(c, 0) + 1) or seen[c] == 1) else f"{c}_{seen[c]}" for c in df.columns]
            df, turned = unpivot(df)
            key = _table_name(name, tables)
            if turned:
                notes.append(f"{key}: {turned} period columns were turned into rows (Period and Value).")
            tables[key] = df
    return tables, notes


def _common_name(names: list, used) -> str:
    """AdventureWorks_Sales_Data_2020 and ..._2021 -> AdventureWorks_Sales_Data."""
    parts = [n.split("_") for n in names]
    same = [p for p in parts[0] if all(p in q for q in parts[1:]) and not re.fullmatch(r"\d+", p)]
    return _table_name("_".join(same) or names[0], used)


def stack(tables: dict) -> tuple[dict, list]:
    """Tables with the same columns become one, with a column that tells which file each row came from."""
    groups: dict = {}
    for name, df in tables.items():
        groups.setdefault(frozenset(re.sub(r"[\W_]+", "", c).casefold() for c in df.columns), []).append(name)
    out, notes = {}, []
    for names in groups.values():
        if len(names) == 1:
            out[names[0]] = tables[names[0]]
            continue
        first = tables[names[0]]
        plain = lambda c: re.sub(r"[\W_]+", "", c).casefold()
        order = {plain(c): c for c in first.columns}
        parts = [tables[n].rename(columns=lambda c: order[plain(c)])[list(first.columns)].assign(**{SOURCE: n}) for n in names]
        kinds = {c: {p[c].dtype.kind in "iufb" for p in parts if p[c].notna().any()} for c in first.columns}
        for c in (c for c, k in kinds.items() if len(k) > 1):           # a code that is a number in one file and text in another
            parts = [p.assign(**{c: p[c].astype("string").astype(object)}) for p in parts]
        name = _common_name(names, out)
        out[name] = pd.concat(parts, ignore_index=True)
        notes.append(f"{len(names)} tables with the same columns were stacked in {name} ({len(out[name]):,} rows).")
    return out, notes


# ---------------------------------------------------------------- relationships

@dataclass(frozen=True)
class Link:
    """Many rows in `table` point to one row in `to`."""
    table: str
    column: str
    to: str
    key: str
    missing: float = 0.0        # share of the rows whose value is not in the key
    sure: bool = True           # names agree as well as values
    active: bool = True

    @property
    def text(self) -> str:
        return f"{self.table}.{self.column} → {self.to}.{self.key}"


_GENERIC = {"id", "key", "no", "nr", "num", "number", "code", "kode", "nbr", "pk", "fk", "sk", "lookup", "dim", "fact", "nummer", "date", "dato"}


def _words(text: str) -> frozenset:
    text = re.sub(r"(?<=[a-zæøå])(?=[A-ZÆØÅ])", "_", str(text)).lower()
    words = {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.split(r"[\W_]+", text) if w}
    return frozenset(words - _GENERIC)


def _likeness(column, key, table) -> float:
    a, b = _words(column), _words(key) or _words(table)
    if not a or not b:
        return 0.0
    both = len(a & b)
    return 0.6 * both / min(len(a), len(b)) + 0.4 * both / len(a | b)


def _comparable(s: pd.Series) -> pd.Series | None:
    """Values as dates without time, numbers or text, so the same key matches across tables. None for amounts."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.tz_localize(None).dt.normalize() if s.dt.tz is not None else s.dt.normalize()
    if pd.api.types.is_bool_dtype(s):
        return None
    if pd.api.types.is_numeric_dtype(s):
        v = s.dropna()
        return s.astype(float) if len(v) and np.isfinite(v).all() and (v % 1 == 0).all() else None
    return s.astype("string").str.strip().astype(object)


def _kind(s: pd.Series) -> str:
    return "date" if pd.api.types.is_datetime64_any_dtype(s) else "number" if pd.api.types.is_numeric_dtype(s) else "text"


def relationships(tables: dict) -> list:
    """
    Links from a column to the unique key of another table. Values decide: nearly all must exist in the key. Many keys are
    just 1, 2, 3 ..., so the names or the share of the key in use decides between several that fit.
    """
    ready = {t: {c: v for c in df.columns if (v := _comparable(df[c])) is not None} for t, df in tables.items()}
    keys = {t: {c: set(v) for c, v in cols.items() if len(v) > 1 and v.notna().all() and v.is_unique} for t, cols in ready.items()}
    found = []
    for t, cols in ready.items():
        for c, v in cols.items():
            values = v.dropna()
            distinct = set(values.unique())
            if not distinct:
                continue
            options = []
            for d, dim in keys.items():
                if d == t:
                    continue
                for k, known in dim.items():
                    if _kind(v) != _kind(ready[d][k]):
                        continue
                    hit = len(distinct & known)
                    inside, cover, like = hit / len(distinct), hit / len(known), _likeness(c, k, d)
                    named = like >= 0.6 and inside >= 0.5
                    dates = _kind(v) == "date" and inside >= 0.95 and len(distinct) > 5
                    by_values = inside >= 0.95 and cover >= 0.5 and len(known) >= 10 and c not in keys[t] and _kind(v) != "date"
                    if named or by_values or (dates and c not in keys[t]):
                        missing = float((~values.isin(known)).mean())
                        options.append((like + inside + 0.5 * cover - (10 * missing if dates else 0), Link(t, c, d, k, missing, named or dates)))
            if options:
                found.append(max(options, key=lambda o: o[0]))
    found.sort(key=lambda o: -o[0])
    out, pairs = [], set()
    for _, link in found:
        if (link.to, link.table) in pairs and any(o.table == link.to and o.to == link.table for o in out):
            continue                                    # the same link seen from the other side
        if not link.sure and (link.table, link.to) in pairs:
            continue                                    # a guess next to a link that is certain
        out.append(replace(link, active=(link.table, link.to) not in pairs))
        pairs.add((link.table, link.to))
    return out


def repair_keys(tables: dict) -> tuple[dict, list]:
    """
    Lookups whose key is spoiled by a handful of rows (a footer from the export, a blank, a repeat) lose those rows.
    Only when another table points to that key by name and values, and always with a note about what went.
    """
    out, notes = dict(tables), []
    for t, df in tables.items():
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_float_dtype(s) and (s.dropna() % 1 != 0).any():
                continue
            if s.dtype == object and pd.to_numeric(s.head(50), errors="coerce").notna().mean() > 0.9:
                numbers = pd.to_numeric(s, errors="coerce")
                s = numbers if numbers.notna().mean() >= 0.99 else s
            good = s.notna() & ~s.duplicated()
            if good.all() or good.mean() < 0.99 or (~good).sum() > 20:
                continue
            known = set(_comparable(s[good]).unique()) if _comparable(s[good]) is not None else set()
            users = [o for o, other in tables.items() if o != t for k in other.columns
                     if _likeness(k, c, t) >= 0.6 and _kind(other[k]) == _kind(s) and (v := _comparable(other[k])) is not None
                     and len(v) > len(df) * 0.5 and v.dropna().isin(known).mean() >= 0.95]
            if not users:
                continue
            gone = df.loc[~good, c].drop_duplicates().astype(str).head(3).tolist()
            out[t] = df[good].assign(**{c: s[good].astype("int64") if pd.api.types.is_numeric_dtype(s) else s[good]}).reset_index(drop=True)
            notes.append(f"{t}: {(~good).sum()} rows without a valid or unique {c} were left out of the lookup ({', '.join(gone)}).")
            break
    return out, notes


def build(tables: dict) -> tuple[dict, list, list]:
    """Stacks, repairs and links the tables. Returns (tables, links, notes)."""
    tables, notes = stack(tables)
    tables, more = repair_keys(tables)
    return tables, relationships(tables), notes + more


def main_table(tables: dict, links: list) -> str:
    """The table with the events: it points to others, nothing points to it, and it is the longest of those."""
    points, pointed = {k.table for k in links}, {k.to for k in links}
    best = [t for t in tables if t in points and t not in pointed] or [t for t in tables if t not in pointed] or list(tables)
    return max(best, key=lambda t: len(tables[t]))


def overview(tables: dict, links: list) -> pd.DataFrame:
    points, pointed = {k.table for k in links}, {k.to for k in links}
    rows = []
    for t, df in tables.items():
        role = "Fact (events)" if t in points and t not in pointed else "Dimension (lookup)" if t in pointed else "Not connected"
        key = row_key(df)
        rows.append({"Table": t, "Role": role, "Rows": len(df), "Columns": df.shape[1], "One row is unique by": " + ".join(key) or "Found no key"})
    return pd.DataFrame(rows)


def join(tables: dict, links: list, start: str) -> tuple[pd.DataFrame, list]:
    """Everything known about each row in `start`, including lookups of lookups. The number of rows never changes."""
    out, notes = tables[start].reset_index(drop=True).copy(), []
    where = {(start, c): c for c in out.columns}
    done, queue = {start}, [start]
    while queue:
        t = queue.pop(0)
        for link in (k for k in links if k.active and k.table == t and k.to not in done):
            dim, column = tables[link.to], where.get((t, link.column))
            if column is None:
                continue
            key = _comparable(dim[link.key])
            if key is None or not key.is_unique:
                notes.append(f"{link.text} is not used: the key is not unique, so rows would have been counted several times.")
                continue
            at = pd.Index(key).get_indexer(_comparable(out[column]) if _comparable(out[column]) is not None else out[column])
            new = {}
            for c in dim.columns:
                if c == link.key:
                    where[(link.to, c)] = column
                    continue
                name = c if c not in out.columns and c not in new else f"{c} ({link.to})"
                where[(link.to, c)] = name
                new[name] = dim[c].take(np.where(at < 0, 0, at)).reset_index(drop=True).where(pd.Series(at >= 0))
            if new:
                out = pd.concat([out, pd.DataFrame(new)], axis=1)
            if (at < 0).any():
                notes.append(f"{(at < 0).sum():,} rows ({(at < 0).mean():.1%}) in {t} has {link.column} that do not exist in {link.to}. They are kept with empty fields.")
            done.add(link.to)
            queue.append(link.to)
    return out, notes


# ---------------------------------------------------------------- amounts

_PRICE, _COST = re.compile(r"price|pris|sats|rate"), re.compile(r"cost|kost|cogs|innkj")


def amount_parts(df: pd.DataFrame) -> dict:
    """Columns to multiply when the rows hold a quantity but no amount: quantity, price and cost. None where nothing fits."""
    nums = [c for c in infer.measures(df) if df[c].nunique() > 1 and not infer.is_identifier(df[c], df)]
    v = {c: df[c].dropna() for c in nums}
    counts = [c for c in nums if (v[c] % 1 == 0).all() and v[c].min() >= 0 and v[c].median() <= 1000 and not _words(c) & {"line", "linje"}]
    quantity = next((c for c in counts if re.search(r"quant|qty|antall|units|volum|stk|pcs|pieces", c.lower())), None)
    named = lambda hint, skip=None: next((c for c in nums if hint.search(c.lower()) and c not in (quantity, skip) and v[c].min() >= 0), None)
    price = named(_PRICE)
    return {"options": nums, "quantity": quantity, "price": price, "cost": named(_COST, price)}


# ---------------------------------------------------------------- Power BI

def dax(tables: dict, links: list, start: str, date: str | None, quantity=None, price=None, cost=None, value=None) -> str:
    """Measures for the same model in Power BI: base measures, year to date, last year and rolling mean."""
    def ref(column):
        for t in [start, *[k.to for k in links]]:
            if column in tables[t].columns:
                return t, f"'{t}'[{column}]"
        return None, None

    def total(a, b):
        (t1, x), (t2, y) = ref(a), ref(b)
        wrap = lambda t, r: r if t == start else f"RELATED ( {r} )"
        return f"SUMX ( '{start}', {wrap(t1, x)} * {wrap(t2, y)} )"
    base = "Revenue" if quantity and price else f"Sum {value}" if value else "Number of rows"
    out = [f"-- Measures for {start}. Paste them into Power BI one by one, or use them in TMDL."]
    add = lambda name, body, form: out.append(f"{name} =\n{body}\n-- Format: {form}")
    add(base, total(quantity, price) if quantity and price else f"SUM ( {ref(value)[1]} )" if value else f"COUNTROWS ( '{start}' )", "#,0")
    if quantity:
        add("Units sold", f"SUM ( {ref(quantity)[1]} )", "#,0")
    if quantity and cost:
        add("Cost", total(quantity, cost), "#,0")
        if price:
            add("Margin", f"[{base}] - [Cost]", "#,0")
            add("Margin %", f"DIVIDE ( [Margin], [{base}] )", "0.0%")
    if date:
        day = f"'{start}'[{date}]"
        out.insert(1, "DimDate =\nVAR FirstDay = MINX ( ALL ( '%s' ), %s )\nVAR LastDay = MAXX ( ALL ( '%s' ), %s )\nRETURN\n    ADDCOLUMNS (\n        CALENDAR ( DATE ( YEAR ( FirstDay ), 1, 1 ), DATE ( YEAR ( LastDay ), 12, 31 ) ),\n        \"Year\", YEAR ( [Date] ),\n        \"Month no\", MONTH ( [Date] ),\n        \"Month\", FORMAT ( [Date], \"mmm\" ),\n        \"Quarter\", \"Q\" & QUARTER ( [Date] )\n    )\n-- Mark as date table, and connect DimDate[Date] (1) to %s (*)" % (start, day, start, day, day))
        add(f"{base} year to date", f"TOTALYTD ( [{base}], 'DimDate'[Date] )", "#,0")
        add(f"{base} last year", f"CALCULATE ( [{base}], SAMEPERIODLASTYEAR ( 'DimDate'[Date] ) )", "#,0")
        add(f"{base} change", f"VAR ThisYear = [{base}]\nVAR LastYear = [{base} last year]\nRETURN\n    IF ( NOT ISBLANK ( LastYear ), ThisYear - LastYear )", "+#,0;-#,0;0")
        add(f"{base} change %", f"DIVIDE ( [{base} change], [{base} last year] )", "+0.0%;-0.0%;0.0%")
        add(f"{base} mean last 3 months", f"DIVIDE (\n    CALCULATE ( [{base}], DATESINPERIOD ( 'DimDate'[Date], MAX ( 'DimDate'[Date] ), -3, MONTH ) ),\n    3\n)", "#,0")
    used = [f"--   {k.text}{'' if k.active else '  (inactive, use USERELATIONSHIP)'}" for k in links]
    if used:
        out.insert(1, "-- Relationships (many to one, single filter direction):\n" + "\n".join(used))
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------- SQL over the model

def sql_examples(tables: dict, links: list, start: str, value: str | None, date: str | None) -> dict:
    """Ready queries with the real names: join and sum, running total, best per group, repeats."""
    q = lambda n: '"' + str(n).replace('"', '""') + '"'
    num = f"SUM(f.{q(value)})" if value else "COUNT(*)"
    out = {"The first rows": f"SELECT * FROM {q(start)} LIMIT 20"}
    link = next((k for k in links if k.active and k.table == start and _kind(tables[k.to][k.key]) != "date"), None)
    label = None
    if link:
        dim = tables[link.to]
        label = next((c for c in dim if _kind(dim[c]) == "text" and 1 < dim[c].nunique() <= 50), None) or next((c for c in dim if c != link.key), link.key)
        out["Join a lookup and sum"] = (f"SELECT d.{q(label)}, {num} AS total, COUNT(*) AS row_count\nFROM {q(start)} f\nLEFT JOIN {q(link.to)} d ON f.{q(link.column)} = d.{q(link.key)}\n"
                                                f"GROUP BY 1 ORDER BY total DESC")
    if date:
        out["Sum per month, running total and change"] = (
            f"WITH m AS (\n  SELECT date_trunc('month', f.{q(date)}) AS month, {num} AS total\n  FROM {q(start)} f GROUP BY 1\n)\nSELECT month, total,\n"
            f"  SUM(total) OVER (PARTITION BY year(month) ORDER BY month) AS year_to_date,\n  total - LAG(total, 12) OVER (ORDER BY month) AS change_from_last_year\nFROM m ORDER BY month")
        if link:
            out["The three largest per month"] = (
                f"SELECT date_trunc('month', f.{q(date)}) AS month, d.{q(label)}, {num} AS total\nFROM {q(start)} f\nLEFT JOIN {q(link.to)} d ON f.{q(link.column)} = d.{q(link.key)}\n"
                f"GROUP BY 1, 2\nQUALIFY ROW_NUMBER() OVER (PARTITION BY month ORDER BY total DESC) <= 3\nORDER BY month, total DESC")
    cols = ", ".join(q(c) for c in list(tables[start].columns)[:12])
    out["Identical rows"] = f"SELECT {cols}, COUNT(*) AS times\nFROM {q(start)}\nGROUP BY ALL HAVING COUNT(*) > 1\nORDER BY times DESC"
    return out
