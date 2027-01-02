"""
Reading a file nobody has seen before: encoding, separator, sheet and header row are worked out from the content.

`layout(path)` says how the file is built, `read(path)` reads it that way. Both take `sheet` and `header` from someone who
knows better. Nothing is left out without being counted in the layout.
"""
from __future__ import annotations

import codecs
import csv
import io
import os
import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from src import infer, sheet_tables

LARGE = 20_000_000    # bytes; a larger file is a table and not a worksheet
SAMPLE = 200          # rows used to work out the layout
SEPARATORS = ",;\t|"
NAMES = {",": "comma", ";": "semicolon", "\t": "tab", "|": "vertical bar"}
FILLED = 0.6          # a header row has names for at least this share of the columns


@dataclass
class Layout:
    header: int = 1                      # row number of the column names, counted from 1. 0: the file has none
    sheet: str | None = None
    sheets: list = field(default_factory=list)
    encoding: str | None = None
    separator: str | None = None
    width: int = 0
    skipped: list = field(default_factory=list)       # line numbers with more fields than there are columns
    chosen: bool = False                 # someone picked the sheet or the header row
    plain: bool = True                   # names on the first line and nothing odd
    tables: list = field(default_factory=list)        # several tables on the sheet, the largest first
    table: int | None = None             # which of them is read. None: the whole sheet
    repeated: int = 0                    # rows that only repeat the column names, as on a printed report
    blank: int = 0                       # empty rows inside a worksheet table
    packed: str | None = None            # the separator, when each row of a worksheet is one cell of text like "a,b,c"

    def notes(self) -> list:
        """What is worth telling about how the file was read. Empty for an ordinary file."""
        out = [f"sheet “{self.sheet}” of {len(self.sheets)}"] if len(self.sheets) > 1 else []
        if self.table is not None:
            out.append(f"table {self.table + 1} of {len(self.tables)} on the sheet, with {self.tables[self.table].label}" if len(self.tables) > 1 else "the table alone, without the notes beside it")
            return out + self._left_out()
        if self.packed:
            out.append(f"text in one column split at each {NAMES[self.packed]}")
        if self.header == 0:
            out.append("no column names in the file, so they are called Column 1, Column 2 and so on")
        elif self.header > 1:
            out.append(f"column names from row {self.header}")
        if self.skipped:
            n = len(self.skipped)
            out.append(f"{n:,} {'line' if n == 1 else 'lines'} with too many fields left out (line {', '.join(map(str, self.skipped[:5]))}{' …' if n > 5 else ''})")
        return out + self._left_out()

    def _left_out(self) -> list:
        return [f"{n:,} {what if n == 1 else many} left out" for n, what, many in ((self.repeated, "row that repeats the column names", "rows that repeat the column names"), (self.blank, "empty row", "empty rows")) if n]


# ---- Rows and headers -------------------------------------------------------
def _empty(v) -> bool:
    return v is None or (isinstance(v, float) and v != v) or v is pd.NaT or not str(v).strip()


def _sort(v) -> str:
    """number, date or text"""
    if isinstance(v, bool):
        return "text"
    if isinstance(v, (int, float)):
        return "number"
    if hasattr(v, "year"):
        return "date"
    t = str(v).strip()
    if infer.parse_numbers(pd.Series([t], dtype=object)) is not None:
        return "number"
    return "date" if infer._DATE_TEXT.match(t.lower()) else "text"


def _number(v) -> float:
    return float(v) if isinstance(v, (int, float)) else float(infer.parse_numbers(pd.Series([str(v)], dtype=object)).iloc[0])


def _has_names(first: list, below: list) -> bool:
    """
    False when the first row is data like the rows below. In doubt it holds the names, as in most files: then a wrong
    guess is seen at once in the column names.
    """
    if len(below) < 3:
        return True
    same, numbers, repeated, texts = 0, [], 0, 0
    for i, name in enumerate(first):
        column = [r[i] for r in below if i < len(r) and not _empty(r[i])]
        if not column or _empty(name):
            continue
        kinds = Counter(map(_sort, column[:50]))
        kind, n = kinds.most_common(1)[0]
        if kind == "text" or n < 0.9 * sum(kinds.values()):
            texts += 1
            repeated += str(name).strip() in {str(v).strip() for v in column}
        elif _sort(name) != kind:
            return True                  # a word above numbers or dates is a name
        else:
            same += 1
            if kind == "number":
                numbers.append((_number(name), [_number(v) for v in column[:50] if _sort(v) == "number"]))
    if not same:
        return not (texts and repeated >= max(2, 0.5 * texts))
    heads = [h for h, _ in numbers]
    if len(heads) >= 2 and len(set(heads)) == len(heads):
        years = all(1900 <= h <= 2100 and h % 1 == 0 for h in heads) and not all(1900 <= v <= 2100 for _, c in numbers for v in c)
        steps = {round(b - a, 9) for a, b in zip(heads, heads[1:])}
        if years or len(heads) >= 3 and steps == {1.0}:
            return True                  # one column per year, or columns numbered 1, 2, 3
    return False


def _filters(rows: list) -> int:
    """
    How many rows to pass over when the sheet starts with filters: a few lines of a name and a value, such as “Country | Canada”, then an
    empty row and the table. A pivot table in Excel is saved like this. 0 when there are none.
    """
    at = [[i for i, v in enumerate(r) if not _empty(v)] for r in rows]
    first = next((i for i, a in enumerate(at) if a), None)
    if first is None:
        return 0
    end = next((i for i in range(first, len(at)) if not at[i]), len(at))
    start = next((i for i in range(end, len(at)) if at[i]), None)
    block = range(first, end)
    if start is None or len(block) > 10 or len(at) - start < 4 or any(a != at[first] for a in at[first:end]) or len(at[first]) != 2 or at[first][1] != at[first][0] + 1:
        return 0
    name, value = at[first]
    if any(_sort(rows[i][name]) != "text" for i in block) or len(block) > 2 and _sort(rows[first][value]) == "text" and all(_sort(rows[i][value]) == "number" for i in block[1:]):
        return 0                         # a small table with its own names
    if len(at[start]) < 2 or any(_sort(rows[start][i]) != "text" for i in at[start]):
        return 0
    return start if any(_sort(r[i]) != "text" for r in rows[start + 1:start + 6] for i in at[start] if i < len(r) and not _empty(r[i])) else 0


def _same(row: list, names: list) -> bool:
    """The row holds the column names once more."""
    cells = [(str(v).strip(), str(n).strip()) for v, n in zip(row, names) if not _empty(v)]
    return len(cells) >= max(2, FILLED * sum(not _empty(n) for n in names)) and all(v == n for v, n in cells)


def _find_header(rows: list) -> int:
    """Row number of the names, counted from 1, or 0 when there are none. Title lines and filters above the table are passed over."""
    if (skip := _filters(rows)) and (found := _find_header(rows[skip:])):
        return skip + found
    filled = [sum(not _empty(v) for v in r) for r in rows]
    some = [n for n in filled if n]
    if not some:
        return 1
    usual = Counter(some[len(some) // 4:]).most_common(1)[0][0]        # the first rows can be titles
    # A table saved with its row numbers has names for all columns but the first
    at = next(i for i, n in enumerate(filled) if n and (n >= FILLED * usual or n == usual - 1 and _empty(rows[i][0])))
    # The names come back after an empty row: the first ones belong to a place for filter criteria above the table
    if filled[at] >= 3:
        at = next((i for i in range(at + 2, min(at + 12, len(rows) - 1)) if not filled[i - 1] and _same(rows[i], rows[at])), at)
    return at + 1 if _has_names(rows[at], [r for r, n in zip(rows[at + 1:], filled[at + 1:]) if n]) else 0


def _first_data(rows: list) -> int:
    """Where the table starts when it has no names."""
    filled = [sum(not _empty(v) for v in r) for r in rows]
    usual = Counter([n for n in filled if n] or [0]).most_common(1)[0][0]
    return next((i for i, n in enumerate(filled) if n and n >= FILLED * usual), 0)


def _named(names: list, width: int) -> list:
    """`width` different names as text. An empty one is called after its position."""
    out, used = [], set()
    for i in range(max(width, len(names))):
        given = names[i] if i < len(names) and not _empty(names[i]) else f"Column {i + 1}"
        base = str(int(given) if isinstance(given, float) and given % 1 == 0 else given).strip()      # the year 2012 and not 2012.0
        name, k = base, 1
        while name in used:
            name, k = f"{base}.{k}", k + 1
        used.add(name)
        out.append(name)
    return out


# ---- CSV --------------------------------------------------------------------
def _encoding(path) -> str:
    with open(path, "rb") as f:
        start = f.read(4096)
    if start.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if len(start) > 3 and start.count(0) > 0.3 * len(start):         # UTF-16 without the mark: every other byte is 0
        return "utf-16-le" if start[1::2].count(0) > start[::2].count(0) else "utf-16-be"
    for name in ("utf-8-sig", "cp1252"):
        decode = codecs.getincrementaldecoder(name)()
        try:
            with open(path, "rb") as f:
                while part := f.read(1 << 20):
                    decode.decode(part)
                decode.decode(b"", True)
            return name
        except UnicodeDecodeError:
            continue
    return "latin1"


def _rows(file, separator, limit=None) -> list:
    out = []
    for r in csv.reader(file, delimiter=separator, skipinitialspace=True):
        out.append(r)
        if limit and len(out) >= limit:
            break
    return out


def _separator(text: str) -> str:
    """The separator that splits most lines into the same, highest number of fields."""
    first = next((line for line in text.splitlines() if line.strip()), "")
    best, most = max(SEPARATORS, key=first.count), 0.0
    for s in SEPARATORS:
        try:
            rows = [r for r in _rows(io.StringIO(text, newline=""), s, SAMPLE) if r]
        except csv.Error:
            continue
        if not rows:
            continue
        width, n = max(Counter(map(len, rows)).items(), key=lambda t: (t[1], t[0]))
        if width == 1:
            continue
        if s == "," and width == 2 and s not in first and all(re.fullmatch(r"[-+]?\d+", v.strip()) for r in rows if len(r) == 2 for v in r):
            best = ";"                   # one column of numbers like 1,5
            continue
        score = (width - 1) * (n / len(rows)) ** 2
        if score > most:
            best, most = s, score
    return best


def _pick(out: Layout, rows: list, table: int | None) -> None:
    """Finds the tables when the sheet has several. `table` is someone's choice, -1 for the whole sheet."""
    import sys
    out.tables = sheet_tables.find(rows, sys.modules[__name__])
    if out.tables and table != -1:
        out.table = table if table is not None and table < len(out.tables) else 0
        out.header, out.plain = out.tables[out.table].header, False
    if out.header:
        part = out.tables[out.table] if out.table is not None else None
        columns = part.columns if part else range(len(rows[out.header - 1]))
        names = _named([rows[out.header - 1][c] for c in columns], len(columns))
        body = rows[part.first:part.last + 1] if part else rows[out.header:]
        likely = [(c, n) for c, n in zip(columns, names)][:3]
        out.repeated = sum(_same([r[c] if c < len(r) else None for c in columns], names) for r in body if any(c < len(r) and str(r[c]).strip() == n for c, n in likely))
        if out.sheet is not None and part is None:
            full = [any(not _empty(v) for v in r) for r in body]
            last = max((i for i, f in enumerate(full) if f), default=-1)
            out.blank = full[:last + 1].count(False)


def _csv_grid(path, plan: Layout) -> list:
    with open(path, encoding=plan.encoding, newline="") as f:
        return _rows(f, plan.separator)


def _csv_layout(path, header, table=None) -> Layout:
    out = Layout(encoding=_encoding(path))
    with open(path, encoding=out.encoding, newline="") as f:
        start = f.read(1 << 18)
    if not start.strip("\ufeff \r\n\t"):
        raise ValueError("The file is empty.")
    if len(start) == 1 << 18:
        start = start[:start.rfind("\n") + 1] or start
    out.separator = _separator(start)
    rows = _rows(io.StringIO(start, newline=""), out.separator, SAMPLE)
    out.header = _find_header(rows) if header is None else min(int(header), len(rows))
    below = rows[out.header:] if out.header else rows[_first_data(rows):]
    names = rows[out.header - 1] if out.header else []
    widths = Counter(max((i for i, v in enumerate(r, 1) if v.strip()), default=0) for r in below if r)
    usual, n = widths.most_common(1)[0] if widths else (0, 0)
    # A few long rows are mistakes. When most rows are longer than the header, it is the header that lacks names
    out.width = max(len(names), usual if not names or n > 0.5 * sum(widths.values()) else 0)
    longer = False
    with open(path, encoding=out.encoding, newline="") as f:
        reader = csv.reader(f, delimiter=out.separator, skipinitialspace=True)
        skip = out.header or _first_data(rows)
        for i, r in enumerate(reader):
            if i >= skip and len(r) > out.width:
                longer = True                              # also when the extra fields are empty: pandas would shift the columns
                if any(v.strip() for v in r[out.width:]):
                    out.skipped.append(reader.line_num)
    first = next((i for i, r in enumerate(rows, 1) if r), 1)
    out.plain = out.header == first and not longer and len(names) == out.width
    if header is None and os.path.getsize(path) < LARGE:
        _pick(out, _csv_grid(path, out), table)
    return out


def _read_csv(path, plan: Layout) -> pd.DataFrame:
    options = {"skipinitialspace": True, "low_memory": False, "float_precision": "round_trip"}
    if plan.table is not None:
        clean = io.StringIO(newline="")
        sheet_tables.cut(_csv_grid(path, plan), plan.tables[plan.table]).to_csv(clean, index=False)
        clean.seek(0)
        return pd.read_csv(clean, **options, skip_blank_lines=False)
    if plan.plain:
        return pd.read_csv(path, sep=plan.separator, encoding=plan.encoding, **options)
    clean = io.StringIO(newline="")
    write = csv.writer(clean)
    with open(path, encoding=plan.encoding, newline="") as f:
        reader = csv.reader(f, delimiter=plan.separator, skipinitialspace=True)
        head = [r for r, _ in zip(reader, range(SAMPLE))]
        write.writerow(_named(head[plan.header - 1] if plan.header else [], plan.width))
        bad = set(plan.skipped)
        f.seek(0)
        reader = csv.reader(f, delimiter=plan.separator, skipinitialspace=True)
        skip = plan.header or _first_data(head)
        for i, r in enumerate(reader):
            if i >= skip and r and reader.line_num not in bad:
                write.writerow((r + [""] * plan.width)[:plan.width])
    clean.seek(0)
    return pd.read_csv(clean, **options, skip_blank_lines=False)


# ---- Excel ------------------------------------------------------------------
def _top(book, sheet) -> list:
    return book.parse(sheet, header=None, nrows=SAMPLE).astype(object).to_numpy().tolist()


def _excel_grid(book, sheet) -> list:
    return book.parse(sheet, header=None).astype(object).to_numpy().tolist()


def _open_sheets(book) -> list:
    """The sheets to choose between: those that can be seen and hold something. Hidden ones are often menus or lists for the macros."""
    names = list(book.sheet_names)
    if len(names) < 2:
        return names
    seen = [s for s in names if getattr(book.book[s], "sheet_state", "visible") == "visible" and any(not _empty(v) for r in _top(book, s) for v in r)]
    return seen or names


def _excel_layout(book, sheet, header, table=None) -> Layout:
    out = Layout(sheets=list(book.sheet_names))
    if sheet in out.sheets:
        out.sheet = sheet
    else:                                # the sheet with most cells that holds a table
        size = {s: (book.book[s].max_row or 0) * (book.book[s].max_column or 0) for s in out.sheets} if len(out.sheets) > 1 else {}
        order = sorted(_open_sheets(book), key=lambda s: -size.get(s, 0))
        out.sheet = next((s for s in order if sum(any(not _empty(v) for v in r) for r in _top(book, s)) > 1), order[0])
    rows = _top(book, out.sheet)
    if not any(not _empty(v) for r in rows for v in r):
        raise ValueError(f"The sheet {out.sheet} is empty.")
    out.header = _find_header(rows) if header is None else min(int(header), len(rows))
    out.width = max(map(len, rows))
    out.plain = out.header == 1
    out.packed = _packed(rows)
    if out.packed:
        out.header = next(i for i, r in enumerate(rows, 1) if any(not _empty(v) for v in r)) if header is None else out.header
        return out
    size = (book.book[out.sheet].max_row or 0) * (book.book[out.sheet].max_column or 0) if hasattr(book.book, "sheetnames") else 0
    if header is None and size <= sheet_tables.MOST_CELLS:
        _pick(out, _excel_grid(book, out.sheet), table)
        if sheet not in out.sheets and len(out.sheets) > 1 and (out.tables or _sparse(_top(book, out.sheet))):        # a worksheet: another sheet may hold more data
            best = max(_open_sheets(book), key=lambda s: _amount(book, s))
            if best != out.sheet:
                return _excel_layout(book, best, None)
    return out


def _sparse(rows: list) -> bool:
    """Mostly empty cells: notes spread over the sheet, and not a table."""
    filled = [[not _empty(v) for v in r] for r in rows]
    used = [i for i in range(max(map(len, filled), default=0)) if any(i < len(r) and r[i] for r in filled)]
    return bool(used) and sum(map(sum, filled)) < 0.3 * len(used) * sum(map(any, filled))


def _amount(book, sheet) -> int:
    """Filled cells in the largest table of a sheet, from the first rows."""
    import sys
    rows = _top(book, sheet)
    if sum(any(not _empty(v) for v in r) for r in rows) < 2:
        return 0
    found = sheet_tables.find(rows, sys.modules[__name__])
    return found[0].cells if found else sum(not _empty(v) for r in rows for v in r)


def _packed(rows: list) -> str | None:
    """The separator when a worksheet holds a CSV file pasted into one column: the same number of fields, three or more, in nearly every row."""
    lines = [[v for v in r if not _empty(v)] for r in rows]
    lines = [r for r in lines if r]
    if len(lines) < 4 or any(len(r) > 1 or not isinstance(r[0], str) for r in lines):
        return None
    text = "\n".join(r[0] for r in lines)
    separator = _separator(text)
    try:
        widths = Counter(map(len, _rows(io.StringIO(text, newline=""), separator)))
    except csv.Error:
        return None
    width, n = widths.most_common(1)[0]
    first = len(next(iter(_rows(io.StringIO(lines[0][0], newline=""), separator)), []))
    return separator if width >= 3 and first == width and n >= 0.9 * sum(widths.values()) else None


def _read_packed(book, plan: Layout) -> pd.DataFrame:
    lines = [str(next(v for v in r if not _empty(v))) for r in _excel_grid(book, plan.sheet)[max(plan.header - 1, 0):] if any(not _empty(v) for v in r)]
    rows = _rows(io.StringIO("\n".join(lines), newline=""), plan.packed)
    names, body = (rows[0], rows[1:]) if plan.header else ([], rows)
    width = max(map(len, rows))          # a longer row gives a column without a name, so that nothing is lost
    clean = io.StringIO(newline="")
    csv.writer(clean).writerows([_named(names, width)] + [r + [""] * (width - len(r)) for r in body])
    clean.seek(0)
    return pd.read_csv(clean, skipinitialspace=True, low_memory=False, float_precision="round_trip", skip_blank_lines=False)


def _read_excel(book, plan: Layout) -> pd.DataFrame:
    if plan.packed:
        return _read_packed(book, plan)
    if plan.table is not None:
        return sheet_tables.cut(_excel_grid(book, plan.sheet), plan.tables[plan.table]).infer_objects()
    if plan.plain:
        return book.parse(plan.sheet)
    rows = _top(book, plan.sheet)
    df = book.parse(plan.sheet, header=None, skiprows=plan.header or _first_data(rows))
    df.columns = _named(rows[plan.header - 1] if plan.header else [], df.shape[1])[:df.shape[1]]
    return df.dropna(axis=1, how="all").infer_objects() if df.columns.str.fullmatch(r"Column \d+").any() and plan.header else df


# ---- Parquet ----------------------------------------------------------------
def _refuse_brotli(path) -> None:
    """
    pyarrow before 26.0.1 can write outside its memory when it unpacks Brotli, so a prepared file could do harm.
    Only the description of the file is read here. It is not compressed.
    """
    import pyarrow
    import pyarrow.parquet as pq
    if tuple(int(n) for n in re.findall(r"\d+", pyarrow.__version__)[:3]) >= (26, 0, 1):
        return
    with pq.ParquetFile(path) as f:
        about = f.metadata
        if any(about.row_group(g).column(c).compression.upper() == "BROTLI" for g in range(about.num_row_groups) for c in range(about.num_columns)):
            raise ValueError("The file is compressed with Brotli, which is not safe to open with this version of pyarrow. Save it with Snappy or Zstandard, or as CSV.")


# ---- All kinds --------------------------------------------------------------
def layout(path, sheet: str | None = None, header: int | None = None, table: int | None = None) -> Layout:
    """How the file is built. `sheet`, `header` (row number, 0 for none) and `table` (-1 for the whole sheet) replace what is worked out."""
    path = str(path)
    kind = os.path.splitext(path)[1].lower()
    if os.path.getsize(path) == 0:
        raise ValueError("The file is empty.")
    if kind == ".csv":
        out = _csv_layout(path, header, table)
    elif kind in (".xlsx", ".xlsm", ".xls"):       # macros are never run, only the cells are read
        with pd.ExcelFile(path) as book:
            out = _excel_layout(book, sheet, header, table)
    elif kind == ".parquet":
        return Layout()
    else:
        raise ValueError(f"Unsupported file format: {kind}")
    out.chosen = sheet is not None or header is not None or table is not None
    return out


def read(path, plan: Layout | None = None) -> pd.DataFrame:
    """The table as it is in the file, with column names as text."""
    path = str(path)
    plan = plan or layout(path)
    if plan.encoding:
        df = _read_csv(path, plan)
    elif plan.sheet is not None:
        with pd.ExcelFile(path) as book:
            df = _read_excel(book, plan)
    else:
        _refuse_brotli(path)
        df = pd.read_parquet(path)
        if any(n is not None for n in df.index.names):       # a column that was saved as the index
            df = df.reset_index(allow_duplicates=True)
    names = [str(c).strip() for c in df.columns]
    df.columns = names if len(set(names)) == len(names) else _named(names, len(names))
    if plan.repeated:
        again = pd.Series(False, index=df.index)
        likely = df.iloc[:, :3].apply(lambda c: c.astype(str).str.strip() == c.name).any(axis=1)
        again[likely] = [_same(list(r), list(df.columns)) for r in df[likely].itertuples(index=False)]
        df = df[~again].reset_index(drop=True).infer_objects()
    if plan.blank:
        df = df[~df.isna().all(axis=1)].reset_index(drop=True).infer_objects()
        for c in df.select_dtypes("float"):          # the gaps had turned whole numbers into decimals
            if df[c].notna().all() and (df[c] % 1 == 0).all() and df[c].abs().max() < 2 ** 53:
                df[c] = df[c].astype("int64")
    return df


def total_row(df: pd.DataFrame) -> bool:
    """True when the last row is the sum of the rows above, so that every total would be counted twice."""
    if len(df) < 4:
        return False
    numbers = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and pd.notna(df[c].iloc[-1])]
    hits = 0
    for c in numbers:
        v = df[c].astype(float)
        last, above = v.iloc[-1], v.iloc[:-1]
        hits += bool(last and (above != 0).sum() >= 2 and abs(above.sum() - last) <= 1e-6 * max(abs(last), above.abs().sum()))
    return hits > 0 and hits >= 0.5 * len(numbers)
