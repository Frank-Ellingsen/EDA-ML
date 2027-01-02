"""
Reviews a workbook as a model reviewer would: formulas that break the pattern of their row, numbers typed over formulas, numbers hidden inside formulas,
errors, checks that fail, and inputs nobody uses. It reads the file and changes nothing.
"""
from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass

import pandas as pd

HIGH, MEDIUM, LOW = "High", "Medium", "Low"
KINDS = {      # finding -> (how serious, why it matters)
    "Error in a cell": (HIGH, "Everything that uses the cell is wrong or an error too."),
    "A check fails": (HIGH, "The workbook says itself that something does not add up."),
    "A number typed over a formula": (HIGH, "The cell no longer follows the inputs, and nobody can see it."),
    "A formula that breaks the pattern": (HIGH, "One period is calculated in another way than the others. Often a copy that went wrong."),
    "Link to another file": (MEDIUM, "The number cannot be followed from here, and stops working when the other file moves."),
    "An empty row in a sum": (MEDIUM, "The row has a name and is part of a sum, but has no numbers. Something is not filled in or not built yet."),
    "Link to an empty cell": (MEDIUM, "The row gives 0 because something is not filled in or not built yet."),
    "A number inside a formula": (MEDIUM, "An assumption nobody can see or change. Move it to the inputs."),
    "An input nobody uses": (LOW, "Changing it does nothing. Delete it, or connect it."),
    "A function that hides what it uses": (LOW, "OFFSET and INDIRECT cannot be followed with Excel's arrows, and make the workbook slow."),
    "Hidden sheet": (LOW, "Say what is on it, or show it."),
}
_REF = re.compile(r"(?:(?:'((?:[^']|'')+)'|([A-Za-zÆØÅæøå_][\w.ÆØÅæøå]*))!)?(\$?)([A-Z]{1,3})(\$?)(\d{1,7})(?::(\$?)([A-Z]{1,3})(\$?)(\d{1,7}))?(?![\w(])")
_TEXT = re.compile(r'"(?:[^"]|"")*"')
_NUMBER = re.compile(r"(?<![\w.$:])(\d+(?:\.\d+)?)(%?)(?![\w.(:!])")
_CHECK = re.compile(r"\b(check|control|difference|kontroll|differanse)\b", re.I)
_PLAIN = {0.0, 1.0, 2.0, 12.0, 100.0}
ERRORS = {"#N/A", "#DIV/0!", "#NAME?", "#REF!", "#VALUE!", "#NUM!", "#NULL!", "#SPILL!", "#CALC!"}
FREE = ("EOMONTH", "EDATE", "ROUND", "ROUNDUP", "ROUNDDOWN", "LEFT", "RIGHT", "MID", "INDEX", "VLOOKUP", "XLOOKUP", "HLOOKUP", "MATCH", "XMATCH", "TEXT", "DATE", "CELL", "SEARCH", "FIND", "CHOOSE", "WEEKDAY", "AGGREGATE", "SUBTOTAL", "LARGE", "SMALL", "OFFSET")


@dataclass
class Review:
    findings: pd.DataFrame      # Seriousness, Finding, Sheet, Cells, Row text, What is there
    sheets: pd.DataFrame        # Sheet, Inputs, Formulas, Different formulas, Texts


def _col(letters: str) -> int:
    n = 0
    for c in letters:
        n = n * 26 + ord(c) - 64
    return n


def _letters(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def pattern(formula: str, row: int, column: int) -> str:
    """The formula with every address written as the distance from the cell, so that a formula that is copied along a row stays the same."""
    def far(dr, r, dc, c):
        return ("R" + (r if dr else f"[{int(r) - row}]")) + ("C" + (str(_col(c)) if dc else f"[{_col(c) - column}]"))

    def put(m):
        sheet = m[1] or m[2]
        return (f"{sheet}!" if sheet else "") + far(m[5], m[6], m[3], m[4]) + (":" + far(m[9], m[10], m[7], m[8]) if m[8] else "")
    return re.sub(r"\s+", "", _REF.sub(put, formula))


def _hidden_numbers(formula: str) -> list:
    """Numbers typed inside a formula, without the ones that are only settings of a function, such as the 0 in EOMONTH(A1, 0)."""
    text = _REF.sub("#", _TEXT.sub('""', formula))
    while True:                            # take away the innermost calls to the functions whose numbers are settings
        new = re.sub(rf"\b(?:_xlfn\.)?(?:{'|'.join(FREE)})\((?:[^()]|\([^()]*\))*\)", "#", text)
        if new == text:
            break
        text = new
    return [m[1] + m[2] for m in _NUMBER.finditer(text) if (float(m[1]) not in _PLAIN or m[2]) and not 1900 <= float(m[1]) <= 2100]


def _span(cells: list, row: int) -> str:
    """[10, 11, 12, 15] on row 4 -> J4:L4, O4"""
    out, start = [], cells[0]
    for a, b in zip(cells, [*cells[1:], None]):
        if b != a + 1:
            out.append(f"{_letters(start)}{row}" + (f":{_letters(a)}{row}" if a != start else ""))
            start = b
    return ", ".join(out[:6]) + (" …" if len(out) > 6 else "")


def review(path) -> Review:
    import openpyxl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        made, seen = openpyxl.load_workbook(path), openpyxl.load_workbook(path, data_only=True)
    found, about, used, typed, empty = [], [], [], [], []
    values = {s.title: s for s in seen.worksheets}
    names = {n.casefold(): n for n in values}

    def add(kind, sheet, cells, label, what):
        found.append((KINDS[kind][0], kind, sheet, cells, label[:80], str(what)[:160]))

    def follow(formula, sheet):
        for m in _REF.finditer(_TEXT.sub('""', formula)):
            at = names.get((m[1] or m[2] or sheet).replace("''", "'").casefold())
            if at:
                r1, r2, c1, c2 = int(m[6]), int(m[10] or m[6]), _col(m[4]), _col(m[8] or m[4])
                used.append((at, min(r1, r2), max(r1, r2), min(c1, c2), max(c1, c2)))

    for book_name in getattr(made, "defined_names", {}).values():
        follow(book_name.attr_text or "", "")
    for s in made.worksheets:
        if s.sheet_state != "visible":
            add("Hidden sheet", s.title, "", "", f"{s.max_row} rows")
        shown, count, kinds = values[s.title], Counter(), set()
        for cells in s.iter_rows():
            text, formulas, numbers = "", {}, {}
            for c in cells:
                v = getattr(c.value, "text", c.value)          # an array formula keeps its text here
                if isinstance(v, str) and v.startswith("="):
                    formulas[c.column] = v
                elif isinstance(v, str) and v.strip():
                    count["Texts"] += 1
                    text = text if len(text) > len(v.strip()) or formulas or numbers else v.strip()
                elif isinstance(v, (int, float)) and not isinstance(v, bool) or hasattr(v, "year"):
                    numbers[c.column] = v
            row = cells[0].row
            if not formulas and not numbers:
                if text:
                    empty.append((s.title, row, text))
                continue
            if not text and formulas:                            # the text can be a link to the inputs
                text = next((str(shown.cell(row, c).value) for c in sorted(formulas) if isinstance(shown.cell(row, c).value, str)), "")
            count["Inputs"] += len(numbers)
            count["Formulas"] += len(formulas)
            same = {}
            for c, f in formulas.items():
                same.setdefault(pattern(f, row, c), []).append(c)
                follow(f, s.title)
            kinds |= set(same)
            _row(add, s.title, row, text, formulas, numbers, same, shown, values, names)
            if text and len(numbers) == 1 and not formulas:
                typed.append((s.title, row, next(iter(numbers)), text, next(iter(numbers.values()))))
        about.append((s.title, count["Inputs"], count["Formulas"], len(kinds), count["Texts"]))
    if any(f[2] for f in about):
        for sheet, row, column, text, v in typed:
            if sum(f[1] for f in about if f[0] == sheet) > 0 and not any(a == sheet and r1 <= row <= r2 and c1 <= column <= c2 for a, r1, r2, c1, c2 in used):
                add("An input nobody uses", sheet, f"{_letters(column)}{row}", text, v)
    sums = {(a, r1, r2, c1, c2) for a, r1, r2, c1, c2 in used if 0 < r2 - r1 <= 40 and c1 == c2}
    for sheet, row, text in empty:
        if len(c := sorted({c1 for a, r1, r2, c1, _ in sums if a == sheet and r1 <= row <= r2})) > 1:          # one column is a heading above a list
            add("An empty row in a sum", sheet, _span(c, row), text, "Nothing")
    made.close()
    seen.close()
    t = pd.DataFrame(found, columns=["Seriousness", "Finding", "Sheet", "Cells", "Row", "What is there"])
    rank = {k: i for i, k in enumerate(KINDS)}
    t = t.iloc[t.Finding.map(rank).argsort(kind="stable")].reset_index(drop=True)
    return Review(t, pd.DataFrame(about, columns=["Sheet", "Typed numbers", "Formulas", "Different formulas", "Texts"]))


def _row(add, sheet, row, text, formulas, numbers, same, shown, values, names) -> None:
    if not formulas:
        return
    now = {c: shown.cell(row, c).value for c in formulas}
    broken = [c for c, v in now.items() if isinstance(v, str) and v in ERRORS]
    if broken:
        add("Error in a cell", sheet, _span(broken, row), text, now[broken[0]])
    linked = all(_REF.fullmatch(f[1:].strip()) for f in formulas.values())             # shows a check from another place
    below = [shown.cell(row + 1, c).value for c in formulas]
    solved = all(isinstance(v, (int, float)) and abs(v) <= 0.005 for v in below) and not any(isinstance(shown.cell(row + 1, c).value, str) for c in range(1, min(formulas)))
    if text and _CHECK.search(text) and not linked and not solved:
        off = [c for c, v in now.items() if v is False or isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) > 0.005]
        says = [c for c, v in now.items() if isinstance(v, bool)]
        off = [c for c in off if c in says] if says else off       # a yes or no speaks for the row
        if off:
            add("A check fails", sheet, _span(off, row), text, now[off[0]] if now[off[0]] is not False else "FALSE")
    main = max(same.values(), key=len)
    if len(main) >= 3:
        normal = formulas[main[0]]
        inside = lambda c: min(main) < c < max(main) or c == max(main) + 1
        other = [c for cells in same.values() if cells is not main for c in cells if inside(c) and len(cells) * 2 < len(main)]
        if other and len(other) * 2 < len(main):
            c = sorted(other)
            add("A formula that breaks the pattern", sheet, _span(c, row), text, f"{formulas[c[0]]}  ·  the others: {normal}")
        over = sorted(c for c in numbers if inside(c))
        if over and len(over) * 2 < len(main):
            add("A number typed over a formula", sheet, _span(over, row), text, f"{numbers[over[0]]}  ·  the others: {normal}")
    for cells in same.values():
        f, c = formulas[cells[0]], sorted(cells)
        if re.search(r"\[[^\]]+\.xl\w+\]|\[\d+\]", f):
            add("Link to another file", sheet, _span(c, row), text, f)
        if hidden := _hidden_numbers(f):
            add("A number inside a formula", sheet, _span(c, row), text, f"{', '.join(dict.fromkeys(hidden))} in {f}")
        if re.search(r"\b(OFFSET|INDIRECT)\(", f, re.I):
            add("A function that hides what it uses", sheet, _span(c, row), text, f)
        m = _REF.fullmatch(f[1:].strip())
        if m and not m[8] and len(c) >= 3:
            at = names.get((m[1] or m[2] or sheet).replace("''", "'").casefold())
            if at:
                empty = [k for k in c if (r := _REF.fullmatch(formulas[k][1:].strip())) and values[at][f"{r[4]}{r[6]}"].value is None]
                if len(empty) == len(c):
                    add("Link to an empty cell", sheet, _span(c, row), text, f)
