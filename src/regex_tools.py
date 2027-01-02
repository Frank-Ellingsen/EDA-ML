"""
Regex tools: test a pattern, clean text in several steps, and pull out the parts you need. Everything runs on this machine.

The `regex` library is used instead of `re`, since it can stop a pattern that would run for ever on a long text.
"""
from __future__ import annotations

import html
import io
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import regex

ROOT = Path(__file__).resolve().parents[1]
SECONDS, MOST_BYTES, SHOWN, MOST_MATCHES = 5, 50_000_000, 20_000, 200_000
TEXT_TYPES, TABLE_TYPES = ("txt", "log", "md", "json", "xml", "html", "htm", "sql", "py", "pdf"), ("csv", "tsv", "xlsx", "xlsm", "parquet")
REPLACE, EXTRACT, KEEP, DROP = "Replace", "Keep only the matches", "Keep lines with a match", "Remove lines with a match"
KINDS = {REPLACE: "Every match is replaced. Leave the new text empty to remove it", EXTRACT: "The text becomes one line per match", KEEP: "Lines without a match are removed", DROP: "Lines with a match are removed"}
FLAGS = {"Ignore case": regex.IGNORECASE, "^ and $ on every line": regex.MULTILINE, ". also matches line breaks": regex.DOTALL}

# name -> (pattern, new text when it is used for cleaning, what it does)
LIBRARY = {
    "Email address": (r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", "", "name@example.com"),
    "Phone number (Norway)": (r"(?<![\d.,])(?:(?:\+|00)47[ ]?)?(?:[2-9]\d(?:[ ]?\d{2}){3}|[489]\d{2}[ ]?\d{2}[ ]?\d{3})(?![\d.,]?\d)", "", "+47 22 33 44 55, 912 34 567"),
    "Organisation number (Norway)": (r"(?<!\d)[89]\d{2}[ ]?\d{3}[ ]?\d{3}(?!\d)", "", "Nine digits that start with 8 or 9. The check digit is not tested"),
    "Date, day first": (r"(?<!\d)(?P<day>0?[1-9]|[12]\d|3[01])[./-](?P<month>0?[1-9]|1[0-2])[./-](?P<year>\d{4}|\d{2})(?!\d)", "", "31.12.2026, 1/2/26"),
    "Date, year first": (r"(?<!\d)(?P<year>\d{4})-(?P<month>0[1-9]|1[0-2])-(?P<day>0[1-9]|[12]\d|3[01])(?!\d)", "", "2026-12-31"),
    "Amount (1 234,50)": (r"(?<![\d.,])[-−]?\d{1,3}(?:[ \u00a0\u202f.]\d{3})+(?:,\d{1,2})?(?![\d])|(?<![\d.,])[-−]?\d+,\d{1,2}(?!\d)", "", "Norwegian format, with or without decimals"),
    "Amount (1,234.50)": (r"(?<![\d.,])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?(?!\d)|(?<![\d.,])[-−]?\d+\.\d{1,2}(?![\d.])", "", "English format, with or without decimals"),
    "Percent": (r"[-−+]?\d+(?:[.,]\d+)?\s?%", "", "12,5 %, 7%"),
    "Web address": (r"https?://[^\s<>\"']+[^\s<>\"'.,;:!?)\]]", "", "Starts with http or https"),
    "Hashtag": (r"(?<!\w)#\w+", "", "#budget"),
    "HTML tags": (r"<!--.*?-->|</?[A-Za-z][^<>]*>", "", "<b>, </p>, <!-- note -->"),
    "Repeated spaces": (r"[ \t\u00a0\u202f]{2,}", " ", "Two or more spaces or tabs become one space"),
    "Spaces at the start and end of lines": (r"(?m)^[ \t\u00a0]+|[ \t\u00a0]+$", "", "Trims every line"),
    "Empty lines": (r"(?m)^[ \t]*(?:\r?\n)", "", "Removes lines with nothing in them"),
    "Word split at the end of a line": (r"(?<=\p{Ll})-\r?\n(?=\p{Ll})", "", "Joins words that a PDF has split with a hyphen"),
    "Signs that are not printed": (r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]", "", "Control signs and invisible spaces"),
    "Repeated words": (r"\b(\w+)(?:\s+\1\b)+", r"\1", "“the the” becomes “the”"),
    "Text in quotes": (r"[\"“\u00ab]([^\"”\u00bb\n]+)[\"”\u00bb]", "", "The text is group 1"),
}


@dataclass(frozen=True)
class Step:
    kind: str
    pattern: str
    new: str = ""
    flags: tuple = ()

    def says(self) -> str:
        return f"{self.kind}: {self.pattern}" + (f" → {self.new or '(nothing)'}" if self.kind == REPLACE else "")


# ---- Patterns ---------------------------------------------------------------
def compiled(pattern: str, flags: tuple = ()):
    """The pattern, or a ValueError that says where it is wrong."""
    if not pattern:
        raise ValueError("Write a pattern first.")
    try:
        return regex.compile(pattern, sum(FLAGS[f] for f in flags))
    except regex.error as e:
        at = f" at sign {e.pos + 1}: “{pattern[:e.pos]}👉{pattern[e.pos:]}”" if getattr(e, "pos", None) is not None else ""
        raise ValueError(f"The pattern is not valid: {e.msg}{at}") from e


def _slow() -> ValueError:
    return ValueError(f"The pattern used more than {SECONDS} seconds and was stopped. This often comes from a repeat inside a repeat, such as (a+)+. Make it more exact.")


def find(text: str, pattern: str, flags: tuple = (), most: int = MOST_MATCHES) -> list:
    p, out = compiled(pattern, flags), []
    try:
        for m in p.finditer(text, timeout=SECONDS):
            out.append(m)
            if len(out) >= most:
                break
    except TimeoutError as e:
        raise _slow() from e
    return out


def group_names(pattern: str, flags: tuple = ()) -> list:
    """A name for every group: its own, or its number."""
    p = compiled(pattern, flags)
    own = {i: n for n, i in p.groupindex.items()}
    return [own.get(i, f"Group {i}") for i in range(1, p.groups + 1)]


def as_table(text: str, pattern: str, flags: tuple = (), source: str | None = None) -> pd.DataFrame:
    """One row per match: line, the match, and one column per group."""
    heads, rows, line, at = group_names(pattern, flags), [], 1, 0
    for m in find(text, pattern, flags):
        line += text.count("\n", at, m.start())
        at = m.start()
        rows.append([line, m[0], *m.groups()])
    used, names = {"line", "match", "source"}, []
    for h in heads:
        names.append(h if h.casefold() not in used else f"{h} (group)")
    out = pd.DataFrame(rows, columns=["Line", "Match", *names])
    if source is not None:
        out.insert(0, "Source", source)
    return out


def marked(text: str, found: list, most: int = SHOWN) -> str:
    """HTML with the matches marked. The text itself is always escaped."""
    out, at = [], 0
    for i, m in enumerate(found):
        if m.start() >= most:
            break
        if m.end() == m.start():
            continue
        end = min(m.end(), most)
        out += [html.escape(text[at:m.start()]), f'<mark style="background:{("#FFE08A", "#A8DADC")[i % 2]};color:#111;border-radius:3px">{html.escape(text[m.start():end])}</mark>']
        at = end
    out.append(html.escape(text[at:most]) + (" …" if len(text) > most else ""))
    return f'<div style="white-space:pre-wrap;word-break:break-word;font-family:monospace;max-height:420px;overflow-y:auto;border:1px solid #8884;border-radius:6px;padding:10px">{"".join(out)}</div>'


# ---- The explanation --------------------------------------------------------
_CLASS = {"d": "a digit", "D": "anything but a digit", "w": "a letter, digit or _", "W": "anything but a letter, digit or _", "s": "a space, tab or line break", "S": "anything but a space", "b": "the edge of a word", "B": "not the edge of a word",
          "n": "a line break", "t": "a tab", "r": "a carriage return", "A": "the start of the text", "Z": "the end of the text"}
_OPEN = [(r"\(\?P?<(?![=!])(\w+)>", "start of the group “{0}”, which is kept"), (r"\(\?:", "start of a group that is not kept"), (r"\(\?=", "only if this comes next:"), (r"\(\?!", "only if this does not come next:"), (r"\(\?<=", "only if this comes before:"),
         (r"\(\?<!", "only if this does not come before:"), (r"\(\?([a-zA-Z]+)\)", "setting: {0}"), (r"\(\?[^)]*", "a special group"), (r"\(", "start of group {n}, which is kept"), (r"\)", "end of the group")]
_MORE = [(r"\*", "zero or more times"), (r"\+", "one or more times"), (r"\?", "may be left out"), (r"\{(\d+)\}", "exactly {0} times"), (r"\{(\d+),\}", "{0} times or more"), (r"\{(\d+),(\d+)\}", "{0} to {1} times"), (r"\{,(\d+)\}", "at most {0} times")]


def explain(pattern: str) -> list:
    """(part, what it means) for each part of the pattern, in plain words."""
    compiled(pattern)
    out, i, n = [], 0, 0
    while i < len(pattern):
        rest = pattern[i:]
        if m := regex.match(r"\[\^?\]?(?:\\.|\[:\w+:\]|[^\]\\])*\]", rest):
            inside = m[0][2:-1] if m[0].startswith("[^") else m[0][1:-1]
            said = f"one sign that is {'not ' if m[0].startswith('[^') else ''}one of: {inside}"
        elif m := regex.match(r"\\[pP]\{\^?\w+(?:=\w+)?\}", rest):
            said = f"a sign of the kind {m[0][3:-1]}" if m[0][1] == "p" else f"a sign that is not of the kind {m[0][3:-1]}"
        elif m := regex.match(r"\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4})", rest):
            said = f"the sign with code {m[0][2:]}"
        elif m := regex.match(r"\\([1-9]\d?)", rest):
            said = f"the same text as in group {m[1]}"
        elif m := regex.match(r"\\(.)", rest, regex.DOTALL):
            said = _CLASS.get(m[1], f"the sign “{m[1]}”")
        elif rest[0] == "(":
            p, text = next((p, t) for p, t in _OPEN if regex.match(p, rest))
            m = regex.match(p, rest)
            kept = m[0] == "(" or "which is kept" in text
            n += kept
            said = text.format(*m.groups(), n=n) if "{" in text else text
        elif rest[0] == ")":
            m, said = regex.match(r"\)", rest), "end of the group"
        elif out and (hit := next(((p, t) for p, t in reversed(_MORE) if regex.match(p, rest)), None)):
            m = regex.match(hit[0] + r"[?+]?", rest)
            said = "the part before: " + hit[1].format(*m.groups()) + (", but as few as possible" if len(m[0]) > 1 and m[0][-1] == "?" else ", and never gives back" if len(m[0]) > 1 and m[0][-1] == "+" else "")
        elif m := regex.match(r"[.^$|]", rest):
            said = {".": "any sign except a line break", "^": "the start", "$": "the end", "|": "or"}[m[0]]
        else:
            m = regex.match(r"[^\\\[\](){}.^$|*+?]+(?![*+?{])|.", rest, regex.DOTALL)
            said = f"the text “{m[0]}”" if m[0].strip() else "a space" if m[0] == " " else "spaces"
        out.append((m[0], said))
        i += m.end()
    return out


# ---- Cleaning ---------------------------------------------------------------
def clean(text: str, steps: list) -> tuple[str, list]:
    """(the new text, how many matches each step had)."""
    counts = []
    for s in steps:
        p = compiled(s.pattern, s.flags)
        try:
            if s.kind == REPLACE:
                try:
                    text, n = p.subn(s.new, text, timeout=SECONDS)
                except (regex.error, IndexError) as e:
                    raise ValueError(f"The new text “{s.new}” is not valid: {e}. Use \\1 or \\g<name> for a group that is in the pattern.") from e
            elif s.kind == EXTRACT:
                got = [m[0] for m in p.finditer(text, timeout=SECONDS)]
                text, n = "\n".join(got), len(got)
            else:
                lines = text.splitlines(keepends=True)
                hit = [bool(p.search(x.rstrip("\r\n"), timeout=SECONDS)) for x in lines]
                text, n = "".join(x for x, h in zip(lines, hit) if h == (s.kind == KEEP)), sum(hit)
        except TimeoutError as e:
            raise _slow() from e
        counts.append(n)
    return text, counts


def clean_table(df: pd.DataFrame, columns: list, steps: list) -> tuple[pd.DataFrame, list]:
    """Cleans the cells in `columns`. Empty cells stay empty. Steps that keep or remove lines work on the rows of the table."""
    out, counts = df.copy(), [0] * len(steps)
    for i, s in enumerate(steps):
        if s.kind in (KEEP, DROP):
            p = compiled(s.pattern, s.flags)
            try:
                hit = out[columns].apply(lambda c: c.map(lambda v: not _empty(v) and bool(p.search(str(v), timeout=SECONDS)))).any(axis=1).astype(bool)
            except TimeoutError as e:
                raise _slow() from e
            counts[i], out = int(hit.sum()), out[hit if s.kind == KEEP else ~hit]
            continue
        for c in columns:
            done = {v: clean(str(v), [s]) for v in out[c].dropna().unique()}
            counts[i] += int(sum(done[v][1][0] for v in out[c].dropna()))
            touched = {v: t for v, (t, n) in done.items() if n[0] or s.kind == EXTRACT}
            if touched:                       # a column where nothing is found keeps its type
                out[c] = out[c].map(lambda v: v if _empty(v) else touched.get(v, v)).astype(object)
    return out, counts


def _empty(v) -> bool:
    return v is None or (not isinstance(v, (list, tuple, dict, set)) and bool(pd.isna(v)))


def columns_from(df: pd.DataFrame, column: str, pattern: str, flags: tuple = ()) -> pd.DataFrame:
    """The table with new columns from the first match in each cell: one per group, or the whole match when there are none."""
    heads, p = group_names(pattern, flags), compiled(pattern, flags)

    def first(v):
        m = None if _empty(v) else p.search(str(v), timeout=SECONDS)
        return [None] * max(1, len(heads)) if m is None else list(m.groups()) if heads else [m[0]]
    try:
        got = [first(v) for v in df[column]]
    except TimeoutError as e:
        raise _slow() from e
    out, taken = df.copy(), {str(c).casefold() for c in df.columns}
    for i, h in enumerate(heads or ["match"]):
        name, k = f"{column} {h}", 2
        while name.casefold() in taken:
            name, k = f"{column} {h} ({k})", k + 1
        taken.add(name.casefold())
        out[name] = pd.Series([g[i] for g in got], index=df.index, dtype=object)
    return out


# ---- Files ------------------------------------------------------------------
def text_of(name: str, data: bytes) -> str:
    """The text in a file. Norwegian letters are right also in old files."""
    if len(data) > MOST_BYTES:
        raise ValueError(f"{name} is larger than {MOST_BYTES // 1_000_000} MB. Split it first.")
    if name.lower().endswith(".pdf"):
        import pypdfium2

        from src.docview import PDFIUM
        with PDFIUM:
            try:
                pdf = pypdfium2.PdfDocument(data)
            except pypdfium2.PdfiumError as e:
                raise ValueError(f"{name} could not be read as a PDF. It may be damaged or locked with a password.") from e
            try:
                text = "\n".join(pdf[i].get_textpage().get_text_bounded() for i in range(len(pdf))).replace("\r\n", "\n")
            finally:
                pdf.close()
        if not text.strip():
            raise ValueError(f"{name} has no text. It is probably scanned pictures, which need OCR first.")
        return text
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def excel(df: pd.DataFrame) -> bytes:
    out = io.BytesIO()
    safe = df.copy()
    for c in safe.columns:
        if isinstance(safe[c].dtype, pd.DatetimeTZDtype):
            safe[c] = safe[c].dt.tz_localize(None)
    with pd.ExcelWriter(out, engine="xlsxwriter", engine_kwargs={"options": {"strings_to_formulas": False, "strings_to_urls": False}}) as w:
        safe.to_excel(w, index=False, sheet_name="Data")
    return out.getvalue()


# ---- Your own patterns ------------------------------------------------------
def _store() -> Path:
    return Path(os.environ.get("EDA_ML_HOME") or ROOT / "mlops") / "regex_patterns.json"


def saved() -> dict:
    """name -> list of steps."""
    try:
        raw = json.loads(_store().read_text(encoding="utf-8"))
        return {n: [Step(s["kind"], s["pattern"], s.get("new", ""), tuple(f for f in s.get("flags", ()) if f in FLAGS)) for s in steps if s["kind"] in KINDS] for n, steps in raw.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def save(name: str, steps: list) -> None:
    name = name.strip()
    if not name:
        raise ValueError("Give the recipe a name.")
    everything = {**saved(), name: steps}
    _write(everything)


def remove(name: str) -> None:
    _write({n: s for n, s in saved().items() if n != name})


def _write(everything: dict) -> None:
    path = _store()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps({n: [asdict(s) for s in steps] for n, steps in everything.items()}, ensure_ascii=False, indent=2), encoding="utf-8")
    part.replace(path)
