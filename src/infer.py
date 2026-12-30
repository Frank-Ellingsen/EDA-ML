"""
What the columns in an unknown dataset are, worked out from the values.

Column names are only used to break a tie, when the values fit more than one reading. Every choice comes with a reason
that the app shows, and the user can change it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_NUMBERS = 15        # columns compared pairwise
_SEP = r"[-/.]"
_MONTH = r"(jan|feb|mar|apr|ma[iy]|jun|jul|aug|sep|o[ck]t|nov|de[cs])[a-zæøå]*\.?"
_DATE_TEXT = re.compile(rf"^(\d{{4}}{_SEP}\d{{1,2}}({_SEP}\d{{1,2}})?([T ].*)?|\d{{1,2}}{_SEP}\d{{1,2}}{_SEP}\d{{2,4}}( .*)?|"
                        rf"(19|20)\d{{6}}|\d{{1,2}}\.?[ -]{_MONTH}[ -]\d{{2,4}}( .*)?|{_MONTH}[ -](\d{{1,2}},? )?\d{{2,4}}( .*)?)$",
                        re.IGNORECASE)
_NORWEGIAN = {"januar": "january", "februar": "february", "mars": "march", "mai": "may", "juni": "june", "juli": "july",
              "oktober": "october", "desember": "december", "okt": "oct", "des": "dec"}

# Tie-breakers only
_word = lambda words: re.compile(rf"(^|[^a-zæøå])({words})([^a-zæøå]|$)")
_YEAR_HINT = _word("year|år|aar|yr")
_RATE_HINT = re.compile(r"%|" + _word("pct|percent|prosent|rate|ratio|price|pris|score|rating|age|alder|temp|temperature|"
                                      "temperatur|humidity|pressure|speed|direction|radiation").pattern)
_TO_DATE_HINT = re.compile(_word("hiå|hia|ytd").pattern + r"|hittil|year.to.date")
_BUDGET_HINT = re.compile(r"bud|plan|target")
_ACTUAL_HINT = re.compile(r"actual|regnskap|faktisk")


def time_unit(freqstr: str) -> str:
    """H, D, W, M, Q or Y for the spacing of a dated index. pandas has spelled hours H and h, and years A and Y. Minutes are T."""
    if freqstr.startswith("min"):
        return "T"
    return {"A": "Y"}.get(freqstr[0].upper(), freqstr[0].upper())


def _name(column) -> str:
    return re.sub(r"(?<=[a-zæøå])(?=[A-ZÆØÅ])", "_", str(column)).lower()       # WindSpeed -> wind_speed


def _is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def is_text(s: pd.Series) -> bool:
    """Text, also when it is stored as a category."""
    return s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype)


def _whole(v: pd.Series) -> bool:
    return len(v) > 0 and bool((v % 1 == 0).all())


# ---- Dates ------------------------------------------------------------------
def is_year(s: pd.Series) -> bool:
    """Whole numbers from 1900 to 2100 that cover most of the years between the first and the last."""
    if not _is_number(s):
        return False
    v = s.dropna()
    if not _whole(v) or not v.between(1900, 2100).all():
        return False
    return v.nunique() >= 0.5 * (v.max() - v.min() + 1) or bool(_YEAR_HINT.search(_name(s.name)))


def _number_format(s: pd.Series) -> str | None:
    """%Y%m%d or %Y%m for numbers like 20260131 and 202601."""
    v = s.dropna()
    if v.nunique() < 3 or not _whole(v):
        return None
    for f, low, high in (("%Y%m%d", 19000101, 21001231), ("%Y%m", 190001, 210012)):
        if v.between(low, high).all():
            text = pd.Series(v.unique()).astype("int64").astype(str)
            return f if pd.to_datetime(text, format=f, errors="coerce").notna().all() else None
    return None


def date_columns(df: pd.DataFrame) -> list:
    """Date columns first, then text and numbers with dates, then years. Columns with a single date are left out."""
    real, text, years = [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            found = real
        elif is_year(s):
            found = years
        elif _is_number(s):
            if _number_format(s) is None:
                continue
            found = text
        elif is_text(s):
            sample = s.dropna().head(50).astype(str).str.strip()
            if not len(sample) or sample.str.match(_DATE_TEXT).mean() <= 0.9 or parse_dates(sample).notna().mean() <= 0.9:
                continue
            found = text
        else:
            continue
        if s.nunique() > 1:
            found.append(c)
    return real + text + years


def _parse_text(t: pd.Series, dayfirst: bool) -> pd.Series:
    """One fixed format when it fits every value, which is about 30 times faster than reading each value freely."""
    day = "%d{0}%m{0}" if dayfirst else "%m{0}%d{0}"
    dates = ["%Y-%m-%d", "%Y%m%d"] + [day.format(sep) + y for sep in "/.-" for y in ("%Y", "%y")]
    first = t.dropna().head(1)
    for f in [d + time for d in dates for time in ("", " %H:%M", " %H:%M:%S")]:
        if pd.to_datetime(first, errors="coerce", format=f).notna().all():
            out = pd.to_datetime(t, errors="coerce", format=f)
            if out.notna().equals(t.notna()):
                return out
    return pd.to_datetime(t, errors="coerce", format="mixed", dayfirst=dayfirst)


def _day_first(t: pd.Series) -> bool:
    """
    Is 03/04/2026 the 3rd of April? A number above 12 must be the day. Otherwise the part that never changes is the
    day (monthly data: 1/1, 2/1, 3/1). Day first when the values fit both.
    """
    parts = t.drop_duplicates().dropna().str.extract(rf"^(\d{{1,2}}){_SEP}(\d{{1,2}}){_SEP}").dropna().astype(int)
    if parts.empty or (parts[0] > 12).any():
        return True
    if (parts[1] > 12).any():
        return False
    return not (parts[1].nunique() == 1 and parts[0].nunique() > 1)


def parse_dates(s: pd.Series) -> pd.Series:
    """Dates without time zone, from dates, text, years and numbers like 20260131."""
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
    elif pd.api.types.is_numeric_dtype(s):
        out = pd.to_datetime(s.astype("Float64").round().astype("Int64").astype("string"),
                             format=_number_format(s) or "%Y", errors="coerce")
    else:
        t = s.astype("string").str.strip()
        if t.str.contains(r"[a-zæøå]{3}", case=False).any():
            t = t.str.lower().str.replace(r"(?<=\d)\.(?= ?[a-z])", "", regex=True).str.replace(
                r"[a-zæøå]+", lambda m: _NORWEGIAN.get(m[0], m[0]), regex=True)
        out = _parse_text(t.astype(object), _day_first(t))
    return out.dt.tz_localize(None) if out.dt.tz is not None else out


def convert_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Text columns that hold dates in every filled row become real dates. Anything less certain stays text."""
    for c in date_columns(df):
        if df[c].dtype == object:
            d = parse_dates(df[c])
            if d.notna().equals(df[c].notna()):
                df[c] = d
    return df


def parse_numbers(s: pd.Series) -> pd.Series | None:
    """
    Text such as "1.234,56", "$1,234", "12 %" or "1 234 kr" as numbers. None when any filled value is not a number.
    Percentages keep their size: "12 %" is 12.
    """
    # One value that is not a number settles it, so ordinary text is turned down without reading every row
    if len(s) > 200 and parse_numbers(s.dropna().head(50)) is None:
        return None
    distinct = pd.Series(s.dropna().unique(), dtype=object)
    if len(distinct) < 0.5 * len(s):
        numbers = parse_numbers(distinct)
        return None if numbers is None else s.map(dict(zip(distinct, numbers))).astype(float if s.isna().any() else numbers.dtype)
    t = s.dropna().astype(str).str.replace(r"[\s\u00a0\u202f]", "", regex=True)
    core = t.str.replace(r"^\((.*)\)$", r"-\1", regex=True).str.replace(
        r"^([-+]?)(?:kr\.?|nok|usd|eur|gbp|[$€£])([-+]?)", r"\1\2", regex=True, case=False).str.replace(
        r"(?:kr\.?|nok|usd|eur|gbp|,-|[$€£%])$", "", regex=True, case=False)
    if core.empty or not core.str.match(r"^[-+]?\d[\d.,]*$").all():
        return None
    # Codes with leading zeros (0301) are not amounts
    if core.str.match(r"^0\d").any():
        return None
    comma, dot = core.str.contains(",", regex=False), core.str.contains(".", regex=False)
    thousands = lambda sep: core.str.match(rf"^[-+]?\d{{1,3}}(?:{re.escape(sep)}\d{{3}})+$")
    both = core[comma & dot]
    if len(both):
        decimal = "," if (both.str.rfind(",") > both.str.rfind(".")).all() else "."
    elif comma.any():       # 1,234 is a thousand only when every comma is followed by three digits
        decimal = "." if thousands(",")[comma].all() else ","
    elif dot.any():         # several points in one number can only separate thousands
        decimal = "," if (core.str.count(r"\.") > 1).any() and thousands(".")[dot].all() else "."
    else:
        decimal = "."
    group = "." if decimal == "," else ","
    out = pd.to_numeric(core.str.replace(group, "", regex=False).str.replace(decimal, ".", regex=False), errors="coerce")
    return out.reindex(s.index) if out.notna().all() else None


# ---- Columns ----------------------------------------------------------------
def is_identifier(s: pd.Series, df: pd.DataFrame | None = None) -> bool:
    """
    Values that name a row or a person rather than measure or describe it: almost every value is different, or
    (with `df`) a repeated whole number that decides what several other columns are, like a customer number.
    """
    v = s.dropna()
    n = v.nunique()
    if len(v) < 3 or pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    if not _is_number(s):
        return n > 0.95 * len(v)
    if not _whole(v) or is_year(s):
        return False
    if n == len(v) and (v.diff().dropna() == 1).all():      # row number
        return True
    if len(v) > 50 and n > 0.95 * len(v):
        # Amounts are also often unique, but identifiers fill their range or have a fixed number of digits
        size = v.abs().astype("int64").astype(str).str.len()
        return n > 0.5 * (v.max() - v.min() + 1) or (size.nunique() == 1 and size.iloc[0] >= 5)
    if df is None or n <= 50 or len(v) < 2 * n:
        return False

    def decided(c, rows):       # every value of s goes with one value of c
        codes = pd.Series(pd.factorize(df[c].iloc[:rows])[0], dtype=float).where(lambda x: x >= 0)
        g = codes.groupby(s.iloc[:rows].to_numpy(), observed=True)
        return bool((g.max().fillna(0) == g.min().fillna(0)).all())
    # What fails on the first rows fails on all of them, so large tables are only read in full for the rest
    others = [c for c in df.columns if c != s.name and (len(df) <= 5000 or decided(c, 5000))]
    return sum(5 <= df[c].nunique() < n and decided(c, len(df)) for c in others) >= 2


def measures(df: pd.DataFrame, columns=None) -> list:
    """Numeric columns, with those that do not measure anything (account codes, identifiers, years, constants) last."""
    nums = [c for c in (df.columns if columns is None else columns) if _is_number(df[c])]
    dates = date_columns(df)
    keys = line_columns(df, dates[0]) if dates else []
    return sorted(nums, key=lambda c: c in keys or df[c].nunique() < 2 or is_year(df[c]) or is_identifier(df[c], df))


def text_columns(df: pd.DataFrame) -> list:
    """Text columns, the one with the most words per row first."""
    cols = [c for c in df.columns if is_text(df[c])]
    words = lambda c: df[c].dropna().head(200).astype(str).str.split().str.len().mean()
    return sorted(cols, key=lambda c: -np.nan_to_num(words(c)))


def class_targets(df: pd.DataFrame, limit: int = 20) -> list:
    """Columns that can be predicted as classes: few different values with several rows each. Two values come first."""
    out = []
    for c in reversed(df.columns):      # the outcome is more often among the last columns
        n = df[c].nunique()
        if 2 <= n <= limit and not pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].value_counts().median() >= 5:
            out.append((n != 2, c))
    return [c for _, c in sorted(out, key=lambda x: x[0])]


def line_columns(df: pd.DataFrame, date) -> list:
    """
    The columns that together identify one line (account, sensor, shop) followed over time: with the date they are
    unique, and their values come back on most dates. Empty when each date has one row, or when rows are transactions.
    """
    t = parse_dates(df[date])
    ok = t.notna()
    t, d = t[ok], df[ok]
    dates = t.nunique()
    if dates < 2 or not t.duplicated().any():
        return []
    codes = {}
    for c in d.columns:
        s = d[c]
        if c == date or pd.api.types.is_float_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        n = s.nunique()
        if n < 2 or n > len(d) / 2:
            continue
        back = pd.DataFrame({"v": s, "t": t}).drop_duplicates().groupby("v", observed=True).size()     # dates per value
        if (s.astype(object).map(back) / dates).mean() >= 0.6:
            codes[c] = pd.Series(pd.factorize(s)[0], index=d.index)
    unique = lambda cols: not pd.DataFrame({"t": t, **{c: codes[c] for c in cols}}).duplicated().any()
    keep = list(codes)
    if not keep or not unique(keep):
        return []
    # The widest columns go first, and numbers before text: an amount that never changes can look like a key
    for c in sorted(codes, key=lambda c: (-codes[c].nunique(), not _is_number(df[c]))):
        rest = [x for x in keep if x != c]
        if rest and unique(rest):
            keep = rest
    return keep


# ---- Measures ---------------------------------------------------------------
@dataclass(frozen=True)
class Kind:
    how: str                # sum, mean or last
    reason: str
    average: bool = False   # lines are averaged, not added (percentages, temperatures)


def _derived(df: pd.DataFrame, value) -> tuple | None:
    """('difference' | 'ratio', a, b) when the column is a - b or a / b of two other columns."""
    nums = [c for c in df.columns if c != value and _is_number(df[c]) and df[c].nunique() > 2][:MAX_NUMBERS]
    d = df[[value, *nums]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    d = d[d[value] != 0]
    if len(d) > 400:
        d = d.sample(400, random_state=0)
    v = d[value].to_numpy()
    if len(d) < 10 or len(np.unique(v)) < 6:
        return None
    x = {c: d[c].to_numpy() for c in nums}
    whole = bool((v % 1 == 0).all())
    tol = max(0.005 * v.std(), 1e-9)
    for a in nums:
        for b in nums:
            if a == b:
                continue
            if (x[b] != 0).mean() > 0.5 and (np.abs(v - (x[a] - x[b])) <= tol).mean() >= 0.97:
                return "difference", a, b
            if whole or (x[b] == 0).any():
                continue
            q = x[a] / x[b]
            # 0.06 and 0.006: percentages are usually stored with one decimal, ratios with two
            if ((np.abs(v - 100 * q) <= 0.06).mean() >= 0.97 or
                    (0.2 < np.median(np.abs(q)) < 5 and (np.abs(v - q) <= min(0.006, 0.05 * q.std())).mean() >= 0.97)):
                return "ratio", a, b
    return None


def _per_line_year(df, t, value, lines):
    """Rows sorted by date with a key per line and calendar year; zeros after the last amount are left out."""
    v = pd.to_numeric(df[value], errors="coerce")
    key = pd.factorize(df[lines].astype(str).agg("|".join, axis=1))[0] if lines else 0
    d = pd.DataFrame({"v": v.astype(float), "t": t, "k": key, "y": t.dt.year}).dropna().sort_values("t", kind="stable")
    amount = d.t[d.v != 0]
    return d[d.t <= amount.max()] if len(amount) else d.iloc[:0]


def _is_to_date(d: pd.DataFrame) -> bool:
    """Grows from about zero through each year and starts again: the first amount is as small as the date suggests."""
    g = d.groupby(["k", "y"], observed=True)
    size = g.v.transform("size")
    d = d[size >= 3]
    if d.empty:
        return False
    g = d.groupby(["k", "y"], observed=True)
    first, last = g.first(), g.last()
    first, last = first[last.v != 0], last[last.v != 0]
    if last.empty:
        return False
    share = first.t.dt.dayofyear / last.t.dt.dayofyear
    start = (first.v / last.v).clip(-1, 5)
    if share.median() > 0.6 or start.median() > 1.5 * share.median() + 0.05 or start.median() < 0:
        return False
    step = g.v.diff() * np.sign(g.v.transform("last"))
    step = step.dropna()
    return bool((step >= 0).mean() >= 0.9 and (step > 0).mean() >= 0.4)


def _is_constant(d: pd.DataFrame) -> bool:
    g = d.groupby(["k", "y"], observed=True).v
    n, size = g.nunique(), g.size()
    return bool((size >= 3).any() and d.k.nunique() > 1 and (n[size >= 3] == 1).mean() >= 0.95)


def _is_instalment(df, t, value, lines, d) -> bool:
    """True when the running total of the column is another column, e.g. a monthly budget next to the budget to date."""
    total = d.v.groupby([d.k, d.y], observed=True).cumsum()
    for c in df.columns:
        if c != value and _is_number(df[c]):
            other = df[c].reindex(d.index).astype(float)
            if (np.abs(other - total) <= 0.01 * total.abs() + 1).mean() >= 0.8 and other.nunique() > 2:
                return True
    return False


def measure_kind(df: pd.DataFrame, date, value, lines=None, _depth: int = 0) -> Kind:
    """How rows with this measure are combined over time, and why."""
    t = parse_dates(df[date])
    v = pd.to_numeric(df[value], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if v.empty:
        return Kind("sum", "no values")
    lines = line_columns(df, date) if lines is None else [c for c in lines if c != value]
    one_row = not t.dropna().duplicated().any()
    if lines or one_row:
        d = _per_line_year(df, t, value, lines)
        if len(d):
            if _is_to_date(d):
                return Kind("last", "it grows from zero through the year, so it is a running total")
            if _is_constant(d):
                if _is_instalment(df, t, value, lines, d):
                    return Kind("sum", "another column is its running total")
                return Kind("last", "it is the same on every date of the year for each line")
    if not _whole(v) and v.between(0, 1).all() and v.nunique() > 10:
        return Kind("mean", "the values are shares between 0 and 1", True)
    made = _derived(df, value) if _depth == 0 else None
    if made and made[0] == "ratio":
        return Kind("mean", f"it is {made[1]} divided by {made[2]}", True)
    if made:
        source = measure_kind(df, date, made[1], lines, 1)
        if source.how == "last":
            return Kind("last", f"it is the difference between {made[1]} and {made[2]}, which are running totals")

    name = _name(value)
    if _RATE_HINT.search(name):
        return Kind("mean", "the name points to a rate, price or measurement", True)
    if _TO_DATE_HINT.search(name):
        return Kind("last", "the name points to a running total")
    if one_row and len(v) >= 20:
        s = pd.Series(v.to_numpy(), index=t.reindex(v.index)).sort_index()
        steps = s.index.to_series().diff().dropna()
        middle = steps.median()
        even = ((steps - middle).abs() <= 0.1 * middle).mean() >= 0.5
        smooth = s.autocorr(1) if s.std() > 0 else 0
        zeros = (s == 0).mean()
        if even and middle < pd.Timedelta(hours=18) and (smooth > 0.8 or zeros < 0.3):
            return Kind("mean", "there is one reading at each even step within the day", True)
        if middle < pd.Timedelta(days=20) and smooth > 0.9 and zeros == 0:
            return Kind("mean", "it changes little from one date to the next, like a level or a price", True)
    return Kind("sum", "nothing in the values points to a rate, a level or a running total")


def unreported(df: pd.DataFrame, date) -> dict:
    """
    {column: last reported date} for columns stored as 0 in every row of the last dates while other amounts go on,
    after having an amount on every earlier date. Columns calculated from these are included.
    """
    t = parse_dates(df[date])
    nums = [c for c in df.columns if c != date and _is_number(df[c]) and df[c].nunique() > 2
            and not is_year(df[c]) and not is_identifier(df[c])]
    keys = line_columns(df, date)
    nums = [c for c in nums if c not in keys]
    if t.nunique() < 4 or len(nums) < 2:
        return {}
    has = (df[nums].fillna(0) != 0).groupby(t, observed=True).any()
    filled = df[nums].notna().groupby(t, observed=True).any()
    out = {}
    for c in nums:
        if not has[c].any():
            continue
        last = has.index[has[c]].max()
        late, before = has.index > last, has.index <= last
        enough = late.sum() >= (1 if t.duplicated().any() else 2)
        if enough and before.sum() >= 3 and has.loc[before, c].all() and filled.loc[late, c].all() and \
                has.loc[late].drop(columns=c).any(axis=1).all():
            out[c] = last
    if out:
        for c in nums:
            made = _derived(df, c) if c not in out else None
            if made and (made[1] in out or made[2] in out):
                # 'budget = variance + actual' also fits, so the column must change character when reporting stops
                source = out.get(made[1], out.get(made[2]))
                other = made[2] if made[1] in out else made[1]
                late = t > source
                if other not in out and np.allclose(df.loc[late, c].abs(), df.loc[late, other].abs()):
                    out[c] = source
    return out


def budget_columns(df: pd.DataFrame) -> dict | None:
    """
    Date, budget, actual, units, whether amounts are running totals, and the last reported date. None when no two
    columns follow each other closely enough. `sure` is False when the choice rests on similarity alone.
    """
    dates = date_columns(df)
    if not dates:
        return None
    date = dates[0]
    lines = line_columns(df, date)
    hidden = unreported(df, date)
    nums = [c for c in measures(df) if c not in lines and c not in dates and df[c].nunique() > 2
            and not is_year(df[c]) and not is_identifier(df[c], df)][:MAX_NUMBERS]
    kinds = {c: measure_kind(df, date, c, lines) for c in nums}
    nums = [c for c in nums if not kinds[c].average]
    t = parse_dates(df[date])

    best = None
    for i, a in enumerate(nums):
        for b in nums[i + 1:]:
            if kinds[a].how != kinds[b].how or (hidden and (a in hidden) == (b in hidden)):
                continue
            rows = t <= min(hidden.get(a, t.max()), hidden.get(b, t.max()))
            x, y = df.loc[rows, a].astype(float), df.loc[rows, b].astype(float)
            if y.sum() == 0 or not 0.5 <= x.sum() / y.sum() <= 2:
                continue
            corr = x.corr(y)
            if corr > (0.5 if hidden else 0.7) and corr < 1 - 1e-12 and (best is None or corr > best[0]):
                best = corr, a, b
    if best is None:        # no two columns move together: only a clear pair of names is left
        pair = [next((c for c in nums if hint.search(_name(c))), None) for hint in (_BUDGET_HINT, _ACTUAL_HINT)]
        if None in pair or pair[0] == pair[1]:
            return None
        best = 0, *pair
    _, a, b = best
    named = [bool(_BUDGET_HINT.search(_name(c))) for c in (a, b)]
    if hidden:
        budget, actual = (a, b) if b in hidden else (b, a)
    elif named[0] != named[1]:
        budget, actual = (a, b) if named[0] else (b, a)
    else:       # budgets are set in round numbers
        rounded = lambda c: (df[c].dropna() % 100 == 0).mean()
        budget, actual = (a, b) if rounded(a) >= rounded(b) else (b, a)
    cats = [c for c in df.columns if c not in (date, a, b) and 2 <= df[c].nunique() <= 50 and is_text(df[c])]
    return {"date": date, "budget": budget, "actual": actual, "units": lines or cats[:1],
            "cumulative": kinds[actual].how == "last", "through": hidden.get(actual),
            "sure": bool(hidden) or named[0] != named[1]}
