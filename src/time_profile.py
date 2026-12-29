"""
Calculations for the interactive time charts in Part I and Part II.

One row per period on a complete time axis. Periods without data are NaN, never 0.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.forecasting import detect_columns

# label -> (pandas period, date_range frequency)
FREQUENCIES = {"Day": ("D", "D"), "Week": ("W", "W-MON"), "Month": ("M", "MS"), "Quarter": ("Q", "QS"),
               "Year": ("Y", "YS")}
# Steps within a day, in minutes
INTRADAY = {"1 minute": 1, "5 minutes": 5, "10 minutes": 10, "15 minutes": 15, "30 minutes": 30, "Hour": 60,
            "2 hours": 120, "3 hours": 180, "4 hours": 240, "6 hours": 360, "8 hours": 480, "12 hours": 720}
DAYS = {**{k: m / 1440 for k, m in INTRADAY.items()}, "Day": 1, "Week": 7, "Month": 30, "Quarter": 91, "Year": 365}
_WINDOWS = {("Month", "Quarter"): 3, ("Month", "Year"): 12, ("Quarter", "Year"): 4}
_WEEKDAY_WINDOWS = {"Week": 5, "Month": 21, "Quarter": 65, "Year": 261}
METHODS = {"sum": "Sum", "mean": "Mean", "last": "Last value"}
VIEWS = ["Values", "Index (start = 100)", "% change"]
MAX_PERIODS = 150_000
MAX_CELLS = 5_000_000

_DATE_TEXT = re.compile(r"^(\d{4}[-/.]\d{1,2}([-/.]\d{1,2})?([T ].*)?|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}( .*)?|(19|20)\d{6})$")
_YEAR_NAME = re.compile(r"(^|[^a-zæøå])(year|år|aar)([^a-zæøå]|$)")
_YEAR_TO_DATE = re.compile(r"(^|[^a-zæøå])(hiå|hia|ytd)([^a-zæøå]|$)|hittil|year.to.date|^(års|ars|annual.?)bud")
_RATIO = re.compile(r"%|(^|[^a-zæøå])(pct|percent|prosent|rate|ratio|price|pris|score|temp|temperature|temperatur|humidity|"
                    r"pressure|speed|direction|radiation)([^a-zæøå]|$)")
_LINE_NAME = re.compile(r"^(ansvar|funksjon|prosjekt|aktivitet|konto|avdeling|account|department|project|cost.?cent(er|re)|"
                        r"vendor|product)")
_REPORTED = re.compile(r"regnskap|avvik|forbruk")


# ---- Dates ------------------------------------------------------------------
def _is_year(s: pd.Series) -> bool:
    if not (pd.api.types.is_numeric_dtype(s) and _YEAR_NAME.search(str(s.name).lower())):
        return False
    v = s.dropna()
    return len(v) > 0 and bool(((v % 1 == 0) & v.between(1900, 2100)).all())


def date_columns(df: pd.DataFrame) -> list:
    """Date columns first, then text with dates, then year columns. Columns with a single date are left out."""
    real, text, years = [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            found = real
        elif _is_year(s):
            found = years
        elif s.dtype == object:
            sample = s.dropna().head(50).astype(str).str.strip()
            if not len(sample) or sample.str.match(_DATE_TEXT).mean() <= 0.9 or parse_dates(sample).notna().mean() <= 0.9:
                continue
            found = text
        else:
            continue
        if s.nunique() > 1:
            found.append(c)
    return real + text + years


def parse_dates(s: pd.Series) -> pd.Series:
    """Dates without time zone. Text is read day first (31.12.2026) unless a value like 03/25/2026 shows otherwise."""
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
    elif pd.api.types.is_numeric_dtype(s):
        out = pd.to_datetime(s.astype("Int64").astype("string"), format="%Y", errors="coerce")
    else:
        t = s.astype("string").str.strip()
        second = pd.to_numeric(t.str.extract(r"^\d{1,2}/(\d{1,2})/", expand=False), errors="coerce")
        out = pd.to_datetime(t.astype(object), errors="coerce", format="mixed", dayfirst=not (second > 12).any())
    return out.dt.tz_localize(None) if out.dt.tz is not None else out


def _spacing_days(dates: pd.Series) -> float:
    d = pd.Series(dates.dropna().dt.normalize().unique()).sort_values()
    return float(d.diff().dt.days.median()) if len(d) > 1 else 1.0


def detect_granularity(dates: pd.Series) -> str:
    """The step between observations. Uneven times within a day (e.g. receipts) count as daily data."""
    t = pd.Series(dates.dropna().unique()).sort_values()
    if len(t) < 2:
        return "Day"
    steps = t.diff().dropna().dt.total_seconds() / 60
    middle = steps.median()
    if middle < 1080:       # under 18 hours
        if ((steps - middle).abs() <= 0.1 * middle).mean() < 0.5:
            return "Day"
        return max((k for k, m in INTRADAY.items() if m <= middle * 1.1), key=INTRADAY.get, default="1 minute")
    days = _spacing_days(dates)
    return next((label for limit, label in ((300, "Year"), (80, "Quarter"), (25, "Month"), (6, "Week")) if days >= limit), "Day")


def rolling_window(base: str, period: str, weekdays_only: bool = False) -> int:
    """Number of `base` steps in one `period`: Hour and Day give 24. A month counts as 30 days, a year as 365."""
    if base == "Day" and weekdays_only:
        return _WEEKDAY_WINDOWS.get(period, 1)
    return _WINDOWS.get((base, period)) or max(1, round(DAYS[period] / DAYS[base]))


def longer_periods(base: str, dates: pd.Series) -> list:
    """The detected step, and every longer period the data covers at least once."""
    span = (dates.max() - dates.min()).total_seconds() / 86400 + DAYS[base]
    return [base] + [p for p in FREQUENCIES if DAYS[p] > DAYS[base] and DAYS[p] <= span]


def suggest_frequency(dates: pd.Series) -> str:
    """The finest frequency that fits the spacing and still gives a readable chart."""
    gap = _spacing_days(dates)
    for days, label in ((300, "Year"), (80, "Quarter"), (25, "Month"), (6, "Week")):
        if gap >= days:
            return label
    span = (dates.max() - dates.min()).days
    return "Day" if span <= 100 else "Week" if span <= 1000 else "Month"


def incomplete_ends(dates: pd.Series, freq: str) -> tuple[bool, bool]:
    """(first, last): True when the data starts or stops inside that period, so its sum is not comparable."""
    if freq in INTRADAY:
        return False, False
    gap = _spacing_days(dates)
    first, last = (d.to_period(FREQUENCIES[freq][0]) for d in (dates.min(), dates.max()))
    if gap >= ((last.end_time - last.start_time).days + 1) / 2:
        return False, False
    slack = pd.Timedelta(days=1.5 * gap + 1)
    return bool(dates.min() - slack > first.start_time), bool(dates.max() + slack < last.end_time)


def movement(s: pd.Series, name: str, ends=(False, False)) -> str:
    """Title: the last fourth of the periods against the first fourth, without incomplete periods."""
    v = s.iloc[int(ends[0]):len(s) - int(ends[1])].dropna()
    k = max(1, len(v) // 4)
    if len(v) < 2 or v.iloc[:k].mean() <= 0:
        return f"{name} over time"
    change = v.iloc[-k:].mean() / v.iloc[:k].mean() - 1
    span = "last period against the first" if k == 1 else f"average of the last {k:,} periods against the first {k:,}"
    word = "is about unchanged" if abs(change) < 0.02 else f"{'rose' if change > 0 else 'fell'} {abs(change):.0%}"
    return f"{name} {word}: {span}"


# ---- Columns ----------------------------------------------------------------
def suggest_method(column) -> str:
    """'mean' for percentages and rates, 'last' for year-to-date and annual amounts, otherwise 'sum'."""
    name = str(column).lower()
    return "mean" if _RATIO.search(name) else "last" if _YEAR_TO_DATE.search(name) else "sum"


def guess_line_columns(df: pd.DataFrame) -> list:
    """Columns that together identify one account line, by name."""
    return [c for c in df.columns if _LINE_NAME.search(str(c).lower())]


def hide_unreported(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """
    The municipal extract stores 0 for actuals and variances in months that are not reported yet.
    Returns a copy where these are empty, and the last reported date; other files are returned as they are.
    """
    found = detect_columns(df)
    through = pd.to_datetime(df[found["through"]], errors="coerce").max() if found and found["through"] else pd.NaT
    if pd.isna(through):
        return df, None
    late = parse_dates(df[found["date"]]) > through
    if not late.any():
        return df, None
    cols = [c for c in df.select_dtypes("number").columns if _REPORTED.search(str(c).lower())]
    out = df.copy()
    out[cols] = out[cols].astype(float).mask(late)
    return out, through


# ---- Series -----------------------------------------------------------------
def aggregate(df: pd.DataFrame, date, value, freq: str, how: str, groups=(), lines=()) -> pd.DataFrame:
    """
    Wide table: one row per period (start date), one column per group.

    how='last' takes the last date of each line in the period and then adds the lines up. A line without a new row
    keeps its value until the end of the calendar year. Percentages are averaged instead of added.
    """
    label = lambda cols: df[list(cols)].astype("string").fillna("(missing)").agg(" | ".join, axis=1)
    d = pd.DataFrame({"t": parse_dates(df[date]), "v": pd.to_numeric(df[value], errors="coerce").astype(float),
                      "g": label(groups) if len(groups) else str(value),
                      "l": label(lines) if len(lines) else ""})
    d["v"] = d.v.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["t"])
    if d.v.notna().sum() == 0:
        raise ValueError(f"No rows with both a valid date in '{date}' and a value in '{value}'.")
    # The axis covers all dates, so a value that stops early is visible as a gap
    if freq in INTRADAY:
        step = pd.Timedelta(minutes=INTRADAY[freq])
        d["p"] = d.t.dt.floor(step)
    else:
        period, step = FREQUENCIES[freq]
        d["p"] = d.t.dt.to_period(period).dt.start_time
    n = (d.p.max() - d.p.min()).total_seconds() / 86400 / DAYS[freq]
    keys = ["g", "l"] if how == "last" else ["g"]
    if n > MAX_PERIODS or n * d.groupby(keys).ngroups > MAX_CELLS:
        raise ValueError("Too many periods or groups. Choose a coarser frequency or fewer groups.")
    weekdays_only = freq == "Day" and d.p.dt.dayofweek.max() < 5
    axis = pd.date_range(d.p.min(), d.p.max(), freq="B" if weekdays_only else step, name=str(date))

    d = d.dropna(subset=["v"])
    ratio = suggest_method(value) == "mean"
    if how == "last":
        by_date = d.groupby(["g", "l", "p", "t"]).v
        per_date = by_date.mean() if ratio else by_date.sum()
        per_line = per_date.groupby(level=["g", "l", "p"]).last().unstack("p").reindex(columns=axis).T
        has_data = per_line.notna().T.groupby(level="g").any().T
        per_line = per_line.groupby(axis.year).ffill().T.groupby(level="g")
        out = (per_line.mean() if ratio else per_line.sum(min_count=1)).T.where(has_data)
    else:
        out = d.groupby(["g", "p"]).v.agg(how).unstack("g").reindex(axis)
    out.columns = out.columns.astype(str)
    return out.rename_axis(columns=None)


def by_size(wide: pd.DataFrame, how: str = "sum") -> pd.DataFrame:
    """Columns ordered by size, largest first: the total for sums, otherwise the average per period."""
    size = wide.sum() if how == "sum" else wide.mean()
    return wide[size.abs().sort_values(ascending=False, kind="stable").index]


def transform(wide: pd.DataFrame, view: str) -> tuple[pd.DataFrame, list]:
    """Index or % change per column. Columns that cannot be shown this way are returned by name."""
    if view == VIEWS[0]:
        return wide, []
    if view == VIEWS[1]:
        first = wide.bfill().iloc[0]
        ok = first > 0
        return wide.loc[:, ok] / first[ok] * 100, wide.columns[~ok].tolist()
    before = wide.shift(1)
    out = (wide / before.where(before > 0) - 1) * 100
    ok = out.notna().any()
    return out.loc[:, ok], wide.columns[~ok].tolist()


def rolling_mean(wide: pd.DataFrame, window: int) -> pd.DataFrame:
    """Average of the last `window` periods; needs at least half of them. Gaps stay gaps."""
    return wide.rolling(window, min_periods=max(1, (window + 1) // 2)).mean().where(wide.notna())


def exponential_mean(wide: pd.DataFrame, span: int) -> pd.DataFrame:
    """Exponential smoothing, alpha = 2 / (span + 1): recent periods count most. Older values fade across gaps too."""
    return wide.ewm(span=span, adjust=True, ignore_na=False).mean().where(wide.notna())


def count_gaps(s: pd.Series) -> int:
    """Periods without data between the first and last period on the axis."""
    return int(s.isna().sum())


def local_trend(s: pd.Series, half: int = 3) -> pd.Series:
    """Centred rolling median. The window shrinks evenly on both sides near the ends, so a steady rise is followed
    all the way; the first and last point are therefore their own trend."""
    n = len(s)
    out = s.astype(float).rolling(2 * half + 1, center=True, min_periods=1).median()
    for i in {*range(min(half, n)), *range(max(0, n - half), n)}:
        h = min(i, n - 1 - i, half)
        out.iloc[i] = s.iloc[i - h:i + h + 1].median()
    return out.where(s.notna())


def day_length(freq: str) -> int:
    """Steps per day for data within a day, otherwise 1."""
    return 1440 // INTRADAY[freq] if freq in INTRADAY else 1


def unusual_points(s: pd.Series, per_day: int = 1) -> pd.Series:
    """
    Points far from the local trend (centred rolling median): more than 3 robust standard deviations.
    Data within a day (`per_day` > 1) is compared with the same time on the days around it, so the normal daily
    swing is not flagged. The limit is then 5, since long series always have some points beyond 3.
    """
    if per_day > 1 and len(s) >= 8 * per_day:
        limit, slot = 5.0, np.arange(len(s)) % per_day
        off = s - pd.concat([local_trend(g) for _, g in s.groupby(slot)]).reindex(s.index)
    else:
        limit, off = 3.0, s - local_trend(s)
    if off.notna().sum() < 8:
        return pd.Series(False, index=s.index)
    off = off - off.median()
    spread = off.abs().median() * 1.4826
    if spread <= 1e-9 * max(1.0, s.abs().max()):      # most points lie exactly on the trend
        spread = off.abs().mean() * 1.2533
    return (off.abs() > limit * spread) & (off.abs() > 1e-9 * max(1.0, s.abs().max()))
