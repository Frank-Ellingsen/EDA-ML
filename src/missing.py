"""
What to do with missing values: delete the rows, impute (fill in), delete the column, or leave them empty.

Rules on the values, no language model, so the same file always gets the same advice, with the reason.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src import infer

DELETE, IMPUTE, COLUMN, LEAVE = "Delete the rows", "Impute", "Delete the column", "Leave empty"
COMMON, UNKNOWN, ALONG, WITHIN, MEDIAN, MEAN = "Most common value", "A category of its own: Unknown", "Interpolate along", "Median within each", "Median", "Mean"
LOWEST, HIGHEST, FORWARD, BACKWARD, BETWEEN, ZERO, OWN = "Lowest value (min)", "Highest value (max)", "Last known value (forward fill)", "Next known value (backward fill)", "Interpolate between neighbours", "Zero", "A value of your own"
BY_ORDER = (FORWARD, BACKWARD, BETWEEN)
BY_GROUP = (MEAN, MEDIAN, COMMON, LOWEST, HIGHEST, FORWARD, BACKWARD, BETWEEN)
FEW = 0.05            # so few rows can be deleted without changing the picture
MOST_LOST = 0.10      # never advise deleting more of the rows than this in total
HALF = 0.5
SMALL = 50            # in a small file every row counts
LARGE = 20_000        # rows. Patterns are looked for in a sample above this
COLUMNS = ["Column", "Missing", "Share", "Recommendation", "How", "Why"]


def mostly_empty(df: pd.DataFrame) -> pd.Series:
    """Rows where more than half of the otherwise filled columns are empty, such as blank lines and half records."""
    used = [c for c in df if df[c].isna().mean() <= HALF]
    return df[used].isna().mean(axis=1) > HALF if len(used) >= 3 else pd.Series(False, index=df.index)


def _stops(df, c, dates) -> str | None:
    """Text when the values end, or begin, at a date: then nothing is lost, it is not reported."""
    m = df[c].isna()
    for d in dates[:2]:
        if d == c:
            continue
        t = infer.parse_dates(df[d])
        empty, full = t[m].dropna(), t[~m].dropna()
        if len(empty) < m.sum() or full.nunique() < 2:
            continue
        if empty.min() > full.max():
            return f"The values stop at {full.max():%d %b %Y} in {d}. They are probably not reported yet, and filling them in would invent numbers."
        if empty.max() < full.min():
            return f"The values begin at {full.min():%d %b %Y} in {d}. They were probably not recorded before that."
    return None


def _group(df, c) -> tuple | None:
    """(column, value, share missing there) when the empty fields belong to one group more than chance explains."""
    m, best, most = df[c].isna().to_numpy(), None, 0.3
    for g in df.columns:
        if g == c or not 2 <= df[g].nunique() <= 20:
            continue
        key = df[g].astype(str).where(df[g].notna())
        rate = pd.Series(m, index=df.index).groupby(key, observed=True).agg(["mean", "size"])
        rate = rate[rate["size"] >= 5]
        if len(rate) < 2:
            continue
        p = np.average(rate["mean"], weights=rate["size"])
        strength = np.sqrt(np.average((rate["mean"] - p) ** 2, weights=rate["size"]) / (p * (1 - p))) if 0 < p < 1 else 0
        worst = rate["mean"].idxmax()
        if strength > most and m.sum() >= 5:
            best, most = (g, worst, rate["mean"][worst]), strength
    return best


def _explains(df, c) -> str | None:
    """The category column that says most about the size of c, when it explains at least 30 % of the variation."""
    v = pd.to_numeric(df[c], errors="coerce").astype(float)
    total, best, most = v.var(ddof=0), None, 0.3
    for g in df.columns:
        if g == c or not 2 <= df[g].nunique() <= 20 or infer.is_year(df[g]) or pd.api.types.is_float_dtype(df[g]) or df.loc[v.isna(), g].isna().any():
            continue
        by = v.groupby(df[g], observed=True)
        if by.count().min() >= 5 and total and (share := 1 - ((v - by.transform("mean")) ** 2).mean() / total) > most:
            best, most = g, share
    return best


def _method(df, c, dates) -> tuple:
    """(way to fill in, what it uses, why that way). The advice is written from this, and `carry_out` does it, so they always agree."""
    s = df[c]
    v = s.dropna()
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or v.nunique() <= 2:
        n = v.value_counts(normalize=True)
        if n.iloc[0] >= 0.8:
            return COMMON, n.index[0], f"{n.iloc[0]:.0%} of the filled rows have it."
        return UNKNOWN, None, "No value is common enough to guess. This keeps the rows and shows what is not known."
    if dates and dates[0] != c:
        t = infer.parse_dates(df[dates[0]])
        follows = v.astype(float)[t[v.index].sort_values().index].autocorr() if t.notna().all() and t.is_unique and len(v) >= 12 else 0
        if follows > 0.5:                # a customer's age has nothing to do with the customer who signed up the day before
            return ALONG, dates[0], "There is one row per date, and values close in time are alike."
    if g := _explains(df if len(df) <= LARGE else df.sample(LARGE, random_state=0), c):
        return WITHIN, g, f"The level differs clearly between the groups in {g}."
    v = v.astype(float)
    v = v[np.isfinite(v)]
    whole = (v % 1 == 0).all()
    if abs(v.skew()) > 1 or whole:
        return MEDIAN, float(round(v.median())) if whole else v.median(), "The median is not pulled by extreme values." if abs(v.skew()) > 1 else "The column has whole numbers, and the median stays close to a value that occurs."
    return MEAN, v.mean(), "The values are spread evenly around the mean."


def _fill(df, c, dates) -> tuple:
    """(how to fill in, why that way), in words."""
    way, by, why = _method(df, c, dates)
    if way in (MEDIAN, MEAN):
        by = f"{by:,.0f}" if way == MEDIAN and by % 1 == 0 else f"{by:,.4g}"
    return f"{way}{'' if by is None else (': ' if way in (COMMON, MEDIAN, MEAN) else ' ') + str(by)}", why


def _filled(df, c, dates) -> pd.Series:
    """The column with its empty fields filled in as advised."""
    way, by, _ = _method(df, c, dates)
    s, m = df[c], df[c].isna()
    if way == COMMON:
        return s.fillna(by).infer_objects()
    if way == UNKNOWN:
        text = s.astype(object)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            text = text.map(lambda v: f"{v:g}", na_action="ignore")       # 0 and 1, not 0.0 and 1.0
        elif infer.is_text(s) is False or text.dropna().map(type).eq(bool).any():
            text = text.map(str, na_action="ignore")
        out = text.where(~m, "Unknown")
        return out.astype("category") if isinstance(s.dtype, pd.CategoricalDtype) else out
    v = s.astype(float)
    real = v[np.isfinite(v)]
    if way == ALONG:
        t = infer.parse_dates(df[by]).astype("int64").astype(float)
        known = t[real.index].sort_values()
        new = pd.Series(np.interp(t[m], known, real[known.index]), index=t[m].index)
    elif way == WITHIN:
        new = real.groupby(df[by], observed=True).median()
        new = df.loc[m, by].astype(object).map(new).astype(float).fillna(real.median())
    else:
        new = pd.Series(by, index=s.index[m])
    if (real % 1 == 0).all():
        new = new.round()
    out = v.copy()
    out[m] = new
    return out.astype(s.dtype)


# ---- Ways someone can pick --------------------------------------------------
def ways(s: pd.Series) -> list:
    """The ways that fit the values in a column, for someone who does not want the recommended one."""
    v = s.dropna()
    if v.empty:
        return [COLUMN, LEAVE]
    if pd.api.types.is_datetime64_any_dtype(s):
        fill = [FORWARD, BACKWARD, LOWEST, HIGHEST, COMMON]
    elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        fill = [MEAN, MEDIAN, COMMON, LOWEST, HIGHEST, FORWARD, BACKWARD, BETWEEN, ZERO, OWN]
    else:
        fill = [COMMON, FORWARD, BACKWARD, UNKNOWN, OWN]
    return [*fill, DELETE, COLUMN, LEAVE]


def _chosen(df: pd.DataFrame, item: tuple) -> pd.Series:
    """The column filled in the way someone picked. Fields without a value to use stay empty. ValueError when the value does not fit."""
    c, way, within, order, value = item
    s, m = df[c], df[c].isna()
    number = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if way in (UNKNOWN, OWN) and not number:
        text = s.astype(object)
        if not infer.is_text(s) or text.dropna().map(type).eq(bool).any():
            text = text.map(str, na_action="ignore")
        out = text.where(~m, "Unknown" if way == UNKNOWN else str(value).strip())
        return out.astype("category") if isinstance(s.dtype, pd.CategoricalDtype) else out
    if way == OWN:
        parsed = infer.parse_numbers(pd.Series([str(value)], dtype=object))
        if parsed is None:
            raise ValueError(f"{c} holds numbers, so “{value}” cannot be filled in.")
    v = s.astype(float).where(lambda x: np.isfinite(x)) if number else s.astype(object)
    key = df[within] if within in df.columns else None
    if way in (ZERO, OWN):
        new = pd.Series(0.0 if way == ZERO else float(parsed.iloc[0]), index=s.index)
    elif way in BY_ORDER:
        if order in df.columns:          # rows without a date have no place in the order
            at = infer.parse_dates(df[order]) if order in infer.date_columns(df[[order]]) else df[order]
            at = at.dropna().sort_values(kind="stable")
        else:
            at = pd.Series(range(len(s)), index=s.index)
        v, near = v[at.index], None if key is None else key[at.index]
        if way == BETWEEN:
            place = at.astype("int64").astype(float) if pd.api.types.is_datetime64_any_dtype(at) else at.astype(float)

            def between(part):
                known = part.dropna()
                return pd.Series(np.interp(place[part.index], place[known.index], known) if len(known) else np.nan, index=part.index)
            new = between(v) if near is None else pd.concat([between(p) for _, p in v.groupby(near, observed=True)] or [v])
        else:
            step = v if near is None else v.groupby(near, observed=True)
            new = step.ffill() if way == FORWARD else step.bfill()
    else:
        def one(part):
            part = part.dropna()
            if part.empty:
                return np.nan
            if way == COMMON:
                return part.value_counts().index[0]
            return {MEAN: part.mean, MEDIAN: part.median, LOWEST: part.min, HIGHEST: part.max}[way]() if number else {LOWEST: min, HIGHEST: max}[way](part)
        new = pd.Series(one(v), index=s.index) if key is None else key.map({g: one(p) for g, p in v.groupby(key, observed=True)}).astype(object)
    if not number:
        out = s.astype(object).where(~m, new.reindex(s.index))
        return pd.to_datetime(out) if pd.api.types.is_datetime64_any_dtype(s) else out.astype(s.dtype)
    out = s.astype(float).where(~m, pd.to_numeric(new).reindex(s.index))
    # A mean of whole numbers is seldom whole, and is not rounded behind anyone's back
    return out.astype(s.dtype) if (out.dropna() % 1 == 0).all() or not pd.api.types.is_integer_dtype(s) else out


def preview(df: pd.DataFrame, item: tuple) -> dict:
    """What a picked way does to its column: fields filled, the values that go in, and the mean before and after."""
    d = df[~mostly_empty(df)]
    s, new = d[item[0]], _chosen(d, item)
    m = s.isna()
    put = new[m].dropna()
    number = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)

    def show(v):
        return f"{v:,.4g}" if number else f"{v:%Y-%m-%d}" if hasattr(v, "strftime") else str(v)[:40]
    different = list(dict.fromkeys(put.head(LARGE)))
    values = "nothing" if put.empty else show(different[0]) if len(different) == 1 else \
        f"values from {show(put.min())} to {show(put.max())}" if number else f"{len(different):,} different values, such as {show(different[0])}"
    return {"missing": int(m.sum()), "filled": len(put), "values": values, "before": s.astype(float).mean() if number else None, "after": new.astype(float).mean() if number else None}


def carry_out(df: pd.DataFrame, columns: tuple = (), blank_rows: bool = False) -> tuple:
    """
    (new table, what was done). Does what `advise` says for `columns`, and deletes the mostly empty rows when `blank_rows`.

    columns: (column, way, within, order, value) for a way that someone picked: see `ways`. `within` is a column to group by and
    `order` one to sort by, or None. Or (column, recommendation, how) as in the advice. One that no longer matches the advice is skipped, so a changed
    table never gets another treatment than the one that was ticked. Values are worked out before anything is deleted.
    `df` is not changed.
    """
    done = {"rows": 0, "filled": 0, "dropped": []}
    blank = mostly_empty(df)
    picked = [t for t in columns if len(t) == 5 and t[0] in df.columns]
    advice = advise(df) if len(picked) < len(columns) else pd.DataFrame(columns=COLUMNS)
    now = {(r.Column, r.Recommendation, r.How) for r in advice.itertuples()}
    todo = [t for t in columns if t in picked or tuple(t) in now]
    d = df[~blank]
    dates = infer.date_columns(d) if todo else []
    out, gone = df.copy(deep=False), blank.copy() if blank_rows else pd.Series(False, index=df.index)
    for c, what, *more in todo:
        if what == DELETE:
            gone |= df[c].isna() & ~blank
        elif what == COLUMN:
            done["dropped"].append(c)
        elif what != LEAVE:
            try:
                new = _filled(d, c, dates) if what == IMPUTE else _chosen(d, (c, what, *more))
            except ValueError:           # a value that does not fit: the page says so
                continue
            done["filled"] += int(d[c].isna().sum() - new.isna().sum())
            out[c] = new if not blank.any() else new.reindex(df.index)
            if blank.any() and not blank_rows:             # half records keep what they had
                out[c] = out[c].astype(object).where(~blank, df[c].astype(object)).astype(out[c].dtype)
    if len(done["dropped"]) == len(df.columns) or gone.all():
        return df, {"rows": 0, "filled": 0, "dropped": []}
    done["rows"] = int(gone.sum())
    out = out.drop(columns=done["dropped"])
    return (out[~gone].reset_index(drop=True) if done["rows"] else out), done


def advise(df: pd.DataFrame) -> pd.DataFrame:
    """One row of advice per column with missing values, the most missing first. Rows that are mostly empty are set aside first."""
    d = df[~mostly_empty(df)]
    todo = [c for c in df if d[c].isna().any()]
    if not todo:
        return pd.DataFrame(columns=COLUMNS)
    dates = infer.date_columns(d)
    looks = d if len(d) <= LARGE else d.sample(LARGE, random_state=0).sort_index()       # patterns show in a sample; counts and values use all rows
    advice, small = {}, []
    for c in todo:
        m, v = d[c].isna(), d[c].dropna()
        share = m.mean()
        if v.empty:
            advice[c] = (COLUMN, "", "It has no values at all.")
        elif text := _stops(d, c, dates):
            advice[c] = (LEAVE, "", text)
        elif (g := _group(looks, c)) and g[2] >= 0.9:
            advice[c] = (LEAVE, "", f"Hardly any values where {g[0]} is {g[1]} ({g[2]:.0%} missing). It may not apply there or was never recorded, and deleting the rows would remove that group.")
        elif share > HALF:
            advice[c] = (COLUMN, "", "More than half is missing, so filled-in values would outnumber the real ones. Keep it only if you can find the source.")
        else:
            words = v.head(200).astype(str).str.split().str.len().mean() if infer.is_text(v) else 1
            is_date = c in dates and not infer.is_year(d[c])
            if is_date or words > 4 or infer.is_identifier(looks[c], looks):
                what = "A date" if is_date else "Free text" if words > 4 else "A name or an ID"
                advice[c] = (DELETE, "", f"{what} cannot be guessed, and few rows are affected.") if share <= FEW and words <= 4 else \
                            (LEAVE, "", f"{what} cannot be guessed. Leave the rows out only where you need this column.")
            elif g:
                how, why = _fill(d, c, dates)
                advice[c] = (IMPUTE, how, f"Missing more often where {g[0]} is {g[1]} ({g[2]:.0%}), so deleting the rows would skew the numbers. {why}")
            elif share <= FEW and len(d) >= SMALL:
                small.append(c)
            else:
                how, why = _fill(d, c, dates)
                advice[c] = (IMPUTE, how, (f"Deleting would cost {share:.0%} of the rows. " if share > FEW else "The file is small, so every row counts. ") + why)
    # Few in each column can be many together: delete for the smallest first, and impute the rest
    gone = d[[c for c in advice if advice[c][0] == DELETE]].isna().any(axis=1)
    for c in sorted(small, key=lambda c: d[c].isna().sum()):
        if (gone | d[c].isna()).mean() <= MOST_LOST:
            gone |= d[c].isna()
            advice[c] = (DELETE, "", "Few rows, and no pattern in which ones are missing, so the rest still gives the right picture.")
        else:
            how, why = _fill(d, c, dates)
            advice[c] = (IMPUTE, how, f"Few rows here, but with the other columns more than {MOST_LOST:.0%} of the rows would be deleted. {why}")
    out = pd.DataFrame([(c, int(d[c].isna().sum()), d[c].isna().mean(), *advice[c]) for c in todo], columns=COLUMNS)
    return out.sort_values("Missing", ascending=False, kind="stable").reset_index(drop=True)


def rows_deleted(df: pd.DataFrame, advice: pd.DataFrame) -> int:
    """How many rows are deleted in all if the advice is followed. A row that is empty in two columns counts once."""
    empty = mostly_empty(df)
    return int((empty | df[list(advice.Column[advice.Recommendation == DELETE])].isna().any(axis=1)).sum())


def summary(df: pd.DataFrame, advice: pd.DataFrame) -> str:
    """The advice in words, as Markdown."""
    blank = int(mostly_empty(df).sum())
    if advice.empty and not blank:
        return "There are no missing values in this file, so there is nothing to delete or impute."
    lines = [f"- **{blank:,} rows are mostly empty:** delete them first. The advice below is for the other rows."] if blank else []
    lines += [f"- **{r.Column}** ({r.Missing:,} missing, {r.Share:.1%}): **{r.Recommendation.lower()}**" + (f". {r.How}" if r.How else "") + f". {r.Why}" for r in advice.itertuples()]
    if n := rows_deleted(df, advice):
        lines.append(f"\nFollowing this deletes {n:,} of {len(df):,} rows ({n / len(df):.1%}).")
    return "\n".join(lines)


CAUTION = ("Find out why the values are missing first: empty is not the same as 0. Do not impute the column you want to predict; delete those rows instead. "
           "Filled-in amounts end up in totals, so do not impute accounting figures you will report.")

ABOUT = re.compile(r"\b(missing|nulls?|nans?|empty|blanks?|imput\w*|mangl\w*|tomme?)\b", re.I)
ACTION = re.compile(r"\b(should|recommend\w*|suggest\w*|handle|deal|delete|drop|remove|fill|impute|do (?:with|about)|bør\w*|skal\w*|gjør\w*|gjøre\w*|slett\w*|fyll\w*|imputer\w*|håndter\w*|anbefal\w*)\b", re.I)


def is_asked(question: str) -> bool:
    """True for "what should I do with the missing values?", but not for "how many are missing?" or "what is imputation?"."""
    return bool(ABOUT.search(question) and ACTION.search(question))
