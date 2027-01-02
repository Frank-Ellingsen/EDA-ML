"""What a dashboard shows for a table: chosen from the values, so it works for files nobody has seen. Calculations only; no screen."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import business as biz
from src import demo, infer
from src import time_profile as tp
from src.quality import outliers

SUM, MEAN, MEDIAN, MIN, MAX, COUNT = "Sum", "Average", "Median", "Minimum", "Maximum", "Rows"
WAYS = [SUM, MEAN, MEDIAN, MIN, MAX, COUNT]
TREND, GROUPS, SPREAD, BOX, RELATION, CORRELATION, GRID, BUDGET, VARIANCE = (
    "Trend over time", "Compare groups", "Distribution", "Spread per group", "Two measures", "Correlations", "Two groups at once", "Budget against actual", "Variance per group")
MOST_GROUPS, MOST_BARS, MOST_CARDS = 200, 12, 12
OTHER, EMPTY = "All others", "(empty)"


class Nothing(ValueError):
    """There is nothing to show, and why."""


def text(v) -> str:
    """The name of a group on the screen. 1 and 1.0 are the same group."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return EMPTY
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _codes(df: pd.DataFrame, measures: list) -> set:
    """Whole numbers that stand for one name each, like the number of a restaurant next to its name."""
    names = [pd.factorize(df[c])[0] for c in df.columns if infer.is_text(df[c]) and df[c].nunique() > 12]
    out = set()
    for c in measures:
        v = df[c].dropna()
        if names and 12 < v.nunique() < len(v) and (v % 1 == 0).all():
            a = pd.factorize(df[c])[0]
            if any(len(pd.DataFrame({"a": a, "b": b}).drop_duplicates()) == a.max() + 1 <= 1.1 * (b.max() + 1) for b in names):        # one name can have two numbers
                out.add(c)
    return out


def dated(df: pd.DataFrame) -> pd.DataFrame:
    """Dates written as text are read once here. Every rule below asks for them again."""
    text_dates = {c: infer.parse_dates(df[c]) for c in infer.date_columns(df) if not pd.api.types.is_datetime64_any_dtype(df[c])}
    return df.assign(**{str(c): v for c, v in text_dates.items()}) if text_dates and all(isinstance(c, str) for c in text_dates) else df


def roles(df: pd.DataFrame, pair: dict | None = None) -> dict:
    """Dates, measures and groups, judged from the values. `pair` is the budget and the actual, found in the file as it is: they cannot be told apart after months without amounts are emptied."""
    dates = infer.date_columns(df)
    keys = infer.line_columns(df, dates[0]) if dates else []
    head = df.iloc[:60_000]
    whole = lambda c: df[c].nunique() <= 12 and (df[c].dropna() % 1 == 0).all()
    measures = [c for c in infer.measures(df) if c not in dates and c not in keys and df[c].nunique() > 1 and not infer.is_identifier(head[c], head) and not infer.is_year(df[c])]
    measures = [c for c in measures if c not in _codes(df, measures)]
    groups = []
    for c in df.columns:
        n = df[c].nunique()
        if c in dates or not 2 <= n <= MOST_GROUPS or n > len(df) / 2 or infer.is_text(df[c]) and df[c].dropna().astype(str).str.len().mean() > 60:
            continue
        number = pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        if not number or c in keys or whole(c) or infer.is_year(df[c]):
            groups.append((number, not 3 <= n <= 30, n, c))
    groups = [c for *_, c in sorted(groups, key=lambda x: x[:3])]
    # a number with few whole values is a measure only when there is nothing better to add up
    rest = [c for c in measures if not whole(c)]
    if rest:                                # and one with two or three values, like a channel 1 or 2, is a group. 0 and 1 give a share
        measures = [c for c in measures if c in rest or c not in groups or df[c].nunique() > 3 or set(df[c].dropna().unique()) <= {0, 1}]
    return {"date": dates[0] if dates else None, "measures": rest + [c for c in measures if whole(c)], "groups": groups, "keys": keys,
            "budget": {k: pair[k] for k in ("budget", "actual")} if pair else None}


def _adds_up(v: pd.Series) -> bool:
    """Without dates nothing shows whether a number may be added up. Amounts vary by more than their own size, while grades, weights and temperatures lie
    around a level. An average is never wrong, so a sum needs the evidence."""
    return bool(len(v) and v.nunique() > 12 and v.std() > 0.6 * abs(v.mean()))


def ready(df: pd.DataFrame, r: dict) -> tuple[pd.DataFrame, dict, list]:
    """(the table with `_t` as the date and running totals turned into what was added, measure -> how it is combined, notes).
    Groups that have only one value where the first measure is known are moved last in `r`: there is nothing to compare."""
    d, how, to_date = df.copy(), {}, []
    if r["date"] is not None:
        d["_t"] = infer.parse_dates(df[r["date"]])
    for c in r["measures"]:
        kind = infer.measure_kind(df, r["date"], c) if r["date"] is not None else None
        v = df[c].dropna()
        share = v.between(0, 1).all() and v.nunique() > 10
        if kind is not None and kind.how == "last":
            d[c] = biz.to_flow(df, r["date"], c)[0]
            how[c] = SUM
            to_date.append(str(c))
        else:
            rate = kind.average if kind is not None else share or bool(infer._RATE_HINT.search(infer._name(c))) or not _adds_up(v)
            two = set(df[c].dropna().unique()) <= {0, 1}
            how[c] = MEAN if rate or two else SUM
    if r["measures"]:
        known = df[r["budget"]["actual"] if r["budget"] else r["measures"][0]].notna()
        r["groups"].sort(key=lambda g: df.loc[known, g].nunique() < 2)
    return d, how, [f"Year to date in the file, but shown here as what was added in each period: {', '.join(to_date)}."] if to_date else []


def combine(g, how: str):
    return {SUM: lambda: g.sum(min_count=1), MEAN: g.mean, MEDIAN: g.median, MIN: g.min, MAX: g.max, COUNT: g.count}[how]()


def one(s: pd.Series, how: str) -> float:
    s = s.dropna()
    if how == COUNT:
        return float(len(s))
    return float({SUM: s.sum, MEAN: s.mean, MEDIAN: s.median, MIN: s.min, MAX: s.max}[how]()) if len(s) else np.nan


def narrow(d: pd.DataFrame, filters: dict, period: tuple | None = None, leave_out=None) -> pd.DataFrame:
    """The rows that pass the filters {column: [names of groups]}. `leave_out`: a column whose own filter is not used."""
    keep = pd.Series(True, d.index)
    for c, chosen in filters.items():
        if chosen and c != leave_out and c in d:
            keep &= d[c].map(text).astype(str).isin(chosen)
    if period and "_t" in d:
        a, b = period
        if a is not None:
            keep &= d._t >= pd.Timestamp(a)
        if b is not None:
            keep &= d._t < pd.Timestamp(b) + pd.Timedelta(days=1)
    return d[keep]


# ---- Numbers ----------------------------------------------------------------
def show(v, share: bool = False, sign: bool = False) -> str:
    """Short enough for a tile: 4.2M, 13.1K, 12.4%."""
    if v is None or not np.isfinite(v):
        return "–"
    plus = "+" if sign else ""
    if share:
        return f"{v:{plus}.1%}"
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e4, "K")):
        if abs(v) >= size:
            return f"{v / (1e3 if unit == 'K' else size):{plus},.1f}{unit}"
    return f"{v:{plus},.0f}" if float(v).is_integer() or abs(v) >= 1000 else f"{v:{plus},.3g}" if abs(v) < 1 else f"{v:{plus},.1f}"


def is_share(s: pd.Series) -> bool:
    v = s.dropna()
    return bool(len(v) and v.between(0, 1).all())


def over_time(d: pd.DataFrame, c, how: str, freq: str) -> tuple[pd.Series, list]:
    """The measure per period, without a jump over empty periods, and the periods where the data starts or stops inside."""
    d = d[d._t.notna() & d[c].notna()]
    if d.empty:
        raise Nothing("No rows with a date and a value are left.")
    s = combine(d.groupby(d._t.dt.to_period(tp.FREQUENCIES[freq][0]), observed=True)[c], how)
    s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq=s.index.freq))
    first, last = tp.incomplete_ends(d._t, freq)
    return s, ([s.index[0]] if first else []) + ([s.index[-1]] if last and len(s) > 1 else [])


def change(d: pd.DataFrame, c, how: str, freq: str) -> dict | None:
    """The last whole period against the one before."""
    try:
        s, part = over_time(d, c, how, freq)
    except Nothing:
        return None
    s = s.drop(index=part)
    if len(s) < 2 or s.iloc[-2:].isna().any():
        return None
    now, before = float(s.iloc[-1]), float(s.iloc[-2])
    return {"now": now, "before": before, "diff": now - before, "share": (now - before) / before if before > 0 else None, "period": name_of(s.index[-1]), "against": name_of(s.index[-2])}


def name_of(p: pd.Period) -> str:
    kind = p.freqstr[0]
    return f"{p.start_time:%b %Y}" if kind == "M" else f"Q{p.quarter} {p.year}" if kind == "Q" else str(p.year) if kind in "YA" else f"week {p.week}, {p.end_time.year}" if kind == "W" else f"{p.start_time:%d %b %Y}"


def figure_names(r: dict, how: dict) -> list:
    """Every key figure that can be chosen, the most useful first."""
    out = []
    for c in r["measures"][:8]:
        out += [(how[c], c), (MEAN if how[c] == SUM else MEDIAN, c)] + ([("Change", c)] if r["date"] is not None else []) + [("Unusual", c)]
        out += [(w, c) for w in (SUM, MEDIAN, MIN, MAX) if (w, c) not in out and not (w == SUM and how[c] == MEAN)]
    return ([("Variance", "")] if r["budget"] else []) + out + [(COUNT, "")]


def first_figures(r: dict, how: dict) -> list:
    if not r["measures"]:
        return [(COUNT, "")]
    a = r["budget"]["actual"] if r["budget"] and r["budget"]["actual"] in r["measures"] else r["measures"][0]
    out = [(how[a], a)] + ([("Variance", "")] if r["budget"] else [(MEAN if how[a] == SUM else MEDIAN, a)]) + ([("Change", a)] if r["date"] is not None else [])
    second = next((c for c in r["measures"] if c != a and (not r["budget"] or c != r["budget"]["budget"])), None)
    return (out + ([(how[second], second)] if second is not None and len(out) < 4 else []) + [("Unusual", a), (COUNT, "")])[:5]


def figure(d: pd.DataFrame, r: dict, how: dict, which: tuple, freq: str | None) -> dict:
    """{label, value, note} for one tile, with the label also split in `kind` and `of`, since names of columns can be long."""
    kind, c = which
    return {**_figure(d, r, how, kind, c, freq), "kind": {"Unusual": "Unusual rows"}.get(kind, kind), "of": str(c)}


def _figure(d: pd.DataFrame, r: dict, how: dict, kind: str, c, freq: str | None) -> dict:
    if kind == COUNT:
        return {"label": "Rows", "value": f"{len(d):,}", "note": ""}
    if kind == "Variance":
        b, a = r["budget"]["budget"], r["budget"]["actual"]
        both = d[[a, b]].dropna()
        diff, base = float(both[a].sum() - both[b].sum()), float(both[b].sum())
        return {"label": "Variance", "value": show(diff, sign=True), "note": f"{diff / base:+.1%} of budget. {a} − {b}" if base else f"{a} − {b}"}
    s = d[c]
    share = is_share(s) and how[c] == MEAN
    if kind == "Change":
        x = change(d, c, how[c], freq)
        if x is None:
            return {"label": f"Change in {c}", "value": "–", "note": "Needs two whole periods."}
        return {"label": f"Change in {c}", "value": f"{x['share']:+.1%}" if x["share"] is not None and not share else f"{100 * x['diff']:+.1f} pp" if share else show(x["diff"], sign=True), "note": f"{x['period']} against {x['against']}"}
    if kind == "Unusual":
        v = s.dropna().astype(float)
        far = outliers(v)[1] if len(v) >= 10 and v.nunique() > 10 else 0
        return {"label": f"Unusual in {c}", "value": f"{far:,} rows", "note": "more than 3 standard deviations from the average"}
    return {"label": f"{kind} of {c}", "value": show(one(s, kind), share and kind != SUM), "note": ""}


# ---- Tables behind the charts -----------------------------------------------
def by_group(d: pd.DataFrame, c, by, how: str, most: int = MOST_BARS) -> pd.DataFrame:
    """[Group, Value, Rows], the largest first. Small groups are put together only when they can be added up."""
    d = d[d[c].notna()]
    if d.empty:
        raise Nothing("No rows are left.")
    key = d[by].map(text).astype(str)
    g = d.groupby(key, observed=True)[c]
    t = pd.DataFrame({"Value": combine(g, how), "Rows": g.size()}).sort_values("Value", ascending=False, key=lambda s: s.abs() if how == SUM else s)
    top, rest = t.iloc[:most], t.iloc[most:]
    if len(rest) and how in (SUM, COUNT):
        top = pd.concat([top, pd.DataFrame({"Value": [rest.Value.sum()], "Rows": [rest.Rows.sum()]}, index=[OTHER])])
    out = top.rename_axis("Group").reset_index()
    out.attrs["left_out"] = 0 if how in (SUM, COUNT) else len(rest)
    return out


def variance(d: pd.DataFrame, r: dict, by, most: int = MOST_BARS) -> pd.DataFrame:
    """[Group, Budget, Actual, Variance]. Variance = actual − budget, so overspend is positive."""
    b, a = r["budget"]["budget"], r["budget"]["actual"]
    x = d[[a, b]].dropna()
    if x.empty:
        raise Nothing("No rows with both budget and actual are left.")
    t = x.groupby(d.loc[x.index, by].map(text).astype(str), observed=True)[[b, a]].sum().set_axis(["Budget", "Actual"], axis=1)
    t["Variance"] = t.Actual - t.Budget
    return t.reindex(t.Variance.abs().sort_values(ascending=False).index).head(most).sort_values("Variance", ascending=False).rename_axis("Group").reset_index()


def bins(d: pd.DataFrame, c) -> pd.DataFrame:
    """[From, To, Rows]. The far ends are put in the outer bins, so a few extreme rows do not flatten the rest."""
    v = d[c].dropna().astype(float)
    if v.empty:
        raise Nothing("No values are left.")
    if v.nunique() <= 12:
        n = v.value_counts().sort_index()
        return pd.DataFrame({"From": n.index, "To": n.index, "Rows": n.to_numpy()})
    low, high = v.quantile([0.005, 0.995])
    low, high = (v.min(), v.max()) if high <= low else (max(low - 0.1 * (high - low), v.min()), min(high + 0.1 * (high - low), v.max()))
    n, edge = np.histogram(v.clip(low, high), bins=min(30, max(8, int(np.sqrt(len(v))))))
    out = pd.DataFrame({"From": edge[:-1], "To": edge[1:], "Rows": n})
    out.attrs["beyond"] = int(((v < low) | (v > high)).sum())
    return out


def grid(d: pd.DataFrame, c, by, other, how: str) -> pd.DataFrame:
    d = d[d[c].notna()]
    if d.empty:
        raise Nothing("No rows are left.")
    a, b = (d[x].map(text).astype(str) for x in (by, other))
    a, b = (s.where(s.isin(s.value_counts().index[:MOST_BARS])) for s in (a, b))
    return combine(d.groupby([a.rename("a"), b.rename("b")], observed=True)[c], how).unstack("b")


def correlations(d: pd.DataFrame, measures: list) -> pd.DataFrame:
    use = [c for c in measures[:10] if d[c].nunique() > 2]
    if len(use) < 2 or len(d) < 5:
        raise Nothing("Needs two measures and at least five rows.")
    return d[use].astype(float).corr()


# ---- The layout -------------------------------------------------------------
def possible(r: dict) -> list:
    """The charts this table can carry."""
    m, g = len(r["measures"]), len(r["groups"])
    return [k for k, ok in ((TREND, m and r["date"] is not None), (GROUPS, m and g), (SPREAD, m), (BOX, m and g), (RELATION, m > 1), (CORRELATION, m > 1), (GRID, m and g > 1),
                            (BUDGET, r["budget"] and r["date"] is not None), (VARIANCE, r["budget"] and g)) if ok]


def card(kind: str, r: dict, how: dict, measure=None, by=None) -> dict:
    m, g = r["measures"], r["groups"]
    c = measure if measure in m else m[0] if m else None
    b = by if by in g else g[0] if g else None
    return {"kind": kind, "measure": c, "by": b, "other": next((x for x in (m if kind == RELATION else g) if x not in (c, b)), None), "how": how.get(c, SUM)}


def suggest(r: dict, how: dict) -> list:
    """The first dashboard: what the table is best suited for, at most six charts."""
    can, m, g = possible(r), r["measures"], r["groups"]
    a = r["budget"]["actual"] if r["budget"] and r["budget"]["actual"] in m else m[0] if m else None
    want = [TREND] if BUDGET not in can else [BUDGET]
    want += [VARIANCE] if VARIANCE in can else []
    want += [GROUPS, SPREAD, CORRELATION]
    out = [card(k, r, how, a) for k in want if k in can]
    if len(g) > 1 and GROUPS in can:
        out.append(card(GROUPS, r, how, a, g[1]))
    if RELATION in can and len(out) < 6:
        out.append(card(RELATION, r, how, a))
    return out[:6]


def signature(df: pd.DataFrame) -> str:
    """Files with the same columns share a layout, so next month's file opens with the dashboard of this month."""
    return hashlib.sha256("|".join(sorted(map(str, df.columns))).encode()).hexdigest()[:16]


def _path(home, sign: str) -> Path:
    return Path(home) / "dashboards" / f"{sign}.json"


def save(home, sign: str, layout: dict) -> None:
    """Names of columns and choices only. No rows from the file."""
    demo.no_saving()
    p = _path(home, sign)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(layout, ensure_ascii=False, default=str), encoding="utf-8")


def forget(home, sign: str) -> None:
    demo.no_saving()
    _path(home, sign).unlink(missing_ok=True)


def load(home, sign: str, r: dict, how: dict) -> dict | None:
    """The saved layout. Charts and figures that no longer fit the table are left out."""
    try:
        got = json.loads(_path(home, sign).read_text(encoding="utf-8"))
        names = {str(c): c for c in [*r["measures"], *r["groups"]]}
        cards = []
        for k in got["cards"]:
            c = {**k, **{x: names.get(str(k.get(x))) for x in ("measure", "by", "other")}}
            if c["kind"] in possible(r) and c["how"] in WAYS:
                cards.append({**card(c["kind"], r, how, c["measure"], c["by"]), **{x: c[x] for x in ("other", "how") if c[x] is not None}})
        can = figure_names(r, how)
        figures = [f for f in ((k, names.get(str(c), c)) for k, c in got["figures"]) if f in can]
        by = [names[str(c)] for c in got["filter_by"] if str(c) in names and names[str(c)] in r["groups"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return {"cards": cards[:MOST_CARDS], "figures": figures, "filter_by": by}


def facts(figures: list, titles: list, chosen: str) -> str:
    """For the language model: results only."""
    return "\n".join(["Result: a dashboard with key figures from one table.", f"Rows: {chosen}.", "Key figures:", *(f"- {f['label']}: {f['value']}" + (f" ({f['note']})" if f["note"] else "") for f in figures),
                      "What the charts show:", *(f"- {t}" for t in titles)])
