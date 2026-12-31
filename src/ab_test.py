"""A/B tests: plan the size, check that the experiment can be trusted, measure the effect, follow it over time and split it in segments.
A change is always variant minus control."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src import infer
from src import stats_tests as t

YES_NO, AMOUNT, RATIO = "Yes or no", "Amount", "Ratio of two columns"
UP, DOWN = "Higher is better", "Lower is better"
OK, WATCH, BAD = "✅ OK", "⚠️ Look at", "❌ Do not trust"
WIN, SMALL, LOSS, SAME, OPEN, BROKEN = "Better", "Better, but little", "Worse", "No difference that matters", "Undecided", "Cannot be trusted"


# -----------------------------------------------------------------------------
# Plan
# -----------------------------------------------------------------------------
def _z(level: float, power: float, two_sided: bool, comparisons: int) -> float:
    return stats.norm.ppf(1 - (1 - level) / comparisons / (2 if two_sided else 1)) + stats.norm.ppf(power)


def rows_needed(base: float, change: float, sd: float | None = None, level=0.95, power=0.8, variants: int = 1, control_share: float | None = None, two_sided=True) -> dict:
    """Rows per group to see `change` (absolute). `sd` None means a share. Several variants share the risk of a chance finding."""
    if not change:
        raise ValueError("The change must be different from 0.")
    new = base + change
    if sd is None and not (0 < base < 1 and 0 < new < 1):
        raise ValueError("Both the present share and the new one must be between 0 and 100%.")
    if sd is not None and not sd > 0:
        raise ValueError("The standard deviation must be above 0.")
    first = 1 / (variants + 1) if control_share is None else control_share
    rest = (1 - first) / variants
    v0, v1 = (base * (1 - base), new * (1 - new)) if sd is None else (sd ** 2, sd ** 2)
    total = _z(level, power, two_sided, variants) ** 2 * (v0 / first + v1 / rest) / change ** 2
    return {"control": int(np.ceil(total * first)), "variant": int(np.ceil(total * rest)), "total": int(np.ceil(total * first)) + variants * int(np.ceil(total * rest))}


def visible_change(base: float, n0, n1, sd: float | None = None, level=0.95, power=0.8, variants=1, two_sided=True):
    """The smallest change that these rows show with the given chance."""
    v = base * (1 - base) if sd is None else sd ** 2
    return _z(level, power, two_sided, variants) * np.sqrt(v / np.asarray(n0, float) + v / np.asarray(n1, float))


def days_needed(total: int, per_day: float, whole_weeks: bool = True) -> int:
    if not per_day > 0:
        raise ValueError("The number of new people per day must be above 0.")
    days = int(np.ceil(total / per_day))
    return int(np.ceil(days / 7) * 7) if whole_weeks else days


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
@dataclass
class Metric:
    name: str
    kind: str
    column: object
    hit: object = None            # the value that counts as yes
    under: object = None          # what a ratio is divided by
    better: str = UP


def group_columns(df: pd.DataFrame) -> list:
    """Columns that could say who saw what: 2 to 6 values, each on many rows. The most even split first, as tests are usually split evenly."""
    out = []
    for c in df.columns:
        size = df[c].value_counts()
        if 2 <= len(size) <= 6 and size.min() >= 10 and not pd.api.types.is_float_dtype(df[c]):
            out.append((abs(size / size.sum() - 1 / len(size)).max(), c))
    return [c for _, c in sorted(out, key=lambda x: x[0])]


CONTROL_WORDS = {"control", "old", "original", "current", "existing", "baseline", "standard", "before", "placebo", "default", "a", "0", "false", "no"}


def likely_control(names: list) -> tuple:
    """The group that is most likely the version in use today, judged by what the groups are called, and whether the name says so. Otherwise the first."""
    for n in names:
        if str(n).lower() in CONTROL_WORDS or n == 0:
            return n, True
    for n in names:
        if set(re.findall(r"[^\W_]+", str(n).lower())) & (CONTROL_WORDS - {"a", "0", "no"}):
            return n, True
    return names[0], False


def yes_no(s: pd.Series):
    """The value that counts as yes in a column with two values, or None. 1 and True are yes; otherwise the rarer value."""
    v = s.dropna()
    if v.nunique() != 2:
        return None
    return max(v.unique()) if set(v.unique()) <= {0, 1} else v.value_counts().index[-1]


def metric_columns(df: pd.DataFrame, group) -> list:
    """Columns that can be measured: two values, or a number that is not a code or an ID."""
    return [c for c in df.columns if c != group and (yes_no(df[c]) is not None or pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 2 and not infer.is_identifier(df[c], df))]


def values(df: pd.DataFrame, m: Metric) -> pd.Series:
    if m.kind == YES_NO:
        return (df[m.column] == m.hit).astype(float).where(df[m.column].notna())
    return df[m.column].astype(float)


def per_unit(df: pd.DataFrame, group, unit, metrics: list, extra: list = ()) -> tuple[pd.DataFrame, int]:
    """One row per person. Several rows from the same person are not independent, and would make chance look like an effect.
    Yes or no: yes at least once. Amounts and the parts of a ratio: the sum. Also the number of people who are in more than one group; they are left out."""
    d = pd.DataFrame({"_unit": df[unit], "_group": df[group]})
    how = {}
    for i, m in enumerate(metrics):
        d[f"m{i}"], how[f"m{i}"] = values(df, m), "max" if m.kind == YES_NO else lambda s: s.sum(min_count=1)
        if m.kind == RATIO:
            d[f"u{i}"], how[f"u{i}"] = df[m.under].astype(float), lambda s: s.sum(min_count=1)
    for c in extra:
        d[c], how[c] = df[c], "first"
    d = d.dropna(subset=["_unit", "_group"])
    seen = d.groupby("_unit")._group.nunique()
    mixed = seen.index[seen > 1]
    d = d[~d._unit.isin(mixed)]
    return d.groupby("_unit", observed=True).agg({"_group": "first", **how}).reset_index(drop=True), len(mixed)


def per_row(df: pd.DataFrame, group, metrics: list, extra: list = ()) -> pd.DataFrame:
    d = pd.DataFrame({"_group": df[group]})
    for i, m in enumerate(metrics):
        d[f"m{i}"] = values(df, m)
        if m.kind == RATIO:
            d[f"u{i}"] = df[m.under].astype(float)
    return d.join(df[[c for c in extra if c not in d]]).dropna(subset=["_group"])


# -----------------------------------------------------------------------------
# Can the experiment be trusted?
# -----------------------------------------------------------------------------
def split_check(sizes: dict, planned: dict | None = None) -> tuple:
    """(status, p, text). More or fewer rows in a group than planned means that something decides who is counted."""
    n = np.array(list(sizes.values()), float)
    want = np.array([planned[k] for k in sizes], float) if planned else np.ones(len(n))
    p = float(stats.chisquare(n, n.sum() * want / want.sum()).pvalue)
    shares = ", ".join(f"{k} {v / n.sum():.1%}" for k, v in sizes.items())
    if p < 0.001:                                            # the usual limit: this check must rarely cry wolf
        return BAD, p, f"{shares}. A split this uneven hardly happens by chance (p {t.show_p(p)}). Some people are lost or counted twice in one group. Find out why before reading the result."
    return OK, p, f"{shares}. As expected from an even split." if not planned else f"{shares}. As planned."


def balance(d: pd.DataFrame, columns: list, control, group="_group") -> pd.DataFrame:
    """Were the groups alike before the test? Difference in standard deviations, per column that the test cannot have changed."""
    rows, base = [], d[d[group] == control]
    for c in columns:
        s = d[c]
        parts = {None: s.astype(float)} if pd.api.types.is_numeric_dtype(s) and s.nunique() > 2 else {v: (s == v).astype(float).where(s.notna()) for v in s.dropna().value_counts().index[:8]}
        for g in [x for x in d[group].unique() if x != control]:
            worst = max(((abs(gap), gap, v, x) for v, x in parts.items() for gap in [_gap(x[d[group] == g], x[base.index])]), key=lambda r: r[0])
            a, b = worst[3][d[group] == g].dropna(), worst[3][base.index].dropna()
            p = float(stats.ttest_ind(a, b, equal_var=False).pvalue) if min(len(a), len(b)) > 2 and (a.std() > 0 or b.std() > 0) else 1.0
            rows.append({"Column": str(c) if worst[2] is None else f"{c} = {worst[2]}", "Variant": g, "Difference (SD)": worst[1], "p": min(1.0, p * len(parts))})
    out = pd.DataFrame(rows, columns=["Column", "Variant", "Difference (SD)", "p"])
    if len(out):
        out["p"] = multipletests(out.p, method="holm")[1]
        out["Status"] = np.where((out.p < 0.01) & (out["Difference (SD)"].abs() > 0.1), WATCH, OK)
    return out.sort_values("Difference (SD)", key=abs, ascending=False, ignore_index=True)


def _gap(a: pd.Series, b: pd.Series) -> float:
    sd = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0


# -----------------------------------------------------------------------------
# The effect
# -----------------------------------------------------------------------------
@dataclass
class Effect:
    metric: Metric
    variant: str
    control: str
    n1: int
    n0: int
    mean1: float
    mean0: float
    diff: float
    se: float
    low: float
    high: float
    p: float
    level: float
    rel: float | None             # relative to the control
    rel_low: float | None
    rel_high: float | None
    better: float                 # probability that the variant is better
    risk: float                   # expected loss when the variant is chosen
    visible: float                # the smallest change this many rows show in 8 of 10 cases
    p_adj: float = 1.0
    checks: list = field(default_factory=list)
    saved: float | None = None    # share of the variance removed by the earlier measurement

    @property
    def share(self) -> bool:
        return self.metric.kind == YES_NO

    @property
    def found(self) -> bool:
        return self.p_adj < 1 - self.level


def _straight(num: pd.Series, den: pd.Series) -> pd.Series:
    """A ratio of sums as one value per person, with the right mean and spread (the delta method)."""
    ok = num.notna() & den.notna()
    num, den = num[ok], den[ok]
    if not den.sum() > 0:
        raise ValueError("The column to divide by must have a sum above 0 in every group.")
    r = num.sum() / den.sum()
    return r + (num - r * den) / den.mean()


def adjust(y: pd.Series, before: pd.Series, group: pd.Series) -> tuple[pd.Series, float]:
    """CUPED: takes away what was already known from before the test. The effect stays the same, but the uncertainty shrinks."""
    ok = y.notna() & before.notna()
    x = before.where(ok, before[ok].mean())                 # those without an earlier value keep their own
    inside = lambda s: s - s.groupby(group).transform("mean")
    a, b = inside(x[y.notna()]), inside(y[y.notna()])
    theta = float((a * b).sum() / (a * a).sum()) if (a * a).sum() > 0 else 0.0
    new = y - theta * (x - x[y.notna()].mean())
    return new, float(1 - inside(new[y.notna()]).var() / b.var()) if b.var() > 0 else 0.0


def effect(d: pd.DataFrame, i: int, m: Metric, variant, control, level=0.95, before=None, cap: float | None = None) -> Effect:
    """Variant minus control for metric number i in a table from per_row or per_unit."""
    d = d[d._group.isin([variant, control])]
    y, saved, one = d[f"m{i}"], None, d._group == variant
    if m.kind == RATIO:
        y = pd.concat([_straight(d[f"m{i}"][k], d[f"u{i}"][k]) for k in (one, ~one)]).reindex(d.index)
    if cap and m.kind == AMOUNT:
        y = y.clip(upper=y.quantile(cap))
    if before is not None:
        y, saved = adjust(y, d[before].astype(float), d._group)
    a, b = y[one].dropna(), y[~one].dropna()
    if min(len(a), len(b)) < 10:
        raise ValueError(f"{m.name}: needs at least 10 rows in each group.")
    names = (str(variant), str(control))
    r = t.two_shares(int(a.sum()), len(a), int(b.sum()), len(b), names, "two", level) if m.kind == YES_NO and before is None else t.two_means(a, b, names, 0.0, "two", level)
    s1, s0 = a.std() / np.sqrt(len(a)), b.std() / np.sqrt(len(b))
    return _finish(m, names, len(a), len(b), float(a.mean()), float(b.mean()), s1, s0, r, level, (int(a.sum()), int(b.sum())) if m.kind == YES_NO and before is None else None, saved)


def typed(name: str, control: tuple, variant: tuple, names=("Variant", "Control"), level=0.95, better=UP) -> Effect:
    """From numbers only: (hits, people) for each group."""
    (k0, n0), (k1, n1) = control, variant
    if not (0 <= k0 <= n0 and 0 <= k1 <= n1 and min(n0, n1) >= 10):
        raise ValueError("Each group needs at least 10 people, and there cannot be more hits than people.")
    r = t.two_shares(k1, n1, k0, n0, names, "two", level)
    p1, p0 = k1 / n1, k0 / n0
    e = _finish(Metric(name, YES_NO, None, better=better), names, n1, n0, p1, p0, np.sqrt(p1 * (1 - p1) / n1), np.sqrt(p0 * (1 - p0) / n0), r, level, (k1, k0), None)
    e.p_adj = e.p
    return e


def _finish(m, names, n1, n0, m1, m0, s1, s0, r, level, hits, saved) -> Effect:
    se, z = float(np.hypot(s1, s0)), stats.norm.ppf(1 - (1 - level) / 2)
    rel = low = high = None
    if m0 > 0:
        rel = m1 / m0 - 1
        if m1 > 0 and s0 / m0 < 0.3 and s1 / m1 < 0.3:       # on the log scale, where a ratio is even
            w = z * np.hypot(s1 / m1, s0 / m0)
            low, high = float(np.exp(np.log(m1 / m0) - w) - 1), float(np.exp(np.log(m1 / m0) + w) - 1)
    sign = 1 if m.better == UP else -1
    if hits:                                                  # small samples are uneven, so draw from the exact shapes
        rng = np.random.default_rng(42)
        gain = sign * (rng.beta(hits[0] + 1, n1 - hits[0] + 1, 100_000) - rng.beta(hits[1] + 1, n0 - hits[1] + 1, 100_000))
        better, risk = float((gain > 0).mean()), float(np.maximum(-gain, 0).mean())
    else:
        g = sign * (m1 - m0)
        better, risk = float(stats.norm.cdf(g / se)), float(se * stats.norm.pdf(g / se) - g * stats.norm.sf(g / se))
    return Effect(m, names[0], names[1], n1, n0, m1, m0, m1 - m0, se, float(r.low), float(r.high), float(r.p), level, rel, low, high, better, risk, float(_z(level, 0.8, True, 1) * se), 1.0, r.checks, saved)


def effects(d: pd.DataFrame, metrics: list, control, level=0.95, before: dict | None = None, cap=None) -> list:
    """Every variant against the control for every metric. The first metric decides; its p-values are adjusted for the number of variants.
    The others are adjusted together, so that many metrics do not turn chance into a finding."""
    out = [effect(d, i, m, v, control, level, (before or {}).get(i), cap) for i, m in enumerate(metrics) for v in sorted((g for g in d._group.unique() if g != control), key=str)]
    first = [e for e in out if e.metric is metrics[0]]
    for part in (first, [e for e in out if e.metric is not metrics[0]]):
        if part:
            for e, p in zip(part, multipletests([e.p for e in part], method="holm")[1]):
                e.p_adj = float(p)
    return out


def verdict(e: Effect, matters: float, trusted: bool = True) -> tuple[str, str]:
    """(word, sentence). `matters`: the smallest change worth acting on, relative to the control (0.05 = 5%)."""
    if not trusted:
        return BROKEN, "The groups do not have the sizes they should have, so the difference can come from who was counted. Fix the cause and run the test again."
    sign, least = 1 if e.metric.better == UP else -1, matters * abs(e.mean0)
    gain, worst, top = sign * e.diff, min(sign * e.low, sign * e.high), max(sign * e.low, sign * e.high)
    if e.found and gain > 0:
        if gain < least:
            return SMALL, "The variant is better, but by less than what you said matters. Choose it only if it costs nothing."
        return WIN, "The variant is better, and by enough to matter." + (" The true change can still be smaller than what matters." if worst < least else "")
    if e.found:
        return LOSS, "The variant is worse. Keep the control."
    if -least < worst and top < least:
        return SAME, "Any difference is smaller than what matters. Choose the cheaper or simpler one."
    more = rows_more(e, least)
    return OPEN, f"The test cannot tell. {f'About {more:,} more people per group are needed to see a change that matters' if more > 0 else 'There were enough people to see a change that matters in 8 of 10 cases, so a large effect is unlikely'}."


def rows_more(e: Effect, least: float) -> int:
    """More rows per group to see the smallest change that matters in 8 of 10 cases."""
    if not least > 0:
        return 0
    n = 2 / (1 / e.n1 + 1 / e.n0)
    return max(0, int(np.ceil(n * (e.visible / least) ** 2 - n)))


# -----------------------------------------------------------------------------
# Over time
# -----------------------------------------------------------------------------
def always_valid(diff, se, scale: float, level=0.95):
    """Half the width of an interval that holds no matter how often you look (a normal mixture). `scale`: the size of change you look for, set before the test."""
    v, s = np.asarray(se, float) ** 2, scale ** 2
    return np.sqrt((v + s) * v / s * np.log((v + s) / (v * (1 - level) ** 2)))


def over_time(d: pd.DataFrame, i: int, m: Metric, day: pd.Series, variant, control, matters: float, level=0.95) -> pd.DataFrame:
    """The change up to and including each day, with the ordinary interval and the one that allows daily looks. Also the change on each day alone."""
    use = d._group.isin([variant, control]) & day.notna()
    d, when = d[use], pd.to_datetime(day[use]).dt.normalize()
    rows, z = [], stats.norm.ppf(1 - (1 - level) / 2)
    y, x, one = d[f"m{i}"].astype(float), d[f"u{i}"].astype(float) if m.kind == RATIO else pd.Series(1.0, d.index), d._group == variant
    ok = y.notna() & x.notna()
    parts = pd.DataFrame({"day": when[ok], "one": one[ok], "n": 1.0, "y": y[ok], "x": x[ok], "yy": y[ok] ** 2, "xx": x[ok] ** 2, "xy": y[ok] * x[ok]})
    each = parts.groupby(["day", "one"])[["n", "y", "x", "yy", "xx", "xy"]].sum().unstack("one", fill_value=0.0)
    if len(each) < 3:
        raise ValueError("Needs at least 3 days with people in both groups.")
    grown = each.cumsum()

    def side(row, k):
        n, sy, sx, yy, xx, xy = (row[(c, k)] for c in ("n", "y", "x", "yy", "xx", "xy"))
        if n < 2 or sx <= 0:
            return np.nan, np.nan
        r = sy / sx
        return r, max(yy - 2 * r * xy + r * r * xx, 0) / (n - 1) / n / (sx / n) ** 2
    least = matters * abs(side(grown.iloc[-1], False)[0])
    for when, (_, now), (_, alone) in zip(each.index, grown.iterrows(), each.iterrows()):
        (a, va), (b, vb), (c, _), (e, _) = side(now, True), side(now, False), side(alone, True), side(alone, False)
        se = np.sqrt(va + vb)
        enough = min(now[("n", True)], now[("n", False)]) >= 10 and se > 0
        wide = float(always_valid(a - b, se, max(least, 1e-12), level)) if enough else np.nan
        rows.append({"Day": when, "People": int(now["n"].sum()), "Change": a - b if enough else np.nan, "Low": a - b - z * se if enough else np.nan, "High": a - b + z * se if enough else np.nan,
                     "Safe low": a - b - wide, "Safe high": a - b + wide, "That day": c - e})
    return pd.DataFrame(rows)


def early_stop(looks: pd.DataFrame) -> dict:
    """The first day on which each kind of interval left out 0, and how often the ordinary one changed its mind."""
    plain = (looks.Low > 0) | (looks.High < 0)
    safe = (looks["Safe low"] > 0) | (looks["Safe high"] < 0)
    return {"plain": looks.Day[plain].min() if plain.any() else None, "safe": looks.Day[safe].min() if safe.any() else None, "flips": int((plain.astype(int).diff().abs() == 1).sum())}


def fades(looks: pd.DataFrame) -> tuple[float, float]:
    """(change per day, p) in the daily changes: news wears off, and habits take time."""
    d = looks["That day"].dropna()
    if len(d) < 7:
        return 0.0, 1.0
    r = stats.spearmanr(np.arange(len(d)), d)
    return float(np.polyfit(np.arange(len(d)), d, 1)[0]), float(r.pvalue)


def looks_risk(looks: int, level=0.95, times: int = 4000) -> float:
    """How often a test without any effect shows a finding on at least one of `looks` evenly spaced looks."""
    steps = np.random.default_rng(42).normal(size=(times, looks)).cumsum(1) / np.sqrt(np.arange(1, looks + 1))
    return float((abs(steps) > stats.norm.ppf(1 - (1 - level) / 2)).any(1).mean())


# -----------------------------------------------------------------------------
# Segments
# -----------------------------------------------------------------------------
def segments(d: pd.DataFrame, i: int, m: Metric, by, variant, control, level=0.95, most: int = 12) -> tuple[pd.DataFrame, float]:
    """The change in each part of the rows, and the p-value for the change being the same everywhere (Cochran's Q)."""
    s = d[by]
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > most:
        s = pd.qcut(s.astype(float), 4, duplicates="drop")
        order = [f"{x.left:,.4g} to {x.right:,.4g}" for x in s.cat.categories]
        s = s.map(lambda x: f"{x.left:,.4g} to {x.right:,.4g}")
    else:
        order = list(s.dropna().value_counts().index[:most])
        order = sorted(order) if pd.api.types.is_numeric_dtype(s) else order
    s, rows = s.astype(object), []
    for name in dict.fromkeys(order):
        try:
            e = effect(d[s == name], i, m, variant, control, level)
        except ValueError:
            continue
        if e.se > 0:
            rows.append({"Segment": str(name), "People": e.n1 + e.n0, "Control": e.mean0, "Variant": e.mean1, "Change": e.diff, "From": e.low, "To": e.high, "p": e.p, "_se": e.se})
    if len(rows) < 2:
        raise ValueError("Needs at least two segments with 10 people in each group and different answers.")
    out = pd.DataFrame(rows)
    w = 1 / out._se ** 2
    q = float((w * (out.Change - (w * out.Change).sum() / w.sum()) ** 2).sum())
    out["p"] = multipletests(out.p, method="holm")[1]
    return out.drop(columns="_se"), float(stats.chi2.sf(q, len(out) - 1))


# -----------------------------------------------------------------------------
# In words
# -----------------------------------------------------------------------------
def show(v: float, share: bool, sign: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    if share:
        return f"{100 * v:{'+' if sign else ''}.2f} pp" if sign else f"{v:.2%}"
    return f"{v:{'+' if sign else ''},.4g}" if abs(v) < 1e4 else f"{v:{'+' if sign else ''},.0f}"


def facts(found: list, matters: float, checks: list) -> tuple[str, bool]:
    """For the language model: results only. Also whether all is well."""
    trusted = all(c[1] != BAD for c in checks)
    first = [e for e in found if e.metric is found[0].metric]
    said = [(e, *verdict(e, matters, trusted)) for e in first]
    lines = [f"Result: an A/B test. The main measure is {found[0].metric.name} ({found[0].metric.better.lower()}).", "Verdict: " + " ".join(f"{e.variant} against {e.control}: {w}. {s}" for e, w, s in said)]
    for e in found:
        rel = f", {e.rel:+.1%} relative to {e.control}" if e.rel is not None else ""
        lines.append(f"- {e.metric.name}, {e.variant}: {show(e.mean1, e.share)} against {show(e.mean0, e.share)}{rel}. " + ("A real difference." if e.found else "Can be chance."))
    lines += [f"- Check: {c[0]}: look at. {c[2]}" for c in checks if c[1] != OK]
    lines.append("Advice: " + ("Find the cause of the uneven groups first." if not trusted else "Introduce the variant and keep following the measure." if said[0][1] == WIN else "Keep the control." if said[0][1] in (LOSS, SMALL, SAME) else "Do not decide yet. Collect the planned number of people before you look again."))
    return "\n".join(lines), trusted and said[0][1] == WIN and all(c[1] == OK for c in checks)
