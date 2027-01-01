"""
Which types of analysis suit a file, best first, and why. Judged from the values, never from the names of columns or files.
What src.scan has measured is used again, so the heavy work is done once.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from src import ab_test, infer, readiness, recommend
from src import time_profile as tp
from src import trend_season as tr
from src.model_pipeline import build_preprocessor, build_schema, coerce_frame, suggest_features
from src.scan import GROUPS, PREDICT, UNUSUAL

STRONG, POSSIBLE, WEAK = "strong", "possible", "weak"
BUDGET, FORECAST, RECOMMEND, TEXT = "Budget against actual", "Time series forecasting", "Recommenders", "Text analysis"
CLASSIFY, REGRESS, CLUSTER = "Classification", "Regression", "Clustering"
COMPARE, AB, ODD = "Group comparison", "A/B testing", "Unusual rows"
# With the same level, what few files can be used for comes first
ORDER = [BUDGET, RECOMMEND, FORECAST, TEXT, CLASSIFY, REGRESS, CLUSTER, COMPARE, AB, ODD]
LEAST, PROBE, PERIODS, SHOWN = 50, 2000, 12, 3
LONGEST = 3000          # periods; a longer series is judged on the latest ones, and by day


@dataclass
class Fit:
    kind: str
    level: str
    why: str                # what was measured
    start: str              # the method to begin with
    page: str
    goal: dict = field(default_factory=dict)


@dataclass
class Advice:
    fits: list              # best first
    unsuited: dict          # type -> reason
    warning: str | None
    target: object          # the column the prediction is about
    choices: list           # columns that can be predicted instead

    def shown(self, always: str | None = None) -> list:
        """The best ones. `always` is a type the user has asked about."""
        top = self.fits[:SHOWN]
        asked = [f for f in self.fits[SHOWN:] if f.kind == always]
        return top[:SHOWN - 1] + asked if asked else top


def _level(value: float, strong: float, possible: float) -> str:
    return STRONG if value >= strong else POSSIBLE if value >= possible else WEAK


# ---- Time -------------------------------------------------------------------
def _series(df, date, x, lines) -> list:
    """[(values per period, name of the period)], on the finest step where hardly any period is empty. Times within a day are also judged by day,
    since the rhythm of the day and of the year do not show on the same step."""
    kind = infer.measure_kind(df, date, x, lines)
    t = infer.parse_dates(df[date]).dropna()
    if t.nunique() < PERIODS:
        return []
    base, out = tp.detect_granularity(t), []
    if tp.DAYS[base] < tp.DAYS["Hour"]:
        base = "Hour"
    days = (t.max() - t.min()).total_seconds() / 86400
    for step in [base, *[f for f in tp.FREQUENCIES if tp.DAYS[f] > tp.DAYS[base]]]:
        n = days / tp.DAYS[step]
        if n < PERIODS - 1.5:
            break
        if n > tp.MAX_PERIODS:
            continue
        y = tp.aggregate(df, date, x, step, kind.how, lines=lines if kind.how == "last" else (), average=kind.average).iloc[:, 0]
        first, last = tp.incomplete_ends(t, step)
        y = y.iloc[int(first):len(y) - int(last)].iloc[-LONGEST:]
        if len(y) >= PERIODS and y.notna().mean() >= 0.8 and y.nunique() > 2:
            out.append((y, step.lower()))
            if step not in tp.INTRADAY:
                break
    return out


def _forecast(df, dates, numbers) -> Fit | str:
    if not dates:
        return "no dates"
    if not numbers:
        return "no amount to follow over time"
    date, best = dates[0], None
    hidden, _ = tp.hide_unreported(df, date)
    lines = infer.line_columns(df, date)
    for x in numbers[:6]:
        try:
            for y, step in _series(hidden, date, x, lines):
                seasons, mode = tr.suggest(y)
                r2 = tr.explain(y, None, seasons, mode)["r2"]
                if best is None or r2 > best[0]:
                    best = (r2, x, y, step, seasons)
        except ValueError:          # too few values for a model, or dates that cannot be read
            continue
    if best is None:
        return f"{date} does not give at least {PERIODS} periods in a row with a value"
    r2, x, y, step, seasons = best
    names = " and ".join(tr.SEASONS[s][0].lower() for s in seasons)
    pattern = f"Trend and season ({names}) explain" if seasons else "A straight trend explains"
    level = _level(r2, 0.5, 0.2)
    if level == STRONG and len(y) < 24:
        level = POSSIBLE
    many = f"a long series, judged on the latest {len(y):,} periods" if len(y) == LONGEST else f"{len(y):,} periods in a row"
    start = "Trend and season. Compare it with the same period last year." if seasons else "A simple trend. Compare it with repeating the last value."
    return Fit(FORECAST, level, f"{x} has {many} (one per {step}). {pattern} {r2:.0%} of the movement.", start, "Forecasting", {"date": date, "value": x})


# ---- Prediction -------------------------------------------------------------
def _probe(df, target, classification: bool) -> tuple | str:
    """(score of the better model, whether the simple one is as good, columns used), or why it cannot be predicted."""
    d = df[df[target].notna()]
    d = d.sample(PROBE, random_state=42) if len(d) > PROBE else d
    if len(d) < LEAST:
        return f"{target} has too few values to learn from"
    if classification:
        size = d[target].value_counts()
        d = d[d[target].isin(size.index[size >= 5])]
        if d[target].nunique() < 2:
            return f"{target} has too few rows of each category"
    features = suggest_features(d, target, 20)
    out = readiness.leave_out(readiness.check(d, target, features, classification), features)
    features = [c for c in features if c not in out]
    if not features:
        return "no other columns to predict from"
    schema = build_schema(d[features])
    X, y = coerce_frame(d[features], schema), pd.factorize(d[target])[0] if classification else d[target].astype(float).to_numpy()
    scores = []
    for simple in (True, False):
        if classification:
            model = LogisticRegression(max_iter=300) if simple else RandomForestClassifier(60, min_samples_leaf=3, random_state=42, n_jobs=2)
            p = cross_val_predict(make_pipeline(build_preprocessor(schema), model), X, y, cv=StratifiedKFold(3, shuffle=True, random_state=42), method="predict_proba")
            scores.append(roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(y, p, multi_class="ovr"))
        else:
            model = Ridge() if simple else RandomForestRegressor(60, min_samples_leaf=3, random_state=42, n_jobs=2)
            scores.append(r2_score(y, cross_val_predict(make_pipeline(build_preprocessor(schema), model), X, y, cv=KFold(3, shuffle=True, random_state=42))))
    return max(scores), scores[0] >= scores[1] - 0.03, len(features)


def predict(df, target, targets) -> Fit | str:
    """How well one column can be predicted from the others, in a quick test on at most 2,000 rows."""
    if target is None:
        return "no column that the others could predict"
    classification = target in targets
    found = _probe(df, target, classification)
    if isinstance(found, str):
        return found
    score, simple, n = found
    goal = {"kind": PREDICT, "target": target}
    good = " That is almost too good: check that no column was filled in after the answer was known." if score >= 0.98 else ""
    columns = f"{n} other column{'' if n == 1 else 's'}"
    if classification:
        why = f"{target} has {df[target].nunique()} categories. In a quick test, {columns} told them apart with an AUC of {score:.2f} (0.5 is guessing).{good}"
        level = _level(score, 0.8, 0.6)
        return Fit(CLASSIFY, level, why, "Logistic regression" if simple or level == WEAK else "Random forest. It was clearly better than logistic regression.", "ML workflow", goal)
    why = f"{target} is a number. In a quick test, {columns} explained " + (f"{score:.0%} of the variation." if score > 0.005 else "nothing of the variation.") + good
    level = _level(score, 0.5, 0.1)
    return Fit(REGRESS, level, why, "Linear regression" if simple or level == WEAK else "Random forest. It was clearly better than linear regression.", "ML workflow", goal)


# ---- The other types --------------------------------------------------------
def _taste(df) -> Fit | str:
    found = recommend.suggest(df)
    if found is None:
        return "no people who meet the same items"
    each = len(df) / df[found["person"]].nunique()
    level = STRONG if found["rating"] is not None and each >= 5 else POSSIBLE
    why = f"Each {found['person']} meets {each:.1f} of {df[found['item']].nunique():,} values of {found['item']} on average" + (f", with {found['rating']} as the rating." if found["rating"] is not None else ", without a rating.")
    return Fit(RECOMMEND, level, why, "Similar items. Compare it with the averages.", "Recommenders")


def _words(df, texts) -> Fit | str:
    best = None
    for c in texts:
        v = df[c].dropna().astype(str)
        v = v.sample(PROBE, random_state=42) if len(v) > PROBE else v
        if len(v) and (words := v.str.split().str.len().median()) >= 4 and v.nunique() > max(10, 0.3 * len(v)) and (best is None or words > best[1]):
            best = c, words
    if best is None:
        return "no column with sentences"
    c, words = best
    n = int(df[c].notna().sum())
    return Fit(TEXT, STRONG if words >= 8 and n >= 100 else POSSIBLE, f"{c} has {n:,} texts, typically of {words:.0f} words.", "Common words and mood, then topics.", "Text analysis")


def _looks_assigned(df) -> tuple | None:
    """(column, groups) when a column splits the rows evenly and the groups are alike in nearly everything else, as after a draw."""
    from scipy import stats
    d = df.sample(5000, random_state=42) if len(df) > 5000 else df
    for c in ab_test.group_columns(d)[:6]:
        size = d[c].value_counts()
        if len(size) > 4 or size.min() < 50 or stats.chisquare(size).pvalue < 0.05:
            continue
        others, differ = 0, 0
        for x in d.columns:
            if x == c or infer.is_identifier(d[x], d) or d[x].nunique() < 2 or pd.api.types.is_datetime64_any_dtype(d[x]):
                continue
            number = pd.api.types.is_numeric_dtype(d[x]) and d[x].nunique() > 10
            if not number and d[x].nunique() > 20:
                continue
            p = stats.kruskal(*[g.dropna() for _, g in d.groupby(c, observed=True)[x] if g.notna().any()]).pvalue if number else stats.chi2_contingency(pd.crosstab(d[c], d[x]))[1]
            others, differ = others + 1, differ + (p < 0.01)
        if others and differ <= max(1, others // 4):
            return c, len(size)
    return None


def _trial(df, everyone_in_all: bool) -> Fit | str:
    found = None if everyone_in_all else _looks_assigned(df)
    if found is None:
        return "no column splits the rows into even groups that are otherwise alike"
    return Fit(AB, POSSIBLE, f"{found[0]} splits the rows into {found[1]} even groups that are otherwise much alike. Only you know whether the groups were drawn at random.",
               "Check the split, then compare the groups.", "A/B testing", {"group": found[0]})


def _budget(budget) -> Fit | str:
    if not budget:
        return "no pair of columns that looks like budget and actual"
    return Fit(BUDGET, STRONG if budget["sure"] else POSSIBLE, f"{budget['actual']} follows {budget['budget']} closely over time, like actual and budget.",
               "Variance so far, then the year-end forecast.", "Forecasting")


def _from_scan(steps) -> dict:
    """The types the scan has measured already."""
    out = {CLUSTER: "the rows form no clear groups", COMPARE: "no category explains much of any number", ODD: "fewer than two columns that measure something"}
    for s in steps:
        m = s.measured
        if "silhouette" in m:
            out[CLUSTER] = Fit(CLUSTER, _level(m["silhouette"], 0.5, 0.25), s.found, f"{m['method']}, then describe each group.", s.page, s.goal)
        elif "share" in m:
            out[COMPARE] = Fit(COMPARE, _level(m["share"], 0.3, 0.1), s.found, "Compare the averages with a test.", s.page)
        elif "extreme" in m:
            out[ODD] = Fit(ODD, POSSIBLE if m["extreme"] else WEAK, s.found, "Look through the most unusual rows by hand.", s.page, s.goal)
    return out


def rank(df: pd.DataFrame, steps: list, targets: list, numbers: list, dates: list, budget: dict | None, texts: list, target=None) -> Advice:
    """`steps` comes from scan.scan, the other lists from src.infer. `target` is the user's own choice of column to predict."""
    enough = len(df) >= LEAST
    numbers = [c for c in numbers if c not in dates and df[c].nunique() > 2 and not infer.is_year(df[c]) and not infer.is_identifier(df[c], df)]
    choices = list(dict.fromkeys([*targets, *numbers])) if enough else []
    if target not in choices:
        target = next((s.goal["target"] for s in steps if s.goal.get("kind") == PREDICT), None)
    found = {BUDGET: _budget(budget), FORECAST: _forecast(df, dates, [budget["actual"]] if budget else numbers)}
    if enough:
        found |= {RECOMMEND: _taste(df), TEXT: _words(df, texts), AB: _trial(df, any(s.goal.get("pivot") for s in steps)), **_from_scan(steps)}
        got = predict(df, target, targets)
        if isinstance(got, Fit):
            found[got.kind] = got
        else:
            found["Prediction"] = got
    fits = sorted((f for f in found.values() if isinstance(f, Fit)), key=lambda f: ((STRONG, POSSIBLE, WEAK).index(f.level), ORDER.index(f.kind)))
    warning = None if enough else f"Only {len(df):,} rows. That is too few to train a model or find groups, so look at the rows and the charts instead" + (", or follow the values over time." if fits else ".")
    return Advice(fits, {k: v for k, v in found.items() if isinstance(v, str)}, warning, target, choices)


def facts(advice: Advice) -> str:
    """One line for the language model, so that its words agree with the box."""
    return "Best suited for: " + ("; ".join(f"{f.kind} ({f.level} fit)" for f in advice.shown()) or "a look at the rows and charts") + "."
