"""
From data to a decision. Each story says what happened, why, what comes next and what can be done about it. The actions are calculated
here: a language model may put them into words, but never adds one. Columns are judged by their values, not by their names.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from src import forecasting, infer, readiness, scan, suited
from src import optimize as op
from src.interpret import num as _n
from src.model_pipeline import build_preprocessor, build_schema, coerce_frame, suggest_features
from src.time_series import season_length

CALCULATED, MODEL, TESTED, PATTERN = "a calculation", "a model", "a tested difference", "a pattern"
RESTS = {
    CALCULATED: "Follows from the numbers and the assumptions shown.",
    MODEL: "Predicted by a model, and tested on rows it had not seen.",
    TESTED: "The difference is too large to be chance. What causes it is not shown.",
    PATTERN: "Seen in the data, with the other columns held still. It may not be a cause.",
}
OUTCOME, NUMBER, BUDGET, SERIES, GROUPS, THEMES = "Who to act on first", "What to change", "End the year on budget", "Reach a goal in time", "Which groups to work on", "What people are unhappy with"
KINDS = {
    BUDGET: "Budget, actual and a date: what must change for the year to end on budget",
    OUTCOME: "A yes/no column: which rows to act on, and where to stop",
    THEMES: "Texts with a rating: the themes that pull the rating down",
    SERIES: "A number over time: when a goal is passed, and the gap until then",
    NUMBER: "A number to influence: what a change in the other columns is expected to give",
    GROUPS: "A number in groups: the few groups worth the effort",
}
ROWS, LEAST, SHOWN = 3000, 30, 4
AMOUNT = "\0amount"              # marks a column used as a number, next to the values of a category
TRY_FIRST = "A pattern is not a cause. Try it on a part first and compare with the rest (A/B testing)."


@dataclass
class Action:
    name: str                       # starts with a verb
    effect: str                     # in words
    rests_on: str
    risk: str
    gain: float | None = None       # expected, in the measure of the story
    low: float | None = None
    high: float | None = None
    cost: float | None = None
    table: pd.DataFrame | None = None
    page: str | None = None         # where to go on


@dataclass
class Story:
    kind: str
    measure: str
    point: str
    happened: str
    why: str
    unexplained: str
    ahead: str
    actions: list
    data: dict = field(default_factory=dict)         # what the charts need

    def facts(self) -> str:
        """What a language model gets: results in words, never rows."""
        out = [f"Result: {self.point}", f"What happened: {self.happened}", f"Why: {self.why}", f"Not explained: {self.unexplained}", f"What comes: {self.ahead}", "Possible actions:"]
        out += [f"{i}. {a.name}. Effect: {a.effect} Rests on: {a.rests_on}. Risk: {a.risk}" for i, a in enumerate(self.actions, 1)]
        return "\n".join(s for s in out if not s.endswith(": "))


def _sign(x: float) -> str:
    """With + or - in front: +12,360 and -0.046."""
    return ("-" if x < 0 else "+") + _n(abs(x))


def _sample(d: pd.DataFrame) -> pd.DataFrame:
    return d.sample(ROWS, random_state=42).sort_index() if len(d) > ROWS else d


def _usable(d: pd.DataFrame, target, classification: bool) -> list:
    """Columns that can explain the target, without those that give the answer away."""
    f = suggest_features(d, target, 20)
    out = readiness.leave_out(readiness.check(d, target, f, classification), f) if f else []
    return [c for c in f if c not in out]


# ---- Who to act on first --------------------------------------------------------
def _marks(d: pd.DataFrame, columns: list, top: pd.Series, most: int = 3) -> list:
    """What sets the chosen rows apart, largest difference first."""
    found = []
    for c in columns:
        a, b = d.loc[top, c].dropna(), d.loc[~top, c].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        if pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 2:
            sd = d[c].std()
            gap = abs(a.mean() - b.mean()) / sd if sd > 0 else 0
            found.append((gap, f"{'higher' if a.mean() > b.mean() else 'lower'} {c} ({_n(a.mean())} on average against {_n(b.mean())})"))
        elif not pd.api.types.is_datetime64_any_dtype(d[c]):
            p, q = a.astype(str).value_counts(normalize=True), b.astype(str).value_counts(normalize=True)
            v = (p - q.reindex(p.index).fillna(0)).idxmax()
            gap = p[v] - q.get(v, 0)
            found.append((2 * gap, f"more often “{v}” in {c} ({p[v]:.0%} against {q.get(v, 0):.0%})"))
    return [t for g, t in sorted(found, key=lambda x: -x[0])[:most] if g >= 0.2]


def outcome(df: pd.DataFrame, target, hit, value: float, cost: float, most: int | None = None) -> Story:
    """Ranks the rows by the chance of `hit`. `value` is what one hit is worth when it is acted on, `cost` is what one contact costs."""
    d = _sample(df[df[target].notna()]).reset_index(drop=True)
    y = (d[target] == hit).astype(int).to_numpy()
    if y.sum() < 10 or (1 - y).sum() < 10:
        raise ValueError(f"{target} needs at least 10 rows with “{hit}” and 10 without.")
    columns = _usable(d, target, True)
    if not columns:
        raise ValueError("There are no other columns to rank the rows by.")
    schema = build_schema(d[columns])
    X, folds = coerce_frame(d[columns], schema), StratifiedKFold(5, shuffle=True, random_state=42)
    tries = [cross_val_predict(make_pipeline(build_preprocessor(schema), m), X, y, cv=folds, method="predict_proba")[:, 1]
             for m in (LogisticRegression(max_iter=500), RandomForestClassifier(100, min_samples_leaf=10, random_state=42, n_jobs=2))]
    p = min(tries, key=lambda t: log_loss(y, np.clip(t, 0.001, 0.999)))
    auc, base = roc_auc_score(y, p), y.mean()
    some = f" Measured on {len(d):,} of {len(df):,} rows." if len(d) < len(df) else ""
    order = np.argsort(-p, kind="stable")
    curve = np.cumsum(value * y[order] - cost)
    good = int((p >= cost / value).sum()) if value > 0 else 0
    n = min(good, most) if most is not None else good
    everyone, lucky = float(value * y.sum() - cost * len(y)), float(n * (base * value - cost))
    data = {"curve": curve, "n": n, "everyone": everyone, "random": lucky, "auc": auc, "rows": len(d), "value": value, "cost": cost}
    happened = f"{y.sum():,} of {len(y):,} rows ({base:.0%}) have “{hit}” in {target}."
    pays = f"A contact costs {_n(cost)} and a hit is worth {_n(value)}, so a chance of {cost / value:.0%} or more pays." if value > 0 else "A hit is worth nothing."
    hits, rest = y.sum(), (1 - y).sum()
    a1, a2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    error = np.sqrt(max(0.0, auc * (1 - auc) + (hits - 1) * (a1 - auc ** 2) + (rest - 1) * (a2 - auc ** 2)) / (hits * rest))       # Hanley and McNeil
    signal = auc >= 0.55 and auc - 1.645 * error > 0.5 and (n == 0 or n == len(y) or value * y[order[:n]].sum() - cost * n > lucky)
    unexplained = f"Take one row with “{hit}” and one without: the model puts the right one first in {100 * auc:.0f} out of 100 such pairs. " + (
        "Guessing gets half of them. This is about the order, and not the share of right answers." if signal else "With this many rows, that is no better than guessing, which gets half.")
    if not signal:
        act = [Action("Find better information before you rank anyone", f"The columns in the file say nothing about who has “{hit}”.", CALCULATED, "Ranking on these columns would be guessing with decimals.", page="Connect files")]
        if value * base > cost:
            act.append(Action("Contact everyone, or as many as you have time for", f"On average each contact gives {_n(base * value - cost)}.", CALCULATED, "The order does not matter.", gain=everyone, low=everyone, high=everyone, cost=cost * len(y)))
        return Story(OUTCOME, "Net gain", f"The file cannot tell which rows have “{hit}” in {target}, so there is no good order to act in.", happened, "No column sets them apart.", unexplained, pays, act, data)
    if n == 0:
        return Story(OUTCOME, "Net gain", f"Contact nobody: the highest chance is {p.max():.0%}, and it takes {cost / value:.0%} to cover the cost." if value > 0 else "Contact nobody: a hit is worth nothing.", happened,
                     "A contact costs more than it can be expected to give.", unexplained, pays,
                     [Action("Make a contact cheaper", f"It pays from a cost of {_n(p.max() * value)} or lower.", CALCULATED, "A cheaper contact can also work less well.")], data)
    if n >= 0.95 * len(y):
        return Story(OUTCOME, "Net gain", f"Act on everyone: a hit is worth so much that {n / len(y):.0%} of the rows pay.", happened, "The ranking hardly matters with these amounts.", unexplained, pays,
                     [Action("Act on everyone", f"{_n(everyone)} net on {len(y):,} rows.", CALCULATED, "Check the two amounts. If a contact really costs this little, a list is not needed.", everyone, everyone, everyone, cost * len(y)),
                      Action("Enter how many you have time for", "The ranking then says who comes first.", MODEL, "A high chance does not prove that a contact changes anything.")], data)
    top = order[:n]
    table = d.loc[top].copy()
    table.insert(0, "Chance", p[top])
    table.insert(1, "Expected gain", p[top] * value - cost)
    draws = np.random.default_rng(42).choice(y[top], (1000, n)).sum(axis=1) * value - cost * n
    gain, (low, high) = float(value * y[top].sum() - cost * n), np.quantile(draws, [0.05, 0.95])
    marks = _marks(d, columns, pd.Series(np.isin(np.arange(len(d)), top)))
    limit = "the number you have time for" if most is not None and most < good else f"a chance of {cost / value:.0%}"
    first = Action(f"Act on the {n:,} rows with the highest chance", f"{_n(gain)} net on these rows, most likely between {_n(low)} and {_n(high)}. The same number picked at random gives {_n(lucky)}.{some}", MODEL,
                   "A high chance does not prove that a contact changes anything. Leave out a few at random and compare.", gain, float(low), float(high), cost * n, table, "ML workflow")
    act = [first]
    if most is not None and most < good:
        more = float(curve[good - 1])
        act.append(Action(f"Find time for {good - n:,} more", f"Down to a chance of {cost / value:.0%} every contact pays. That gives {_n(more)} in all, {_n(more - gain)} more.", MODEL, "The last ones give least.", more, cost=cost * good))
    act.append(Action("Act on everyone", f"{_n(everyone)} net, {_n(abs(gain - everyone))} {'less' if everyone < gain else 'more'} than the ranked list.", CALCULATED, "You also pay for those who were never likely.", everyone, everyone, everyone, cost * len(y)))
    return Story(OUTCOME, "Net gain", f"Act on {n:,} of {len(d):,} rows ({n / len(d):.0%}): they hold {y[top].sum() / y.sum():.0%} of all with “{hit}” in {target}." + (" It may still not pay." if low < 0 else ""), happened,
                 "Those with the highest chance have " + "; ".join(marks) + "." if marks else "No single column sets them apart. It takes several together.", unexplained,
                 f"{pays} The list stops at {limit}.", act, data)


# ---- What a change gives ----------------------------------------------------------
def number(df: pd.DataFrame, target, can_change: list, higher_is_better: bool = True) -> Story:
    """The expected change in `target` when a column you can change moves, with the other columns held still."""
    if not can_change:
        raise ValueError("Choose at least one column that you can change.")
    d = _sample(df[df[target].notna()]).reset_index(drop=True)
    y, sign = d[target].astype(float), 1 if higher_is_better else -1
    usable = _usable(d, target, False)
    left = {c: "does not vary enough, or gives the answer away" for c in can_change if c not in usable}
    parts, levels = [], {}
    for c in usable:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            continue
        if pd.api.types.is_numeric_dtype(d[c]):
            parts.append(d[c].astype(float).fillna(d[c].median()).rename((c, AMOUNT)))
            if d[c].isna().any():
                parts.append(d[c].isna().astype(float).rename((c, "missing")))
        else:
            v = d[c].astype(str).where(d[c].notna(), "missing")
            size = v.value_counts()
            keep = [k for k in size.index if size[k] >= 20][:10]
            if len(keep) < 2:
                left[c] = "has too few rows of each value"
                continue
            levels[c] = keep
            parts += [(v == k).astype(float).rename((c, k)) for k in keep[1:]]                # measured against the most common value
            if (~v.isin(keep)).any():
                parts.append((~v.isin(keep)).astype(float).rename((c, "other values")))
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=d.index)
    X.columns = pd.Index(list(X.columns), tupleize_cols=False)
    X = X.loc[:, X.nunique() > 1]
    if X.shape[1] == 0 or len(d) < X.shape[1] + 20:
        raise ValueError(f"{target} has too few rows, or too few other columns, to say what a change gives.")
    fit = sm.OLS(y.to_numpy(), sm.add_constant(X.to_numpy(float), has_constant="add")).fit(cov_type="HC3")
    beta, error = dict(zip(X.columns, fit.params[1:])), dict(zip(X.columns, fit.bse[1:]))
    share, mean = max(0.0, float(fit.rsquared_adj)), float(y.mean())
    asked = [k for k in X.columns if k[0] in can_change and k[1] not in ("missing", "other values")]
    wide = stats.norm.ppf(1 - 0.025 / max(1, len(asked)))          # many columns are tried, so each must show more
    steps, unclear = [], []
    for k in asked:
        c, level = k
        b, e = beta[k], error[k]
        if level == AMOUNT:
            mid, (lo, hi) = d[c].median(), d[c].quantile([0.25, 0.75])
            if lo == mid or hi == mid:
                lo, hi = d[c].quantile([0.05, 0.95])
            to = hi if b * sign > 0 else lo
            by = to - mid
            if by == 0:
                left[c] = "hardly varies"
                continue
            name = f"{'Raise' if by > 0 else 'Lower'} {c} from {_n(mid)} to {_n(to)}"
        else:
            mid, to, by, name = levels[c][0], level, 1.0, f"Choose “{level}” over “{levels[c][0]}” in {c}"
            if b * sign < 0:                                        # worse than the most common value
                continue
        steps.append({"column": c, "name": name, "from": mid, "to": to, "gain": b * by, "low": b * by - wide * e * abs(by), "high": b * by + wide * e * abs(by)})
        if steps[-1]["low"] <= 0 <= steps[-1]["high"] or not np.isfinite(e):
            unclear.append(steps.pop()["column"])
    steps.sort(key=lambda s: -abs(s["gain"]))
    once, seen = [], set()
    for s in steps:                                                 # the best value of each column
        if s["column"] not in seen:
            seen.add(s["column"])
            once.append(s)
    act = [Action(s["name"], f"{target} is expected to change by {_sign(s['gain'])} on average, most likely between {_sign(s['low'])} and {_sign(s['high'])}.", PATTERN, TRY_FIRST, s["gain"], s["low"], s["high"], page="A/B testing") for s in once[:SHOWN]]
    strong = sorted(((abs(beta[k] * X[k].std()), k[0]) for k in X.columns), reverse=True)
    names = list(dict.fromkeys(c for _, c in strong))[:3]
    unclear = [c for c in dict.fromkeys(unclear) if c not in seen]
    gone = [f"{', '.join(unclear)}: no clear effect." if unclear else "", *(f"{c} {why}." for c, why in left.items() if c in can_change)]
    if not act:
        act = [Action("Change nothing on this basis", f"None of the columns you can change has a clear effect on {target}.", PATTERN, "An effect can still exist. It may be small, or need more rows.", page="Statistics")]
    point = (f"{once[0]['name']}: that is the change that promises most for {target} ({_sign(once[0]['gain'])} on average)." if once else f"Nothing you can change has a clear effect on {target} in this file.")
    lo, hi = y.quantile([0.25, 0.75])
    return Story(NUMBER, str(target), point, f"{target} is {_n(mean)} on average, and half of the rows lie between {_n(lo)} and {_n(hi)}.", f"{', '.join(map(str, names))} follow {target} most closely." if len(names) > 1 else f"{names[0]} follows {target} most closely.",
                 " ".join([f"The columns explain {share:.0%} of the variation. The rest has other reasons.", *filter(None, gone)]),
                 f"With that change the average is expected to be {_n(mean + once[0]['gain'])}, against {_n(mean)} today." if once else f"Without a change, expect about {_n(mean)}.", act,
                 {"steps": once, "share": share, "mean": mean, "higher_is_better": higher_is_better})


# ---- Groups -----------------------------------------------------------------------
def groups(df: pd.DataFrame, value, group, higher_is_better: bool = True) -> Story:
    """The groups that are clearly worse than the middle group, and what lifting them would give."""
    d, sign = df[[value, group]].dropna(), 1 if higher_is_better else -1
    t = d.groupby(group, observed=True)[value].agg(["mean", "std", "size"])
    few, t = t[t["size"] < 10], t[t["size"] >= 10].copy()
    if len(t) < 3:
        raise ValueError(f"{group} needs at least three groups with 10 rows or more.")
    middle, overall = float(t["mean"].median()), float(d[value].mean())
    used = d[d[group].isin(t.index)]
    p = float(stats.kruskal(*[g.to_numpy() for _, g in used.groupby(group, observed=True)[value]]).pvalue) if used[value].nunique() > 1 else 1.0
    t["margin"] = stats.t.ppf(1 - 0.025 / len(t), t["size"] - 1) * t["std"] / np.sqrt(t["size"])
    t["gain"] = (middle - t["mean"]) * t["size"] / len(d)
    t["clear"] = ((middle - t["mean"]) * sign > t.margin) & (p < 0.05)
    worst = t[t.clear].sort_values("gain", key=lambda s: -s.abs())
    act = [Action(f"Lift {g} to the middle group", f"{g} has {_n(r['mean'])} on average over {int(r['size']):,} rows, and the middle group has {_n(middle)}. Closing that gap moves the overall average by {_sign(r.gain)}, to {_n(overall + r.gain)}.", TESTED,
                  "The groups may differ in other ways. Find out what the better groups do before you copy it.", float(r.gain), *sorted(((middle - r["mean"] - m * r.margin) * r["size"] / len(d) for m in (1, -1))), page="Statistics") for g, r in worst.head(SHOWN - 1).iterrows()]
    best = (t["mean"] * sign).idxmax()
    if act:
        together = float(worst.head(SHOWN - 1).gain.sum())
        act.append(Action(f"Find out what {best} does differently", f"{best} has the {'highest' if sign > 0 else 'lowest'} average, {_n(t['mean'][best])}.", PATTERN, TRY_FIRST, page="Explore data"))
        k = len(worst)
        point = f"{k} of {len(t)} groups in {group} {'are' if k > 1 else 'is'} clearly {'below' if sign > 0 else 'above'} the middle. Start with {worst.index[0]}."
        ahead = f"Lifting {', '.join(map(str, worst.index[:SHOWN - 1]))} to the middle would move the average of {value} from {_n(overall)} to {_n(overall + together)}."
    else:
        act = [Action("Treat the groups alike", f"No group in {group} is clearly worse than the middle.", TESTED, "A small group can hide a real problem.", page="Statistics")]
        point = f"The groups in {group} differ no more than chance explains." if p >= 0.05 else f"The groups in {group} differ, but none is clearly {'below' if sign > 0 else 'above'} the middle."
        ahead = f"Expect about {_n(overall)} in every group." if p >= 0.05 else f"The average of {value} stays near {_n(overall)}."
    strong = scan._differences(used, [value], [group])
    return Story(GROUPS, str(value), point, f"The averages of {value} run from {_n(t['mean'].min())} ({t['mean'].idxmin()}) to {_n(t['mean'].max())} ({t['mean'].idxmax()}).",
                 f"{group} explains {max(0, strong[0]) if strong else 0:.0%} of the variation in {value}.", "The rest varies within the groups." + (f" {len(few)} group{'s' if len(few) > 1 else ''} with fewer than 10 rows {'are' if len(few) > 1 else 'is'} left out." if len(few) else ""), ahead, act,
                 {"table": t, "middle": middle, "overall": overall, "p": p, "group": str(group), "higher_is_better": higher_is_better})


# ---- Budget ------------------------------------------------------------------------
def _cuts(rest: pd.Series, need: float, most_cut: float) -> tuple[pd.DataFrame, float]:
    """(cut per unit, what is still missing). The largest share that any unit gives up is as small as possible."""
    rest = rest[rest > 0]
    room = float(rest.sum() * most_cut)
    target = min(need, room)
    if target <= 0 or rest.empty:
        return pd.DataFrame(columns=["Unit", "Planned for the rest", "Cut", "Left to spend"]), need
    names = [f"u{i}" for i in range(len(rest))]
    problem = op.Problem(op.MIN, (*(op.Decision(n, 0.0, 0.0, float(r * most_cut)) for n, r in zip(names, rest)), op.Decision("largest share", 1.0)),
                         (op.Limit("All cuts", dict.fromkeys(names, 1.0), op.AT_LEAST, target * (1 - 1e-12)), *(op.Limit(f"Share {n}", {n: 1.0, "largest share": -float(r)}, op.AT_MOST, 0.0, True) for n, r in zip(names, rest))), "Largest share")
    found = op.solve(problem, value_of_limits=False)
    if not found.solved:
        raise ValueError("The cuts could not be shared between the units.")
    cut = found.plan[names].to_numpy(float)
    t = pd.DataFrame({"Unit": rest.index, "Planned for the rest": rest.to_numpy(), "Cut": cut, "Left to spend": rest.to_numpy() - cut})
    return t.sort_values("Cut", ascending=False, ignore_index=True), max(0.0, need - target)


def budget(df: pd.DataFrame, date, budget, actual, unit, protect=(), most_cut: float = 0.2, cumulative: bool = False, through=None) -> Story:
    """What must change for the year to end on budget. Variance = actual - budget, so overspend is positive."""
    monthly = forecasting.monthly_budget_actual(df, date, budget, actual, [unit], cumulative, through)
    known = monthly.groupby("period").actual.apply(lambda s: s.notna().any())
    t = monthly.groupby(unit, observed=True)[["budget", "actual"]].sum()
    if not known.any():
        raise ValueError("There are no actual amounts yet.")
    if known.all():
        v = (t.actual - t.budget).sort_values(key=lambda s: -s.abs())
        total = float(v.sum())
        return Story(BUDGET, "Variance", f"The period ended {_n(abs(total))} {'over' if total > 0 else 'under'} budget.", f"{_n(t.actual.sum())} was spent against a budget of {_n(t.budget.sum())}.",
                     f"{v.index[0]} stands for {v.iloc[0]:+,.0f}.", "Why the units are off is not in the numbers.", "The period is complete, so nothing in it can be changed.",
                     [Action(f"Go through {v.index[0]} before the next budget", f"{v.iloc[0]:+,.0f} against budget, the largest variance.", CALCULATED, "A one-time cost should not be carried into the next budget.", page="Forecasting")],
                     {"variance": v, "forecast": None, "missing": 0.0})
    f = forecasting.forecast_year(monthly, [unit])
    total, s = f["total"], f["summary"].set_index("unit")
    over, margin = float(total.variance_year), float(total.margin)
    ytd = float(total.variance_ytd)
    sure = np.isfinite(margin)
    range_ = f", most likely between {_n(abs(over - margin))} {'over' if over - margin > 0 else 'under'} and {_n(abs(over + margin))} {'over' if over + margin > 0 else 'under'}" if sure else ""
    way = "over" if over > 0 else "under"
    v = s.variance_year.sort_values(key=lambda x: -x.abs())
    same = v[np.sign(v) == np.sign(over)]
    lead = same.index[0] if len(same) else v.index[0]
    months = int((~known).sum())
    data = {"forecast": f, "variance": v, "missing": 0.0}
    act = []
    if over > 1e-6 * max(1.0, abs(total.budget_year)):
        rest = (s.forecast_year - s.actual_ytd).drop(index=[str(p) for p in protect], errors="ignore")
        table, missing = _cuts(rest, over, most_cut)
        data["missing"] = missing
        if len(table):
            share = float((table.Cut / table["Planned for the rest"]).max())
            enough = f"That brings the year to budget: {_n(table.Cut.sum())} less over {months} month{'s' if months > 1 else ''}." if missing <= 1e-6 * over else f"That is not enough: {_n(table.Cut.sum())} is saved, and {_n(missing)} is still missing."
            act.append(Action(f"Cut {share:.1%} of what is left to spend" + (f", but nothing in {', '.join(map(str, protect))}" if len(protect) else ""), enough, CALCULATED, "Pay and contracts can often not be cut this year. Protect those units and see what it does to the others.", -float(table.Cut.sum()), table=table, page="Optimization"))
        else:
            data["missing"] = over
        act.append(Action(f"Ask for {_n(over)} more", "The budget then covers the forecast.", CALCULATED, "The reason for the overspend is still there next year.", cost=over))
        act.append(Action(f"Stop the overspend in {lead}", f"{lead} is heading for {v[lead]:+,.0f} against its own budget.", CALCULATED, "Find out first whether it is a one-time cost or will go on.", -float(v[lead]), page="Forecasting"))
    elif over < -0.01 * abs(total.budget_year):
        safe = max(0.0, -(over + (margin if sure else 0)))
        act.append(Action(f"Release {_n(safe)} now" if safe > 0 else "Wait before you release money", f"The year is heading for {over:+,.0f}." + (f" Even at the high end of the forecast, {_n(safe)} is left." if safe > 0 and sure else "" if safe > 0 else " The forecast is still so uncertain that it may all be needed."), CALCULATED, "Late invoices can use it up.", safe or None))
        act.append(Action(f"Ask why {lead} is behind", f"{lead} is heading for {v[lead]:+,.0f} against its budget.", CALCULATED, "Less spending can also mean work that was not done.", page="Forecasting"))
    else:
        act.append(Action("Keep to the plan", "The year is heading for the budget.", CALCULATED, "Check again when the next month is in.", page="Forecasting"))
    error = f["backtest"].set_index("method").error_pct.get(f["method"], np.nan)
    return Story(BUDGET, "Variance", f"The year is heading for {_n(abs(over))} {way} budget ({over / total.budget_year:+.1%})." if total.budget_year else f"The year is heading for {_n(abs(over))} {way} budget.",
                 f"So far {_n(total.actual_ytd)} is spent against a budget of {_n(total.budget_ytd)} ({ytd:+,.0f}).", f"{lead} stands for {v[lead]:+,.0f} of the {over:+,.0f} at the end of the year.",
                 "The numbers show where, not why." + (f" In a test on earlier months the forecast missed by {error:.0f}% on average." if np.isfinite(error) else " There are too few months to test the forecast."),
                 f"{_n(total.forecast_year)} by the end of the year{range_}.", act, data)


# ---- Time ---------------------------------------------------------------------------
def _ways(season: int) -> dict:
    def last(v, h):
        return np.repeat(v[-1], h)

    def trend(v, h):
        w = v[-max(8, min(len(v), 2 * season or 24)):]
        a, b = np.polyfit(np.arange(len(w)), w, 1)
        return b + a * (len(w) - 1 + np.arange(1, h + 1)) + (w[-1] - (b + a * (len(w) - 1))) * 0.5 ** np.arange(1, h + 1)

    def round_(v, h):
        again = v[-season:][np.arange(h) % season]
        rise = (v[-season:].mean() - v[-2 * season:-season].mean()) if len(v) >= 2 * season else 0.0
        return again + rise * (1 + np.arange(h) // season)
    return {"repeats the last value": last, "follows the trend": trend, **({"repeats the last season": round_} if season >= 2 else {})}


def series(y: pd.Series, goal: float | None = None, ahead: int = 12, higher_is_better: bool = True) -> Story:
    """`y` has one value per period, in order of time. Three simple forecasts are tested on the past, and the best one is used."""
    y = y.astype(float).interpolate().dropna()
    n = len(y)
    if n < 12:
        raise ValueError("At least 12 periods in a row are needed.")
    if isinstance(y.index, pd.PeriodIndex):
        y.index = y.index.to_timestamp()
    v, sign = y.to_numpy(), 1 if higher_is_better else -1
    season = season_length(y)
    season = season if n >= 2 * season + 4 else 0
    ahead = min(ahead, max(3, n // 3))
    origins = range(max(8, 2 * season, n - 36), n)
    ways, errors = _ways(season), {}
    for name, f in ways.items():
        e = np.full((len(origins), ahead), np.nan)
        for i, o in enumerate(origins):
            h = min(ahead, n - o)
            e[i, :h] = v[o:o + h] - f(v[:o], ahead)[:h]
        errors[name] = e
    score = {k: np.nanmean(np.abs(e)) for k, e in errors.items()}
    method = min(score, key=lambda k: score[k] + (0 if k == "repeats the last value" else 1e-12))
    method = "repeats the last value" if score["repeats the last value"] <= score[method] * 1.02 else method
    f = ways[method](v, ahead)
    with np.errstate(all="ignore"):
        enough = np.sum(np.isfinite(errors[method]), axis=0) >= 5
        width = np.array([np.nanquantile(np.abs(errors[method][:, h]), 0.8) if enough[h] else np.nan for h in range(ahead)])
    width = pd.Series(width).ffill().to_numpy() if np.isfinite(width).any() else np.full(ahead, np.nanmax(np.abs(errors[method])))
    first_gap = np.maximum.accumulate(np.nan_to_num(width))
    step = pd.infer_freq(y.index) or y.index.to_series().diff().median()
    when = pd.date_range(y.index[-1], periods=ahead + 1, freq=step)[1:]
    form = "%d %b %Y" if y.index.to_series().diff().median() < pd.Timedelta(days=27) else "%b %Y"
    t = pd.DataFrame({"value": f, "low": f - first_gap, "high": f + first_gap}, index=when)
    now, end = float(v[-1]), float(f[-1])
    data = {"past": y, "forecast": t, "goal": goal, "passed": None, "method": method, "season": season}
    name = str(y.name) if y.name is not None else "The value"
    rate = score[method]
    happened = f"{name} went from {_n(v[0])} in {y.index[0]:{form}} to {_n(now)} in {y.index[-1]:{form}}."
    ahead_text = f"Expect {_n(end)} in {when[-1]:{form}}, most likely between {_n(t.low.iloc[-1])} and {_n(t.high.iloc[-1])}."
    bad = t.low.iloc[0] if higher_is_better else t.high.iloc[0]
    alarm = Action(f"Act if {when[0]:{form}} is {'below' if higher_is_better else 'above'} {_n(bad)}", "Only about one value in ten falls outside on that side by chance, so it is a sign that something has changed.", CALCULATED, "One odd value can also be an error in the data.", page="Business analysis")
    plan = Action(f"Plan for {_n(t.low.min())} to {_n(t.high.max())}", f"That is the likely range until {when[-1]:{form}}.", MODEL, "The forecast only knows the past. A new price or a new law is not in it.", page="Forecasting")
    act, point = [], f"{name} is heading for {_n(end)} in {when[-1]:{form}}."
    if goal is not None:
        beyond = lambda x: (np.asarray(x) - goal) * sign >= 0
        if beyond(now):
            ahead_text = f"The goal of {_n(goal)} is already reached. " + ahead_text
            point = f"{name} has already reached the goal of {_n(goal)}."
            act = [Action("Set a new goal, or use the room", f"{name} is {_n(abs(now - goal))} past the goal.", CALCULATED, "Check that it is not one lucky period.", now - goal)]
        else:
            hit = np.flatnonzero(beyond(f))
            best, worst = (np.flatnonzero(beyond(t[c])) for c in (("high", "low") if higher_is_better else ("low", "high")))
            if len(hit):
                data["passed"] = when[hit[0]]
                point = f"{name} is heading for the goal of {_n(goal)} in {when[hit[0]]:{form}}."
                ahead_text = f"The goal is expected to be passed in {when[hit[0]]:{form}}, at the earliest in {when[best[0]]:{form}}" + (f" and at the latest in {when[worst[0]]:{form}}." if len(worst) else ". It is not certain within the time shown.")
                act = [Action("Keep the course", ahead_text, MODEL, "It holds as long as the past repeats itself.", page="Forecasting")]
            else:
                gap = goal - end
                point = f"{name} will not reach {_n(goal)} by {when[-1]:{form}}: {_n(abs(gap))} is missing."
                ahead_text = f"The goal is not expected to be reached by {when[-1]:{form}}." + (f" With luck it is reached in {when[best[0]]:{form}}." if len(best) else "") + f" Expect {_n(end)}."
                act = [Action(f"Find {abs(gap) / ahead:,.4g} {'more' if gap > 0 else 'less'} in each period", f"Added every period until {when[-1]:{form}}, that closes the gap of {_n(abs(gap))}.", CALCULATED, "It must come on top of what already happens.", gap),
                       Action(f"Move the goal to {_n(end)}", f"That is where {name} is heading.", MODEL, "A goal that is reached without effort changes nothing.")]
    return Story(SERIES, name, point, happened, f"The forecast {method}." + (f" The pattern repeats every {season} periods." if season else " No season was found."), f"In tests on the past it missed by {_n(rate)} on average.", ahead_text, [*act, plan, alarm][:SHOWN], data)


# ---- Themes --------------------------------------------------------------------------
def themes(df: pd.DataFrame, text, rating, count: int = 5) -> Story:
    """Themes in the texts, and how far each pulls the average rating down."""
    from src.nlp_engine import run_nmf_topic_modeling
    d = df[[text, rating]].dropna()
    d = d.sample(5000, random_state=42) if len(d) > 5000 else d
    for k in range(count, 1, -1):
        try:
            words, docs, *_ = run_nmf_topic_modeling(d[text], k)
            break
        except ValueError:
            if k == 2:
                raise
    named = {t: ", ".join(w.split(", ")[:4]) for t, w in zip(words.Topic, words["Top Keywords"])}
    at, r = docs.Assigned_Topic, d[rating].astype(float)
    overall, rows = float(r.mean()), []
    for k, label in named.items():
        mine, others = r[at == k], r[at != k]
        if len(mine) < 10 or len(others) < 10:
            continue
        gap = float(others.mean() - mine.mean())
        se = np.sqrt(mine.var() / len(mine) + others.var() / len(others))
        part = len(mine) / len(r)
        rows.append({"Theme": label, "Texts": len(mine), "Average": mine.mean(), "Pull": -gap * part, "gain": gap * part, "low": (gap - 2.58 * se) * part, "high": (gap + 2.58 * se) * part})
    if not rows:
        raise ValueError("The texts do not divide into themes with enough texts in each.")
    t = pd.DataFrame(rows).sort_values("gain", ascending=False, ignore_index=True)
    worst = t[t.low > 0]
    act = [Action(f"Work on “{w.Theme}”", f"{w.Texts:,} texts give {_n(w.Average)} on average. If they were like the rest, the overall average would move by {_sign(w.gain)}, from {_n(overall)} to {_n(overall + w.gain)}.", TESTED,
                  "The theme is a group of words. Read some of the texts before you decide what is wrong.", w.gain, w.low, w.high, page="Text analysis") for w in worst.head(SHOWN - 1).itertuples()]
    best = t.iloc[-1]
    if best.high < 0:
        act.append(Action(f"Keep and show “{best.Theme}”", f"{best.Texts:,} texts give {_n(best.Average)} on average, higher than the rest.", TESTED, "Praise can come from a few eager writers.", page="Text analysis"))
    if not act:
        act = [Action("Read the lowest ratings yourself", "No theme stands out.", PATTERN, "The themes may be too rough to catch the reason.", page="Text analysis")]
    return Story(THEMES, str(rating), f"“{worst.Theme.iloc[0]}” pulls the average down most." if len(worst) else f"No theme pulls {rating} clearly down.", f"{len(r):,} texts give {_n(overall)} on average.",
                 f"The themes run from {_n(t.Average.min())} to {_n(t.Average.max())} on average.", "Themes are found from words that occur together. Irony and mixed reviews are not caught.",
                 f"Solving the first theme could move the average to {_n(overall + worst.gain.iloc[0])}." if len(worst) else f"Expect the average to stay near {_n(overall)}.", act, {"table": t, "overall": overall})


def _yes(s: pd.Series):
    """The value that means yes, or None when the two values are two kinds of something."""
    said = {str(v).strip().lower().removesuffix(".0"): v for v in s.dropna().unique()}
    return next((said[yes] for yes, no in (("1", "0"), ("yes", "no"), ("true", "false"), ("y", "n"), ("t", "f")) if set(said) == {yes, no}), None)


# ---- What the file can be used for ----------------------------------------------------
def offered(df: pd.DataFrame) -> list:
    """[(kind, the arguments for its function)], the most specific first. Empty when nothing can be decided from the file."""
    if len(df) < LEAST:
        return []
    out, few = [], df.sample(ROWS, random_state=42).sort_index() if len(df) > ROWS else df
    dates, numbers = infer.date_columns(df), [c for c in infer.measures(few) if not infer.is_identifier(few[c], few) and not infer.is_year(few[c])]
    plan = infer.budget_columns(df) if dates else None
    if plan and plan["units"]:
        unit = next((u for u in sorted(plan["units"], key=lambda u: df[u].nunique()) if 2 <= df[u].nunique() <= 50), None)
        one_year = infer.parse_dates(df[plan["date"]]).dt.year.nunique() == 1
        if unit is not None and one_year:
            out.append((BUDGET, {"date": plan["date"], "budget": plan["budget"], "actual": plan["actual"], "unit": unit, "cumulative": plan["cumulative"], "through": plan["through"]}))
    two = [c for c in infer.class_targets(few) if few[c].nunique() == 2 and few[c].value_counts().min() >= 10 and c not in dates and _usable(few, c, True)]
    answers = [c for c in two if _yes(few[c]) is not None]                     # an outcome, and not two kinds of something
    last = []
    if answers:
        out.append((OUTCOME, {"target": answers[0], "hit": _yes(few[answers[0]])}))
    elif two:
        last.append((OUTCOME, {"target": two[0], "hit": few[two[0]].value_counts().idxmin()}))
    amounts = [c for c in numbers if few[c].nunique() > 5]
    texts = [c for c in infer.text_columns(few) if scan._sentences(df[c])]          # all rows: a list that comes back again and again is not a review
    rated = sorted((c for c in numbers if 3 <= few[c].nunique() <= 101), key=lambda c: few[c].nunique())
    if texts and rated:
        out.append((THEMES, {"text": texts[0], "rating": rated[0]}))
    if dates and not (out and out[0][0] == BUDGET):
        for x in amounts[:6]:
            try:
                if suited._series(df, dates[0], x, infer.line_columns(df, dates[0])):
                    out.append((SERIES, {"date": dates[0], "value": x}))
                    break
            except ValueError:
                continue
    target = _explained(few, amounts, dates) if len(df) >= 50 else None
    if target is not None:
        out.append((NUMBER, {"target": target}))
    sets = [c for c in few.columns if c not in numbers and c not in dates and c not in texts and 3 <= few[c].nunique() <= 30 and not infer.is_identifier(few[c], few) and (few[c].value_counts() >= 10).sum() >= 3]
    strong = scan._differences(few, amounts[:10], sets[:12]) if amounts and sets else None
    if strong and strong[0] > 0.01:
        clear = strong[0] >= 0.05 and out and out[-1][0] == NUMBER            # the groups tell a story at once, the number needs a choice first
        out.insert(len(out) - 1 if clear else len(out), (GROUPS, {"value": strong[1], "group": strong[2]}))
    return out + last


def changeable(df: pd.DataFrame, target) -> list:
    """Columns that can be tried in `number`. Which of them someone can really change is not in the data."""
    few = _sample(df)
    return [c for c in _usable(few, target, False) if not pd.api.types.is_datetime64_any_dtype(few[c])]


def _explained(d: pd.DataFrame, amounts: list, dates: list):
    """The number that the other columns explain best. Of two that are about as good, the last: a result often stands after what it comes from."""
    best = None
    wide = [c for c in amounts if d[c].nunique() > 10] or amounts
    for c in wide[-8:]:
        free = [f for f in changeable(d, c) if f not in dates]
        rows = d[d[c].notna()]
        if not free or len(rows) < 50:
            continue
        X = pd.get_dummies(rows[free].apply(lambda s: s.astype(float).fillna(s.median()) if pd.api.types.is_numeric_dtype(s) else s.astype(str)), dtype=float)
        if len(rows) < X.shape[1] + 20:
            continue
        share = round(float(sm.OLS(rows[c].astype(float).to_numpy(), sm.add_constant(X.to_numpy(), has_constant="add")).fit().rsquared_adj), 1)
        if share >= 0.1 and (best is None or share >= best[0]):
            best = (share, c)
    return best[1] if best else None


def over_time(df: pd.DataFrame, date, value) -> pd.Series:
    """One value per period, on the finest step where hardly any period is empty."""
    found = suited._series(df, date, value, infer.line_columns(df, date))
    if not found:
        raise ValueError(f"{value} does not have at least 12 periods in a row.")
    y = found[-1][0]
    return y.rename(str(value))


def tell(df: pd.DataFrame, kind: str, chosen: dict, **more) -> Story:
    """The story for one of the kinds, with the columns from `offered` and the choices made on the page."""
    a = {**chosen, **more}
    if kind == OUTCOME:
        return outcome(df, **{"value": 100.0, "cost": 10.0, **a})
    if kind == SERIES:
        return series(over_time(df, a.pop("date"), a.pop("value")), **a)
    return {BUDGET: budget, NUMBER: number, GROUPS: groups, THEMES: themes}[kind](df, **a)
