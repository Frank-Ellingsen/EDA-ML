"""
First look at a new file: what stands out, and in which order to follow it up. Everything is measured in the values, so it
works for any file and any column names. A language model may put the result into words, but the path comes from here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import cluster_choice as cc
from src import recommend
from src import infer, readiness
from src.interpret import num as _n
from src.model_pipeline import suggest_features

ROWS = 5000
PREDICT, GROUPS, UNUSUAL = "Predict a column", "Find groups of similar rows", "Find unusual rows"


@dataclass
class Step:
    title: str
    found: str                 # what the scan measured
    learn: str                 # the question the step answers
    page: str
    goal: dict = field(default_factory=dict)      # {"kind", "target", "features"} when it starts the machine learning workflow
    measured: dict = field(default_factory=dict)  # the figures src.suited rates the analysis by


def _sentences(s: pd.Series) -> bool:
    """Running text, not names or categories."""
    v = s.dropna().astype(str)
    return len(v) > 0 and v.nunique() > max(10, 0.3 * len(v)) and v.str.split().str.len().median() >= 4


def _differences(df, numbers, groups) -> tuple | None:
    """The number and category where the groups explain most: (share explained, number, category, highest, lowest, means)."""
    best = None
    for g in groups:
        for x in numbers:
            d = df[[x, g]].dropna()
            size = d.groupby(g, observed=True)[x].agg(["mean", "size"])
            size = size[size["size"] >= max(5, 0.02 * len(d))]
            if len(size) < 2:
                continue
            d = d[d[g].isin(size.index)]
            total = float(((d[x] - d[x].mean()) ** 2).sum())
            between = float((size["size"] * (size["mean"] - d[x].mean()) ** 2).sum())
            free = len(d) - len(size)
            share = 1 - ((total - between) / free) / (total / (len(d) - 1)) if total > 0 and free > 0 else 0       # corrected for the number of groups
            if best is None or share > best[0]:
                best = (share, x, g, size["mean"].idxmax(), size["mean"].idxmin(), size["mean"])
    return best


def _relation(df, numbers) -> tuple | None:
    """The strongest relation between two numbers that is not simply the same thing twice."""
    c = df[numbers].corr("spearman").abs()
    pairs = [(c.loc[a, b], a, b) for i, a in enumerate(numbers) for b in numbers[i + 1:] if pd.notna(c.loc[a, b]) and c.loc[a, b] < 0.98]
    return max(pairs, key=lambda p: p[0]) if pairs else None


def _trend(df, date, numbers) -> tuple | None:
    t = infer.parse_dates(df[date]) if not pd.api.types.is_datetime64_any_dtype(df[date]) else df[date]
    best = None
    for x in numbers:
        s = df[x].groupby(t.dt.to_period("M")).mean().dropna()
        if len(s) < 6:
            s = df[x].groupby(t.dt.to_period("D")).mean().dropna()
        if len(s) >= 6 and s.nunique() > 2:
            r = pd.Series(range(len(s))).corr(s.reset_index(drop=True), method="spearman")
            if best is None or abs(r) > abs(best[0]):
                best = (r, x, len(s))
    return best


def scan(df: pd.DataFrame, numbers: list, targets: list, dates: list, budget: dict | None, texts: list) -> list:
    """The path, in the order to follow it. `numbers`, `targets`, `dates`, `budget` and `texts` come from src.infer."""
    if df.empty:
        return [Step("Check the file", "The file has no rows.", "Was the right file or sheet read?", "Data quality")]
    path, few = [], df.sample(ROWS, random_state=42).sort_index() if len(df) > ROWS else df
    numbers, texts = [c for c in numbers if not infer.is_identifier(few[c], few)], [c for c in texts if _sentences(few[c])]
    empty, repeated = df.columns[df.isna().any()], int(df.duplicated().sum())
    said = []
    if len(empty):
        worst = df.isna().mean().idxmax()
        said.append(f"{len(empty)} of {len(df.columns)} columns have gaps, most in {worst} ({df[worst].isna().mean():.0%})")
    if repeated:
        said.append(f"{repeated:,} row{' is' if repeated == 1 else 's are'} repeated")
    tails = cc.skewed(few, numbers)
    if tails:
        said.append(f"{', '.join(map(str, tails[:3]))} {'has' if len(tails) == 1 else 'have'} a few very large values")
    path.append(Step("Make the data trustworthy" if len(empty) or repeated else "Get to know the columns", ("; ".join(said) or "No gaps and no repeated rows") + ".",
                     "Can the numbers be trusted, and what is normal?", "Data quality"))
    long = _long(few if len(df) == len(few) else df, numbers)
    if long:
        path.append(Step("Turn the table around", f"Each {long[0]} has one row per {long[1]}. As a pivot, each {long[0]} is one row with a column for every {long[1]}.",
                         f"Which {long[0]} are alike, and what goes together?", "Data quality", {"pivot": True}))
    if budget:
        path.append(Step("Compare actual with budget", f"{budget['actual']} and {budget['budget']} look like actual and budget.", "Where is the overspend, and where will the year end?", "Forecasting"))
    if dates and numbers:
        trend = _trend(few, dates[0], numbers[:8])
        if trend and abs(trend[0]) >= 0.5:
            path.append(Step("Explain the change over time", f"{trend[1]} {'rises' if trend[0] > 0 else 'falls'} along {dates[0]} (rank correlation {trend[0]:+.2f} over {trend[2]} periods).", "What moved it, and will it go on?", "Business analysis"))
        elif not budget:
            path.append(Step("Follow the numbers over time", f"{dates[0]} is a date and {numbers[0]} can be followed along it. No steady trend was found.", "Is there a season, or a month that stands out?", "Business analysis"))
    groups = [c for c in few.columns if c not in numbers and c not in dates and c not in texts and 2 <= few[c].nunique() <= 30 and not infer.is_identifier(few[c], few)]
    strong = _differences(few, numbers[:10], groups[:12]) if numbers and groups else None
    if strong and strong[0] >= 0.05:
        share, x, g, high, low, mean = strong
        path.append(Step("Look into the largest difference", f"{g} explains {share:.0%} of the variation in {x}: {_n(mean[high])} on average for “{high}” against {_n(mean[low])} for “{low}”.",
                         "Is the difference real, and what lies behind it?", "Statistics", measured={"share": share}))
    link = _relation(few, numbers[:12]) if len(numbers) > 1 else None
    if link and link[0] >= 0.4:
        path.append(Step("See what follows what", f"{link[1]} and {link[2]} follow each other (rank correlation {link[0]:.2f}).", "Does one drive the other, or does something else drive both?", "Explore data"))
    if texts:
        path.append(Step("Read what people write", f"{texts[0]} contains sentences.", "Which topics and what mood come up most?", "Text analysis"))

    if taste := recommend.suggest(few if len(df) <= len(few) else df):
        path.append(Step(f"Recommend {taste['item']}", f"{df[taste['person']].nunique():,} values of {taste['person']} meet {df[taste['item']].nunique():,} of {taste['item']}, " + (f"with {taste['rating']} as the rating." if taste["rating"] is not None else "without a rating."),
                         "Who may like what they have not tried yet?", "Recommenders"))
    if len(df) >= 50:
        target = _worth_predicting(few, targets, numbers, strong)
        if target is not None:
            about = f"{few[target].nunique()} different values" if target in targets else f"a number between {_n(few[target].min())} and {_n(few[target].max())}"
            path.append(Step(f"Predict {target}", f"{target} has {about}, and {len(suggest_features(few, target, 50))} other columns can be used to predict it.", f"What decides {target}, and can it be foreseen?", "ML workflow",
                             {"kind": PREDICT, "target": target}))
        measures = amounts(few, numbers, 2)
        if len(measures) >= 2 and few[measures].dropna().shape[0] >= 50:
            logs = cc.skewed(few, measures)
            found = cc.compare(cc.with_logs(few, logs), measures)
            if found["best"]:
                n = int(found["table"].set_index("Method").Groups[found["best"]])
                path.append(Step("Find types of rows", f"{found['best'].replace(' Clustering', '')} finds {n} groups that {'stand clearly apart' if found['tries'][found['best']]['silhouette'] >= 0.5 else 'partly overlap'} (silhouette {found['tries'][found['best']]['silhouette']:.2f}).",
                                 "Which types are there, and do they need different treatment?", "ML workflow", {"kind": GROUPS, "features": measures},
                                 {"silhouette": float(found["tries"][found["best"]]["silhouette"]), "method": found["best"]}))
            odd = cc.anomalies(few, measures, share=0.02)
            path.append(Step("Check the unusual rows", f"In the most unusual row {odd['top'].Why.iloc[0]}.", "Is it an error, fraud or a special case?", "ML workflow", {"kind": UNUSUAL, "features": measures},
                             {"extreme": bool(cc.skewed(few, measures))}))
    return path


def amounts(df: pd.DataFrame, numbers: list, least: int = 1) -> list:
    """Numbers that measure something. Codes such as 1, 2, 3 and row numbers make groups without meaning. Falls back to all when too few are left."""
    good = [c for c in numbers if df[c].nunique() > 5 and not infer.is_identifier(df[c], df)]
    return (good if len(good) >= least else [])[:8]


def _long(df, numbers) -> tuple | None:
    """(what the rows are about, what is measured) when one number is spread over several rows per thing. A pivot then shows more."""
    if len(numbers) != 1 or len(df) < 20:
        return None
    rest = [c for c in df.columns if c not in numbers]
    kinds = [c for c in rest if 2 <= df[c].nunique() <= 20]
    for k in kinds:
        for who in rest:
            n = df[who].nunique()
            if who != k and n > df[k].nunique() and not df.duplicated([who, k]).any() and len(df) > 0.8 * n * df[k].nunique():
                return who, k
    return None


def _worth_predicting(df, targets, numbers, strong):
    """A number that another column explains well comes first, then a column with few values. None for a column that is given away by another."""
    for c in [*([strong[1]] if strong and strong[0] >= 0.3 else []), *targets[:4], *([strong[1]] if strong else []), *numbers[:3]]:
        features = suggest_features(df, c, 8)
        if len(features) < 2 or df[c].notna().sum() < 50:
            continue
        found = readiness.check(df, c, features, c in targets)
        good = [f for f in features if f not in readiness.leave_out(found, features)]
        if len(good) >= 2 and not any(f.status == readiness.BAD and f.check != "No column gives the answer away" for f in found):
            return c
    return None


def facts(path: list, rows: int, columns: list, suited: str = "") -> str:
    """What the language model gets: the measured findings, never rows."""
    lines = [f"File: {rows:,} rows and {len(columns)} columns: {', '.join(map(str, columns[:25]))}.", "Verdict: The scan shows where to look. Nothing is proven yet.", *([suited] if suited else []), "Suggested path:"]
    lines += [f"{i}. {s.title}: {s.found} Question: {s.learn}" for i, s in enumerate(path, 1)]
    return "\n".join(lines + ["Advice: Follow the path in this order."])


RULES = ("You help a business user get started with a new data file, in plain English. Use only the facts given. Never invent numbers, columns or causes. "
         "Write three short paragraphs, starting with “What the file is about:”, “Most promising:” and “Start with:”. "
         "Guess what the file is about from the column names. Then say which findings can give the most insight and why. Then name the first two steps of the path. "
         "A few very large values are unusual rows to check. They say nothing about profit, demand or success. Write nothing after the third paragraph. At most 130 words.")
