"""
A reproducible first analysis of a file with a rare outcome, made for the Credit Card Fraud dataset (data/creditcard.csv, from Kaggle mlg-ulb/creditcardfraud).

    python -m src.eda_creditcard                          # data/creditcard.csv -> reports/eda/
    python -m src.eda_creditcard my.csv --out out/ --target Hit --time Seconds --amount Sum

The roles of the columns are read from the values, so it also works when they are called something else. The input file is only read.
Quality is checked on the whole file. Everything about how the outcome relates to the other columns is measured on the training rows only,
so that the test rows stay unseen until a model is judged. Rows are never removed: repeated rows are counted and kept on the same side of the split.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):                    # started as a file instead of with -m
    sys.path.insert(0, str(ROOT))
from src import viz_style as ft  # noqa: E402

log = logging.getLogger("eda")
SEED, TEST_SHARE = 42, 0.2
COMMON, RARE = ft.REFERENCE, ft.NEGATIVE


@dataclass(frozen=True)
class Roles:
    target: str
    hit: object                                  # the rare value of the target
    time: str | None
    amount: str | None
    features: tuple


# ---- Read and check -----------------------------------------------------------
def load(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} was not found. Download the dataset from kaggle.com/datasets/mlg-ulb/creditcardfraud and put creditcard.csv in data/.")
    df = pd.read_parquet(path) if path.suffix.casefold() == ".parquet" else pd.read_csv(path, engine="pyarrow")      # exact decimals: the default reader rounds the last digit, and the split depends on every digit
    if df.empty:
        raise ValueError(f"{path.name} has no rows.")
    return df


def roles(df: pd.DataFrame, target: str | None = None, time: str | None = None, amount: str | None = None) -> Roles:
    """Which column is what. Given names are checked, the rest is read from the values."""
    for c in (target, time, amount):
        if c and c not in df.columns:
            raise ValueError(f"There is no column called {c}. The columns are: {', '.join(map(str, df.columns))}")
    if target is None:
        two = [c for c in df.columns if df[c].nunique() == 2]
        if not two:
            raise ValueError("No column has exactly two values, so there is no outcome to study. Name it with --target.")
        target = min(two, key=lambda c: df[c].value_counts(normalize=True).min())       # the rarest outcome
    counts = df[target].value_counts()
    if len(counts) != 2:
        raise ValueError(f"{target} has {len(counts)} different values. The outcome must have two.")
    numbers = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    if not numbers:
        raise ValueError("There are no columns with numbers to study.")
    if time is None:                             # never goes down, starts at the beginning, and moves
        time = next((c for c in numbers if df[c].is_monotonic_increasing and df[c].nunique() > 50 and not df[c].is_unique), None)
    if amount is None:                           # money: never negative, at most two decimals, and a long tail
        def money(s):
            v = s.dropna()
            return len(v) and v.min() >= 0 and np.allclose(v * 100, (v * 100).round(), atol=1e-6) and v.nunique() > 50 and v.mean() > v.median()
        amount = next((c for c in numbers if c != time and money(df[c])), None)
    return Roles(target, counts.index[-1], time, amount, tuple(c for c in numbers if c != time))


def quality(df: pd.DataFrame, r: Roles) -> tuple[pd.DataFrame, dict]:
    """(one row per column, facts about the whole file)."""
    rows = []
    for c in df.columns:
        s = df[c]
        number = c != r.target and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        v = s.astype(float) if number else None
        q1, q3 = v.quantile([.25, .75]) if number else (np.nan, np.nan)
        rows.append({"Column": c, "Type": str(s.dtype), "Missing": int(s.isna().sum()), "Infinite": int(np.isinf(v).sum()) if number else 0, "Different values": int(s.nunique()), "Zero": int((v == 0).sum()) if number else 0,
                     "Negative": int((v < 0).sum()) if number else 0, "Far out (3 x IQR)": int(((v < q1 - 3 * (q3 - q1)) | (v > q3 + 3 * (q3 - q1))).sum()) if number else 0})
    t = pd.DataFrame(rows)
    hit = df[r.target] == r.hit
    again = df.duplicated(keep="first")
    seen = df.duplicated(keep=False)
    without = [c for c in df.columns if c != r.target]
    both = df.loc[df.duplicated(subset=without, keep=False) & ~seen]
    facts = {"rows": len(df), "columns": len(df.columns), "hits": int(hit.sum()), "rate": float(hit.mean()), "missing": int(t.Missing.sum()), "infinite": int(t.Infinite.sum()),
             "repeated": int(again.sum()), "repeated_hits": int((again & hit).sum()), "in_groups": int(seen.sum()), "contradictions": len(both), "text_columns": [c for c in without if not pd.api.types.is_numeric_dtype(df[c])],
             "constant": t.Column[t["Different values"] <= 1].tolist()}
    return t, facts


def components(df: pd.DataFrame, r: Roles) -> list[str]:
    """Columns that look like principal components: centred on 0 and not correlated with each other. The outcome is not used."""
    x = df[[c for c in r.features if c != r.amount]].astype(float)
    x = x.loc[:, np.isfinite(x).all()]
    x = x.loc[:, x.mean().abs() < 1e-3 * x.std()]
    while x.shape[1] >= 3:
        follow = (np.abs(np.corrcoef(x.to_numpy(), rowvar=False)) - np.eye(x.shape[1]) >= 0.01).sum(axis=0)
        if not follow.any():
            return x.columns.tolist()
        x = x.drop(columns=x.columns[follow.argmax()])                   # the one that follows the most others does not belong
    return []


def meaning(df: pd.DataFrame, r: Roles, hidden: list) -> pd.DataFrame:
    """What each column is, and how to treat it."""
    rows = []
    if r.time:
        rows.append((r.time, "Time since the first row", "A number. Useful as the hour of the day if the clock time of the first row is known"))
    if hidden:
        name = f"{hidden[0]} to {hidden[-1]} ({len(hidden)} columns)"
        rows.append((name, "Look like principal components: centred on 0 and not correlated with each other", "Use as they are. Negative values are valid. They are not percentages, and must not be explained as business drivers"))
    rows += [(c, "A number", "Scale it for linear models") for c in r.features if c not in hidden and c != r.amount]
    if r.amount:
        rows.append((r.amount, "An amount", "A number. Skewed, so try the logarithm in linear models"))
    used = {r.time, r.target, *r.features}
    rows += [(c, "Not a number", "Left out here. Encode it before training") for c in df.columns if c not in used and not pd.api.types.is_numeric_dtype(df[c])]
    rows.append((r.target, f"The outcome. {r.hit} is a hit", "What a model is to predict. Never an input"))
    return pd.DataFrame(rows, columns=["Column", "What it is", "How to treat it"])


def split(df: pd.DataFrame, r: Roles) -> pd.Series:
    """'train' or 'test' for each row. The same share of hits on both sides, and identical rows always together, so no test row has been seen in training."""
    group = pd.util.hash_pandas_object(df.drop(columns=r.target), index=False)
    one = pd.DataFrame({"group": group, "hit": (df[r.target] == r.hit).to_numpy()}).groupby("group").hit.max()
    if one.sum() < 2 or (~one).sum() < 2:
        raise ValueError("Each outcome needs at least two different rows to be split.")
    _, test = train_test_split(one.index.to_numpy(), test_size=TEST_SHARE, random_state=SEED, stratify=one.to_numpy())
    return pd.Series(np.where(group.isin(test), "test", "train"), index=df.index, name="Part")


def split_by_time(df: pd.DataFrame, r: Roles) -> pd.Series:
    """The last part of the period as the test, which is how a model meets new rows in real use. Rows from the same moment stay together."""
    return pd.Series(np.where(df[r.time] > df[r.time].quantile(1 - TEST_SHARE), "test", "train"), index=df.index, name="Part by time")


# ---- Measure, on the training rows ---------------------------------------------
def describe(train: pd.DataFrame, r: Roles) -> pd.DataFrame:
    """Statistics for each column with numbers, for hits and the rest."""
    columns = [*([r.time] if r.time else []), *r.features]
    out = []
    for name, part in (("Hit", train[train[r.target] == r.hit]), ("Rest", train[train[r.target] != r.hit])):
        v = part[columns].astype(float).replace([np.inf, -np.inf], np.nan)
        out.append(pd.DataFrame({"Column": columns, "Outcome": name, "Rows": v.count().to_numpy(), "Mean": v.mean().to_numpy(), "Std": v.std().to_numpy(), "Min": v.min().to_numpy(), **{f"P{int(q * 100)}": v.quantile(q).to_numpy() for q in (.01, .25, .5, .75, .99)},
                                 "Max": v.max().to_numpy(), "Skew": v.skew().to_numpy()}))
    return pd.concat(out, ignore_index=True)


def separation(train: pd.DataFrame, r: Roles) -> pd.DataFrame:
    """How well each column alone tells hits from the rest. Separation is the ROC-AUC, turned so that 0.5 is nothing and 1 is perfect."""
    y = (train[r.target] == r.hit).to_numpy()
    rows = []
    for c in r.features:
        v = train[c].astype(float).replace([np.inf, -np.inf], np.nan)
        ok = v.notna().to_numpy()
        if v.nunique() < 2 or y[ok].all() or not y[ok].any():
            continue
        auc = roc_auc_score(y[ok], v[ok])
        p = mannwhitneyu(v[ok & y], v[ok & ~y], method="asymptotic").pvalue
        rows.append({"Column": c, "Separation": max(auc, 1 - auc), "Hits are": "higher" if auc >= 0.5 else "lower", "Correlation": np.corrcoef(v[ok], y[ok])[0, 1], "Median of hits": v[y].median(), "Median of the rest": v[~y].median(), "p": p})
    if not rows:
        return pd.DataFrame(columns=["Column", "Separation", "Hits are", "Correlation", "Median of hits", "Median of the rest", "p (Holm)"])
    t = pd.DataFrame(rows).sort_values("p", ignore_index=True)
    t["p (Holm)"] = (t.pop("p") * np.arange(len(t), 0, -1)).cummax().clip(upper=1)          # many columns are tested, so some would pass by chance
    return t.sort_values("Separation", ascending=False, ignore_index=True)


def by_amount(train: pd.DataFrame, r: Roles, parts: int = 10) -> pd.DataFrame:
    """The rate of hits in ten equally large groups by amount, with an interval for the uncertainty."""
    cut = pd.qcut(train[r.amount], parts, duplicates="drop")
    return _rates((train[r.target] == r.hit).groupby(cut, observed=True).agg(["size", "sum"]), "Amount")


def by_hour(train: pd.DataFrame, r: Roles, seconds: float = 1.0) -> pd.DataFrame:
    """Transactions and hits for each hour since the first row. `seconds` is how many seconds one step of the time column is."""
    hour = ((train[r.time] - train[r.time].min()) * seconds // 3600).astype(int)
    return _rates((train[r.target] == r.hit).groupby(hour).agg(["size", "sum"]), "Hour")


def _rates(t: pd.DataFrame, name: str) -> pd.DataFrame:
    """Wilson's interval, which also holds when there are few hits or none."""
    n, k, z = t["size"].to_numpy(float), t["sum"].to_numpy(float), 1.96
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return pd.DataFrame({name: t.index.astype(str) if name == "Amount" else t.index, "Rows": n.astype(int), "Hits": k.astype(int), "Rate": p, "Low": np.clip(mid - half, 0, p), "High": np.clip(mid + half, p, 1)})      # the rate itself is always inside, also after rounding


def varies(t: pd.DataFrame, draws: int = 9999) -> float:
    """p for 'the rate is the same in every group'. The hits are dealt out at random many times, since most groups have too few hits for the usual chi-square table."""
    n, k = t.Rows.to_numpy(), t.Hits.to_numpy()
    expected = k.sum() * n / n.sum()
    dealt = np.random.default_rng(SEED).multivariate_hypergeometric(n, k.sum(), size=draws)
    return (1 + int((((dealt - expected) ** 2 / expected).sum(axis=1) >= ((k - expected) ** 2 / expected).sum() - 1e-9).sum())) / (draws + 1)


def sampling(train: pd.DataFrame, r: Roles) -> pd.DataFrame:
    """What can be done about the imbalance, in numbers from this file."""
    k = int((train[r.target] == r.hit).sum())
    n = len(train) - k
    return pd.DataFrame([
        ("Keep all rows, weigh the classes", n + k, k, f"Each hit counts as {n / k:,.0f} others", "Start here. No rows are lost or made up. The probabilities become too high and must be calibrated if they are to be used as they are."),
        ("Keep all rows, choose the limit", n + k, k, "The limit for an alarm is set from precision and recall", "Keeps honest probabilities. The limit is chosen on validation rows, never on the test."),
        ("Draw 10 of the rest for each hit", k * 11, k, f"{max(0, n - 10 * k):,} rows are not used", "Fast to train. The model sees less of what is normal, so count false alarms on the full data."),
        ("Make artificial hits (SMOTE)", 2 * n, n, f"{n - k:,} rows are made up from {k:,}", "Only inside the training folds. Compare with weights before you choose it."),
    ], columns=["Strategy", "Rows to train on", "Hits", "What it does", "When"])


# ---- Draw ----------------------------------------------------------------------
def _save(fig, out: Path, name: str) -> Path:
    import matplotlib.pyplot as plt
    f = out / f"{name}.png"
    fig.savefig(f, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f


def draw(train: pd.DataFrame, r: Roles, sep: pd.DataFrame, hours: pd.DataFrame | None, amounts: pd.DataFrame | None, out: Path) -> list[tuple[Path, str]]:
    """(file, what it shows)."""
    import matplotlib.pyplot as plt
    ft.apply_ft_theme()
    hit = train[r.target] == r.hit
    rest_few = train[~hit].sample(min(50_000, int((~hit).sum())), random_state=SEED)
    made = []
    if r.amount:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        top = max(train[r.amount].max(), 1)
        edges = np.concatenate([[0], np.geomspace(0.01, top * 1.001, 45)])
        at = np.arange(len(edges) - 1)
        for part, colour, name in ((train.loc[~hit, r.amount], COMMON, "Rest"), (train.loc[hit, r.amount], RARE, "Hits")):
            share = np.histogram(part.dropna(), edges)[0] / max(part.notna().sum(), 1)
            ax.step(at, share, where="mid", color=colour, lw=2, label=name)
            ax.fill_between(at, share, step="mid", color=colour, alpha=0.15)
        marks = [v for v in (0.1, 1, 10, 100, 1000, 10_000, 100_000) if v <= top]
        ax.set_xticks([0, *(float(np.interp(np.log(v), np.log(edges[1:]), np.arange(len(edges) - 1))) + 0.5 for v in marks)], ["0", *(f"{v:,g}" for v in marks)])
        ax.set_xlabel(f"{r.amount} (logarithmic scale)")
        ax.set_ylabel("Share of the rows")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.legend(frameon=False)
        a, b = train.loc[hit, r.amount].median(), train.loc[~hit, r.amount].median()
        ft.style_axes(ax, f"Half of the hits are below {a:,.2f}, half of the rest below {b:,.2f}", f"Distribution of {r.amount}, training rows")
        made.append((_save(fig, out, "amount_distribution"), "How large the amounts are, for hits and for the rest."))
        made.append((_rate_chart(amounts, "Amount", out, f"The rate of hits by {r.amount}", "rate_by_amount", "Ten groups with about as many rows in each"), "The rate of hits for small and large amounts. The lines show the uncertainty."))
    if hours is not None:
        fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, layout="constrained")
        a.bar(hours.Hour, hours.Rows, color=COMMON, width=0.85)
        ft.style_axes(a, "Transactions per hour", "Hours since the first row, training rows")
        b.errorbar(hours.Hour, hours.Rate, yerr=[hours.Rate - hours.Low, hours.High - hours.Rate], fmt="o", color=RARE, ecolor=RARE, elinewidth=1, ms=5, alpha=0.9)
        b.axhline(hit.mean(), color=ft.INK, lw=1, ls="--")
        b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
        ft.style_axes(b, "Rate of hits per hour", "The line is the average, the bars show the uncertainty")
        b.set_xlabel("Hour")
        made.append((_save(fig, out, "by_hour"), "When there is traffic, and when a hit is more likely. Quiet hours have few rows and wide intervals."))
    if len(sep):
        s = sep.head(15)
        fig, ax = plt.subplots(figsize=(8, 0.36 * len(s) + 1.6))
        y = np.arange(len(s))[::-1]
        ax.hlines(y, 0.5, s.Separation, color="#c9d3d3", lw=2)
        ax.plot(s.Separation, y, "o", color=ft.TEAL, ms=8)
        for i, v in zip(y, s.Separation):
            ax.annotate(f"{v:.3f}", (v, i), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9, color=ft.INK)
        ax.set_yticks(y, [f"{c} ({w})" for c, w in zip(s.Column, s["Hits are"])])
        ax.set_xlim(0.5, min(1.06, s.Separation.max() + 0.08))
        ax.set_xlabel("ROC-AUC of the column alone (0.5 is a coin toss, 1 is perfect)")
        ft.style_axes(ax, f"{s.Column[0]} tells hits from the rest best on its own", "In brackets: whether hits are higher or lower")
        made.append((_save(fig, out, "separation"), "How much each column tells on its own, before any model."))
        best = s.Column.head(6).tolist()
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), layout="constrained")
        for ax, c in zip(axes.flat, best):
            ends = [np.nanpercentile(part.astype(float), [1, 99]) for part in (train.loc[hit, c], rest_few[c])]      # each on its own, or the few hits would be cut away
            lo, hi = min(e[0] for e in ends), max(e[1] for e in ends)
            edges = np.linspace(lo, hi, 50) if hi > lo else 10
            ax.hist(rest_few[c], edges, density=True, color=COMMON, alpha=0.55, label="Rest")
            ax.hist(train.loc[hit, c], edges, density=True, histtype="step", color=RARE, lw=2, label="Hits")
            ft.style_axes(ax, str(c))
            ax.set_yticks([])
        for ax in list(axes.flat)[len(best):]:
            ax.set_visible(False)
        axes.flat[0].legend(frameon=False, fontsize=9)
        made.append((_save(fig, out, "best_columns"), "The six columns that separate best. The less the two overlap, the easier the hits are to find."))
        names = [*([r.time] if r.time else []), *([r.amount] if r.amount else []), *[c for c in sep.Column if c != r.amount][:13]]
        corr = train[names].astype(float).corr(method="spearman")
        made_by = ft.correlation_heatmap(corr, "How the columns follow each other", "Spearman's rank correlation, training rows")
        fig = getattr(made_by, "figure", made_by)
        for ax in fig.axes:
            if "Pearson" in ax.get_ylabel():
                ax.set_ylabel("Spearman's rank correlation")
        made.append((_save(fig, out, "correlation"), "Columns that follow each other carry the same information. Much blue or red off the diagonal is a warning for a linear model."))
    return made


def _rate_chart(t: pd.DataFrame, name: str, out: Path, title: str, file: str, subtitle: str) -> Path:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(t))
    ax.errorbar(x, t.Rate, yerr=[t.Rate - t.Low, t.High - t.Rate], fmt="o", color=RARE, elinewidth=1.5, ms=7)
    ax.axhline(t.Hits.sum() / t.Rows.sum(), color=ft.INK, lw=1, ls="--")
    ax.set_xticks(x, [_range(v) for v in t[name]], rotation=30, ha="right")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=2))
    ax.set_ylim(bottom=0)
    ft.style_axes(ax, title, subtitle + ". The dashed line is the average")
    return _save(fig, out, file)


# ---- Report ---------------------------------------------------------------------
def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def findings(f: dict, r: Roles, sep: pd.DataFrame, part: pd.Series, train: pd.DataFrame, amounts: pd.DataFrame | None, hours: pd.DataFrame | None) -> dict[str, list[str]]:
    """What the numbers say, under the question each of them answers."""
    sound = ["No values are missing." if not f["missing"] else f"**{f['missing']:,} values are missing.** See quality.csv for which columns."]
    if f["infinite"]:
        sound.append(f"**{f['infinite']:,} values are infinite** and must be handled before training.")
    if f["repeated"]:
        sound.append(f"**{f['repeated']:,} rows are exact copies of an earlier row, {f['repeated_hits']} of them hits.** They are kept, since nothing shows that they are errors. Identical rows are on the same side of the split, so the test is not made easier by them.")
    if f["contradictions"]:
        sound.append(f"{f['contradictions']:,} rows are the same in every column except the outcome. No model can get all of these right.")
    if f["text_columns"]:
        sound.append(f"Left out because they are not numbers: {', '.join(map(str, f['text_columns']))}.")
    out = {"Is the data reliable?": sound,
           "How rare are the hits?": [f"**{f['hits']:,} of {f['rows']:,} rows are hits ({f['rate']:.3%}), or one in {1 / f['rate']:,.0f}.** A model that never raises an alarm is right {1 - f['rate']:.3%} of the time, so accuracy says nothing here. Judge by PR-AUC, recall and precision. A random guess has a PR-AUC of {f['rate']:.4f}."]}
    if amounts is not None:
        hit = train[r.target] == r.hit
        top, p = amounts.loc[amounts.Rate.idxmax()], varies(amounts)
        answer = [f"**{'Yes' if p < 0.05 else 'Not clearly'}.** Half of the hits are below {train.loc[hit, r.amount].median():,.2f}, half of the rest below {train.loc[~hit, r.amount].median():,.2f}. The rate is highest for {_range(top.Amount)} ({top.Rate:.2%}). Test of the same rate in all groups: {_p(p)}."]
        zero = train[train[r.amount] == 0]
        if len(zero):
            k = int((zero[r.target] == r.hit).sum())
            answer.append(f"{len(zero):,} training rows have {r.amount} 0, and {k} of them are hits ({k / len(zero):.2%}, {k / len(zero) / f['rate']:.1f} times the average). Find out what they are before they are treated as errors.")
        a, b = train.loc[hit, r.amount], train.loc[~hit, r.amount]
        answer.insert(1, f"The average is {a.mean():,.2f} for hits and {b.mean():,.2f} for the rest, and the largest is {a.max():,.2f} and {b.max():,.2f}. Few large amounts pull the averages up, so compare the medians.")
        out["Are the amounts of hits different?"] = answer
    if hours is not None:
        top, p = hours.loc[hours.Rate.idxmax()], varies(hours)
        out["Does the rate vary over time?"] = [f"**{'Yes' if p < 0.05 else 'Not clearly'}.** It is highest in hour {int(top.Hour)} after the first row, with {int(top.Hits)} hits in {int(top.Rows):,} rows ({top.Rate:.2%}). Test of the same rate in all hours: {_p(p)}.",
                                                f"The file covers {hours.Hour.max() + 1} hours, which is too short to say anything about weekdays or seasons."]
    if len(sep):
        s, sure = sep.iloc[0], int((sep["p (Holm)"] < 0.05).sum())
        out["Which columns tell hits from the rest?"] = [
            f"**{s.Column} separates best on its own** (ROC-AUC {s.Separation:.3f}, hits are {s['Hits are']})." + (f" {int((sep.Separation > 0.8).sum())} columns are above 0.8, so a simple logistic regression should already do well." if (sep.Separation > 0.8).sum() > 1 else ""),
            f"{sure} of {len(sep)} columns differ between hits and the rest (Mann-Whitney, p below 0.05 after Holm's correction). With this many rows a small difference is also significant, so rank the columns by ROC-AUC and not by p.",
            f"The strongest correlations with the outcome: {', '.join(f'{c} ({v:+.2f})' for c, v in sep.set_index('Column').Correlation.sort_values(key=abs, ascending=False).head(5).items())}. Correlation only sees straight lines and is held down when hits are rare. Neither it nor ROC-AUC sees a column that matters only at both ends or together with another."]
        if f["components"]:
            out["Which columns tell hits from the rest?"].append("The columns that look like principal components have no known meaning. They can be used to predict, but not to explain why a row is a hit in terms of customers, places or habits. That takes a file with columns that have names.")
    k = int((train[r.target] == r.hit).sum())
    test = f["hits"] - k
    last = [f"The split has {int((part == 'train').sum()):,} rows with {k} hits for training, and {int((part == 'test').sum()):,} rows with {test} hits for the test. With so few hits in the test, recall is uncertain by about ±{196 * np.sqrt(0.8 * 0.2 / max(test, 1)):.0f} percentage points at 80%, so small differences between models mean little."]
    if r.time:
        last.append(f"{r.time} never goes down, so the rows are in order. A random split lets the model learn from what came after. Test also with the last part of the period as the test, which is closer to real use: {f['time_test_rows']:,} rows with {f['time_test_hits']} hits, in split.parquet as Part by time.")
    last.append("Scaling, choice of columns and resampling must be fitted on the training rows only. Artificial hits (SMOTE) made before the split would put copies of the test in the training.")
    out["Before a model is trained"] = last
    return out


def _short(v: float) -> str:
    return f"{v:.3f}" if v == 0 or abs(v) >= 0.001 else f"{v:.0e}"


def _range(name: str) -> str:
    return name.replace("(-0.001", "[0").replace(", ", " – ").strip("([]")


def _bold(text: str) -> str:
    bits = escape(text).split("**")
    return "".join(f"<b>{b}</b>" if i % 2 else b for i, b in enumerate(bits))


def report(out: Path, source: Path, sha: str, r: Roles, f: dict, told: dict, pictures: list, tables: list) -> Path:
    """One HTML file with everything in it, which can be opened without the internet."""
    cards = [("Rows", f"{f['rows']:,}"), ("Hits", f"{f['hits']:,}"), ("Rate of hits", f"{f['rate']:.3%}"), ("Missing values", f"{f['missing']:,}"), ("Repeated rows", f"{f['repeated']:,}")]
    body = [f"<h1>First analysis of {escape(source.name)}</h1><p class=m>Outcome: {escape(str(r.target))} = {escape(str(r.hit))} (called hits below). Time: {escape(str(r.time or 'none'))}. Amount: {escape(str(r.amount or 'none'))}. "
            "How the outcome relates to the columns is measured on the training rows only.</p>",
            "<div class=c>" + "".join(f"<div><span>{a}</span><b>{b}</b></div>" for a, b in cards) + "</div>", "<h2>What the data says</h2>" + "".join(f"<h3>{escape(q)}</h3><ul>{''.join(f'<li>{_bold(t)}</li>' for t in texts)}</ul>" for q, texts in told.items()) + "<h2>Charts</h2>"]
    for p, text in pictures:
        body.append(f'<figure><img alt="{escape(text)}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"><figcaption>{escape(text)}</figcaption></figure>')
    for title, t, fmt in tables:
        body.append(f"<h2>{escape(title)}</h2><div class=t>{t.to_html(index=False, border=0, float_format=fmt, na_rep='–', formatters={c: '{:,}'.format for c in t if pd.api.types.is_integer_dtype(t[c])})}</div>")
        words = [i for i, c in enumerate(t, 1) if not pd.api.types.is_numeric_dtype(t[c])]
        left = ",".join(f"#t{len(body)} :is(td,th):nth-child({i})" for i in words)
        body[-1] = (f"<style>{left}{{text-align:left}}</style>" if left else "") + body[-1].replace("<div class=t>", f"<div class=t id=t{len(body)}>", 1)
    body.append(f"<p class=m>Made by src/eda_creditcard.py with seed {SEED}. SHA-256 of the file: {sha}</p>")
    css = ("body{font:16px/1.55 system-ui,sans-serif;max-width:980px;margin:40px auto;padding:0 20px;color:#222}h1{font-size:30px}h2{margin-top:40px;font-size:21px}h3{margin:22px 0 0;font-size:16px}.m{color:#5f6368;font-size:14px;overflow-wrap:anywhere}.c{display:flex;gap:12px;flex-wrap:wrap}"
           ".c div{flex:1;min-width:130px;background:#f2f7f7;border-radius:8px;padding:12px 16px}.c span{display:block;font-size:13px;color:#5f6368}.c b{font-size:22px}img{max-width:100%}figure{margin:24px 0}figcaption{color:#5f6368;font-size:14px}"
           ".t{overflow-x:auto}table{border-collapse:collapse;font-size:13px}td,th{padding:5px 10px;text-align:right;border-bottom:1px solid #e3e8e8;font-variant-numeric:tabular-nums}li{margin:8px 0}")
    f_out = out / "report.html"
    f_out.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>First analysis of {escape(source.name)}</title><style>{css}</style></head><body>{"".join(body)}</body></html>', encoding="utf-8")
    return f_out


def run(source: str | Path, out: str | Path, target: str | None = None, time: str | None = None, amount: str | None = None, seconds: float = 1.0) -> dict:
    """Does all of it. Returns the facts, and writes the tables, the charts, the split and report.html to `out`."""
    source, out = Path(source), Path(out)
    df = load(source)
    r = roles(df, target, time, amount)
    log.info("%s: %s rows. Outcome %s = %s, time %s, amount %s", source.name, f"{len(df):,}", r.target, r.hit, r.time, r.amount)
    out.mkdir(parents=True, exist_ok=True)
    checked, f = quality(df, r)
    f["components"] = components(df, r)
    part = split(df, r)
    later = split_by_time(df, r) if r.time else None
    if r.time:
        f |= {"time_test_rows": int((later == "test").sum()), "time_test_hits": int(((later == "test") & (df[r.target] == r.hit)).sum())}
    train = df[part == "train"]
    stats, sep, ways = describe(train, r), separation(train, r), sampling(train, r)
    hours = by_hour(train, r, seconds) if r.time and (df[r.time].max() - df[r.time].min()) * seconds >= 3 * 3600 else None
    amounts = by_amount(train, r) if r.amount else None
    pictures = draw(train, r, sep, hours, amounts, out)
    told = findings(f, r, sep, part, train, amounts, hours)
    classes = pd.DataFrame({"Outcome": [f"{r.hit} (hit)", "Rest"], "Rows": [f["hits"], f["rows"] - f["hits"]], "Share": [f"{f['rate']:.3%}", f"{1 - f['rate']:.3%}"]})
    columns = meaning(df, r, f["components"])
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    for name, t in (("quality", checked), ("columns", columns), ("classes", classes), ("statistics", stats), ("separation", sep), ("sampling", ways), ("rate_by_amount", amounts), ("by_hour", hours)):
        if t is not None:
            t.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.concat([p for p in (part, later) if p is not None], axis=1).rename_axis("Row").reset_index().to_parquet(out / "split.parquet", index=False)
    facts = {**f, "target": str(r.target), "hit": str(r.hit), "time": r.time, "amount": r.amount, "train_rows": len(train), "train_hits": int((train[r.target] == r.hit).sum()), "seed": SEED, "sha256": sha}
    (out / "summary.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    main_ones = stats[stats.Column.isin([c for c in (r.amount, r.time) if c])].sort_values("Column", kind="stable")
    shown = [("What the columns are", columns, str), ("How the outcome is distributed", classes, str), *([("Amount and time, hits and the rest", main_ones, "{:,.2f}".format)] if len(main_ones) else []), ("Separation, column by column", sep, _short), ("Ways to handle the imbalance", ways, "{:,.0f}".format)]
    if amounts is not None:
        shown.append(("Rate of hits by amount", amounts, "{:.3%}".format))
    f_out = report(out, source, sha, r, f, told, pictures, [*shown, ("Quality, column by column", checked, "{:,.0f}".format)])
    log.info("Written to %s", f_out)
    return facts


def main(given: list | None = None) -> int:
    p = argparse.ArgumentParser(description="A first analysis of a file with a rare outcome.")
    p.add_argument("source", nargs="?", default=ROOT / "data" / "creditcard.csv")
    p.add_argument("--out", default=ROOT / "reports" / "eda")
    p.add_argument("--target", help="the outcome, when it is not the rarest column with two values")
    p.add_argument("--time", help="the column with time since the start")
    p.add_argument("--amount", help="the column with amounts")
    p.add_argument("--seconds", type=float, default=1.0, help="seconds in one step of the time column (1 in the Credit Card Fraud dataset)")
    a = p.parse_args(given)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run(a.source, a.out, a.target, a.time, a.amount, a.seconds)
    except (OSError, ValueError) as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    matplotlib.use("Agg")
    sys.exit(main())
