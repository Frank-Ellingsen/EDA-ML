"""
Baseline models for a rare outcome, judged by what the mistakes cost. Works on any file with an outcome of two values.

    python -m src.rare_model                                        # data/creditcard.csv -> reports/baseline/
    python -m src.rare_model my.csv --out out/ --target Hit --fp 15 --fn 250 --tp 5

Three models are compared with no alarms at all and with the best single column: logistic regression, the same with class weights, and a random forest.
Everything that learns (filling in, scaling, categories, the alarm limit) is fitted on the training rows. The test rows are used once, at the end.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):                    # started as a file instead of with -m
    sys.path.insert(0, str(ROOT))
from src import eda_creditcard as eda  # noqa: E402
from src import infer, reader  # noqa: E402
from src import viz_style as ft  # noqa: E402

log = logging.getLogger("rare")
SEED = eda.SEED
FEWEST = 20                                      # hits in the training rows. With fewer, a model says more about chance than about the data
LINEAR, WEIGHTED, FOREST = "Logistic regression", "Logistic regression, weighted", "Random forest"
MODELS = (LINEAR, WEIGHTED, FOREST)


@dataclass(frozen=True)
class Costs:
    """What each result costs. The defaults are illustrations, not figures from a bank."""
    fp: float = 15.0                             # a false alarm
    fn: float = 250.0                            # a hit that was missed
    tp: float = 5.0                              # a hit that was found and dealt with
    tn: float = 0.0

    def total(self, tn, fp, fn, tp):
        return tn * self.tn + fp * self.fp + fn * self.fn + tp * self.tp

    def limit(self) -> float:
        """The probability where an alarm pays, for calibrated probabilities and the same cost for every row."""
        wasted, saved = self.fp - self.tn, self.fn - self.tp
        return wasted / (wasted + saved) if saved > 0 else 1.0


# ---- The file ------------------------------------------------------------------
def load(path: str | Path) -> pd.DataFrame:
    """Any table the app can read, with text that is dates turned into dates."""
    path = Path(path)
    try:
        df = eda.load(path) if path.suffix.casefold() in (".csv", ".parquet") else None
    except (UnicodeDecodeError, pd.errors.ParserError):
        df = None
    if df is None or df.shape[1] < 2:            # another separator or encoding, or Excel
        df = reader.read(str(path))
    return infer.convert_dates(df)


def given_away(df: pd.DataFrame, target: str) -> str | None:
    """A column that decides the outcome completely, such as a date for a status that only says what has been closed. Columns that are different on most rows are left out."""
    for c in df.columns:
        if c == target or not 2 <= df[c].nunique() <= len(df) / 5:
            continue
        if df.groupby(c, observed=True, dropna=False)[target].nunique().max() == 1:
            return c
    return None


def is_code(s: pd.Series) -> bool:
    """A whole number that names something, such as an account or a department: a fixed number of digits, few different values, and each of them many times."""
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    v = s.dropna()
    n = v.nunique()
    if not 2 <= n <= 200 or len(v) < 5 * n or not (v % 1 == 0).all() or infer.is_year(s):
        return False
    digits = pd.Series(v.unique()).abs().astype("int64").astype(str).str.len()
    return bool(digits.nunique() == 1 and digits.iloc[0] >= 3)


def inputs(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict, list]:
    """(the columns a model can use, kind of each, those left out and why). Dates become weekday and day of the month, since a later date was never seen in training."""
    x, kinds, out = {}, {}, []
    for c in df.columns:
        s, name = df[c], str(c)
        if c == target:
            continue
        if s.nunique() < 2:
            out.append((name, "The same value on every row"))
        elif pd.api.types.is_datetime64_any_dtype(s):
            x[f"{name} (weekday)"], x[f"{name} (day)"] = s.dt.dayofweek.astype(float), s.dt.day.astype(float)
            kinds |= {f"{name} (weekday)": "number", f"{name} (day)": "number"}
        elif pd.api.types.is_bool_dtype(s):
            x[name], kinds[name] = s.astype(float), "number"
        elif pd.api.types.is_numeric_dtype(s):
            if is_code(s):                       # the size of the number means nothing
                x[name], kinds[name] = s.astype("string").astype(object), "category"
                continue
            if infer.is_identifier(s, df):
                out.append((name, "Looks like an ID"))
                continue
            v = s.astype(float).replace([np.inf, -np.inf], np.nan)
            x[name], kinds[name] = v, "amount" if v.min() >= 0 and v.skew() > 2 else "number"
        elif s.nunique() > max(50, len(df) / 20):
            out.append((name, "Nearly every row has its own text"))
        else:
            x[name], kinds[name] = s.astype("string").astype(object), "category"
    if not x:
        raise ValueError("No columns can be used to predict the outcome.")
    return pd.DataFrame(x, index=df.index), kinds, out


def _named(s):
    return pd.DataFrame(s).astype(object).where(pd.notna(s), "(missing)")


def model(name: str, kinds: dict, rows: int = 0):
    """A model with its preparation, so that both are fitted on the same rows. In large files each tree sees about 35,000 rows, which costs little in quality and saves most of the time."""
    of = lambda *k: [c for c, kind in kinds.items() if kind in k]
    fill = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if name == FOREST:
        steps = [("number", fill(), of("number", "amount"))]
        last = RandomForestClassifier(100, min_samples_leaf=2, max_samples=35_000 if rows > 35_000 else None, max_features="sqrt", n_jobs=max(1, (os.cpu_count() or 2) - 1), random_state=SEED)
    else:
        steps = [("number", make_pipeline(fill(), StandardScaler()), of("number")), ("amount", make_pipeline(fill(), FunctionTransformer(np.log1p), StandardScaler()), of("amount"))]
        last = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced" if name == WEIGHTED else None)
    steps.append(("category", make_pipeline(FunctionTransformer(_named), OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)), of("category")))
    return make_pipeline(ColumnTransformer([s for s in steps if s[2]]), last)


# ---- Validate on the training rows ------------------------------------------------
def folds(df: pd.DataFrame, target: str, y: np.ndarray, most: int = 5) -> list:
    """Rows with equal content are in the same part, or the validation would be too good."""
    group = pd.util.hash_pandas_object(df.drop(columns=target), index=False).to_numpy()
    one = pd.Series(y).groupby(group).max()
    n = int(min(most, one.sum()))
    at = np.empty(len(one), int)
    for i, (_, part) in enumerate(StratifiedKFold(n, shuffle=True, random_state=SEED).split(one.index, one)):
        at[part] = i
    of = pd.Series(at, one.index).loc[group].to_numpy()
    return [(np.flatnonzero(of != i), np.flatnonzero(of == i)) for i in range(n)]


def curve(y: np.ndarray, p: np.ndarray, costs: Costs) -> pd.DataFrame:
    """Every limit that gives a different result, and last none that gives an alarm. Limits are 'alarm from this probability and up'."""
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order]
    last = np.append(np.flatnonzero(np.diff(p)), len(p) - 1)
    tp = np.cumsum(y)[last]
    fp = last + 1 - tp
    t = pd.DataFrame({"Limit": np.append(p[last], np.inf), "TP": np.append(tp, 0), "FP": np.append(fp, 0)})
    t["FN"], t["TN"] = int(y.sum()) - t.TP, int(len(y) - y.sum()) - t.FP
    t["Alarms"] = t.TP + t.FP
    t["Cost"] = costs.total(t.TN, t.FP, t.FN, t.TP)
    t["Recall"], t["Precision"] = t.TP / max(y.sum(), 1), t.TP / t.Alarms.where(t.Alarms > 0)
    return t


def best(t: pd.DataFrame) -> pd.Series:
    """The lowest cost. With a tie, the one with the fewest alarms."""
    return t[t.Cost == t.Cost.min()].sort_values("Alarms").iloc[0]


def at(y: np.ndarray, p: np.ndarray, limit: float, costs: Costs) -> dict:
    alarm = p >= limit
    tp, fp = int((alarm & (y == 1)).sum()), int((alarm & (y == 0)).sum())
    fn, tn = int(y.sum()) - tp, int(len(y) - y.sum()) - fp
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "Recall": tp / max(tp + fn, 1), "Precision": tp / (tp + fp) if tp + fp else np.nan, "Cost": float(costs.total(tn, fp, fn, tp))}


def _sorted(y: np.ndarray, p: np.ndarray):
    """Average precision for many sets of weights, with the sorting done once."""
    order = np.argsort(-p, kind="stable")
    last = np.append(np.flatnonzero(np.diff(p[order])), len(p) - 1)

    def measure(w):
        w = w[order]
        tp, both = np.cumsum(w * y[order])[last], np.cumsum(w)[last]
        return float((np.diff(tp, prepend=0) * np.divide(tp, both, out=np.zeros_like(tp), where=both > 0)).sum() / tp[-1])
    return measure


def spread(y: np.ndarray, scores: dict, limits: dict, costs: Costs, draws: int = 400) -> tuple[pd.DataFrame, np.ndarray]:
    """Average precision and cost for the same new draws of the test rows, for all models. Hits and the rest are drawn separately."""
    rng = np.random.default_rng(SEED)
    hits, rest = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows, precision = [], {n: _sorted(y, p) for n, p in scores.items()}
    for i in range(draws):
        w = np.zeros(len(y))
        w[hits] = rng.multinomial(len(hits), np.full(len(hits), 1 / len(hits)))
        w[rest] = rng.multinomial(len(rest), np.full(len(rest), 1 / len(rest)))
        for name, p in scores.items():
            a = p >= limits[name]
            tp, fp = w[a & (y == 1)].sum(), w[a & (y == 0)].sum()
            rows.append((i, name, precision[name](w), tp / len(hits), costs.total(len(rest) - fp, fp, len(hits) - tp, tp)))
    return pd.DataFrame(rows, columns=["Draw", "Model", "Average precision", "Recall", "Cost"])


def one_column(x: pd.DataFrame, kinds: dict, y: np.ndarray) -> tuple[str, int] | None:
    """The best single number, and whether high (1) or low (-1) values are the hits. What a model has to beat."""
    found = []
    for c in (c for c, k in kinds.items() if k != "category"):
        v = x[c].fillna(x[c].median()).to_numpy()
        found += [(average_precision_score(y, way * v), c, way) for way in (1, -1)]
    return max(found)[1:] if found else None


def importance(fitted: list, x: pd.DataFrame, y: np.ndarray, most: int = 5000, times: int = 3) -> pd.DataFrame:
    """How much average precision falls on rows the model has not seen, when one column is shuffled. All hits and a part of the rest are used, weighted back to the true share."""
    rng, rows = np.random.default_rng(SEED), []
    for m, part in fitted:
        hits, rest = part[y[part] == 1], part[y[part] == 0]
        few = rng.choice(rest, min(most, len(rest)), replace=False)
        use = np.concatenate([hits, few])
        w = np.concatenate([np.ones(len(hits)), np.full(len(few), len(rest) / len(few))])
        v, a = x.iloc[use], y[use]
        base = average_precision_score(a, m.predict_proba(v)[:, 1], sample_weight=w)
        for c in x.columns:
            drop = [base - average_precision_score(a, m.predict_proba(v.assign(**{c: v[c].to_numpy()[rng.permutation(len(v))]}))[:, 1], sample_weight=w) for _ in range(times)]
            rows.append((c, np.mean(drop)))
    t = pd.DataFrame(rows, columns=["Column", "Fall"]).groupby("Column").Fall.agg(["mean", "std", "min"]).reset_index()
    t.columns = ["Column", "Fall in average precision", "Spread between the folds", "Smallest fall"]
    return t.sort_values("Fall in average precision", ascending=False, ignore_index=True)


def _chance(m, x: pd.DataFrame) -> np.ndarray:
    """The probability of a hit. A forest adds up its trees in any order, so its last digit differs from run to run and is rounded away. The others are left as they are, since many of theirs are very close to 1."""
    p = m.predict_proba(x)[:, 1]
    return p.round(12) if isinstance(m[-1], RandomForestClassifier) else p


def compete(df: pd.DataFrame, target: str, hit, part: pd.Series, costs: Costs, names=MODELS, without=(), explain: bool = True) -> dict:
    """Trains and validates on the 'train' rows, chooses model and limit there, and then looks at the 'test' rows once."""
    y = (df[target] == hit).to_numpy().astype(int)
    tr, te = (part == "train").to_numpy(), (part == "test").to_numpy()
    if y[tr].sum() < FEWEST or not y[te].any():
        raise ValueError(f"There are {y[tr].sum()} hits in the training rows and {y[te].sum()} in the test. At least {FEWEST} and 1 are needed. Use rules that need no training instead, such as limits, repeated rows and Benford's law.")
    x, kinds, out = inputs(df.drop(columns=list(without)), target)
    xt, yt = x[tr], y[tr]
    cv = folds(df[tr], target, yt)
    valid, limits, scores, kept, rows = {}, {}, {}, {}, []
    single = one_column(xt, kinds, yt)
    if single:
        c, way = single
        name = f"{c} alone"
        mid = xt[c].median()
        valid[name], scores[name] = way * xt[c].fillna(mid).to_numpy(), way * x.loc[te, c].fillna(mid).to_numpy()
    for name in names:
        p, fitted = np.zeros(len(yt)), []
        for a, b in cv:
            m = model(name, kinds, len(a)).fit(xt.iloc[a], yt[a])
            p[b] = _chance(m, xt.iloc[b])
            fitted.append((m, b))
        valid[name], kept[name] = p, fitted
        scores[name] = _chance(model(name, kinds, len(yt)).fit(xt, yt), x[te])
        log.info("%s: average precision %.3f in the validation", name, average_precision_score(yt, p))
    curves = {n: curve(yt, p, costs) for n, p in valid.items()}
    for n, t in curves.items():
        b = best(t)
        limits[n] = b.Limit
        rows.append({"Model": n, "Average precision (validation)": average_precision_score(yt, valid[n]), "Cost (validation)": b.Cost, "Limit": b.Limit,
                     "Average precision": average_precision_score(y[te], scores[n]), **at(y[te], scores[n], b.Limit, costs)})
    t = pd.DataFrame(rows).sort_values("Cost (validation)", ignore_index=True, kind="stable")
    chosen = next(n for n in t.Model if n in names)
    s = spread(y[te], scores, limits, costs)
    for what in ("Average precision", "Recall", "Cost"):
        q = s.groupby("Model")[what].quantile([0.025, 0.975]).unstack()
        t[f"{what} from"], t[f"{what} to"] = t.Model.map(q[0.025]), t.Model.map(q[0.975])
    nothing = float(costs.total((y[te] == 0).sum(), 0, y[te].sum(), 0))
    return {"table": t, "chosen": chosen, "curves": curves, "limits": limits, "scores": scores, "y": y[te], "draws": s, "nothing": nothing, "left out": out, "columns": list(x), "single": f"{single[0]} alone" if single else None,
            "train": (int(tr.sum()), int(yt.sum())), "test": (int(te.sum()), int(y[te].sum())), "importance": importance(kept[chosen], xt, yt) if explain else None}


def difference(r: dict, a: str, b: str, what: str = "Average precision") -> tuple[float, float, float]:
    """(a minus b, and the interval) on the same draws of the test rows."""
    d = r["draws"].pivot(index="Draw", columns="Model", values=what)
    t = r["table"].set_index("Model")[what]
    lo, hi = (d[a] - d[b]).quantile([0.025, 0.975])
    return float(t[a] - t[b]), float(lo), float(hi)


# ---- Report -----------------------------------------------------------------------
def _money(v: float) -> str:
    return f"{v:,.0f}"


def _pct(v: float) -> str:
    return "–" if pd.isna(v) else f"{v:.0%}"


def findings(runs: dict, costs: Costs) -> dict[str, list[str]]:
    first = next(iter(runs))
    r = runs[first]
    t = r["table"].set_index("Model")
    c = t.loc[r["chosen"]]
    saved = r["nothing"] - c.Cost
    lo, hi = r["nothing"] - c["Cost to"], r["nothing"] - c["Cost from"]
    money = [f"**{r['chosen']} had the lowest cost in the validation, and costs {_money(c.Cost)} on the test.** No alarms at all would cost {_money(r['nothing'])}, so it {'saves' if saved >= 0 else 'loses'} {_money(abs(saved))} (95% interval {_money(lo)} to {_money(hi)}).",
             f"It finds {c.TP:.0f} of {c.TP + c.FN:.0f} hits ({_pct(c.Recall)}, interval {_pct(c['Recall from'])} to {_pct(c['Recall to'])}) and gives {c.FP:.0f} false alarms, so {_pct(c.Precision)} of the alarms are right.",
             f"The costs are illustrations: {costs.fp:g} for a false alarm, {costs.fn:g} for a missed hit, {costs.tp:g} for a hit that is found. Change them with --fp, --fn and --tp."]
    if r["single"] and r["chosen"] != r["single"]:
        d, a, b = difference(r, r["chosen"], r["single"])
        money.append(f"Average precision is {c['Average precision']:.3f}, against {t.loc[r['single'], 'Average precision']:.3f} for {r['single']}. The difference is {d:+.3f} (interval {a:+.3f} to {b:+.3f})" + (", so the model adds something." if a > 0 else ", so it is not clear that the model adds anything."))
    models = []
    for n in t.index:
        if n in (r["chosen"], r["single"]):
            continue
        d, a, b = difference(r, r["chosen"], n, "Cost")
        models.append(f"{r['chosen']} costs {_money(abs(d))} {'less' if d < 0 else 'more'} than {n} on the test (interval {_money(a)} to {_money(b)})" + (". The difference is clear." if a > 0 or b < 0 else ". This can be chance."))
    limit = [f"The limit {r['limits'][r['chosen']]:.4g} was chosen on the training rows, among every limit that gives a different result. The textbook formula gives {costs.limit():.2%}, but it only holds when the probabilities are calibrated, which has not been checked here."]
    out = {"What does the model give?": money, "Is one model clearly better?": models, "Where is the alarm limit?": limit}
    others = [k for k in runs if k != first]
    if others:
        out["Does it hold for later rows?"] = [f"{k}: {runs[k]['chosen']} finds {u.TP:.0f} of {u.TP + u.FN:.0f} hits with {u.FP:.0f} false alarms. Average precision {u['Average precision']:.3f} (interval {u['Average precision from']:.3f} to {u['Average precision to']:.3f}), cost {_money(u.Cost)} against {_money(runs[k]['nothing'])} without alarms."
                                               for k in others for u in [runs[k]["table"].set_index("Model").loc[runs[k]["chosen"]]]]
    if r["importance"] is not None:
        top = r["importance"].head(5)
        none = int((r["importance"]["Smallest fall"] <= 0).sum())
        out["Which columns does it need?"] = [f"Average precision falls most when these are shuffled: {', '.join(f'{a} ({b:.3f})' for a, b in zip(top.Column, top['Fall in average precision']))}.",
                                              f"{none} of {len(r['importance'])} columns gave no fall in at least one fold, so their use is uncertain. This is what the model uses, not what causes the outcome."]
    if r["left out"]:
        out["What was left out?"] = [f"{a}: {b}." for a, b in r["left out"]]
    return out


def draw(r: dict, costs: Costs, out: Path) -> list[tuple[Path, str]]:
    import matplotlib.pyplot as plt
    ft.apply_ft_theme()
    made, t = [], r["table"].set_index("Model")
    c = t.loc[r["chosen"]]
    fig, ax = plt.subplots(figsize=(9, 4))
    names = ["No alarms", *t.index]
    cost = [r["nothing"], *t.Cost]
    at_ = np.arange(len(names))[::-1]
    ax.barh(at_, cost, color=[ft.REFERENCE, *[ft.TEAL if n == r["chosen"] else "#c9d3d3" for n in t.index]], height=0.6)
    ax.errorbar(t.Cost, at_[1:], xerr=[(t.Cost - t["Cost from"]).clip(lower=0), (t["Cost to"] - t.Cost).clip(lower=0)], fmt="none", ecolor=ft.INK, elinewidth=1, capsize=3)
    for i, v, end in zip(at_, cost, [r["nothing"], *t["Cost to"]]):
        ax.annotate(_money(v), (max(v, end), i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10)
    ax.set_yticks(at_, names)
    ax.set_xlim(0, max(max(cost), t["Cost to"].max()) * 1.12)
    ax.set_xlabel("Cost on the test rows")
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ft.style_axes(ax, f"{r['chosen']} costs {_money(c.Cost)}, no alarms cost {_money(r['nothing'])}", "Each model at the limit chosen on the training rows. The lines are 95% intervals")
    made.append((eda._save(fig, out, "cost"), "What the mistakes of each model cost, with the same prices."))
    k = r["curves"][r["chosen"]]
    k = k[(k.Alarms > 0) & (k.Alarms <= max(40 * best(k).Alarms, 50))]
    b = best(r["curves"][r["chosen"]])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(k.Alarms, k.Cost, color=ft.TEAL, lw=2)
    ax.axhline(costs.total(b.TN + b.FP, 0, b.TP + b.FN, 0), color=ft.INK, ls="--", lw=1)
    ax.plot(b.Alarms, b.Cost, "o", color=ft.NEGATIVE, ms=9)
    ax.annotate(f"{int(b.Alarms):,} alarms, {_money(b.Cost)}", (b.Alarms, b.Cost), xytext=(10, -14), textcoords="offset points", fontsize=10)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Number of alarms (logarithmic scale)")
    ax.set_ylabel("Cost")
    ft.style_axes(ax, "The cost falls with more alarms, and then rises", "Validation on the training rows. The dashed line is no alarms at all")
    made.append((eda._save(fig, out, "limit"), "How the limit was chosen. To the left hits are missed, to the right the false alarms cost more than they save."))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for n, colour in zip([n for n in t.index if n != r["chosen"]] + [r["chosen"]], ["#8fb3b3", "#b9a98c", "#9aa5b1", "#c9c9c9"][:len(t) - 1] + [ft.TEAL]):
        p, q, _ = precision_recall_curve(r["y"], r["scores"][n])
        ax.plot(q, p, color=colour, lw=2.4 if n == r["chosen"] else 1.5, label=f"{n} ({t.loc[n, 'Average precision']:.3f})", drawstyle="steps-post")
    if c.TP + c.FP:
        ax.plot(c.Recall, c.Precision, "o", color=ft.NEGATIVE, ms=9, label="The chosen limit")
    ax.set_xlabel("Share of the hits that are found (recall)")
    ax.set_ylabel("Share of the alarms that are right (precision)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ft.style_axes(ax, "How many false alarms each hit costs", "Test rows. In brackets: average precision")
    made.append((eda._save(fig, out, "precision_recall"), "The further up and to the right, the better."))
    if r["importance"] is not None:
        s = r["importance"].head(15)
        fig, ax = plt.subplots(figsize=(8, 0.34 * len(s) + 1.6))
        i = np.arange(len(s))[::-1]
        ax.barh(i, s["Fall in average precision"], xerr=s["Spread between the folds"].fillna(0), color=ft.TEAL, height=0.6, error_kw={"elinewidth": 1, "ecolor": ft.INK})
        ax.set_yticks(i, s.Column)
        ax.set_xlabel("Fall in average precision when the column is shuffled")
        ft.style_axes(ax, f"{s.Column[0]} is needed most", "Measured on rows the model has not seen. The lines show the spread between the folds")
        made.append((eda._save(fig, out, "importance"), "What the model would miss. Small values can be chance."))
    return made


CSS = ("body{font:16px/1.55 system-ui,sans-serif;max-width:980px;margin:40px auto;padding:0 20px;color:#222}h1{font-size:30px}h2{margin-top:40px;font-size:21px}h3{margin:22px 0 0;font-size:16px}.m{color:#5f6368;font-size:14px;overflow-wrap:anywhere}"
       "img{max-width:100%}figure{margin:24px 0}figcaption{color:#5f6368;font-size:14px}.t{overflow-x:auto}table{border-collapse:collapse;font-size:13px}td,th{padding:5px 10px;text-align:right;border-bottom:1px solid #e3e8e8;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}li{margin:8px 0}")


def shown(t: pd.DataFrame) -> pd.DataFrame:
    """The table as it is read by people."""
    return pd.DataFrame({"Model": t.Model, "Average precision": [f"{a:.3f} ({b:.3f}–{c:.3f})" for a, b, c in zip(t["Average precision"], t["Average precision from"], t["Average precision to"])], "In the validation": t["Average precision (validation)"].map("{:.3f}".format),
                         "Limit": t.Limit.map("{:.4g}".format), "Found": t.TP, "Missed": t.FN, "False alarms": t.FP, "Recall": t.Recall.map(_pct), "Precision": t.Precision.map(_pct), "Cost": t.Cost.map(_money)})


def report(out: Path, source: str, target: str, hit, runs: dict, costs: Costs, pictures: list) -> Path:
    body = [f"<h1>Baseline models for {escape(source)}</h1><p class=m>Outcome: {escape(str(target))} = {escape(str(hit))} (called hits below). The models and the alarm limit are chosen on the training rows. The results are from test rows that were not used before.</p>"]
    body += [f"<h3>{escape(q)}</h3><ul>{''.join(f'<li>{eda._bold(t)}</li>' for t in texts)}</ul>" for q, texts in findings(runs, costs).items() if texts]
    body.append("<h2>Charts</h2>")
    body += [f'<figure><img alt="{escape(text)}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"><figcaption>{escape(text)}</figcaption></figure>' for p, text in pictures]
    for name, r in runs.items():
        body.append(f"<h2>{escape(name)}</h2><p class=m>{r['train'][0]:,} rows with {r['train'][1]:,} hits for training, {r['test'][0]:,} rows with {r['test'][1]:,} hits for the test. Sorted by the cost in the validation. In brackets: 95% interval.</p><div class=t>{shown(r['table']).to_html(index=False, border=0)}</div>")
    f = out / "report.html"
    f.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Baseline models for {escape(source)}</title><style>{CSS}</style></head><body>{"".join(body)}</body></html>', encoding="utf-8")
    return f


def run(source: str | Path, out: str | Path, target: str | None = None, costs: Costs = Costs(), names=MODELS) -> dict:
    """Does all of it and writes the report, the tables and the charts to `out`. Returns the results for each split."""
    source, out = Path(source), Path(out)
    df = load(source)
    r = eda.roles(df, target)
    told = given_away(df, r.target)
    if told:
        raise ValueError(f"{r.target} follows {told} exactly, so there is nothing to predict. It looks like a status and not an outcome. Name another column with --target.")
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].nunique() > 10]
    clock = r.time or (dates[0] if dates else None)
    log.info("%s: %s rows. Outcome %s = %s, time %s", source.name, f"{len(df):,}", r.target, r.hit, clock)
    runs = {"Random test rows": compete(df, r.target, r.hit, eda.split(df, r), costs, names)}
    if clock:
        later = pd.Series(np.where(df[clock] > df[clock].quantile(1 - eda.TEST_SHARE), "test", "train"), index=df.index)
        best_one = (runs["Random test rows"]["chosen"],)
        for name, without, which in (("The last part of the period as the test", (), names), (f"The same, without {clock}", (clock,), best_one)):
            try:
                if not without or clock == r.time:
                    runs[name] = compete(df, r.target, r.hit, later, costs, which, without, explain=False)
            except ValueError as e:
                log.warning("%s: %s", name, e)
    out.mkdir(parents=True, exist_ok=True)
    first = runs["Random test rows"]
    pictures = draw(first, costs, out)
    pd.concat([x["table"].assign(Split=n) for n, x in runs.items()]).to_csv(out / "models.csv", index=False, encoding="utf-8-sig")
    first["importance"].to_csv(out / "importance.csv", index=False, encoding="utf-8-sig")
    first["curves"][first["chosen"]].to_csv(out / "limits.csv", index=False, encoding="utf-8-sig")
    (out / "summary.json").write_text(json.dumps({"source": source.name, "target": str(r.target), "hit": str(r.hit), "chosen": first["chosen"], "costs": asdict(costs), "seed": SEED, "no alarms": first["nothing"],
                                                  "models": first["table"].to_dict("records")}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("Written to %s", report(out, source.name, r.target, r.hit, runs, costs, pictures))
    return runs


def main(given: list | None = None) -> int:
    p = argparse.ArgumentParser(description="Baseline models for a rare outcome, judged by cost.")
    p.add_argument("source", nargs="?", default=ROOT / "data" / "creditcard.csv")
    p.add_argument("--out", default=ROOT / "reports" / "baseline")
    p.add_argument("--target", help="the outcome, when it is not the rarest column with two values")
    for name, text in (("fp", "a false alarm"), ("fn", "a missed hit"), ("tp", "a hit that is found"), ("tn", "a row that is rightly left alone")):
        p.add_argument(f"--{name}", type=float, default=getattr(Costs, name), help=f"cost of {text}")
    a = p.parse_args(given)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run(a.source, a.out, a.target, Costs(a.fp, a.fn, a.tp, a.tn))
    except (OSError, ValueError) as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    matplotlib.use("Agg")
    sys.exit(main())
