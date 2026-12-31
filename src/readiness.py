"""Control before training: is this table ready for a model? Everything is judged from the values, not from the names."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.infer import is_identifier, is_text
from src.model_pipeline import MAX_CATEGORIES, build_schema, coerce_frame

OK, WATCH, BAD = "✅ OK", "⚠️ Look at", "❌ Fix first"
ROWS = 3000
MAX_CLASSES = 50


@dataclass
class Finding:
    check: str
    status: str
    measured: str
    meaning: str
    leave_out: list = field(default_factory=list)      # columns that should not be features
    together: str | None = None                        # column whose rows should stay on the same side of the split


def _names(columns, most: int = 4) -> str:
    columns = [str(c) for c in columns]
    return ", ".join(columns[:most]) + (f" and {len(columns) - most} more" if len(columns) > most else "")


def _rows(y, features, X, classification) -> list:
    n = len(y)
    width = sum(min(X[c].nunique(), MAX_CATEGORIES) if is_text(X[c]) else 1 for c in features)
    per = n / max(1, width)
    return [Finding("Enough rows", BAD if n < 30 else WATCH if n < 200 else OK, f"{n:,} rows with an answer",
                    "Under 30 the test says nothing. Under 200 the result depends a lot on which rows end up in the test."),
            Finding("Rows per column", BAD if per < 2 else WATCH if per < 10 else OK, f"{per:,.0f} rows per prepared column ({width})",
                    "With few rows per column the model learns noise. Categories count once per value. Choose fewer columns, or merge them with PCA.")]


def _target(y: pd.Series, missing: int, classification: bool) -> list:
    out, name = [], "Target"
    if missing:
        out.append(Finding("Rows without an answer", OK if missing < 0.2 * (missing + len(y)) else WATCH, f"{missing:,} rows",
                           "They are left out of the training. If many answers are missing, check that they are not missing for a reason."))
    n = y.nunique()
    if not classification:
        skew = float(y.skew()) if n > 2 else 0.0
        status = BAD if n < 2 else WATCH if n <= 10 or abs(skew) > 2 else OK
        out.append(Finding(name, status, f"{n:,} different values, skewness {skew:+.1f}",
                           "The target never changes, so there is nothing to learn." if n < 2 else
                           "Few different values. Classification may fit better." if n <= 10 else
                           "A few very large values decide most of the error. Random forest or the log of the target often helps." if abs(skew) > 2 else
                           "The values are spread well enough for regression."))
        return out
    if n < 2 or n > MAX_CLASSES:
        out.append(Finding(name, BAD, f"{n:,} different values", "Classification needs at least two classes." if n < 2 else
                           f"Classification takes at most {MAX_CLASSES} classes. Use regression for numbers that measure something."))
        return out
    count = y.value_counts()
    rare, share = int(count.iloc[-1]), count.iloc[-1] / len(y)
    out.append(Finding("Balance between the classes", BAD if rare < 2 else WATCH if rare < 10 or share < 0.4 / n else OK,
                       f"“{count.index[-1]}” has {rare:,} rows ({share:.1%})",
                       "Too few to be in both training and test." if rare < 2 else
                       "The model can look good without finding the rare class. Judge it on recall and F1, and give rare classes more weight."
                       if rare < 10 or share < 0.4 / n else "Every class has enough rows."))
    return out


def _useless(X: pd.DataFrame) -> list:
    out = []
    empty = [c for c in X if X[c].nunique() < 2]
    ids = [c for c in X if c not in empty and is_identifier(X[c], X)]
    wide = [c for c in X if c not in empty + ids and is_text(X[c]) and X[c].nunique() > MAX_CATEGORIES]
    text = [c for c in wide if X[c].nunique() > 0.5 * X[c].notna().sum()]
    out.append(Finding("Columns that vary", WATCH if empty else OK, _names(empty) or "All of them", "A column with one value, or none, teaches the model nothing.", empty))
    out.append(Finding("No row numbers or IDs", WATCH if ids else OK, _names(ids) or "None found", "The model learns an ID by heart, and it means nothing for new rows.", ids))
    if wide:
        out.append(Finding("Categories with many values", WATCH, _names(f"{c} ({X[c].nunique():,})" for c in wide),
                           f"Only the {MAX_CATEGORIES} most common values are kept apart. Leave out free text, or group rare categories under Data quality.", text))
    share = X.isna().mean()
    gone = [c for c in X if share[c] > 0.5 and c not in empty]
    out.append(Finding("Missing values", WATCH if gone or share.max() > 0.2 else OK, f"{share[share > 0].count()} columns, at most {share.max():.0%}",
                       "Gaps are filled with the median, or marked as missing, learned from the training rows. Over half missing is mostly guesswork.", gone))
    return out


def _leaks(X: pd.DataFrame, y: pd.Series, classification: bool) -> list:
    """Columns that give the answer away: alone, or added together."""
    if len(y) < 50 or y.nunique() < 2 or not len(X.columns):
        return []
    schema = build_schema(X)
    raw = coerce_frame(X, schema)
    codes = pd.DataFrame({c: pd.factorize(raw[c])[0] if i["kind"] == "category" else raw[c].fillna(raw[c].median()) for c, i in schema.items()}, index=X.index).fillna(0).astype(float)
    if classification:
        target = pd.Series(pd.factorize(y.astype(str))[0])
        target = target.where(target.map(target.value_counts()) >= 5)       # classes too small to be tested on
        codes, target = codes[target.notna().to_numpy()], target.dropna().astype(int)
        if target.nunique() < 2:
            return []
        tree, judge, limit = DecisionTreeClassifier(min_samples_leaf=2, class_weight="balanced", random_state=42), balanced_accuracy_score, 0.985
    else:
        target, tree, judge, limit = y.astype(float), DecisionTreeRegressor(min_samples_leaf=3, random_state=42), r2_score, 0.99
    give, target = {}, target.to_numpy()
    for c in codes:
        order = np.random.default_rng(42).permutation(len(codes))      # sorted files would give folds without all values
        said = cross_val_predict(tree, codes[[c]].to_numpy()[order], target[order], cv=3)
        score = judge(target[order], said)
        if not classification and codes[c].nunique() > 1:          # a tree follows a straight line only in steps
            score = max(score, np.corrcoef(codes[c], target)[0, 1] ** 2)
        if score >= limit:
            give[c] = score
    out = [Finding("No column gives the answer away", BAD if give else OK, _names(give) or "None found",
                   "Alone it predicts the target almost perfectly. It is probably calculated from the target or known only afterwards, so the model fails in real use.",
                   [c for c in X if str(c) in give])]
    numeric = [c for c, i in schema.items() if i["kind"] == "numeric" and c not in give]
    if not classification and len(numeric) > 1:
        fit = LinearRegression().fit(codes[numeric], target)
        if fit.score(codes[numeric], target) > 0.99999:
            size = np.abs(fit.coef_) * codes[numeric].std().to_numpy()
            parts = [c for c, v in zip(numeric, size) if v > 1e-6 * size.max()]
            out.append(Finding("The target is not a sum of the columns", BAD, _names(parts),
                               "Together these columns give the target exactly, as in a total and its parts. Then there is nothing to predict."))
    return out


def _overlap(X: pd.DataFrame, y: pd.Series, classification: bool) -> list:
    numbers = X.select_dtypes("number").astype(float)
    numbers = numbers.loc[:, numbers.nunique() > 1]
    if numbers.shape[1] < 2:
        return []
    target = pd.Series(pd.factorize(y.astype(str))[0] if classification else y.astype(float), index=y.index)
    near, link = numbers.corr().abs(), numbers.corrwith(target).abs().fillna(0)
    out, pairs = [], []
    for i, a in enumerate(near.columns):
        for b in near.columns[i + 1:]:
            if near.loc[a, b] > 0.95 and a not in out and b not in out:
                pairs.append(f"{a} and {b} ({near.loc[a, b]:.2f})")
                out.append(b if link[a] >= link[b] else a)
    return [Finding("Columns that differ", WATCH if pairs else OK, _names(pairs, 3) or "No pair above 0.95",
                    "Two columns that follow each other make coefficients unstable and split the importance. One is enough; trees cope better.", out)]


def _split(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, target, group, classification) -> list:
    out = []
    same = float(pd.concat([X, y.rename("\0y")], axis=1).duplicated(keep=False).mean()) if len(X.columns) else 0.0
    out.append(Finding("No repeated rows", WATCH if same > 0.05 and any(X[c].nunique() > 20 for c in X) else OK, f"{same:.0%} of the rows have a twin",
                       "The same row can end up in both training and test, and then the test is too kind."))
    if group is None:
        who = [c for c in df.columns if c != target and df[c].duplicated().any() and is_identifier(df[c], df)]
        if who:
            out.append(Finding("Rows that belong together", WATCH, f"{who[0]} is repeated",
                               "Several rows come from the same one. Keep them on the same side of the split, or the model recognises them in the test.", together=who[0]))
    for c in df.columns[[pd.api.types.is_datetime64_any_dtype(t) for t in df.dtypes]]:
        when = df.loc[y.index, c].dropna().sort_values(kind="stable")
        if when.nunique() < 20 or c == target:
            continue
        values = y.loc[when.index]
        values = pd.Series(pd.factorize(values.astype(str))[0] if classification else values.astype(float).to_numpy())
        follow = values.groupby(when.to_numpy()).mean().autocorr(1) if values.nunique() > 1 else 0
        if follow > 0.5:
            out.append(Finding("Order in time", WATCH, f"The target follows itself along {c} ({follow:.2f})",
                               "A random split lets the model see the future. Use Forecasting to predict ahead, or read the test result as too kind."))
            break
    return out


def _extremes(X: pd.DataFrame) -> list:
    numbers = X.select_dtypes("number").astype(float)
    skew = numbers.loc[:, numbers.nunique() > 10].skew().abs()
    odd = list(skew[skew > 3].sort_values(ascending=False).index)
    return [Finding("Extreme values", WATCH if odd else OK, _names(odd) or "No column is strongly skewed",
                    "A few very large values pull linear models, KNN and PCA. Take the log under Explore data, or use a tree model.")]


def check(df: pd.DataFrame, target, features: list, classification: bool, group=None, made_from=()) -> list:
    """All the findings, the serious ones first. `made_from`: the columns the target was made from, when it is a group found by the app. Leaks and overlap are measured on at most 3,000 random rows."""
    y = df[target].dropna()
    features = [c for c in features if c not in (target, group)]
    X = df.loc[y.index, features]
    out = _rows(y, features, X, classification) + _target(y, int(df[target].isna().sum()), classification)
    if features and len(y):
        some = y.sample(ROWS, random_state=42) if len(y) > ROWS else y
        useless = _useless(X)
        dull = {c for f in useless for c in f.leave_out}
        test = X.loc[some.index, [c for c in features if c not in dull]]
        own = [c for c in features if c in made_from]
        if own:
            out.append(Finding("The groups are not predicted from themselves", WATCH, _names(own), "The groups were made from these columns, so a high score is no surprise. Fine for explaining the groups or sorting new rows. "
                               "Use other columns to learn something new about them."))
        out += _leaks(test.drop(columns=[c for c in own if c in test]), some, classification) + useless + _overlap(test, some, classification) + _split(df, X, y, target, group, classification) + _extremes(X)
    return sorted(out, key=lambda f: (BAD, WATCH, OK).index(f.status))


def leave_out(found: list, features: list) -> list:
    """The columns the findings advise against, in the order they were chosen. Never all of them."""
    out = {c for f in found for c in f.leave_out}
    out = [c for c in features if c in out]
    return out if len(out) < len(features) else []
