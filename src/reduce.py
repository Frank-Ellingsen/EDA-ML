"""Fewer columns for a model: rank them by what they say about the target, keep the strongest, or merge them with PCA.
The steps learn from the training rows only and are saved with the model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

from src.infer import is_identifier
from src.model_pipeline import MAX_CATEGORIES, build_schema, coerce_frame

ALL, STRONGEST, COMPONENTS = "Use all the columns", "Keep the strongest columns", "Merge the columns with PCA"
WAYS = (ALL, STRONGEST, COMPONENTS)
ROWS = 3000            # enough to rank columns, and quick
ALIKE = 0.9            # correlation where two columns say nearly the same


def _twins(codes: pd.DataFrame, y: np.ndarray, discrete: list) -> dict:
    """Number column -> (the column it repeats, their correlation). The one that follows the target best is kept."""
    numbers = codes.loc[:, ~np.array(discrete)]
    if numbers.shape[1] < 2:
        return {}
    near = numbers.corr("spearman").abs().fillna(0)
    link = numbers.corrwith(pd.Series(y, index=codes.index), method="spearman").abs().fillna(0).sort_values(ascending=False, kind="stable")
    kept, out = [], {}
    for c in link.index:
        twin = next((k for k in kept if near.loc[c, k] >= ALIKE), None)
        if twin is None:
            kept.append(c)
        else:
            out[c] = (twin, float(near.loc[c, twin]))
    return out


def strength(codes: pd.DataFrame, y, discrete: list, classification: bool, folds: int = 3, repeats: int = 3) -> tuple[pd.Series, pd.Series, dict]:
    """How much worse a random forest predicts rows it has not seen when one column is shuffled. That also finds columns that only
    help together with others, and curved relations. Returns the loss, the part of it that can be chance, and the twins."""
    codes = codes.reset_index(drop=True)
    y = pd.factorize(pd.Series(y).astype(str))[0] if classification else np.asarray(y, float)
    if len(codes) > ROWS:
        pick = np.random.default_rng(42).choice(len(codes), ROWS, replace=False)
        codes, y = codes.iloc[pick].reset_index(drop=True), y[pick]
    twins = _twins(codes, y, discrete)
    X = codes.drop(columns=list(twins))
    forest = (RandomForestClassifier(60, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=2) if classification
              else RandomForestRegressor(60, min_samples_leaf=3, random_state=42, n_jobs=2))
    loss = []
    for train, test in KFold(folds, shuffle=True, random_state=42).split(X):
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            continue
        forest.fit(X.iloc[train], y[train])
        loss.append(permutation_importance(forest, X.iloc[test], y[test], n_repeats=repeats, random_state=42,
                                           scoring="balanced_accuracy" if classification else "r2").importances)
    if not loss:
        return pd.Series(0.0, index=codes.columns), pd.Series(np.inf, index=codes.columns), twins
    loss = np.hstack(loss)
    score = pd.Series(loss.mean(axis=1), index=X.columns)
    limit = pd.Series(2 * loss.std(axis=1, ddof=1) / np.sqrt(len(loss[0]) / 2), index=X.columns).clip(lower=0.002)
    return score.reindex(codes.columns, fill_value=0.0), limit.reindex(codes.columns, fill_value=np.inf), twins


def _origins(encoded: list, schema: dict) -> dict:
    """Encoded column -> the column it was made from. “colour_red” comes from colour."""
    category = sorted((c for c, i in schema.items() if i["kind"] == "category"), key=len, reverse=True)
    numeric = {c for c, i in schema.items() if i["kind"] != "category"}
    return {e: e if e in numeric else next((c for c in category if e.startswith(f"{c}_")), e) for e in encoded}


class KeepStrongest(TransformerMixin, BaseEstimator):
    """Keeps the `count` columns that a random forest misses most. All the parts of a category stay or go together."""

    def __init__(self, count: int = 5, classification: bool = True, schema: dict | None = None):
        self.count, self.classification, self.schema = count, classification, schema

    def fit(self, X, y):
        parts = {}
        for e, c in _origins(list(X.columns), self.schema or {}).items():
            parts.setdefault(c, []).append(e)
        single = {c: (self.schema or {}).get(c, {}).get("kind") != "category" for c in parts}
        codes = pd.DataFrame({c: X[e[0]].to_numpy() if single[c] else X[e].to_numpy().argmax(axis=1) for c, e in parts.items()})
        score, _, twins = strength(codes, y, [not single[c] for c in parts], self.classification, repeats=2)
        score[list(twins)] = score.min() - 1            # a repetition is only used when there is nothing else left
        self.scores_ = score.sort_values(ascending=False, kind="stable")
        self.kept_ = list(self.scores_.index[:max(1, self.count)])
        self.columns_ = [e for c in parts if c in self.kept_ for e in parts[c]]
        return self

    def transform(self, X):
        return X[self.columns_]


class Components(TransformerMixin, BaseEstimator):
    """PCA that keeps the given share of the variation. The new columns are called PC1, PC2 …"""

    def __init__(self, share: float = 0.9):
        self.share = share

    def fit(self, X, y=None):
        self.pca_ = PCA(self.share if self.share < 1 else None, svd_solver="full").fit(X)
        self.columns_ = [f"PC{i + 1}" for i in range(self.pca_.n_components_)]
        return self

    def transform(self, X):
        return pd.DataFrame(self.pca_.transform(X), columns=self.columns_, index=X.index)


def step(reduce: dict | None, classification: bool, schema: dict):
    """The step to put between preparation and model, or None. `reduce` = {"way": one of WAYS, "count": n, "share": 0–1}."""
    way = (reduce or {}).get("way", ALL)
    if way == STRONGEST:
        return KeepStrongest(int(reduce.get("count", 5)), classification, schema)
    return Components(float(reduce.get("share", 0.9))) if way == COMPONENTS else None


def in_words(fitted, before: int) -> str:
    """What the step did, for the page and the audit trail."""
    if isinstance(fitted, KeepStrongest):
        return f"Kept {len(fitted.kept_)} of {len(fitted.scores_)} columns: {', '.join(fitted.kept_)}"
    return f"Merged {before} prepared columns into {len(fitted.columns_)} components with {fitted.pca_.explained_variance_ratio_.sum():.0%} of the variation"


# -----------------------------------------------------------------------------
# The ranking shown to the user
# -----------------------------------------------------------------------------
def rank(X: pd.DataFrame, y: pd.Series, classification: bool) -> pd.DataFrame:
    """One row per column, strongest first: Strength (100 = the strongest), Keep, Why. Use training rows only."""
    y = y.dropna()
    X = X.loc[y.index]
    if len(X) > ROWS:
        X = X.sample(ROWS, random_state=42)
        y = y.loc[X.index]
    left_out = {}
    for c in X.columns:
        n, text = X[c].nunique(), not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_datetime64_any_dtype(X[c])
        if n < 2:
            left_out[c] = "Has the same value in every row." if n else "Is empty."
        elif is_identifier(X[c], X):
            left_out[c] = "Identifies the row, so the model would learn it by heart."
        elif text and n > MAX_CATEGORIES and n > 0.5 * len(X):
            left_out[c] = "Free text: nearly every value is different."
    use = [c for c in X.columns if c not in left_out]
    rows = []
    if use:
        schema = build_schema(X[use])
        raw = coerce_frame(X[use], schema)
        discrete = [schema[str(c)]["kind"] == "category" for c in use]
        codes = pd.DataFrame({c: pd.factorize(raw[str(c)])[0] + 1 if d else raw[str(c)].fillna(raw[str(c)].median()) for c, d in zip(use, discrete)}, index=raw.index)
        score, limit, twins = strength(codes.astype(float), y, discrete, classification)
        for c in score.sort_values(ascending=False, kind="stable").index:
            if c in twins:
                keep, why = False, f"Says nearly the same as {twins[c][0]} (correlation {twins[c][1]:.2f}), which follows the target better."
            elif score[c] <= limit[c]:
                keep, why = False, "Predictions are no worse without it than by chance."
            else:
                keep, why = True, f"New rows are predicted {'clearly' if score[c] >= 0.05 * score.max() else 'slightly'} worse without it."
            rows.append({"Column": c, "Strength": round(100 * score[c] / score.max()) if score[c] > limit[c] else 0, "Keep": keep, "Why": why})
    rows += [{"Column": c, "Strength": 0, "Keep": False, "Why": why} for c, why in left_out.items()]
    return pd.DataFrame(rows, columns=["Column", "Strength", "Keep", "Why"])


def components_needed(ratio) -> dict:
    """Share of the variation -> how many components it takes."""
    total = np.cumsum(ratio)
    return {s: int(np.searchsorted(total, s - 1e-9) + 1) for s in (0.8, 0.9, 0.95)}
