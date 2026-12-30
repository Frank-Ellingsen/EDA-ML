"""
Competition workflow: train.csv with the answer, test.csv without it, and a submission file with one row per test row.
Roles are read by comparing the files, so it works for any competition with tables.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.infer import is_identifier
from src.model_pipeline import build_preprocessor, build_schema, coerce_frame, suggest_features

rmse = lambda a, p: float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(p, float)) ** 2)))


def _rmsle(a, p):
    return rmse(np.log1p(a), np.log1p(np.clip(p, 0, None)))


# name -> (score function, higher is better, needs probabilities)
REGRESSION = {"RMSE": (rmse, False, False), "RMSLE": (_rmsle, False, False), "MAE": (mean_absolute_error, False, False),
              "R²": (r2_score, True, False)}
CLASSES = {"Accuracy": (accuracy_score, True, False), "F1 (macro)": (lambda a, p: f1_score(a, p, average="macro"), True, False),
           "ROC-AUC": (None, True, True), "Log loss": (None, False, True)}
MODELS = {"Simple (linear)": (lambda: LogisticRegression(max_iter=1000), lambda: Ridge()),
          "Random Forest": (lambda: RandomForestClassifier(300, min_samples_leaf=2, random_state=42, n_jobs=2),
                            lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=42, n_jobs=2)),
          "Gradient Boosting": (lambda: HistGradientBoostingClassifier(learning_rate=0.06, early_stopping=True, max_iter=400, random_state=42),
                                lambda: HistGradientBoostingRegressor(learning_rate=0.06, early_stopping=True, max_iter=400, random_state=42))}
BLEND = "Average of the models"


def roles(train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame | None = None) -> dict:
    """target = in train but not in test. id = in every file and different on each test row. Empty when unclear."""
    only_train = [c for c in train.columns if c not in test.columns]
    if sample is not None:
        only_train = [c for c in only_train if c in sample.columns] or only_train
    ids = [c for c in (sample.columns if sample is not None else test.columns) if c in test.columns and test[c].is_unique]
    ids = [c for c in ids if sample is not None or is_identifier(test[c], test)]
    return {"target": only_train[0] if only_train else None, "options": only_train, "id": ids[0] if ids else None}


def is_classes(y: pd.Series) -> bool:
    """Text and few whole values are classes. Many or fractional values are amounts."""
    v = y.dropna()
    if not pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v):
        return True
    return v.nunique() <= 15 and bool((v % 1 == 0).all()) and v.nunique() < 0.2 * len(v)


def shift(train: pd.DataFrame, test: pd.DataFrame, features: list) -> pd.DataFrame:
    """Columns where test looks different from train, so the validation score may not hold there."""
    rows = []
    for c in features:
        a, b = train[c], test[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            sd = a.std()
            gap = abs(a.mean() - b.mean()) / sd if sd else 0.0
            if gap > 0.25:
                rows.append((c, f"The mean has moved {gap:.1f} standard deviations"))
        elif not pd.api.types.is_numeric_dtype(a):
            new = ~b.dropna().astype(str).isin(a.dropna().astype(str).unique())
            if new.mean() > 0.05:
                rows.append((c, f"{new.mean():.0%} of test has values that do not exist in train"))
        if b.isna().mean() - a.isna().mean() > 0.1:
            rows.append((c, f"Missing more often in test: {b.isna().mean():.0%} vs {a.isna().mean():.0%}"))
    return pd.DataFrame(rows, columns=["Column", "Difference"])


def _score(metric: str, y, out, labels) -> float:
    if metric == "ROC-AUC":
        if len(labels) == 2:
            return roc_auc_score(np.asarray(y) == labels[1], out[:, 1])
        return roc_auc_score(y, out, multi_class="ovr", labels=labels)
    if metric == "Log loss":
        return log_loss(y, out, labels=labels)
    if metric in CLASSES:
        return CLASSES[metric][0](np.asarray(y), np.asarray(labels)[out.argmax(axis=1)])
    return REGRESSION[metric][0](y, out)


def compete(train: pd.DataFrame, test: pd.DataFrame, target: str, features: list, metric: str, folds: int = 5,
            models=tuple(MODELS), group: str | None = None, progress=None) -> dict:
    """
    Scores each model by cross-validation and predicts test with the average of the fold models.
    Every validation row is predicted by models that never saw it, so the score is what to expect on the leaderboard.
    Returns table (one row per model, best first), out (test predictions per model), best and labels.
    """
    d = train.dropna(subset=[target])
    classes = metric in CLASSES
    y = d[target]
    if classes and pd.api.types.is_float_dtype(y) and (y % 1 == 0).all():
        y = y.astype("int64")
    labels = sorted(y.unique(), key=lambda v: (str(type(v)), v)) if classes else []
    if classes and y.value_counts().min() < 2:
        raise ValueError("One class has only one row in train and cannot be validated.")
    if classes and len(labels) > 50:
        raise ValueError(f"The target has {len(labels)} classes. Choose a metric for numbers, such as RMSE.")
    log = metric == "RMSLE"
    if log and (y < 0).any():
        raise ValueError("RMSLE requires a target that is not negative.")
    missing = [c for c in features if c not in test]
    if missing or not features:
        raise ValueError(f"Not in test: {', '.join(missing)}" if missing else "Choose at least one feature.")

    schema = build_schema(d[features])
    X, X_test = coerce_frame(d[features], schema), coerce_frame(test[features], schema)
    if group:
        g = d[group].astype(str)
        split = GroupKFold(min(folds, g.nunique())).split(X, y, g)
    elif classes:
        split = StratifiedKFold(max(2, min(folds, int(y.value_counts().min()))), shuffle=True, random_state=42).split(X, y)
    else:
        split = KFold(min(folds, len(X)), shuffle=True, random_state=42).split(X)
    split = list(split)
    width = (len(labels),) if classes else ()
    held = {m: np.zeros((len(X), *width)) for m in models}
    out = {m: np.zeros((len(X_test), *width)) for m in models}
    step = 0
    for tr, va in split:
        prep = build_preprocessor(schema)
        A, B, C = prep.fit_transform(X.iloc[tr]), prep.transform(X.iloc[va]), prep.transform(X_test)
        for m in models:
            est = MODELS[m][0 if classes else 1]()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(A, np.log1p(y.iloc[tr]) if log else y.iloc[tr])
            if classes:
                at = [labels.index(c) for c in est.classes_]
                held[m][np.ix_(va, at)] = est.predict_proba(B)
                out[m][:, at] += est.predict_proba(C) / len(split)
            else:
                back = (lambda v: np.expm1(np.clip(v, None, 700))) if log else (lambda v: v)
                held[m][va] = back(est.predict(B))
                out[m] += back(est.predict(C)) / len(split)
            step += 1
            if progress:
                progress(step / (len(split) * len(models)))
    if len(models) > 1:
        held[BLEND], out[BLEND] = (np.mean([v[m] for m in models], axis=0) for v in (held, out))
    better = (CLASSES | REGRESSION)[metric][1]
    rows = []
    for m, v in held.items():
        per_fold = [_score(metric, y.iloc[va], v[va], labels) for _, va in split if not classes or y.iloc[va].nunique() == len(labels)
                    or metric not in ("ROC-AUC",)]
        rows.append({"Model": m, metric: _score(metric, y, v, labels), "Spread between the folds": float(np.std(per_fold))})
    # The simplest guess: the middle value or the most common class
    if classes:
        share = y.value_counts(normalize=True).reindex(labels).to_numpy()
        guess = np.tile(share, (len(y), 1))
    else:
        guess = np.full(len(y), np.expm1(np.log1p(y).mean()) if log else y.median() if metric == "MAE" else y.mean())
    table = pd.DataFrame(rows).sort_values(metric, ascending=not better, ignore_index=True)
    return {"table": table, "best": table.Model[0], "out": out, "labels": labels, "metric": metric, "higher": better,
            "baseline": _score(metric, y, guess, labels), "folds": len(split), "target": target, "test_index": test.index}


def submission(result: dict, model: str, test: pd.DataFrame, id_col: str | None, sample: pd.DataFrame | None = None,
               as_probability: bool = False) -> pd.DataFrame:
    """The file to upload. Follows the columns and the row order of the sample when there is one."""
    p, labels, target = result["out"][model], result["labels"], result["target"]
    ids = test[id_col].to_numpy() if id_col else np.arange(len(test))
    name = id_col or "Id"
    if labels and as_probability:
        if len(labels) == 2:
            out = pd.DataFrame({name: ids, target: p[:, 1]})
        else:
            out = pd.DataFrame(p, columns=[str(c) for c in labels])
            out.insert(0, name, ids)
    else:
        out = pd.DataFrame({name: ids, target: np.asarray(labels)[p.argmax(axis=1)] if labels else p})
    if sample is not None:
        if id_col in sample and out.columns.difference(sample.columns).empty and set(sample[id_col]) == set(ids):
            out = out.set_index(id_col).loc[sample[id_col]].reset_index()[[c for c in sample.columns if c in out.columns]]
    return out


def problems(sub: pd.DataFrame, sample: pd.DataFrame | None) -> list:
    """What would make the upload fail."""
    out = [f"Empty values in {c}" for c in sub if sub[c].isna().any()]
    if sample is None:
        return out
    if list(sub.columns) != list(sample.columns):
        out.append(f"The columns are {list(sub.columns)}, but the sample file has {list(sample.columns)}")
    if len(sub) != len(sample):
        out.append(f"{len(sub):,} rows, but the sample file has {len(sample):,}")
    elif sub.columns[0] in sample and set(sub.iloc[:, 0]) != set(sample[sub.columns[0]]):
        out.append(f"The values in {sub.columns[0]} are not the same as in the sample file")
    return out


def default_features(train: pd.DataFrame, test: pd.DataFrame, target: str, id_col: str | None) -> list:
    return [c for c in suggest_features(train, target, 200) if c in test.columns and c != id_col]
