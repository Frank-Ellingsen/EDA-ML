"""
Competition workflow: train.csv with the answer, test.csv without it, and a submission file with one row per test row.
Roles are read by comparing the files, so it works for any competition with tables.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, mean_absolute_error, r2_score, roc_auc_score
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
           "ROC-AUC": (None, True, True), "Average precision": (None, True, True), "Log loss": (None, False, True)}


class _Coded:
    """XGBoost wants classes as 0, 1, 2. This gives it that, and gives the real names back."""
    def __init__(self, model):
        self.model = model

    def set_params(self, **given):
        self.model.set_params(**given)
        return self

    def fit(self, X, y):
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        self.model.fit(X, codes)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def _xgb(classes: bool):
    import xgboost
    given = {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "random_state": 42, "n_jobs": 2, "verbosity": 0}
    return _Coded(xgboost.XGBClassifier(**given)) if classes else xgboost.XGBRegressor(**given)


def _lgbm(classes: bool):
    import lightgbm
    given = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "random_state": 42, "n_jobs": 2, "verbose": -1}
    return lightgbm.LGBMClassifier(**given) if classes else lightgbm.LGBMRegressor(**given)


MODELS = {"Simple (linear)": (lambda: LogisticRegression(max_iter=1000), lambda: Ridge()),
          "Random Forest": (lambda: RandomForestClassifier(300, min_samples_leaf=2, random_state=42, n_jobs=2),
                            lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=42, n_jobs=2)),
          "Gradient Boosting": (lambda: HistGradientBoostingClassifier(learning_rate=0.06, early_stopping=True, max_iter=400, random_state=42),
                                lambda: HistGradientBoostingRegressor(learning_rate=0.06, early_stopping=True, max_iter=400, random_state=42)),
          "LightGBM": (lambda: _lgbm(True), lambda: _lgbm(False)),
          "XGBoost": (lambda: _xgb(True), lambda: _xgb(False))}
FIRST = ("Simple (linear)", "Random Forest", "LightGBM")       # a simple baseline and two different kinds of trees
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
    if metric == "Average precision":
        if len(labels) == 2:
            return average_precision_score(np.asarray(y) == labels[1], out[:, 1])
        return float(np.mean([average_precision_score(np.asarray(y) == c, out[:, i]) for i, c in enumerate(labels)]))
    if metric == "Log loss":
        return log_loss(y, out, labels=labels)
    if metric in CLASSES:
        return CLASSES[metric][0](np.asarray(y), np.asarray(labels)[out.argmax(axis=1)])
    return REGRESSION[metric][0](y, out)


def _ready(train, target, features, metric, folds, group=None, test=None):
    """Checks the choices and makes the folds. The same choices always give the same folds."""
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
    missing = [c for c in features if c not in (train if test is None else test)]
    if missing or not features:
        raise ValueError(f"Not in test: {', '.join(missing)}" if missing else "Choose at least one feature.")

    schema = build_schema(d[features])
    X = coerce_frame(d[features], schema)
    if group:
        g = d[group].astype(str)
        split = GroupKFold(min(folds, g.nunique())).split(X, y, g)
    elif classes:
        split = StratifiedKFold(max(2, min(folds, int(y.value_counts().min()))), shuffle=True, random_state=42).split(X, y)
    else:
        split = KFold(min(folds, len(X)), shuffle=True, random_state=42).split(X)
    split = list(split)
    return d, y, labels, log, schema, X, split


def _back(log: bool):
    return (lambda v: np.expm1(np.clip(v, None, 700))) if log else (lambda v: v)


def compete(train: pd.DataFrame, test: pd.DataFrame, target: str, features: list, metric: str, folds: int = 5,
            models=tuple(FIRST), group: str | None = None, progress=None, settings: dict | None = None) -> dict:
    """
    Scores each model by cross-validation and predicts test with the average of the fold models.
    Every validation row is predicted by models that never saw it, so the score is what to expect on the leaderboard.
    `settings` holds other settings for some of the models, as `tune` returns them.
    Returns table (one row per model, best first), out (test predictions per model), best and labels.
    """
    d, y, labels, log, schema, X, split = _ready(train, target, features, metric, folds, group, test)
    classes = metric in CLASSES
    X_test = coerce_frame(test[features], schema)
    width = (len(labels),) if classes else ()
    held = {m: np.zeros((len(X), *width)) for m in models}
    out = {m: np.zeros((len(X_test), *width)) for m in models}
    step = 0
    for tr, va in split:
        prep = build_preprocessor(schema)
        A, B, C = prep.fit_transform(X.iloc[tr]), prep.transform(X.iloc[va]), prep.transform(X_test)
        for m in models:
            est = MODELS[m][0 if classes else 1]()
            if (settings or {}).get(m):
                est.set_params(**settings[m])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(A, np.log1p(y.iloc[tr]) if log else y.iloc[tr])
            if classes:
                at = [labels.index(c) for c in est.classes_]
                held[m][np.ix_(va, at)] = est.predict_proba(B)
                out[m][:, at] += est.predict_proba(C) / len(split)
            else:
                back = _back(log)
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


# What is tried for each model: (lowest, highest, whether it is tried on a log scale). Whole numbers stay whole
SPACE = {
    "Simple (linear)": {True: {"C": (1e-3, 1e2, True)}, False: {"alpha": (1e-3, 1e3, True)}},
    "Random Forest": {"n_estimators": (100, 300, False), "min_samples_leaf": (1, 30, True), "max_features": (0.2, 1.0, False)},
    "Gradient Boosting": {"learning_rate": (0.01, 0.3, True), "max_leaf_nodes": (7, 127, True), "min_samples_leaf": (5, 200, True), "l2_regularization": (1e-3, 10.0, True)},
    "LightGBM": {"n_estimators": (100, 1000, True), "learning_rate": (0.01, 0.3, True), "num_leaves": (7, 127, True), "min_child_samples": (5, 200, True), "colsample_bytree": (0.4, 1.0, False), "reg_lambda": (1e-3, 10.0, True)},
    "XGBoost": {"n_estimators": (100, 1000, True), "learning_rate": (0.01, 0.3, True), "max_depth": (3, 10, False), "min_child_weight": (1.0, 50.0, True), "colsample_bytree": (0.4, 1.0, False), "reg_lambda": (1e-3, 10.0, True)},
}


def tune(train: pd.DataFrame, target: str, features: list, metric: str, model: str, folds: int = 5, group: str | None = None,
         seconds: float = 60, tries: int = 200, progress=None) -> dict:
    """
    Searches for better settings with Optuna, on the same folds as `compete`. The standard settings are always among what is scored.
    Returns settings (empty when nothing beat the standard), before, after, tries and history.
    """
    import time

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d, y, labels, log, schema, X, split = _ready(train, target, features, metric, folds, group)
    classes, better = metric in CLASSES, (CLASSES | REGRESSION)[metric][1]
    ready = []
    for tr, va in split:
        prep = build_preprocessor(schema)
        ready.append((prep.fit_transform(X.iloc[tr]), prep.transform(X.iloc[va]), tr, va))
    space = SPACE[model].get(classes, SPACE[model])

    def score(given: dict, trial=None) -> float:
        held = np.zeros((len(X), len(labels)) if classes else len(X))
        for n, (A, B, tr, va) in enumerate(ready):
            est = MODELS[model][0 if classes else 1]()
            if given:
                est.set_params(**given)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(A, np.log1p(y.iloc[tr]) if log else y.iloc[tr])
            if classes:
                held[np.ix_(va, [labels.index(c) for c in est.classes_])] = est.predict_proba(B)
            else:
                held[va] = _back(log)(est.predict(B))
            if trial is not None and time.monotonic() > end and n + 1 < len(ready):
                raise optuna.TrialPruned
        return float(_score(metric, y, held, labels))

    end = time.monotonic() + seconds
    before = score({})
    study = optuna.create_study(direction="maximize" if better else "minimize", sampler=optuna.samplers.TPESampler(seed=42))

    def one(trial):
        given = {k: trial.suggest_int(k, lo, hi, log=steep) if isinstance(lo, int) else trial.suggest_float(k, lo, hi, log=steep) for k, (lo, hi, steep) in space.items()}
        return score(given, trial)

    def tell(study, trial):
        if progress:
            progress(min(1.0, 1 - (end - time.monotonic()) / seconds))

    left = end - time.monotonic()
    if left > 0:
        study.optimize(one, n_trials=tries, timeout=left, callbacks=[tell])
    done = [t for t in study.trials if t.value is not None]
    best = study.best_trial if done else None
    won = best is not None and (best.value > before if better else best.value < before)
    return {"settings": dict(best.params) if won else {}, "before": before, "after": best.value if won else before, "tries": len(done), "history": [before, *(t.value for t in done)], "higher": better}


def explain(train: pd.DataFrame, target: str, features: list, metric: str, model: str, settings: dict | None = None, rows: int = 500) -> dict:
    """
    What moves the predictions, measured with SHAP on rows drawn from train. The parts of a text column are added together.
    Returns table (Feature, Effect, Direction), unit and about (the class the effects are for, or None).
    """
    import shap
    d, y, labels, log, schema, X, _ = _ready(train, target, features, metric, 2)
    classes = metric in CLASSES
    prep = build_preprocessor(schema)
    A = prep.fit_transform(X)
    est = MODELS[model][0 if classes else 1]()
    if settings:
        est.set_params(**settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(A, np.log1p(y) if log else y)
        few = A.sample(min(rows, len(A)), random_state=42)
        inner = getattr(est, "model", est)
        how = shap.LinearExplainer(inner, A.sample(min(1000, len(A)), random_state=42)) if model == "Simple (linear)" else shap.TreeExplainer(inner)
        values = how.shap_values(few)
    if isinstance(values, list):                     # one table for each class
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    about = labels[-1] if classes and len(labels) == 2 else None
    if values.ndim == 3:
        values = values[:, :, 1] if len(labels) == 2 else values
    owner = _owners(prep, schema)
    out = []
    for c in features:
        at = [i for i, o in enumerate(owner) if o == c]
        part = values[:, at].sum(axis=1)             # added together before the size is taken, as they belong to one column
        size = float(np.abs(part).mean())
        way = ""
        if part.ndim == 1 and schema[c]["kind"] != "category" and size > 0:
            x = few.iloc[:, at[0]].to_numpy(float)
            r = np.corrcoef(x, part)[0, 1] if x.std() > 0 and part.std() > 0 else 0.0
            way = "Higher values pull up" if r > 0.3 else "Higher values pull down" if r < -0.3 else "Goes both ways"
        elif part.ndim == 1 and size > 0:
            by = pd.Series(part).groupby(X.loc[few.index, c].astype(str).to_numpy()).agg(["mean", "size"])
            by = by[by["size"] >= min(5, by["size"].max())]["mean"]
            way = f"{by.idxmax()} pulls up most"
        out.append((c, size, way))
    t = pd.DataFrame(out, columns=["Feature", "Effect", "Direction"]).sort_values("Effect", ascending=False, ignore_index=True)
    return {"table": t, "about": about, "rows": len(few)}


def _owners(prep, schema: dict) -> list:
    """The column in the file that each prepared column comes from, in order."""
    out = []
    for name, step, columns in prep.transformers_:
        if name == "num":
            out += list(columns)
        elif name == "cat":
            encoder = step.named_steps["encode"]
            out += [c for c, n in zip(columns, encoder._n_features_outs) for _ in range(n)]
    return out


def thin(train: pd.DataFrame, target: str, most: int) -> pd.DataFrame:
    """A random part of train with the same share of each class. Rare classes keep at least ten rows, or all they have."""
    if len(train) <= most:
        return train
    if not is_classes(train[target]):
        return train.sample(most, random_state=42).sort_index()
    share = most / len(train)
    return pd.concat([g.sample(min(len(g), max(10, round(len(g) * share))), random_state=42) for _, g in train.groupby(target, observed=True)]).sort_index()


def same_metric(text: str, among: list) -> str | None:
    """The app's metric for the name Kaggle uses, such as 'Root Mean Squared Logarithmic Error'."""
    low = re.sub(r"[^a-z0-9]+", " ", str(text).casefold()).strip()
    tests = [("RMSLE", r"rmsle|log\w* error|root mean squared log"), ("RMSE", r"rmse|root mean squared? error"), ("MAE", r"\bmae\b|mean absolute error"), ("R²", r"\br2\b|r 2 score|r squared|r2 score"),
             ("Average precision", r"average precision|precision recall|\bauprc\b|pr auc"), ("ROC-AUC", r"\bauc\b|receiver operating|roc"), ("Log loss", r"log ?loss|logarithmic loss|cross entropy"),
             ("F1 (macro)", r"macro f1|f1 macro|macro f ?score"), ("Accuracy", r"^(categorization )?accuracy( score)?$|categorization accuracy")]
    return next((m for m, p in tests if m in among and re.search(p, low)), None)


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
