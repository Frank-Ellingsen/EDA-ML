"""Grid search: every combination of settings is measured with cross-validation on the training rows, and the best is compared with the standard settings."""
from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline

QUICK, WIDE = "Quick", "Thorough"
SIZES = [QUICK, WIDE]
CLASS_SCORES = {"F1, all classes equal": "f1_macro", "F1, weighted by class size": "f1_weighted", "ROC-AUC": "roc_auc_ovr_weighted", "Accuracy": "accuracy"}
NUMBER_SCORES = {"R²": "r2", "MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error"}
ROWS = 10_000          # rows used by the search; the chosen settings are then trained on all training rows
OPEN = ("C", "alpha", "learning_rate", "max_depth", "n_neighbors", "max_leaf_nodes")       # settings where a better value may lie outside the range


def scores(classification: bool) -> dict:
    return CLASS_SCORES if classification else NUMBER_SCORES


def _kind(name: str) -> str | None:
    for word, kind in (("Voting", None), ("Ensemble", None), ("OLS", None), ("Logistic", "logistic"), ("Decision Tree", "tree"), ("Forest", "forest"), ("Boosting", "boosting"), ("Neighbors", "knn"), ("Bayes", "bayes"),
                       ("ElasticNet", "elastic"), ("Lasso", "lasso"), ("Ridge", "ridge")):
        if word in name:
            return kind
    return None


def can_tune(name: str) -> bool:
    return _kind(name) is not None


def grid(name: str, classification: bool, size: str = QUICK, rows: int = 1000, reach: float = 1.0) -> dict:
    """
    {setting: values}. `rows` are the rows in one training fold: a leaf or a neighbourhood cannot be larger than the data.
    `reach` is the penalty at which Lasso leaves out every column. It depends on the unit of the target, so the range follows it.
    """
    kind, wide = _kind(name), size == WIDE
    leaf = [n for n in ([1, 2, 5, 10, 20, 50] if wide else [1, 5, 20]) if n == 1 or n <= rows / 10]
    if kind == "logistic":
        return {"C": [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0] if wide else [0.01, 0.1, 1.0, 10.0]}
    if kind == "tree":
        return {"max_depth": [2, 3, 4, 5, 7, 10, 15, None] if wide else [3, 5, 10, None], "min_samples_leaf": leaf, **({"criterion": ["gini", "entropy"]} if wide else {})}
    if kind == "forest":
        return {"max_depth": [5, 10, 20, None] if wide else [5, 10, None], "min_samples_leaf": [n for n in leaf if n in ((1, 2, 10) if wide else (1, 5))], **({"max_features": ["sqrt", 0.5, 1.0]} if wide else {})}
    if kind == "boosting":
        return {"learning_rate": [0.02, 0.05, 0.1, 0.2] if wide else [0.03, 0.1, 0.3], "max_leaf_nodes": [4, 8, 15, 31] if wide else [7, 31], **({"min_samples_leaf": [n for n in (5, 20, 50) if n <= max(5, rows / 10)]} if wide else {})}
    if kind == "knn":
        most = max(5, int(1.5 * np.sqrt(rows)))
        return {"n_neighbors": [n for n in ([1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 75, 101] if wide else [1, 3, 5, 9, 15, 25]) if n <= most], "weights": ["uniform", "distance"], **({"p": [1, 2]} if wide else {})}
    if kind == "bayes":
        return {"var_smoothing": [float(x) for x in np.logspace(-9, 0, 10 if wide else 4)]}
    if kind == "ridge":
        return {"alpha": [float(f"{x:.2g}") for x in np.logspace(-3, 5, 17 if wide else 9)]}
    if kind == "lasso":
        return {"alpha": [float(f"{x:.2g}") for x in reach * np.logspace(-4, 0, 13 if wide else 5)]}
    if kind == "elastic":                   # half of its penalty does not follow the unit of the target, so the range starts low whatever the unit is
        low = np.log10(min(1e-3, reach * 1e-4))
        steps = int(np.ceil(np.log10(reach) - low)) + 1
        return {"alpha": [float(f"{x:.2g}") for x in np.logspace(low, np.log10(reach), 2 * steps - 1 if wide else steps)], "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9] if wide else [0.2, 0.5, 0.8]}
    raise ValueError(f"{name} has no settings to search.")


def combinations(name: str, classification: bool, size: str, rows: int) -> int:
    """How many settings are tried, the standard ones included."""
    return len(ParameterGrid(grid(name, classification, size, rows))) + 1


def _folds(y, groups, classification: bool, folds: int):
    if groups is not None:
        return GroupKFold(max(2, min(folds, groups.nunique())))
    most = int(y.value_counts().min()) if classification else len(y) // 3
    return (StratifiedKFold if classification else KFold)(max(2, min(folds, most)), shuffle=True, random_state=42)


def search(steps: list, base, name: str, X, y, *, classification: bool, groups=None, folds: int = 5, size: str = QUICK, score: str | None = None, own: dict | None = None) -> dict:
    """
    `steps` are the untrained preparation steps, learned again in every fold; `base` is the model with its standard settings.
    {best: settings, table, better, note, ...}. `own` replaces the grid.
    """
    known = scores(classification)
    score = score if score in known else next(iter(known))
    y = pd.Series(y)
    total = len(y)
    if classification:                      # a class with one row cannot be in both parts of a fold
        often = y.map(y.value_counts()) >= 2
        X, y = X.loc[often.to_numpy()], y[often]
    if len(y) > ROWS:
        keep = np.sort(np.random.default_rng(42).choice(len(y), ROWS, replace=False))
        X, y = X.iloc[keep], y.iloc[keep]
        if classification:
            often = (y.map(y.value_counts()) >= 2).to_numpy()
            X, y = X.loc[often], y[often]
    if len(y) < 6 or classification and y.nunique() < 2:
        raise ValueError("There are too few rows to compare settings. Turn off the automatic search.")
    groups = groups.loc[y.index].astype(str) if groups is not None else None
    cv = _folds(y, groups, classification, folds)
    base = clone(base)
    if "n_jobs" in base.get_params():
        base.set_params(n_jobs=1)           # the search itself uses the processors
    pipe = Pipeline([*((n, clone(s)) for n, s in steps), ("model", base)])
    reach = 1.0
    if _kind(name) in ("lasso", "elastic"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Z = np.asarray(Pipeline(pipe.steps[:-1]).fit_transform(X, y) if len(pipe.steps) > 1 else X, float)
        reach = float(np.abs((Z - Z.mean(0)).T @ (y.to_numpy(float) - y.mean())).max() / len(y)) or 1.0
    values = own or grid(name, classification, size, int(len(y) * (1 - 1 / cv.get_n_splits(groups=groups, X=X, y=y))), reach)
    standard = {k: base.get_params()[k] for k in values}
    every = [{f"model__{k}": v for k, v in p.items()} for p in ParameterGrid(values)]
    first = {f"model__{k}": v for k, v in standard.items()}
    every = [first, *(p for p in every if p != first)]
    with warnings.catch_warnings(), joblib.parallel_config(backend="threading"):       # threads share the table; processes would each hold a copy
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.filterwarnings("ignore", message="The least populated class")
        found = GridSearchCV(pipe, [{k: [v] for k, v in p.items()} for p in every], cv=cv, scoring=known[score], n_jobs=2, refit=False, return_train_score=True, error_score=np.nan).fit(X, y, groups=groups)
    return _judge(found, values, standard, score, known[score].startswith("neg_"), len(y), total)


def _judge(found, values: dict, standard: dict, score: str, loss: bool, used: int, total: int) -> dict:
    r, k = found.cv_results_, found.n_splits_
    test = np.column_stack([r[f"split{i}_test_score"] for i in range(k)])
    mean = test.mean(1)
    if np.isnan(mean).all():
        raise ValueError(f"{score} could not be measured on these rows. Choose another measure, or turn off the automatic search.")
    top = int(np.nanargmax(mean))
    gain = test[top] - test[0]
    noise = float(np.std(gain, ddof=1) * np.sqrt(1 / k + 1 / max(1, k - 1))) if k > 1 else 0.0       # folds share rows, so the plain standard error is too small
    better = bool(top and gain.mean() > 2 * noise and gain.mean() > 1e-9)
    settings = [{n.removeprefix("model__"): v for n, v in p.items()} for p in r["params"]]
    sign = -1 if loss else 1
    table = pd.DataFrame([{n: show(v) for n, v in s.items()} for s in settings])
    table[score], table["Spread"] = sign * mean, test.std(1, ddof=1) if k > 1 else 0.0
    table["On the training rows"] = sign * r["mean_train_score"]
    table["Standard"] = [i == 0 for i in range(len(table))]
    order = np.argsort(-np.nan_to_num(mean, nan=-np.inf), kind="stable")
    table = table.iloc[order].reset_index(drop=True)
    best = settings[top]
    edge = [n for n in OPEN if n in values and len(nums := sorted(v for v in values[n] if v is not None)) > 2 and best[n] in (nums[0], nums[-1]) and None not in values[n] and not (n == "n_neighbors" and best[n] == 1)]
    return {"best": best, "standard": standard, "score": float(sign * mean[top]), "standard_score": float(sign * mean[0]), "measure": score, "lower_is_better": loss, "better": better, "chance": 2 * noise,
            "gain": float(gain.mean()), "table": table, "tried": len(settings), "folds": k, "rows": used, "all_rows": total, "edge": edge, "curve": _curve(settings, sign * mean, sign * r["mean_train_score"], values, loss)}


def show(v) -> str:
    return "no limit" if v is None else f"{v:.3g}" if isinstance(v, float) else str(v)


def _curve(settings: list, test, train, values: dict, loss: bool) -> dict | None:
    """The setting that matters most: its best result per value, with the result on the training rows beside it."""
    pick, most = None, -1.0
    for name, options in values.items():
        rows = []
        for v in options:
            at = [i for i, s in enumerate(settings) if s[name] == v and not np.isnan(test[i])]
            if at:
                i = min(at, key=lambda j: test[j]) if loss else max(at, key=lambda j: test[j])
                rows.append({"Value": show(v), "Tested": float(test[i]), "Trained": float(train[i])})
        t = pd.DataFrame(rows)
        if len(t) > 1 and (reach := t.Tested.max() - t.Tested.min()) > most:
            pick, most = {"setting": name, "table": t}, reach
    return pick


def in_words(s: dict) -> str:
    """What the search found, in one or two sentences."""
    n = "{:,.3f}" if abs(s["score"]) < 100 else "{:,.4g}"
    best = ", ".join(f"{k} = {show(v)}" for k, v in s["best"].items())
    if s["best"] == s["standard"]:
        text = f"The standard settings were best of {s['tried']} tried: {best}. {s['measure']} {n.format(s['score'])}."
    else:
        text = f"Best of {s['tried']} settings: {best}. {s['measure']} {n.format(s['score'])}, against {n.format(s['standard_score'])} with the standard settings."
        text += " That is more than chance." if s["better"] else " The difference may be chance, so do not expect a clearly better model."
    if s["edge"]:
        text += f" The best {' and '.join(s['edge'])} is at the end of the range that was tried, so a better value may lie outside it."
    if s["rows"] < s["all_rows"]:
        text += f" The search used {s['rows']:,} of {s['all_rows']:,} training rows; the model was then trained on all of them."
    return text
