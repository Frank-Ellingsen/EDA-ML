"""
How good is the model, and what makes it better? The findings are calculated, the improvements are tested on the training
rows, and a language model (src/interpret.py) may only interpret those results. It never supplies a number of its own.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import recall_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import model_checks as mc
from src import reduce as rd
from src.interpret import drivers
from src.machine_learning import GRADIENT_BOOSTING, WEIGHTED, estimator
from src.model_pipeline import build_preprocessor, build_schema, coerce_frame, split_data

OK, WATCH, BAD = "✅ OK", "⚠️ Look at", "❌ Problem"
ROWS = 8000              # rows used when improvements are tried


ITSELF = "The answer is not in the columns"
FAULT = {"Not overfitted": "it is overfitted", "Every class is found": "it misses most of a class"}


@dataclass
class Finding:
    check: str
    status: str
    measured: str
    advice: str


def _classifier(res: dict, settings: dict) -> list:
    actual, said = pd.Series(res["y_test"]).astype(str).to_numpy(), pd.Series(res["y_pred"]).astype(str).to_numpy()
    classes, n = np.unique(actual), len(actual)
    each = recall_score(actual, said, labels=classes, average=None, zero_division=0)
    found, chance = float(each.mean()), 1 / max(2, len(classes))
    acc, base, train = res["metrics"]["Accuracy"], res["baseline_accuracy"], res["train_accuracy"]
    out = [Finding("Better than guessing", BAD if found < chance + 0.05 else WATCH if found < chance + 0.4 * (1 - chance) else OK,
                   f"Finds {found:.0%} of each class on average. Guessing finds {chance:.0%}. Accuracy {acc:.0%}, against {base:.0%} for always answering the most common class",
                   "The columns say little about the target. New columns help more than another algorithm." if found < chance + 0.4 * (1 - chance) else "The model has learned something real.")]
    gap = train - acc
    out.append(Finding("Not overfitted", BAD if gap > 0.2 else WATCH if gap > 0.08 else OK, f"Accuracy {train:.0%} in training, {acc:.0%} in the test",
                       "The model has learned noise. Use a simpler model, fewer columns or more rows." if gap > 0.08 else "It does about as well on new rows as on the training rows."))
    low = int(each.argmin())
    rows = int((actual == classes[low]).sum())
    out.append(Finding("Every class is found", BAD if each[low] < 0.2 else WATCH if each[low] < 0.5 else OK, f"Finds {each[low]:.0%} of “{classes[low]}” ({rows:,} test rows)",
                       "Give rare classes more weight, or lower the decision threshold. That gives more false alarms." if each[low] < 0.5 else "No class is overlooked."))
    if len(classes) == 2:
        fp, fn = res["metrics"]["FP"], res["metrics"]["FN"]
        out.append(Finding("Kind of error", WATCH if max(fp, fn) > 3 * max(1, min(fp, fn)) and max(fp, fn) >= 10 else OK, f"{fn:,} missed cases, {fp:,} false alarms" + (f" when looking for “{res['positive']}”" if res.get("positive") is not None else ""),
                           "Decide which error costs most, and move the threshold that way."))
    half = 1.96 * np.sqrt(max(acc * (1 - acc), 1e-9) / n)
    out.append(Finding("Certain result", WATCH if half > 0.05 else OK, f"Accuracy is {acc:.0%} ± {100 * half:.0f} percentage points on {n:,} test rows",
                       "Small differences between models mean nothing here. Use cross-validation, or more rows." if half > 0.05 else "The test is large enough to compare models."))
    if min(acc, found) > 0.99:
        out.append(Finding("Too good to be true", WATCH, f"Accuracy {acc:.1%}", "Check whether a column is known only after the answer."))
    return out


def _regressor(res: dict, settings: dict) -> list:
    y, said = np.asarray(res["y_test"], float), np.asarray(res["y_pred"], float)
    r2, rmse, miss = res["metrics"]["R-squared (R2)"], res["metrics"]["RMSE"], y - said
    guess = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    out = [Finding("Better than guessing", BAD if r2 < 0.05 else WATCH if r2 < 0.5 else OK,
                   f"Typical error (RMSE) {rmse:,.4g}, against {guess:,.4g} for always answering the average. R² {r2:.2f}",
                   "The columns say little about the target. New columns help more than another algorithm." if r2 < 0.5 else "The model has learned something real.")]
    gap = res["train_r2"] - r2
    out.append(Finding("Not overfitted", BAD if gap > 0.25 else WATCH if gap > 0.1 else OK, f"R² {res['train_r2']:.2f} in training, {r2:.2f} in the test",
                       "The model has learned noise. Use fewer columns, more regularization or more rows." if gap > 0.1 else "It does about as well on new rows as on the training rows."))
    worst = np.sort(miss ** 2)[::-1]
    share = worst[:max(1, round(0.05 * len(worst)))].sum() / max(worst.sum(), 1e-300)
    if len(y) >= 40 and rmse > 1e-9 * max(1, np.abs(y).max()):
        out.append(Finding("No few rows decide", WATCH if share > 0.5 else OK, f"The 5% largest errors make up {share:.0%} of the squared error",
                           "Look at those rows first: they can be errors in the data, or cases that need a model of their own." if share > 0.5 else "The error is spread over many rows."))
    lean = miss.mean() / max(rmse, 1e-300)
    out.append(Finding("Neither too high nor too low", WATCH if abs(lean) > 0.25 else OK, f"The answers lean {abs(miss.mean()):,.4g} too {'high' if miss.mean() < 0 else 'low'}. This is not the size of the error",
                       "The model is off in one direction. Check whether the test rows differ from the training rows." if abs(lean) > 0.25 else "The errors even out."))
    if len(y) < 100:
        out.append(Finding("Certain result", WATCH, f"{len(y):,} test rows", "Few test rows. The numbers would change with another split."))
    if r2 > 0.995:
        out.append(Finding("Too good to be true", WATCH, f"R² {r2:.3f}", "Check whether a column is calculated from the target."))
    if res.get("checks"):
        done = {f.check for f in out}
        # broken assumptions make the coefficients and the uncertainty doubtful, not the predictions measured above
        out += [Finding(r.Assumption, WATCH, r.Measured, r.Meaning) for r in res["checks"]["table"].itertuples() if r.Status != mc.OK and r.Assumption not in done]
    return out


def review(res: dict, classification: bool, settings: dict) -> list:
    """What the test shows, the most serious first. `settings["own"]`: columns that the predicted groups were made from."""
    found = (_classifier if classification else _regressor)(res, settings)
    if settings.get("own"):
        found.append(Finding(ITSELF, WATCH, f"The groups were made from {', '.join(map(str, settings['own'][:6]))}", "The high score only shows that the groups can be recreated. Use the model to explain the groups or to sort new rows. "
                             "Train with other columns to learn who belongs to which group and why."))
    return sorted(found, key=lambda f: (BAD, WATCH, OK).index(f.status))


def verdict(found: list) -> str:
    """One line that sums up. The language model is told to agree with it."""
    first = next((f for f in found if f.check == "Better than guessing"), None)
    bad, watch = [f for f in found if f.status == BAD], [f for f in found if f.status == WATCH]
    if first and first.status == BAD:
        return "Do not use this model: it is hardly better than guessing."
    if bad:
        return f"Not ready for use: {FAULT.get(bad[0].check, bad[0].check.lower())}."
    if any(f.check == ITSELF for f in watch):
        return "Recreates the groups from the columns they were made from. A high score is expected and proves nothing new."
    if watch:
        return f"Usable with care: {len(watch)} thing{'s' if len(watch) > 1 else ''} to look at."
    return "Works well on rows it has not seen."


# -----------------------------------------------------------------------------
# Improvements: tested, not guessed
# -----------------------------------------------------------------------------
def ideas(found: list, classification: bool, settings: dict, columns: int) -> list:
    """[(label, changed settings)]. Only changes that make sense for this model."""
    name, weak, out = settings["model_name"], {f.check for f in found if f.status != OK}, []
    over = "Not overfitted" in weak
    if classification and name in WEIGHTED and not settings.get("balanced"):
        out.append(("Give rare classes more weight", {"balanced": True}))
    if over and name in ("Decision Tree", "Random Forest") and classification and (settings.get("max_depth") or 20) > 2:
        out.append(("Shallower trees", {"max_depth": max(2, (settings.get("max_depth") or 20) // 2)}))
    if over and name == "Logistic Regression":
        out.append(("Stronger regularization", {"C": max(0.01, round(settings.get("C", 1.0) / 10, 2))}))
    if over and name == "K-Nearest Neighbors (KNN)":
        out.append(("More neighbours", {"n_neighbors": min(15, settings.get("n_neighbors", 5) * 2 + 1)}))
    if over and name == "Linear Regression (OLS)":
        out.append(("Ridge Regression (L2)", {"model_name": "Ridge Regression (L2)"}))
    for other in (("Logistic Regression" if classification else "Linear Regression (OLS)"), "Random Forest", GRADIENT_BOOSTING):
        if other != name:
            out.append((other, {"model_name": other}))
    way = (settings.get("reduce") or {}).get("way", rd.ALL)
    if columns >= 4 and way != rd.STRONGEST:
        out.append((f"Only the {(columns + 1) // 2} strongest columns", {"reduce": {"way": rd.STRONGEST, "count": (columns + 1) // 2}}))
    if columns >= 4 and way != rd.COMPONENTS:
        out.append(("PCA with 90% of the variation", {"reduce": {"way": rd.COMPONENTS, "share": 0.9}}))
    if way != rd.ALL:
        out.append(("All the columns", {"reduce": {"way": rd.ALL}}))
    return out


def _scores(X, y, groups, cv, classification, s: dict) -> np.ndarray:
    schema = build_schema(X)
    model = estimator(s["model_name"], classification, **s).set_params(**(s.get("extra") or {}))
    steps = [("prep", build_preprocessor(schema)), ("reduce", rd.step(s.get("reduce"), classification, schema)), ("model", model)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return cross_validate(Pipeline([(n, m) for n, m in steps if m is not None]), coerce_frame(X, schema), y, groups=groups, cv=cv,
                              scoring="f1_macro" if classification else "r2", error_score=np.nan)["test_score"]


def try_out(X, y, classification: bool, settings: dict, tests: list, groups=None, folds: int = 5, progress=None) -> pd.DataFrame:
    """
    The current model and each change, on the same folds of the training rows. The test rows are not touched, so the final
    test stays honest. “Better” needs a gain larger than the chance between folds, “Maybe better” half of that.
    """
    X_tr, _, y_tr, _ = split_data(X, y, groups, stratify=classification)
    if len(X_tr) > ROWS:
        X_tr, _, y_tr, _ = split_data(X_tr, y_tr, None, stratify=classification, test_size=1 - ROWS / len(X_tr))
    g = groups.loc[X_tr.index].astype(str) if groups is not None else None
    if classification:
        y_tr = y_tr.astype(str)
        count = y_tr.value_counts()
        y_tr = y_tr[y_tr.map(count) >= 2]
        X_tr, g = X_tr.loc[y_tr.index], g.loc[y_tr.index] if g is not None else None
        folds = max(2, min(folds, int(y_tr.value_counts().min())))
    if g is not None:
        cv = GroupKFold(max(2, min(folds, g.nunique())))
    else:
        cv = (StratifiedKFold if classification else KFold)(folds, shuffle=True, random_state=42)
    all_tests, rows, now = [("The model as it is", {}), *tests], [], None
    for i, (label, change) in enumerate(all_tests):
        if progress:
            progress(i / len(all_tests), label)
        s = _scores(X_tr, y_tr, g, cv, classification, {**settings, **({"extra": None} if "model_name" in change else {}), **change})
        now = s if now is None else now
        gain = s - now
        noise = float(np.std(gain, ddof=1) * np.sqrt(1 / len(s) + 1 / max(1, len(s) - 1)))     # folds share rows, so plain standard error is too small
        mean = float(gain.mean())
        if not change:
            say = "In use now"
        elif np.isnan(mean):
            say = "Could not be tested"
        else:
            say = "Better" if mean > max(2 * noise, 0.005) else "Maybe better" if mean > max(noise, 0.005) else "Worse" if mean < -max(2 * noise, 0.005) else "About the same"
        rows.append({"Change": label, "F1 (all classes equal)" if classification else "R²": float(s.mean()), "Gain": mean, "Chance": 2 * noise, "Result": say})
    return pd.DataFrame(rows)


def best(tried: pd.DataFrame) -> int | None:
    """Row number in `tests` of the change that gained most. Clear gains go before those that may be chance."""
    for result in ("Better", "Maybe better"):
        good = tried[tried.Result == result]
        if len(good):
            return int(good.Gain.idxmax()) - 1
    return None


# -----------------------------------------------------------------------------
# Error analysis: where is the model wrong?
# -----------------------------------------------------------------------------
def weak_spots(X: pd.DataFrame, res: dict, classification: bool, most: int = 8) -> pd.DataFrame:
    """Parts of the test rows where the errors are clearly larger than elsewhere: [Where, Rows, Error, Elsewhere, Measured]."""
    y, said = pd.Series(np.asarray(res["y_test"]), index=X.index), pd.Series(np.asarray(res["y_pred"]), index=X.index)
    miss = (y.astype(str) != said.astype(str)).astype(float) if classification else (y.astype(float) - said.astype(float)).abs()
    rows, least = [], max(10, 0.05 * len(X))
    for c in X.columns:
        v = X[c]
        if pd.api.types.is_numeric_dtype(v) and v.nunique() > 6:
            part = pd.qcut(v.astype(float), 4, duplicates="drop").map(lambda i: f"{c} {i.left:,.4g} to {i.right:,.4g}")
        elif pd.api.types.is_datetime64_any_dtype(v):
            part = v.dt.year.map(lambda x: f"{c} in {x:.0f}", na_action="ignore")
        else:
            part = v.astype(object).map(lambda x: f"{c} = {x}", na_action="ignore")
        part = part.astype(object).where(v.notna(), f"{c} is missing")
        for name, group in miss.groupby(part):
            rest = miss.drop(group.index)
            if len(group) < least or len(rest) < least:
                continue
            gap, spread = group.mean() - rest.mean(), np.sqrt(group.var() / len(group) + rest.var() / len(rest))
            if gap > 3 * spread and gap > 0.2 * miss.mean():          # 3: many parts are compared, so some differ by chance
                show = (lambda x: f"{x:.0%} wrong") if classification else (lambda x: f"off by {x:,.4g}")
                rows.append({"Where": name, "Rows": len(group), "Error": float(group.mean()), "Elsewhere": float(rest.mean()), "Measured": f"{show(group.mean())}, against {show(rest.mean())} elsewhere"})
    out = pd.DataFrame(rows, columns=["Where", "Rows", "Error", "Elsewhere", "Measured"])
    return out.assign(gain=(out.Error - out.Elsewhere) * out.Rows).sort_values("gain", ascending=False).drop(columns="gain").head(most).reset_index(drop=True)


# -----------------------------------------------------------------------------
# In words, by a language model
# -----------------------------------------------------------------------------
def question(found: list, tried: pd.DataFrame | None, settings: dict, target, classification: bool, importance=None, weak: pd.DataFrame | None = None, schema: dict | None = None, positive=None) -> str:
    """What the language model gets to interpret: results only, never rows from the file. Small models make too much of a harmless figure,
    so a check that is fine is only named. How good the model is, is always given in numbers."""
    lines = [f"Model: {settings['model_name']}, predicts {target} ({'a class' if classification else 'a number'}).", f"Verdict: {verdict(found)}"]
    if lean := drivers(importance, target if positive is None else f"the chance of {target} = {positive}", schema):
        lines.append("What the model leans on, most important first: " + "; ".join(lean) + ".")
    if weak is not None and len(weak):
        lines.append("The errors are larger for these rows than for the rest. It is not bias against them, only harder cases to predict: " + "; ".join(f"{r.Where} ({r.Measured})" for r in weak.head(3).itertuples()) + ".")
    lines.append("Test results:")
    lines += [f"- {f.check}: {'fine' if f.status == OK else 'problem' if f.status == BAD else 'look at'}. {f.measured}." + ("" if f.status == OK else f" Advice: {f.advice}") for f in found if f.status != OK or f.check == "Better than guessing"]
    if fine := [f.check.lower() for f in found if f.status == OK and f.check != "Better than guessing"]:
        lines.append(f"Checks without remarks: {', '.join(fine)}.")
    if tried is not None:
        score = tried.columns[1]
        lines.append(f"Tested changes ({score}, now {tried[score].iloc[0]:.2f}):")
        lines += [f"- {r.Change}: {r.Result.lower()} ({r[score]:.2f})" for _, r in tried.iloc[1:].iterrows()]
    else:
        lines.append("Tested changes: none yet.")
    return "\n".join(lines)
