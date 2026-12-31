"""The way from a question to a model in use, in eight steps. The status of each step comes from what has been done in the app, not from ticking boxes."""
from __future__ import annotations

from dataclasses import dataclass

from src.scan import GROUPS, PREDICT, UNUSUAL

KINDS = (PREDICT, GROUPS, UNUSUAL)
DONE, NOW, LATER, FIX, NONE = "done", "now", "later", "fix", "none"
ICON = {DONE: "✅", NOW: "👉", LATER: "⚪", FIX: "⚠️", NONE: "➖"}
# measure -> (name in the results, higher is better, first suggestion)
MEASURES = {True: {"F1": ("F1-Score", True, 0.70), "Recall": ("Recall", True, 0.70), "Precision": ("Precision", True, 0.70), "Accuracy": ("Accuracy", True, 0.80), "ROC-AUC": ("ROC-AUC", True, 0.80)},
            False: {"R²": ("R-squared (R2)", True, 0.60), "MAE": ("MAE", False, None), "RMSE": ("RMSE", False, None)}}


@dataclass
class Stage:
    name: str
    about: str                 # what is done here, and why
    status: str
    said: str                  # what has been found or done
    page: str
    tab: tuple | None = None   # (session key, tab label) to open


def reached(goal: dict, metrics: dict) -> bool | None:
    """Is the result as good as the goal asks for? None when it cannot be told."""
    name, higher, _ = MEASURES[goal["classification"]][goal["measure"]]
    value = metrics.get(name)
    return None if value is None else bool(value >= goal["limit"] if higher else value <= goal["limit"])


def stages(goal: dict | None, seen: set, facts: dict) -> list:
    """
    `seen`: pages opened with this file. `facts`: what is known now, all optional: rows, gaps, repeated, handled, bad, watch,
    checked, baseline, result (metrics), verdict, tried, explained, groups, silhouette, compared, judged, marked, label,
    saved, approved, scored, drift.
    """
    kind = goal["kind"] if goal else None
    f, target = facts.get, goal.get("target") if goal else None
    out = [Stage("Define the goal", "What do you want to find out, and when is the answer good enough? Decide before you see the result.", DONE if goal else NOW,
                 (f"{kind}{f': {target}' if target else ''}." + (f" Good enough: {goal['measure']} {'at least' if MEASURES[goal['classification']][goal['measure']][1] else 'at most'} {goal['limit']:g}." if kind == PREDICT else "")) if goal else "Not set yet.",
                 "ML workflow")]
    dirty = f("gaps", 0) or f("repeated", 0)
    said = ", ".join(x for x in (f"{f('gaps', 0)} columns with gaps" if f("gaps") else "", f"{f('repeated', 0):,} repeated rows" if f("repeated") else "") if x)
    looked = "Data quality" in seen
    out.append(Stage("Check the data", "Is it complete and correct? Errors here follow into everything later.", DONE if looked or not dirty else NOW,
                     f"{f('rows', 0):,} rows. " + (f"{said[0].upper()}{said[1:]}." + (" Looked at under Data quality." if looked else " Decide what to do with them.") if dirty else "No gaps or repeated rows.") + (f" {f('handled')}." if f("handled") else ""), "Data quality"))
    explored = bool({"Explore data", "Statistics", "Business analysis"} & seen)
    out.append(Stage("Understand the data", "What is normal, what goes together, what stands out? Gives ideas for new columns.", DONE if explored else NOW, "Explored." if explored else "Not explored yet.", "Explore data"))
    if kind in (None, PREDICT):
        regression = goal is not None and not goal["classification"]
        tab = ("open_ml", "📈 Supervised Regression" if regression else "🎯 Supervised Classification")
        bad, result = f("bad", []), f("result")
        out.append(Stage("Prepare the columns", "Choose the columns and let the app look for leaks, IDs and too few rows. Filling, scaling and encoding are learned from the training rows only.",
                         FIX if bad else DONE if f("checked") else NOW, f"Fix first: {', '.join(bad)}." if bad else f"Ready for training, {f('watch', 0)} things to look at." if f("checked") else "Not checked yet.", "Machine learning", tab))
        out.append(Stage("Split and baseline", "20% of the rows are kept away for the test, and guessing sets the bar to beat. The app does both when it trains.", DONE if result else NOW,
                         f"{f('baseline')}." if result else "Happens when you train.", "Machine learning", tab))
        out.append(Stage("Train and tune", "Start simple. Then test improvements with cross-validation on the training rows.", DONE if result and f("tried") else NOW,
                         ("Trained and tuned: " if f("tried") else "Trained: ") + f"{f('algorithm')}." + ("" if f("tried") else " Improvements are not tested yet.") if result else "No model for this goal yet.", "Machine learning", tab))
        hit = reached(goal, result) if result else None
        if result:
            name = MEASURES[goal["classification"]][goal["measure"]][0]
            line = f"{f('verdict')} {goal['measure']} is {result[name]:.3g}: the goal is {'reached' if hit else 'not reached'}." if hit is not None else f"{f('verdict')}"
        out.append(Stage("Evaluate and interpret", "Is it good enough on rows it has not seen, where is it wrong, and what does it lean on?", LATER if not result else DONE if hit else FIX, line if result else "Needs a trained model.", "Machine learning", tab))
    else:
        tab, groups = ("open_ml", "🔍 Unsupervised Learning & PCA"), kind == GROUPS
        out.append(Stage("Prepare the columns", "Choose the numbers that matter for the question. Leave out IDs, and use the logarithm when a few values are very large.", DONE if f("groups") or f("marked") else NOW,
                         "Columns are chosen and scaled." if f("groups") or f("marked") else "Choose columns.", "Machine learning", tab))
        out.append(Stage("Choose the method", "There is no answer to compare with, so no test rows are needed. The methods are tried on your data instead." if groups else "The app suggests the method that fits, from how the rows lie.",
                         DONE if f("compared") or f("marked") or f("groups") else NOW, "The methods are compared." if f("compared") else "The app shows which method fits." if not (f("groups") or f("marked")) else "A method is chosen. Compare the methods to be sure.", "Machine learning", tab))
        if groups:
            out.append(Stage("Find the groups", "See them in 2D and 3D, and give them names.", DONE if f("groups") else NOW, f"{f('groups')} groups found." if f("groups") else "No groups yet.", "Machine learning", tab))
            s = f("silhouette")
            out.append(Stage("Evaluate and interpret", "Clear in the numbers is not the same as useful. Someone who knows the field must recognise the groups.", LATER if not f("groups") else DONE if f("explained") or f("label") else NOW,
                             (f"Silhouette {s:.2f}: {'clearly apart' if s >= 0.5 else 'partly overlapping' if s >= 0.25 else 'hardly any groups'}. " if s is not None else "") + ("Interpreted." if f("explained") else "Read what sets each group apart.") if f("groups") else "Needs groups.", "Machine learning", tab))
        else:
            out.append(Stage("Find the unusual rows", "They are candidates, not proven errors.", DONE if f("marked") else NOW, f"{f('marked'):,} rows are marked." if f("marked") else "Not searched yet.", "Machine learning", tab))
            judged = f("judged", (0, 0))
            out.append(Stage("Let a person judge", "Look at the rows, and say which are real problems. That shows how many false alarms you get.", LATER if not f("marked") else DONE if judged[0] >= min(10, f("marked")) else NOW,
                             f"{judged[0]} judged, {judged[1]} real problems." if judged[0] else "No row is judged yet." if f("marked") else "Needs unusual rows.", "Machine learning", tab))
    if kind in (GROUPS, UNUSUAL):
        out.append(Stage("Use it", "Add the result as a column, and train a classifier on it to sort new rows. Or download the rows and follow them up.", DONE if f("label") else LATER if not (f("groups") or f("marked")) else NOW,
                         f"In use as the column {f('label')}." if f("label") else "Not in use yet.", "Machine learning", tab))
    else:
        drift = f("drift")
        status = LATER if not f("result") and not f("saved") else NOW if not (f("saved") and f("approved") and f("scored")) else FIX if drift in ("alert", "watch") else DONE
        said = ("New data has drifted. Train again on newer rows." if drift == "alert" else "New data is starting to differ. Keep an eye on it." if drift == "watch" else "In use, and new data resembles the training data.") if f("scored") and f("approved") else \
            "Approved. Use it on new rows to see whether they resemble the training data." if f("approved") else "Saved. Approve it before it is used." if f("saved") else "Save the model when it is good enough."
        page, tab = (("Machine learning", tab) if not f("saved") else ("Monitoring", None) if not f("approved") or f("scored") else ("Machine learning", ("open_ml", "🔮 Batch Prediction on Unseen Data")))
        out.append(Stage("Use, monitor, retrain", "Save, approve and use it on new rows. Train again when the data changes or the errors grow.", status, said, page, tab))
    first = next((i for i, s in enumerate(out) if s.status in (NOW, FIX)), None)
    for i, s in enumerate(out):         # one step at a time is pointed out
        if s.status == NOW and i != first:
            s.status = LATER
    return out


def current(steps: list) -> int | None:
    return next((i for i, s in enumerate(steps) if s.status in (NOW, FIX)), None)
