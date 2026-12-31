"""Train, score and monitor. Used by both the Streamlit app and the command line."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import monitoring as mon
from src.data_pipeline import read_and_clean
from src.machine_learning import predict_on_unseen_data
from src.model_pipeline import InputError, validate_input
from src.registry import Registry, sha256_file

REPORT_METRICS = ("Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC", "Average Precision",
                  "R-squared (R2)", "Adjusted R2", "MAE", "MSE", "RMSE")


def register_result(reg: Registry, name: str, result: dict, *, algorithm: str, target: str, is_classification: bool,
                    threshold: float = 0.5, data_path=None, rows: int | None = None) -> str:
    """Saves the result of train_and_eval_classifier / _regressor / run_automl_experiment as a candidate model."""
    data_name = Path(data_path).name if data_path else None
    data_hash = sha256_file(data_path) if data_path else None
    with reg.run("training", input_name=data_name, input_hash=data_hash) as run:
        model_id = reg.register(
            name, {"pipeline": result["model"], "schema": result["schema"], "profile": result["profile"],
                   "prediction_profile": result["prediction_profile"]},
            algorithm=algorithm, target=target, is_classification=is_classification, threshold=threshold,
            params=result.get("best_params"),
            metrics={k: result["metrics"][k] for k in REPORT_METRICS if result["metrics"].get(k) is not None},
            data_name=data_name, data_hash=data_hash, positive=result.get("positive"))
        run.update(row_count=rows, message=f"Model {model_id}")
    return model_id


def _row_keys(df: pd.DataFrame, key_col: str | None) -> list[str]:
    if key_col is None:
        return [str(i) for i in range(1, len(df) + 1)]
    if key_col not in df.columns:
        raise InputError(f"The key column '{key_col}' is not in the file.")
    if df[key_col].isna().any() or df[key_col].duplicated().any():
        raise InputError(f"The key column '{key_col}' must be filled in and unique for every row.")
    return df[key_col].astype(str).tolist()


def score_file(reg: Registry, model_id: str, path, key_col: str | None = None, *,
               allow_unapproved: bool = False) -> dict:
    """
    Scores a file, logs the run and measures drift. Every row is kept, duplicates included.
    Returns run_id, scored, warnings, drift and drift_level.
    """
    m = reg.get(model_id)
    if m["status"] != "approved" and not allow_unapproved:
        raise ValueError(f"{m['name']} v{m['version']} is {m['status']}, not approved.")
    with reg.run("scoring", model_id, Path(path).name, sha256_file(path)) as run:
        art = reg.load(model_id)
        df = read_and_clean(path)
        run["row_count"] = len(df)
        keys = _row_keys(df, key_col)
        scored, warnings = predict_on_unseen_data(art["pipeline"], art["schema"], df, m["target"],
                                                  m["is_classification"], m["threshold"], m["classes"][1] if len(m["classes"]) == 2 else None)
        pred, proba = scored[f"Predicted_{m['target']}"], scored.get(f"Probability_{m['target']}")
        X, _ = validate_input(df, art["schema"])
        drift = mon.drift_report(X, art["schema"], art["profile"], pred if proba is None else proba,
                                 art["prediction_profile"])
        reg.save_scoring(run["run_id"], keys, pred, proba, drift)
        run["drift_level"] = mon.worst(drift.level)
        run["message"] = f"{len(warnings)} input warnings"
    scored.insert(0, "row_key", keys)
    return {"run_id": run["run_id"], "scored": scored, "warnings": pd.DataFrame(warnings), "drift": drift,
            "drift_level": run["drift_level"]}


def run_performance(reg: Registry, run_id: str) -> tuple[dict, pd.DataFrame]:
    """Compares predictions with registered outcomes: (metrics now, comparison with training)."""
    df = reg.query("SELECT a.value, p.prediction, p.probability FROM prediction p "
                   "JOIN actual a USING (run_id, row_key) WHERE p.run_id = ?", (run_id,))
    if df.empty:
        return {}, mon.compare_performance({"n": 0}, {})
    m = reg.get(reg.query("SELECT model_id FROM run WHERE run_id = ?", (run_id,)).model_id[0])
    proba = df.probability if df.probability.notna().all() else None
    now = mon.performance(df.value, df.prediction, proba, m["classes"], m["is_classification"])
    return now, mon.compare_performance(now, m["metrics"])


def performance_history(reg: Registry, model_id: str) -> pd.DataFrame:
    runs = reg.query("SELECT DISTINCT r.run_id, r.started_at FROM run r JOIN actual a USING (run_id) "
                     "WHERE r.model_id = ? ORDER BY r.started_at", (model_id,))
    return pd.DataFrame([{"run_id": r.run_id, "started_at": r.started_at, **run_performance(reg, r.run_id)[0]}
                         for r in runs.itertuples()])
