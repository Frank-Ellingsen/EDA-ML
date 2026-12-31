"""
Command line for training, scoring and monitoring. Run from the project folder:

    python -m src.cli train data/income_model_ready.csv --target salstat --name income
    python -m src.cli approve <model_id> --by "Controller" --comment "Checked"
    python -m src.cli score new.csv --model income --out scored.csv

Exit codes: 0 = OK, 1 = error, 2 = drift or performance alert.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from src import forecasting as fc  # noqa: E402
from src import infer  # noqa: E402
from src import monitoring as mon  # noqa: E402
from src import service  # noqa: E402
from src import tuning  # noqa: E402
from src.data_pipeline import read_and_clean  # noqa: E402
from src.model_pipeline import suggest_features  # noqa: E402
from src.registry import Registry, sha256_file  # noqa: E402

ALGORITHMS = {
    "logistic": ("Logistic Regression", True), "tree": ("Decision Tree", True), "forest": ("Random Forest", True),
    "knn": ("K-Nearest Neighbors (KNN)", True), "bayes": ("Naïve Bayes", True),
    "linear": ("Linear Regression (OLS)", False), "ridge": ("Ridge Regression (L2)", False),
    "lasso": ("Lasso Regression (L1)", False), "elasticnet": ("ElasticNet Regression", False),
}


def _write(df, out):
    if out:
        path = Path(out)
        if path.suffix.lower() not in (".csv", ".parquet"):
            raise ValueError("--out must end in .csv or .parquet")
        if path.suffix.lower() == ".parquet":
            df.to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Saved: {path}")


def _alert(level) -> int:
    return 2 if level == mon.ALERT else 0


def train(reg, a):
    from src.machine_learning import train_and_eval_classifier, train_and_eval_regressor
    df = read_and_clean(a.file)
    if a.drop_duplicates:
        df = df.drop_duplicates()
    if a.target not in df.columns:
        raise ValueError(f"The target column '{a.target}' is not in the file.")
    if a.group and a.group not in df.columns:
        raise ValueError(f"The group column '{a.group}' is not in the file.")
    df = df.dropna(subset=[a.target])
    feats = a.features or [c for c in suggest_features(df, a.target, 30) if c != a.group]
    unknown = [c for c in feats if c not in df.columns or c == a.target]
    if unknown or not feats:
        raise ValueError(f"Invalid features: {unknown or 'none'}")
    algorithm, is_class = ALGORITHMS[a.algorithm]
    evaluate = train_and_eval_classifier if is_class else train_and_eval_regressor
    res = evaluate(df[feats], df[a.target], model_name=algorithm, groups=df[a.group] if a.group else None,
                   threshold=a.threshold, classification_mode="Soft Classification", positive=a.positive,
                   grid_search=a.tune is not None, search_size=a.tune)
    model_id = service.register_result(reg, a.name, res, algorithm=algorithm, target=a.target,
                                       is_classification=is_class, threshold=a.threshold, data_path=a.file, rows=len(df))
    m = reg.get(model_id)
    print(f"Model {model_id} ({m['name']} v{m['version']}, candidate)\nFeatures: {', '.join(feats)}")
    if len(m["classes"]) == 2:
        print(f"Precision, recall and the threshold are about: {m['classes'][1]}")
    for k, v in m["metrics"].items():
        print(f"  {k}: {v:.4f}")
    if res["search"]:
        print(f"Grid search: {tuning.in_words(res['search'])}")
    elif a.tune:
        print("Grid search: this model has no settings to search.")
    return 0


def approve(reg, a):
    reg.set_status(a.model_id, "approved", a.by, a.comment)
    print(f"Approved: {a.model_id}")
    return 0


def retire(reg, a):
    reg.set_status(a.model_id, "retired", a.by, a.comment)
    print(f"Retired: {a.model_id}")
    return 0


def models(reg, a):
    print(reg.query("SELECT model_id, name, version, algorithm, target, status, created_at FROM model "
                    "ORDER BY name, version").to_string(index=False))
    return 0


def score(reg, a):
    res = service.score_file(reg, reg.approved(a.model)["model_id"], a.file, a.key)
    print(f"Run {res['run_id']}: {len(res['scored']):,} rows scored, drift: {res['drift_level']}")
    for w in res["warnings"].itertuples():
        print(f"  Warning: {w.feature}: {w.issue}, {w.rows} rows ({w.detail})")
    _write(res["scored"], a.out)
    return _alert(res["drift_level"])


def add_actuals(reg, a):
    df = read_and_clean(a.file)
    absent = [c for c in (a.key, a.value) if c not in df.columns]
    if absent:
        raise ValueError(f"Missing columns: {', '.join(absent)}")
    if df[a.key].isna().any() or df[a.key].duplicated().any():
        raise ValueError(f"'{a.key}' must be filled in and unique for every row.")
    print("Outcomes: {matched} matched, {unmatched} without a prediction, {changed} changed".format(
        **reg.add_actuals(a.run_id, df[a.key], df[a.value])))
    return 0


def monitor(reg, a):
    runs = reg.query("SELECT r.run_id, r.started_at, r.row_count, r.drift_level FROM run r JOIN model m USING (model_id) "
                     "WHERE m.name = ? AND r.kind = 'scoring' AND r.status = 'ok' ORDER BY r.started_at DESC, r.rowid DESC",
                     (a.model,))
    if runs.empty:
        raise ValueError(f"No scoring runs for '{a.model}'.")
    last = runs.iloc[0]
    print(f"Latest run {last.run_id} ({last.started_at}), {last.row_count:,} rows, drift: {last.drift_level}")
    drift = reg.query("SELECT feature, measure, value, level FROM drift_metric WHERE run_id = ? AND level <> 'ok' "
                      "ORDER BY value DESC", (last.run_id,))
    print(drift.to_string(index=False) if len(drift) else "No features above the limits.")
    level = last.drift_level
    for run_id in runs.run_id:      # latest run that has outcomes
        now, comparison = service.run_performance(reg, run_id)
        if now:
            print(f"\nPerformance in run {run_id} ({now['n']:,} outcomes)\n{comparison.to_string(index=False)}")
            level = mon.worst([level, *comparison.level])
            break
    return _alert(level)


def forecast(reg, a):
    df = read_and_clean(a.file)
    cols = infer.budget_columns(df) or {"units": [], "cumulative": False, "through": None}
    cols.update({k: v for k, v in (("date", a.date), ("budget", a.budget), ("actual", a.actual)) if v})
    if a.amounts:
        cols["cumulative"] = a.amounts == "to-date"
    units = a.units or cols["units"]
    if not units or not all(cols.get(k) for k in ("date", "budget", "actual")):
        raise ValueError("Could not work out which columns hold date, budget, actual and unit. "
                         "Give them with --date, --budget, --actual and --units.")
    unknown = [c for c in (cols["date"], cols["budget"], cols["actual"], *units) if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown columns: {', '.join(unknown)}")
    with reg.run("forecast", input_name=Path(a.file).name, input_hash=sha256_file(a.file)) as run:
        monthly = fc.monthly_budget_actual(df, cols["date"], cols["budget"], cols["actual"], units, cols["cumulative"],
                                           cols["through"])
        res = fc.forecast_year(monthly, units, a.method)
        reg.save_forecast(run["run_id"], res["rows"])
        run.update(row_count=len(df), message=res["method"])
    t = res["total"]
    print(f"Columns used: date '{cols['date']}', budget '{cols['budget']}', actual '{cols['actual']}', "
          f"units {', '.join(map(str, units))}; amounts {'to date' if cols['cumulative'] else 'per period'}")
    print(f"Run {run['run_id']}: actuals through {res['origin']:%Y-%m}, method: {res['method']}")
    print(res["backtest"].to_string(index=False, float_format="%.2f"))
    print(f"Year-end forecast {t.forecast_year:,.0f} against budget {t.budget_year:,.0f}: variance {t.variance_year:+,.0f} "
          "(positive = overspend)")
    print(f"Indicative 80 % interval: {t.lower:,.0f} to {t.upper:,.0f}")
    _write(res["summary"], a.out)
    return 0


def verify_audit(reg, a):
    ok, message, head = reg.verify_audit(a.expect)
    print(f"{message}\nLatest hash: {head}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.cli", description="Train, score, monitor and audit models.")
    p.add_argument("--home", help="Folder for registry, models and log (default: mlops)")
    sub = p.add_subparsers(dest="command", required=True)

    def cmd(func, name, help_, *args):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(func=func)
        for flags, kw in args:
            s.add_argument(flags, **kw)

    req = {"required": True}
    cmd(train, "train", "Train and save a candidate model", ("file", {}), ("--target", req), ("--name", req),
        ("--algorithm", {"choices": list(ALGORITHMS), "default": "logistic"}), ("--features", {"nargs": "+"}),
        ("--group", {"help": "Column whose rows must stay together in the split, e.g. customer id"}),
        ("--threshold", {"type": float, "default": 0.5}),
        ("--positive", {"help": "The class to find, which precision, recall and the threshold are about. Default: 1, or the rarer class"}),
        ("--tune", {"nargs": "?", "const": tuning.QUICK, "choices": tuning.SIZES, "help": "Find the best settings with grid search. Quick when no size is given"}),
        ("--drop-duplicates", {"action": "store_true", "help": "Use rows that are equal in every column only once"}))
    for func, name in ((approve, "approve"), (retire, "retire")):
        cmd(func, name, f"{name.capitalize()} a model", ("model_id", {}), ("--by", req), ("--comment", req))
    cmd(models, "models", "List models")
    cmd(score, "score", "Score a file with the approved model", ("file", {}), ("--model", req),
        ("--key", {"help": "Unique row id, needed to match outcomes later"}), ("--out", {}))
    cmd(add_actuals, "add-actuals", "Register outcomes for a scoring run", ("run_id", {}), ("file", {}),
        ("--key", req), ("--value", req))
    cmd(monitor, "monitor", "Show drift and performance", ("--model", req))
    cmd(forecast, "forecast", "Year-end forecast from budget and actuals", ("file", {}), ("--units", {"nargs": "+"}),
        ("--date", {"help": "Date column (found from the values when left out)"}), ("--budget", {}), ("--actual", {}),
        ("--amounts", {"choices": ["to-date", "per-period"], "help": "Whether amounts are running totals"}),
        ("--method", {"choices": list(fc.METHODS)}), ("--out", {}))
    cmd(verify_audit, "verify-audit", "Check the audit trail", ("--expect", {"help": "Hash noted earlier"}))
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    reg = None
    try:
        reg = Registry(args.home)
        return args.func(reg, args)
    except Exception as e:
        if reg:
            reg.log.error("command %s failed: %s", args.command, e)
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
