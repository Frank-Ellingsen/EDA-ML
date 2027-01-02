"""Saving, scoring, monitoring and audit pages on top of the model registry."""
import os

import pandas as pd
import streamlit as st
from src.glossary import tip
from src import demo
from src import monitoring as mon
from src import service
from src import viz_style as ft
from src import viz_time as vt
from src.analytics import generate_ft_model_audit_pdf_bytes
from src.data_pipeline import read_and_clean
from src.model_pipeline import InputError
from src.registry import Registry
from src.ui.lazy_tabs import intro_tabs
from src.ui.lazy_tabs import intro_tabs

UPLOADS = os.path.join("data", "uploads")
LEVEL = {"ok": "🟢 OK", "watch": "🟡 Watch", "alert": "🔴 Alert", "unreliable": "⚪ Too few rows"}
STATUS = {"candidate": "Candidate", "approved": "Approved", "retired": "Retired"}


def save_upload(file) -> str:
    """Uploads get their own folder, so they never overwrite the datasets in data/."""
    demo.no_saving()
    os.makedirs(UPLOADS, exist_ok=True)
    path = os.path.join(UPLOADS, os.path.basename(file.name))
    with open(path, "wb") as f:
        f.write(file.getbuffer())
    return path


def _label(m) -> str:
    return f"{m['name']} v{m['version']} · {m['algorithm']} · {STATUS[m['status']]}"


def _models(reg):
    return reg.query("SELECT * FROM model ORDER BY created_at DESC, rowid DESC")


def save_model(key: str):
    """Shown below a trained model: saves the one last trained in this tab."""
    t = st.session_state.get(f"trained_{key}")
    if not t or demo.on():
        return
    st.divider()
    st.write(f"#### 💾 Save the model ({t['algorithm']}, target: {t['target']})")
    name = st.text_input("Model name", value=t["target"], key=f"save_name_{key}",
                         help="The same name gives a new version of the model.")
    if st.button("Save as candidate", key=f"btn_save_{key}", help=tip("btn_save_model")):
        try:
            model_id = service.register_result(Registry(), name, **t)
            st.success(f"Saved as {model_id}. Approve it under Monitoring before it is used from the command line.")
        except Exception as e:
            st.error(f"Could not save the model: {e}")


def scoring_tab():
    st.subheader("4. Predict on new data", help=tip("H: 4. Prediction"))
    st.markdown("The file must have the same columns the model was trained on. All rows are kept, and the run is logged.")
    if demo.on():
        st.info("This needs a saved model and a new file, so it only works in the full app.")
        return
    reg = Registry()
    models = _models(reg).query("status != 'retired'")
    if models.empty:
        st.info("No saved models yet. Train a model and save it first.")
        return
    options = {m["model_id"]: m for m in models.sort_values("status").to_dict("records")}    # approved first
    model_id = st.selectbox("Model", list(options), format_func=lambda i: _label(options[i]), key="score_model",
        help=tip("score_model"))
    if options[model_id]["status"] != "approved":
        st.warning("The model is not approved. Use the result for testing only.")
    file = st.file_uploader("New dataset (CSV, XLSX, Parquet)", type=["csv", "xlsx", "xlsm", "parquet"], key="uploader_unseen_file",
        help=tip("uploader_unseen_file"))
    if not file:
        return
    path = save_upload(file)
    try:
        columns = read_and_clean(path).columns.tolist()
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        return
    key = st.selectbox("Unique row ID (needed to add actual outcomes later)", [None] + columns,
                       format_func=lambda c: c or "Row number", key="score_key", help=tip("score_key"))
    if st.button("🚀 Calculate predictions", key="btn_score", help=tip("btn_score")):
        try:
            st.session_state["score_result"] = service.score_file(reg, model_id, path, key, allow_unapproved=True)
        except InputError as e:
            st.session_state.pop("score_result", None)
            st.error(f"The file does not fit the model: {e}")
        except Exception as e:
            st.session_state.pop("score_result", None)
            st.error(f"Error during prediction: {e}")
    res = st.session_state.get("score_result")
    if not res:
        return
    scored = res["scored"]
    st.success(f"Run {res['run_id']}: {len(scored):,} rows · drift from the training data: {LEVEL[res['drift_level']]}")
    if len(res["warnings"]):
        st.warning("Some values are new to the model. The predictions for these rows are less certain.")
        st.dataframe(res["warnings"], width="stretch", hide_index=True)
    st.dataframe(scored.head(20), width="stretch")
    st.download_button("📥 Download result (CSV)", scored.to_csv(index=False).encode("utf-8-sig"),
                       f"scored_{res['run_id']}.csv", "text/csv", key="dl_scored_csv", help=tip("dl_scored_csv"))


def _model_tab(reg, models):
    show = models[["model_id", "name", "version", "algorithm", "target", "status", "created_at", "created_by"]]
    st.dataframe(show.assign(status=show.status.map(STATUS)), width="stretch", hide_index=True)
    options = {m["model_id"]: m for m in models.to_dict("records")}
    m = reg.get(st.selectbox("Model", list(options), format_func=lambda i: _label(options[i]), key="mon_model",
        help=tip("mon_model")))
    left, right = st.columns(2)
    left.write("**Result on test data**")
    left.dataframe(pd.Series(m["metrics"], name="Value", dtype=float).round(4), width="stretch")
    right.write("**Traceability**")
    trace = {"Training file": m["data_name"], "File SHA-256": m["data_hash"], "Model file SHA-256": m["file_hash"],
             "Code version": m["code_commit"], "Packages": ", ".join(f"{k} {v}" for k, v in m["packages"].items()),
             "Features": ", ".join(m["features"]), "Threshold": m["threshold"] if m["is_classification"] else "-",
             "Precision and recall are about": m["classes"][1] if len(m["classes"]) == 2 else "-"}
    right.dataframe(pd.Series(trace, name="Value").astype(str), width="stretch")

    events = reg.query("SELECT at, actor, event, details FROM audit_event WHERE object = ? ORDER BY seq", (m["model_id"],))
    approval = events[events.event == "model_approved"].tail(1)
    trace["Status"] = STATUS[m["status"]] + (f" of {approval.actor.iloc[0]}, {approval['at'].iloc[0]}" if len(approval) else "")
    st.download_button("📄 Model report (PDF)", generate_ft_model_audit_pdf_bytes(
        _label(m), m["metrics"], traceability=trace), f"model_{m['model_id']}.pdf", "application/pdf", key="dl_model_pdf", help=tip("dl_model_pdf"))

    if m["status"] == "retired":
        return
    with st.form("status_form", clear_on_submit=True):
        st.write("**Approve or retire**")
        actor = st.text_input("Name or role", help=tip("Name or role"))
        comment = st.text_input("Reason", help=tip("Reason"))
        a, b = st.columns(2)
        ok = a.form_submit_button("✅ Approve", help=tip("btn_approve"), disabled=m["status"] == "approved")
        out = b.form_submit_button("Retire", help=tip("btn_retire"))
    if ok or out:
        try:
            reg.set_status(m["model_id"], "approved" if ok else "retired", actor, comment)
            st.rerun()
        except ValueError as e:
            st.error(str(e))


def _drift_tab(reg, models):
    names = models.name.unique().tolist()
    name = st.selectbox("Model name", names, key="mon_drift_name", help=tip("Drift"))
    runs = reg.query("SELECT r.run_id, r.model_id, r.started_at, r.row_count, r.drift_level, m.version FROM run r "
                     "JOIN model m USING (model_id) WHERE m.name = ? AND r.kind = 'scoring' AND r.status = 'ok' "
                     "ORDER BY r.started_at, r.rowid", (name,))
    if runs.empty:
        st.info("The model has not been used on new data yet.")
        return
    info = runs.set_index("run_id")
    run_id = st.selectbox("Run", runs.run_id[::-1].tolist(), key="mon_run", format_func=lambda i: (
        f"{info.started_at[i][:16].replace('T', ' ')} · v{info.version[i]} · {info.row_count[i]:,.0f} rows · {LEVEL[info.drift_level[i]]}"),
            help=tip("mon_run"))
    drift = reg.query("SELECT feature, measure, value, level FROM drift_metric WHERE run_id = ?", (run_id,))
    psi = drift[drift.measure == "psi"].set_index("feature")["value"]
    title = (f"{psi.idxmax()} has changed most since training" if psi.max() > mon.PSI_WATCH
             else "New data resembles the training data")
    st.pyplot(ft.ranked_barh(psi, title, f"PSI per feature · below {mon.PSI_WATCH} = stable, above {mon.PSI_ALERT} = alert",
                             fmt="{:.3f}"))
    if info.drift_level[run_id] == mon.UNRELIABLE:
        st.caption(f"Under {mon.MIN_ROWS} rows: the numbers are too uncertain to raise an alert.")
    found = drift[drift.level.isin([mon.WATCH, mon.ALERT])]
    if len(found):
        st.dataframe(found.assign(level=found.level.map(LEVEL)), width="stretch", hide_index=True)

    if len(runs) > 1:
        worst = reg.query("SELECT d.run_id, MAX(d.value) AS psi FROM drift_metric d JOIN run r USING (run_id) "
                          "JOIN model m USING (model_id) WHERE m.name = ? AND d.measure = 'psi' GROUP BY d.run_id", (name,))
        st.pyplot(vt.metric_over_runs(runs.merge(worst, on="run_id").rename(columns={"psi": "Highest PSI"}), ["Highest PSI"],
                                      "Largest change per run", "Highest PSI among features and prediction",
                                      [(mon.PSI_WATCH, "Watch"), (mon.PSI_ALERT, "Alert")]))

    st.divider()
    st.markdown("#### Accuracy when the outcome is known", help=tip("H: Accuracy when"))
    now, comparison = service.run_performance(reg, run_id)
    if now:
        st.caption(f"{now['n']:,} rows with known outcomes in this run")
        st.dataframe(comparison.assign(level=comparison.level.map(LEVEL)), width="stretch", hide_index=True)
        history = service.performance_history(reg, info.model_id[run_id])
        shown = [c for c in ("ROC-AUC", "Precision", "Recall", "MAE") if c in history]
        if len(history) > 1:
            st.pyplot(vt.metric_over_runs(history, shown, "Accuracy per run", "Measured against recorded outcomes"))
    file = st.file_uploader("Actual outcomes for the run (CSV, XLSX, Parquet)", type=["csv", "xlsx", "xlsm", "parquet"], key="uploader_actuals",
        help=tip("uploader_actuals"))
    if file:
        try:
            df = read_and_clean(save_upload(file))
            a, b = st.columns(2)
            key = a.selectbox("Row ID", df.columns, key="act_key", help=tip("act_key"))
            value = b.selectbox("Actual outcome", df.columns, index=len(df.columns) - 1, key="act_value", help=tip("act_value"))
            if st.button("Record outcomes", key="btn_actuals", help=tip("btn_actuals")):
                if df[key].isna().any() or df[key].duplicated().any():
                    st.error("Row ID must be filled in and unique.")
                else:
                    n = reg.add_actuals(run_id, df[key], df[value])
                    st.success(f"{n['matched']} rows matched, {n['unmatched']} without a prediction, {n['changed']} changed. "
                               "The numbers above update at the next view.")
        except Exception as e:
            st.error(f"Could not record the outcomes: {e}")


def _log_tab(reg):
    st.write("#### Runs")
    st.dataframe(reg.query("SELECT started_at, kind, status, model_id, input_name, row_count, seconds, drift_level, os_user, "
                           "message, run_id FROM run ORDER BY started_at DESC, rowid DESC LIMIT 500"),
                 width="stretch", hide_index=True)
    st.markdown("#### Audit trail", help=tip("H: Audit trail"))
    noted = st.text_input("Checksum noted earlier (optional)", key="audit_expected", help=tip("audit_expected")).strip()
    ok, message, head = reg.verify_audit(noted or None)
    (st.success if ok else st.error)(f"{'The chain is intact' if ok else 'The check failed'}: {message}")
    st.caption("Note the checksum somewhere else. Without it, events removed at the end cannot be detected.")
    st.code(head, language=None)
    events = reg.query("SELECT * FROM audit_event ORDER BY seq DESC")
    st.dataframe(events.head(500), width="stretch", hide_index=True)
    st.download_button("📥 Download audit trail (CSV)", events.to_csv(index=False).encode("utf-8-sig"),
                       "audit_trail.csv", "text/csv", key="dl_audit", help=tip("dl_audit"))


def render():
    reg = Registry()
    models = _models(reg)
    tab_models, tab_drift, tab_log = intro_tabs(["🗂️ Models and approval", "📡 Monitoring", "🧾 Log and audit"])
    for tab, page in ((tab_models, _model_tab), (tab_drift, _drift_tab)):
        with tab:
            if models.empty:
                st.info("No saved models yet. Train a model under Machine learning and save it.")
            else:
                page(reg, models)
    with tab_log:
        _log_tab(reg)
