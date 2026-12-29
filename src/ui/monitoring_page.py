"""Saving, scoring, monitoring and audit pages on top of the model registry."""
import os

import pandas as pd
import streamlit as st

from src.glossary import tip
from src import monitoring as mon
from src import service
from src import viz_style as ft
from src import viz_time as vt
from src.analytics import generate_ft_model_audit_pdf_bytes
from src.data_pipeline import read_and_clean
from src.model_pipeline import InputError
from src.registry import Registry

UPLOADS = os.path.join("data", "uploads")
LEVEL = {"ok": "🟢 OK", "watch": "🟡 Følg med", "alert": "🔴 Varsel", "unreliable": "⚪ For få rader"}
STATUS = {"candidate": "Kandidat", "approved": "Godkjent", "retired": "Utfaset"}


def save_upload(file) -> str:
    """Uploads get their own folder, so they never overwrite the datasets in data/."""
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
    if not t:
        return
    st.divider()
    st.write(f"#### 💾 Lagre modellen ({t['algorithm']}, mål: {t['target']})")
    name = st.text_input("Modellnavn", value=t["target"], key=f"save_name_{key}",
                         help="Samme navn gir ny versjon av modellen.")
    if st.button("Lagre som kandidat", key=f"btn_save_{key}"):
        try:
            model_id = service.register_result(Registry(), name, **t)
            st.success(f"Lagret som {model_id}. Godkjenn den under PART VI før den brukes fra kommandolinjen.")
        except Exception as e:
            st.error(f"Kunne ikke lagre modellen: {e}")


def scoring_tab():
    st.subheader("4. Prediksjon på nye data", help=tip("H: 4. Prediksjon"))
    st.markdown("Filen må ha de samme kolonnene som modellen ble trent på. Alle rader beholdes, og kjøringen logges.")
    reg = Registry()
    models = _models(reg).query("status != 'retired'")
    if models.empty:
        st.info("Ingen lagrede modeller ennå. Tren en modell og lagre den først.")
        return
    options = {m["model_id"]: m for m in models.sort_values("status").to_dict("records")}    # approved first
    model_id = st.selectbox("Modell", list(options), format_func=lambda i: _label(options[i]), key="score_model",
        help=tip("score_model"))
    if options[model_id]["status"] != "approved":
        st.warning("Modellen er ikke godkjent. Bruk resultatet bare til test.")
    file = st.file_uploader("Nytt datasett (CSV, XLSX, Parquet)", type=["csv", "xlsx", "parquet"], key="uploader_unseen_file",
        help=tip("uploader_unseen_file"))
    if not file:
        return
    path = save_upload(file)
    try:
        columns = read_and_clean(path).columns.tolist()
    except Exception as e:
        st.error(f"Kunne ikke lese filen: {e}")
        return
    key = st.selectbox("Unik rad-ID (trengs for å koble på fasit senere)", [None] + columns,
                       format_func=lambda c: c or "Radnummer", key="score_key", help=tip("score_key"))
    if st.button("🚀 Beregn prediksjoner", key="btn_score"):
        try:
            st.session_state["score_result"] = service.score_file(reg, model_id, path, key, allow_unapproved=True)
        except InputError as e:
            st.session_state.pop("score_result", None)
            st.error(f"Filen passer ikke til modellen: {e}")
        except Exception as e:
            st.session_state.pop("score_result", None)
            st.error(f"Feil under prediksjon: {e}")
    res = st.session_state.get("score_result")
    if not res:
        return
    scored = res["scored"]
    st.success(f"Kjøring {res['run_id']}: {len(scored):,} rader · avvik fra treningsdata: {LEVEL[res['drift_level']]}")
    if len(res["warnings"]):
        st.warning("Noen verdier er nye for modellen. Prediksjonene for disse radene er mer usikre.")
        st.dataframe(res["warnings"], width="stretch", hide_index=True)
    st.dataframe(scored.head(20), width="stretch")
    st.download_button("📥 Last ned resultat (CSV)", scored.to_csv(index=False).encode("utf-8-sig"),
                       f"scored_{res['run_id']}.csv", "text/csv", key="dl_scored_csv")


def _model_tab(reg, models):
    show = models[["model_id", "name", "version", "algorithm", "target", "status", "created_at", "created_by"]]
    st.dataframe(show.assign(status=show.status.map(STATUS)), width="stretch", hide_index=True)
    options = {m["model_id"]: m for m in models.to_dict("records")}
    m = reg.get(st.selectbox("Modell", list(options), format_func=lambda i: _label(options[i]), key="mon_model",
        help=tip("mon_model")))
    left, right = st.columns(2)
    left.write("**Resultat på testdata**")
    left.dataframe(pd.Series(m["metrics"], name="Verdi", dtype=float).round(4), width="stretch")
    right.write("**Sporbarhet**")
    trace = {"Treningsfil": m["data_name"], "Filens SHA-256": m["data_hash"], "Modellfilens SHA-256": m["file_hash"],
             "Kodeversjon": m["code_commit"], "Pakker": ", ".join(f"{k} {v}" for k, v in m["packages"].items()),
             "Features": ", ".join(m["features"]), "Terskel": m["threshold"] if m["is_classification"] else "-"}
    right.dataframe(pd.Series(trace, name="Verdi").astype(str), width="stretch")

    events = reg.query("SELECT at, actor, event, details FROM audit_event WHERE object = ? ORDER BY seq", (m["model_id"],))
    approval = events[events.event == "model_approved"].tail(1)
    trace["Status"] = STATUS[m["status"]] + (f" av {approval.actor.iloc[0]}, {approval['at'].iloc[0]}" if len(approval) else "")
    st.download_button("📄 Modellrapport (PDF)", generate_ft_model_audit_pdf_bytes(
        _label(m), m["metrics"], traceability=trace), f"model_{m['model_id']}.pdf", "application/pdf", key="dl_model_pdf")

    if m["status"] == "retired":
        return
    with st.form("status_form", clear_on_submit=True):
        st.write("**Godkjenn eller fas ut**")
        actor = st.text_input("Navn eller rolle", help=tip("Navn eller rolle"))
        comment = st.text_input("Begrunnelse", help=tip("Begrunnelse"))
        a, b = st.columns(2)
        ok = a.form_submit_button("✅ Godkjenn", disabled=m["status"] == "approved")
        out = b.form_submit_button("Fas ut")
    if ok or out:
        try:
            reg.set_status(m["model_id"], "approved" if ok else "retired", actor, comment)
            st.rerun()
        except ValueError as e:
            st.error(str(e))


def _drift_tab(reg, models):
    names = models.name.unique().tolist()
    name = st.selectbox("Modellnavn", names, key="mon_drift_name", help=tip("Drift"))
    runs = reg.query("SELECT r.run_id, r.model_id, r.started_at, r.row_count, r.drift_level, m.version FROM run r "
                     "JOIN model m USING (model_id) WHERE m.name = ? AND r.kind = 'scoring' AND r.status = 'ok' "
                     "ORDER BY r.started_at, r.rowid", (name,))
    if runs.empty:
        st.info("Modellen har ikke vært brukt på nye data ennå.")
        return
    info = runs.set_index("run_id")
    run_id = st.selectbox("Kjøring", runs.run_id[::-1].tolist(), key="mon_run", format_func=lambda i: (
        f"{info.started_at[i][:16].replace('T', ' ')} · v{info.version[i]} · {info.row_count[i]:,.0f} rader · {LEVEL[info.drift_level[i]]}"),
            help=tip("mon_run"))
    drift = reg.query("SELECT feature, measure, value, level FROM drift_metric WHERE run_id = ?", (run_id,))
    psi = drift[drift.measure == "psi"].set_index("feature")["value"]
    title = (f"{psi.idxmax()} har endret seg mest siden trening" if psi.max() > mon.PSI_WATCH
             else "Nye data ligner på treningsdataene")
    st.pyplot(ft.ranked_barh(psi, title, f"PSI per feature · under {mon.PSI_WATCH} = stabilt, over {mon.PSI_ALERT} = varsel",
                             fmt="{:.3f}"))
    if info.drift_level[run_id] == mon.UNRELIABLE:
        st.caption(f"Under {mon.MIN_ROWS} rader: tallene er for usikre til å gi varsel.")
    found = drift[drift.level.isin([mon.WATCH, mon.ALERT])]
    if len(found):
        st.dataframe(found.assign(level=found.level.map(LEVEL)), width="stretch", hide_index=True)

    if len(runs) > 1:
        worst = reg.query("SELECT d.run_id, MAX(d.value) AS psi FROM drift_metric d JOIN run r USING (run_id) "
                          "JOIN model m USING (model_id) WHERE m.name = ? AND d.measure = 'psi' GROUP BY d.run_id", (name,))
        st.pyplot(vt.metric_over_runs(runs.merge(worst, on="run_id").rename(columns={"psi": "Høyeste PSI"}), ["Høyeste PSI"],
                                      "Største endring per kjøring", "Høyeste PSI blant features og prediksjon",
                                      [(mon.PSI_WATCH, "Følg med"), (mon.PSI_ALERT, "Varsel")]))

    st.divider()
    st.markdown("#### Treffsikkerhet når fasiten er kjent", help=tip("H: Treffsikkerhet når"))
    now, comparison = service.run_performance(reg, run_id)
    if now:
        st.caption(f"{now['n']:,} rader med fasit i denne kjøringen")
        st.dataframe(comparison.assign(level=comparison.level.map(LEVEL)), width="stretch", hide_index=True)
        history = service.performance_history(reg, info.model_id[run_id])
        shown = [c for c in ("ROC-AUC", "Precision", "Recall", "MAE") if c in history]
        if len(history) > 1:
            st.pyplot(vt.metric_over_runs(history, shown, "Treffsikkerhet per kjøring", "Målt mot registrert fasit"))
    file = st.file_uploader("Fasit for kjøringen (CSV, XLSX, Parquet)", type=["csv", "xlsx", "parquet"], key="uploader_actuals",
        help=tip("uploader_actuals"))
    if file:
        try:
            df = read_and_clean(save_upload(file))
            a, b = st.columns(2)
            key = a.selectbox("Rad-ID", df.columns, key="act_key", help=tip("act_key"))
            value = b.selectbox("Faktisk utfall", df.columns, index=len(df.columns) - 1, key="act_value", help=tip("act_value"))
            if st.button("Registrer fasit", key="btn_actuals"):
                if df[key].isna().any() or df[key].duplicated().any():
                    st.error("Rad-ID må være utfylt og unik.")
                else:
                    n = reg.add_actuals(run_id, df[key], df[value])
                    st.success(f"{n['matched']} rader koblet, {n['unmatched']} uten prediksjon, {n['changed']} endret. "
                               "Tallene over oppdateres ved neste visning.")
        except Exception as e:
            st.error(f"Kunne ikke registrere fasit: {e}")


def _log_tab(reg):
    st.write("#### Kjøringer")
    st.dataframe(reg.query("SELECT started_at, kind, status, model_id, input_name, row_count, seconds, drift_level, os_user, "
                           "message, run_id FROM run ORDER BY started_at DESC, rowid DESC LIMIT 500"),
                 width="stretch", hide_index=True)
    st.markdown("#### Revisjonsspor", help=tip("H: Revisjonsspor"))
    noted = st.text_input("Tidligere notert kontrollsum (valgfritt)", key="audit_expected", help=tip("audit_expected")).strip()
    ok, message, head = reg.verify_audit(noted or None)
    (st.success if ok else st.error)(f"{'Kjeden er hel' if ok else 'Kontrollen feilet'}: {message}")
    st.caption("Noter kontrollsummen et annet sted. Uten den kan ikke fjernede hendelser på slutten oppdages.")
    st.code(head, language=None)
    events = reg.query("SELECT * FROM audit_event ORDER BY seq DESC")
    st.dataframe(events.head(500), width="stretch", hide_index=True)
    st.download_button("📥 Last ned revisjonsspor (CSV)", events.to_csv(index=False).encode("utf-8-sig"),
                       "audit_trail.csv", "text/csv", key="dl_audit")


def render():
    reg = Registry()
    models = _models(reg)
    tab_models, tab_drift, tab_log = st.tabs(["🗂️ Modeller og godkjenning", "📡 Overvåking", "🧾 Logg og revisjon"])
    for tab, page in ((tab_models, _model_tab), (tab_drift, _drift_tab)):
        with tab:
            if models.empty:
                st.info("Ingen lagrede modeller ennå. Tren en modell i PART III og lagre den.")
            else:
                page(reg, models)
    with tab_log:
        _log_tab(reg)
