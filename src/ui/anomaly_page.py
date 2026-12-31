"""Machine learning, unusual rows: found, explained, looked at in 2D and 3D, and judged by a person."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import cluster_choice as cc
from src import interpret
from src.glossary import tip
from src.ui import group_tools
from src.ui.cache import cache_data
from src.ui.interpret_box import explain

METHOD = "Anomaly Detection"
REAL, FALSE, OPEN = "Real problem", "False alarm", "Not checked"


@cache_data(show_spinner=False, max_entries=4)
def _suits(df, columns: tuple):
    return cc.suits(df, list(columns))


@cache_data(show_spinner=False, max_entries=8)
def _eps(df, columns: tuple, need: int) -> tuple:
    return cc.suggest_eps(df, list(columns), need)


def _distance(place, ready, features) -> tuple:
    """The two settings of DBSCAN, filled in from the data. The number of unusual rows follows from them."""
    st.session_state.setdefault("anomaly_need", cc.neighbours_needed(len(features)))
    need = place.slider("Neighbours needed", 3, 40, key="anomaly_need", help=tip("anomaly_need"))
    start, most = _eps(ready, tuple(features), need)
    basis = (st.session_state["anomaly_for"], tuple(ready.columns), float(ready.sum(numeric_only=True).sum()), need)
    if "anomaly_eps" not in st.session_state or st.session_state.get("anomaly_eps_for") != basis:
        st.session_state["anomaly_eps"], st.session_state["anomaly_eps_for"] = start, basis
    top = max(most, start + 0.05)
    st.session_state["anomaly_eps"] = min(st.session_state["anomaly_eps"], top)
    eps = place.slider("Distance (eps)", 0.01, top, step=0.01, key="anomaly_eps", help=tip("anomaly_eps"))
    place.caption(f"Suggested from the data: {start:g}. A shorter distance marks more rows.")
    return eps, need


def render(df, features: list, logs: list, table, path) -> None:
    if len(features) < 2:
        st.info("Choose at least 2 columns.")
        return
    ready = cc.with_logs(df[features], logs)
    try:
        best, why = _suits(ready, tuple(features))
    except ValueError as e:
        st.info(str(e))
        return
    st.info(f"**{best}** fits these numbers. {why}")
    a, b = st.columns(2)
    if "anomaly_method" not in st.session_state or st.session_state.get("anomaly_for") != (table, tuple(features)):
        st.session_state["anomaly_method"], st.session_state["anomaly_for"] = best, (table, tuple(features))
    method = a.radio("Method", [cc.FOREST, cc.LOCAL, cc.BOTH, cc.SPARSE], key="anomaly_method", help=tip("anomaly_method"))
    st.session_state.setdefault("anomaly_share", 3.0)
    if dense := method == cc.SPARSE:
        limit = _distance(b, ready, features)
    else:
        limit = b.slider("Share of the rows to mark", 0.5, 20.0, step=0.5, format="%.1f%%", key="anomaly_share", help=tip("anomaly_share")) / 100
    how = {"eps": limit[0], "need": limit[1]} if dense else {"share": limit}
    basis = (table, tuple(features), tuple(logs), method, limit, len(df))
    if st.button("🚀 Find unusual rows", key="btn_run_anomaly", help=tip("btn_run_anomaly")):
        try:
            with st.spinner("Looking for unusual rows..."):
                found = cc.anomalies(ready, features, method, **how)
        except ValueError as e:
            st.warning(str(e))
            return
        if logs and found["count"]:             # the reasons are easier to read in the original numbers
            found["top"][features] = df.loc[found["top"].index, features]
        st.session_state["anomalies"] = {"basis": basis, "found": found, "judged": {}, "second": cc.second_opinion(ready, features, found)}
    kept = st.session_state.get("anomalies")
    if not kept or kept["basis"] != basis:
        return
    found = kept["found"]
    st.success(f"{found['count']:,} of {found['rows']:,} rows are marked as unusual. They are candidates to look at, not proven errors.")
    if kept.get("second") and kept["second"][1] < 0.3 * kept["second"][2]:
        other, both, count = kept["second"]
        st.warning(f"**The methods disagree:** {other} marks only {both:,} of these {count:,} rows. {cc.LOCAL} finds rows that differ from their neighbours, and misses unusual rows that lie close to each other. "
                   f"{cc.FOREST} finds rows far from the rest. Try both, and look at the rows before you trust one of them.")
    if dense:
        with st.expander("How the distance was chosen"):
            fig = cc.distance_plot(ready, features, limit[0], limit[1] - 1)
            st.pyplot(fig)
            plt.close(fig)
    if not found["count"]:
        st.info("Every row lies in or next to a dense area. A shorter distance marks more rows." if dense else "No row was marked by both methods. Mark a larger share to look for more.")
        return
    labels = pd.Series(found["labels"], index=found["index"])
    group_tools.as_labels(df, labels, features, path, "Unusual row", "anomaly")
    a, b = st.columns(2)
    for place, draw in ((a, cc.score_plot), (b, cc.anomaly_map)):
        fig = draw(found)
        place.pyplot(fig)
        plt.close(fig)
    group_tools.space(df, features, labels, logs, "anomaly")
    _review(df, kept, features)
    explain("anomaly", interpret.anomalies(found, features) + _said(kept), False)


def _review(df, kept, features) -> None:
    """The human in the loop: what was marked is judged, and the share of false alarms is shown."""
    st.markdown("#### 👀 The unusual rows, most unusual first", help=tip("H: 👀 The unusual"))
    top = kept["found"]["top"].head(200)
    rest = [c for c in df.columns if c not in features]
    show = top[["Score", "Why"]].join(df.loc[top.index, [*features, *rest]])
    show.insert(0, "Judgement", [kept["judged"].get(i, OPEN) for i in show.index])
    new = st.data_editor(show, key=f"anomaly_review_{hash(kept['basis'])}", width="stretch", disabled=[c for c in show.columns if c != "Judgement"], column_config={
        "Judgement": st.column_config.SelectboxColumn(options=[OPEN, REAL, FALSE], required=True, help="What you found when you looked at the row."),
        "Score": st.column_config.NumberColumn(format="%.1f", help="100 = the most unusual row."), "Why": st.column_config.TextColumn(width="large")})
    kept["judged"] = {i: v for i, v in new["Judgement"].items() if v != OPEN}
    if kept["judged"]:
        real = sum(v == REAL for v in kept["judged"].values())
        more, fewer = ("Shorten the distance", "Lengthen the distance") if kept["found"]["method"] == cc.SPARSE else ("Mark a larger share", "Mark a smaller share")
        st.info(f"You have judged {len(kept['judged'])} of {kept['found']['count']:,} rows: {real} real problem{'' if real == 1 else 's'}, {len(kept['judged']) - real} false alarms. "
                + (f"{more} to look for more." if real / len(kept["judged"]) >= 0.5 else f"{fewer}, or leave out columns that cause false alarms."))
    st.download_button("Download the unusual rows", lambda: new.to_csv(index=True, index_label="Row").encode("utf-8-sig"), file_name="unusual_rows.csv", mime="text/csv", key="btn_dl_anomaly", on_click="ignore", help=tip("btn_dl_anomaly"))


def _said(kept) -> str:
    judged = kept["judged"]
    return f"\nChecked by a person: {len(judged)} rows, {sum(v == REAL for v in judged.values())} real problems." if judged else "\nNo row has been checked by a person yet."
