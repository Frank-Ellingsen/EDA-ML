"""The guided way through machine learning: set a goal, see where you are, and go straight to the next step."""
import os

import streamlit as st

from src import model_advice as advice
from src import demo
from src import readiness
from src import workflow as wf
from src.glossary import tip
from src.registry import Registry
from src.scan import GROUPS, PREDICT, UNUSUAL
from src.ui import facts, navigation, prepare_page
from src.ui.anomaly_page import METHOD as ANOMALY
from src.ui.anomaly_page import REAL
from src.ui.cache import cache_data

PAGE = "ML workflow"
ON = (PAGE, "Data quality", "Explore data", "Statistics", "Business analysis", "Machine learning")
WAY = {PREDICT: "I know the answer for old rows, such as price or yes/no, and want it for new ones.", GROUPS: "I do not know which types exist, and want the app to find them.", UNUSUAL: "I want to find rows that may be errors, fraud or special cases."}


def goal(table) -> dict | None:
    return st.session_state.get("goals", {}).get(table)


def set_goal(table, new: dict, numbers: list = ()) -> None:
    """Keeps the goal for this table, and fills it in on the pages where the work is done."""
    st.session_state.setdefault("goals", {})[table] = new
    if new["kind"] == PREDICT:
        key = "cls" if new["classification"] else "reg"
        if st.session_state.get("kept_choices", {}).get(key, {}).get("values", {}).get(f"ml_{key}_target") != new["target"]:
            st.session_state.get("kept_choices", {}).pop(key, None)
        st.session_state[f"ml_{key}_target"] = new["target"]
        navigation.open_tab("open_ml", "🎯 Supervised Classification" if new["classification"] else "📈 Supervised Regression")
    else:
        if new.get("features"):
            st.session_state["mselect_uns_feats"] = [c for c in new["features"] if c in numbers] or list(numbers[:4])
        if new["kind"] == UNUSUAL:
            st.session_state["select_uns_algo"] = ANOMALY
        elif st.session_state.get("select_uns_algo") == ANOMALY:
            del st.session_state["select_uns_algo"]
        navigation.open_tab("open_ml", "🔍 Unsupervised Learning & PCA")


def from_scan(table, found: dict, classes: list, numbers: list) -> None:
    """Starts the workflow from a step in the suggested path."""
    new = dict(found)
    if new["kind"] == PREDICT:
        new["classification"] = new["target"] in classes
        measure = next(iter(wf.MEASURES[new["classification"]]))
        new |= {"measure": measure, "limit": wf.MEASURES[new["classification"]][measure][2]}
    set_goal(table, new, numbers)
    navigation.go(PAGE)


@cache_data(show_spinner=False, max_entries=6)
def _state(df) -> dict:
    return {"rows": len(df), "gaps": int(df.isna().any().sum()), "repeated": int(df.duplicated().sum())}


def _facts(df, table, path, aim: dict | None) -> dict:
    """What is known now, gathered from the pages."""
    s, own = st.session_state, prepare_page.labels(path)
    out = {**_state(df), "handled": s.get("missing_done") or ""}
    if aim is None:
        return out
    if aim["kind"] == PREDICT:
        key = "cls" if aim["classification"] else "reg"
        ready, run = s.get(f"{key}_ready"), s.get(f"{key}_run")
        if ready and ready["table"] == table and ready["target"] == aim["target"]:
            out |= {"checked": True, "bad": [f.check.lower() for f in ready["found"] if f.status == readiness.BAD], "watch": sum(f.status == readiness.WATCH for f in ready["found"])}
        if run and run["table"] == table and run["target"] == aim["target"] and run["rows"] == len(df):
            found = advice.review(run["res"], aim["classification"], run["effective"])
            first = next(f for f in found if f.check == "Better than guessing")
            out |= {"result": run["res"]["metrics"], "algorithm": run["settings"]["model_name"], "tried": run.get("tried") is not None or bool(run["res"].get("search")), "verdict": advice.verdict(found), "baseline": first.measured.rstrip(".")}
        if demo.on():
            return out
        try:
            reg = Registry()
            mine = reg.query("SELECT model_id, status FROM model WHERE target = ? AND data_name = ? AND status != 'retired'", (str(aim["target"]), os.path.basename(str(path).split("|")[0])))
            if len(mine):
                runs = reg.query("SELECT r.drift_level FROM run r JOIN model m USING (model_id) WHERE m.target = ? AND m.data_name = ? AND r.kind = 'scoring' AND r.status = 'ok' ORDER BY r.started_at, r.rowid",
                                 (str(aim["target"]), os.path.basename(str(path).split("|")[0])))
                out |= {"saved": True, "approved": bool((mine.status == "approved").any()), "scored": len(runs) > 0, "drift": runs.drift_level.iloc[-1] if len(runs) else None}
        except Exception as e:
            st.caption(f"Saved models could not be read: {e}")
        return out
    if aim["kind"] == GROUPS:
        kept = s.get("clusters")
        if kept and kept["basis"][0] == table:
            out |= {"groups": len(kept["profile"].distance.drop("-1", errors="ignore")), "silhouette": kept["found"].get("silhouette_score")}
        out |= {"compared": (s.get("compared") or (None,))[0] == table, "explained": "cluster" in s.get("interpreted", {})}
        out["label"] = next((x for x in own if x in df), None)
    else:
        kept = s.get("anomalies")
        if kept and kept["basis"][0] == table:
            out |= {"marked": kept["found"]["count"], "judged": (len(kept["judged"]), sum(v == REAL for v in kept["judged"].values()))}
        out["label"] = next((x for x in own if x in df), None)
    return out


def _steps(df, table, path) -> list:
    aim = goal(table)
    return wf.stages(aim, st.session_state.get("seen", {}).get(table, set()), _facts(df, table, path, aim))


def _open(stage: wf.Stage) -> None:
    if stage.tab:
        navigation.open_tab(*stage.tab)
    navigation.go(stage.page)


def bar(df, table, path, page: str) -> None:
    """One line on the pages in the workflow: where you are, and what comes next. Shown when a goal is set."""
    if page not in ON:
        return
    st.session_state.setdefault("seen", {}).setdefault(table, set()).add(page)
    if page == PAGE or goal(table) is None:
        return
    st.session_state["bar_place"] = st.container(border=True)


def fill_bar(df, table, path, page: str) -> None:
    """Fills in the line after the page is drawn, so that it shows what was just done."""
    place = st.session_state.pop("bar_place", None)
    if place is None:
        return
    steps = _steps(df, table, path)
    i = wf.current(steps)
    a, b, c = place.columns([6, 2, 2], vertical_alignment="center")
    a.markdown("".join(wf.ICON[s.status] for s in steps) + ("  All eight steps are done." if i is None else f"  **Step {i + 1} of {len(steps)}: {steps[i].name}.** {steps[i].said}"))
    b.button("Show the workflow", key="btn_workflow", on_click=navigation.go, args=(PAGE,), width="stretch", help=tip("btn_workflow"))
    if i is not None:
        c.button("Go to this step", key="btn_workflow_next", type="primary", on_click=_open, args=(steps[i],), disabled=steps[i].page == page and page != "Machine learning", width="stretch", help=tip("btn_workflow_next"))


def render(df, targets: list, numbers: list, table, path) -> None:
    aim = goal(table)
    st.caption("The app follows what you do and points to the next step. You can go back at any time: a poor result often means better columns or another question.")
    _goal(df, targets, numbers, table, aim)
    steps = _steps(df, table, path)
    i = wf.current(steps)
    done = sum(s.status == wf.DONE for s in steps)
    st.progress(done / len(steps), f"{done} of {len(steps)} steps done")
    for n, s in enumerate(steps):
        with st.container(border=True):
            a, b = st.columns([6, 2], vertical_alignment="center")
            a.markdown(f"{wf.ICON[s.status]} **{n + 1}. {s.name}** — {s.said}")
            a.caption(s.about)
            if n:
                b.button("Go to this step" if n == i else "Open", key=f"btn_step_{n}", type="primary" if n == i else "secondary", on_click=_open, args=(s,), disabled=aim is None, width="stretch", help=tip("btn_workflow_next"))
    st.caption("Steps are judged from what is done in this session, and from saved models. The goal is forgotten when the app is closed.")


def _goal(df, targets, numbers, table, aim) -> None:
    with st.expander("🎯 The goal", expanded=aim is None):
        first = aim or {}
        kind = st.radio("What do you want to do?", wf.KINDS, index=wf.KINDS.index(first.get("kind", PREDICT)), captions=[WAY[k] for k in wf.KINDS], key=f"goal_kind_{table}", help=tip("goal_kind"))
        new = {"kind": kind}
        if kind == PREDICT:
            if not targets:
                st.info("The table has no column to predict.")
                return
            a, b, c = st.columns(3)
            target = a.selectbox("Column to predict", targets, index=targets.index(first["target"]) if first.get("target") in targets else 0, key=f"goal_target_{table}", help=tip("Target column"))
            classes = facts.class_targets(df)
            is_class = target in classes or target not in numbers
            measure = b.selectbox("Judge it by", list(wf.MEASURES[is_class]), index=list(wf.MEASURES[is_class]).index(first["measure"]) if first.get("measure") in wf.MEASURES[is_class] else 0, key=f"goal_measure_{table}_{is_class}", help=tip("goal_measure"))
            _, higher, start = wf.MEASURES[is_class][measure]
            if start is None:
                y = df[target].dropna().astype(float)
                start = float(f"{0.6 * (y - y.mean()).abs().mean() if measure == 'MAE' else 0.6 * y.std():.3g}")
            limit = c.number_input("At least" if higher else "At most", value=float(first["limit"]) if first.get("measure") == measure and first.get("target") == target else start, min_value=0.0, key=f"goal_limit_{table}_{target}_{measure}", help=tip("goal_limit"))
            st.caption(f"{target} is predicted as {'a class' if is_class else 'a number'}." + (" Accuracy looks good when one class is rare, even if the model never finds it. F1 or recall is safer." if measure == "Accuracy" else ""))
            new |= {"target": target, "classification": is_class, "measure": measure, "limit": limit}
        elif len(numbers) < 2:
            st.info("This needs at least two numeric columns.")
            return
        elif first.get("features") and first.get("kind") != PREDICT:
            new["features"] = first["features"]
        st.button("Set the goal" if aim is None else "Change the goal", key="btn_goal", type="primary", on_click=set_goal, args=(table, new, numbers), disabled=new == aim, help=tip("btn_goal"))
