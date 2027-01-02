"""The box on the start page that says which types of analysis suit the open file, and why."""
import streamlit as st

from src import infer, suited
from src.glossary import tip
from src.ui import facts, workflow_page
from src.ui.cache import cache_data
from src.ui.navigation import go

BADGE = {suited.STRONG: "green", suited.POSSIBLE: "blue", suited.WEAK: "gray"}


@cache_data(show_spinner="Finding the analysis that suits the file …", max_entries=16)
def advice(df, _steps: list, target=None) -> suited.Advice:
    """`_steps` follows from the table, so it is not compared."""
    dates = infer.date_columns(df)
    return suited.rank(df, _steps, facts.class_targets(df), facts.measures(df), dates, facts.budget_columns(df) if dates else None, infer.text_columns(df), target)


def _open(fit: suited.Fit, table, df) -> None:
    """Fills in the columns on the page, and opens it."""
    if fit.goal.get("kind"):
        workflow_page.from_scan(table, fit.goal, facts.class_targets(df), facts.measures(df))
        return
    if fit.kind == suited.FORECAST:
        st.session_state["ts_date_col_select"] = st.session_state["ts_u_date"] = fit.goal["date"]
        st.session_state["ts_target_select"] = st.session_state["ts_u_target_select"] = fit.goal["value"]
    if fit.kind == suited.AB:
        st.session_state["ab_group"] = fit.goal["group"]
    go(fit.page)


def render(df, table: str, steps: list) -> suited.Advice:
    key = f"suited_target_{table}"            # another file gets its own choice
    first = advice(df, steps)
    chosen = st.session_state.get(key)
    got = advice(df, steps, chosen) if chosen in first.choices and chosen != first.target else first
    st.subheader("Best suited for", help=tip("H: Best suited for"))
    if got.warning:
        st.warning(got.warning)
    asked = suited.CLASSIFY if got.target in facts.class_targets(df) else suited.REGRESS
    for i, fit in enumerate(got.shown(asked if got is not first else None)):
        with st.container(border=True):
            a, b = st.columns([6, 2], vertical_alignment="center")
            a.markdown(f"**{i + 1}. {fit.kind}** :{BADGE[fit.level]}-badge[{fit.level} fit]")
            a.caption(f"{fit.why}\n\n**Start with:** {fit.start}")
            b.button(fit.page, key=f"suited_{i}", type="primary" if i == 0 else "secondary", width="stretch", on_click=_open, args=(fit, table, df), help=tip("suited_open"))
    if got.choices:
        st.selectbox("Column to predict", got.choices, index=got.choices.index(first.target) if first.target in got.choices else None, key=key,
                     placeholder="Choose a column", help=tip("suited_target"))
    rest = [f for f in got.fits if f not in got.shown(asked if got is not first else None)]
    if rest:
        st.caption("**Also:** " + ", ".join(f"{f.kind.lower() if f.kind != suited.AB else f.kind} ({f.level})" for f in rest) + ".")
    if got.unsuited:
        st.expander("Why not the other kinds of analysis?", icon=":material/help_center:").caption("**Not suited:** " + "; ".join(f"{k.lower() if k != suited.AB else k} ({why})" for k, why in got.unsuited.items()) + ".")
    return got
