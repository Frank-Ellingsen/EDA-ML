"""One box for all the models: the AI assistant interprets the calculated result. It gets no rows, and sentences that do not match the result are removed."""
import streamlit as st

from src import assistant as ai
from src import interpret
from src.glossary import tip
from src.ui import local_ai
from src.ui.assistant_page import pick_model


def explain(key: str, facts: str, all_well: bool) -> None:
    """The interpretation stays until the result changes."""
    st.markdown("#### ✨ What does this mean?", help=tip("H: ✨ What does"))
    a, b = st.columns([3, 2], vertical_alignment="bottom")
    model = pick_model(a, local_ai.models(), f"{key}_eval_model", "you get the calculated results without an interpretation")
    kept = st.session_state.setdefault("interpreted", {})
    if b.button("✨ Let the AI assistant interpret", key=f"btn_explain_{key}", disabled=model is None, help=tip("btn_explain")):
        try:
            with st.spinner(f"{model} is reading the results. It can take a minute on this machine."):
                kept[key] = (facts, *interpret.read("".join(ai.chat(model, interpret.RULES, facts, 340)), facts, all_well), model)
        except Exception as e:
            local_ai.failed()
            st.warning(f"The language model did not answer ({e}). The calculated results hold without it.")
    if key in kept and kept[key][0] == facts:
        show(*kept[key][1:])


def show(text: str, removed: int, model: str) -> None:
    if text:
        with st.container(border=True):
            st.markdown(text.replace("$", "\\$"))
    else:
        st.warning("The language model gave no usable answer. The calculated results hold without it.")
    st.caption(f"Written by {model} on this machine, from calculated results; no rows were sent."
               + (f" {removed} sentence{'s' if removed > 1 else ''} did not match the results and {'were' if removed > 1 else 'was'} removed." if removed else "")
               + " If it disagrees with the tables, trust the tables.")
