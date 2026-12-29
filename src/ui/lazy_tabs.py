"""Tabs where only the open one is drawn. The choices made in the closed tabs are kept."""
import streamlit as st


def lazy_tabs(key: str, tabs: dict, dataset: str) -> list:
    """
    tabs = {label: (prefixes of the widget keys in that tab)}. Draw a tab's content only when `tab.open` is true.

    Streamlit forgets widgets that are not drawn, so the values in closed tabs are written back on each run.
    They are dropped when `dataset` changes, since the columns are then different. Buttons and charts cannot be
    written back and must not use these prefixes.
    """
    shown = st.tabs(list(tabs), key=key, on_change="rerun")
    same = st.session_state.get(f"{key}_dataset") == dataset
    st.session_state[f"{key}_dataset"] = dataset
    if same:
        for tab, prefixes in zip(shown, tabs.values()):
            if not tab.open:
                for k in [k for k in st.session_state if str(k).startswith(prefixes)]:
                    st.session_state[k] = st.session_state[k]
    return shown
