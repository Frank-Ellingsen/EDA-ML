"""Tabs that start with one line about what they are for, and tabs where only the open one is drawn."""
import streamlit as st

from src.glossary import TABS


def intro_tabs(labels: list, start: str | None = None, key: str | None = None) -> list:
    """Like st.tabs, with the explanation from TABS on top of each tab. Streamlit has no hover text for single tabs. `start` is the tab that is open
    first. With another `key` it is opened again, also when someone has clicked on another tab."""
    shown = st.tabs(labels, default=start, key=key)
    for tab, label in zip(shown, labels):
        tab.caption(TABS[label])
    return shown


def lazy_tabs(key: str, tabs: dict, dataset: str) -> list:
    """
    tabs = {label: (prefixes of the widget keys in that tab)}. Draw a tab's content only when `tab.open` is true.

    Streamlit forgets widgets that are not drawn, so the values in closed tabs are written back on each run. They are
    also written back when a tab opens: only then is the browser told the value, and it would show the first choice.
    They are dropped when `dataset` changes, since the columns are then different. Buttons and charts cannot be
    written back and must not use these prefixes.
    """
    shown = st.tabs(list(tabs), key=key, on_change="rerun")
    same = st.session_state.get(f"{key}_dataset") == dataset
    st.session_state[f"{key}_dataset"] = dataset
    before = st.session_state.get(f"{key}_open")
    for tab, (label, prefixes) in zip(shown, tabs.items()):
        if tab.open:
            tab.caption(TABS[label])
            st.session_state[f"{key}_open"] = label
        if same and not (tab.open and label == before):
            for k in [k for k in st.session_state if str(k).startswith(prefixes)]:
                st.session_state[k] = st.session_state[k]
    return shown
