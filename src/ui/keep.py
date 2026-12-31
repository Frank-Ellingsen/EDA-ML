"""Streamlit forgets the controls on a page that is not drawn. These two bring the choices back when the user returns."""
import streamlit as st


def restore(name: str, keys: tuple, table, start: dict | None = None, allowed: dict | None = None) -> None:
    """Call before the controls are drawn. `start`: first values. `allowed`: key -> the values that exist now."""
    saved = st.session_state.get("kept_choices", {}).get(name, {})
    for k in keys:
        if k not in st.session_state:
            if saved.get("table") == table and k in saved["values"]:
                st.session_state[k] = saved["values"][k]
            elif k in (start or {}):
                st.session_state[k] = start[k]
        if k in (allowed or {}) and k in st.session_state and st.session_state[k] not in allowed[k]:
            del st.session_state[k]


def keep(name: str, keys: tuple, table) -> None:
    """Call after the controls are drawn."""
    old = st.session_state.setdefault("kept_choices", {}).get(name, {})
    before = old.get("values", {}) if old.get("table") == table else {}
    st.session_state["kept_choices"][name] = {"table": table, "values": before | {k: st.session_state[k] for k in keys if k in st.session_state}}
