"""How the open file was read, in the menu, with a way to correct it. The choices are kept per file."""
import os

import streamlit as st

from src import reader
from src.ui.cache import cache_data


@cache_data(show_spinner="Looking at the file...", max_entries=20)
def _layout(path, changed, size, sheet, header, table):
    return reader.layout(path, sheet, header, table)


def _choices(path) -> dict:
    return st.session_state.setdefault("read_as", {}).setdefault(path, {"sheet": None, "header": None, "table": None})


def _set_sheet(path, key):
    st.session_state["read_as"][path] = {"sheet": st.session_state[key], "header": None, "table": None}     # another sheet has its own header


def _set_header(path, key):
    st.session_state["read_as"][path] |= {"header": int(st.session_state[key]), "table": None}


def _set_table(path, key):
    st.session_state["read_as"][path] |= {"header": None, "table": st.session_state[key]}


def _reset(path):
    st.session_state["read_as"].pop(path, None)


def chosen(path) -> bool:
    """Someone has picked the sheet, the header row or the table."""
    return any(v is not None for v in _choices(path).values())


def choose(path: str, place) -> tuple:
    """(layout, name of this table). The name is the path, with the sheet and header row added when someone has chosen them."""
    c, about = _choices(path), os.stat(path)
    plan = _layout(path, about.st_mtime_ns, about.st_size, c["sheet"], c["header"], c.get("table"))
    if plan.encoding is None and plan.sheet is None:
        return plan, path
    if notes := plan.notes():
        place.caption(f"📄 Read as: {'; '.join(notes)}.")
    with place.expander("How the file is read", icon=":material/table_view:"):
        if len(plan.sheets) > 1:
            key = f"read_sheet_{path}"
            st.session_state[key] = plan.sheet
            st.selectbox("Sheet", plan.sheets, key=key, on_change=_set_sheet, args=(path, key), help="The app opens the sheet with the most data. Pick another one here.")
        if plan.tables:
            key = f"read_table_{path}"
            st.session_state[key] = -1 if plan.table is None else plan.table
            st.selectbox("Table on the sheet", [*range(len(plan.tables)), -1], key=key, format_func=lambda i: "The whole sheet as one table" if i < 0 else plan.tables[i].label, on_change=_set_table, args=(path, key),
                         help="The sheet has data with other tables, notes or results beside it. The app opens the largest table. Pick another one here.")
        key = f"read_header_{path}"
        st.session_state[key] = plan.header
        st.number_input("Row with the column names", 0, max(reader.SAMPLE, plan.header), step=1, key=key, on_change=_set_header, args=(path, key),
                        help="Counted from the top of the file. Rows above it are left out. 0 means that the file has no column names.")
        if plan.separator:
            st.caption(f"Columns are separated by {reader.NAMES[plan.separator]}. Text encoding: {plan.encoding.removesuffix('-sig')}.")
        if plan.chosen:
            st.button("Let the app decide", key="btn_read_reset", on_click=_reset, args=(path,), help="Removes your choices for this file.")
    return plan, f"{path} [{c['sheet']}, {c['header']}{'' if c.get('table') is None else ', table ' + str(c['table'] + 1)}]" if plan.chosen else path
