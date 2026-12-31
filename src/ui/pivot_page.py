"""Pivot under Data quality, Types & Groups: seen there first, and used by the whole app when ticked."""
import os

import pandas as pd
import streamlit as st

from src import pivot as pv
from src.glossary import tip
from src.ui.cache import cache_data

PARTS = ("rows", "columns", "values", "how", "period", "zero")


@cache_data(show_spinner="Making the pivot table...", max_entries=6)
def _pivot(df, rows, columns, values, how, period, zero, totals=False):
    return pv.pivot(df, rows, columns, values, how, period, zero, totals)


@cache_data(show_spinner=False, max_entries=4)
def _suggest(df) -> dict:
    return pv.suggest(df)


@cache_data(show_spinner=False, max_entries=6)
def _cells(df, rows, columns, period):
    return pv.cells(df, rows, columns, period)


def _made(df, c, totals=False):
    p = c["pivot"]
    return _pivot(df, *(tuple(p[k]) if isinstance(p[k], list) else p[k] for k in PARTS), totals=totals)


def in_words(p: dict) -> str:
    listed = lambda x: ", ".join(map(str, x))
    return (f"one row per {listed(p['rows'])}" + (f", one column per {listed(p['columns'])}" if p["columns"] else "")
            + (f", {listed(p['how']).lower()} of {listed(p['values'])}" if p["values"] else ", number of rows"))


def used(df, c: dict, place):
    """The pivoted table when it is ticked, otherwise `df`. `c` holds the choices for the file."""
    if not c.get("pivot_on"):
        return df
    try:
        out = _made(df, c)
    except ValueError as e:
        place.warning(f"The pivot is not in use. {e}")
        return df
    place.caption(f"🔄 Pivoted: {in_words(c['pivot'])}. See Data quality, Types & Groups.")
    return out


def _keep(c, path):
    c["pivot"] = {k: st.session_state[f"prepare_pivot_{k}_{path}"] for k in PARTS if f"prepare_pivot_{k}_{path}" in st.session_state} | {
        k: v for k, v in c["pivot"].items() if f"prepare_pivot_{k}_{path}" not in st.session_state}


def _switch(c, key):
    c["pivot_on"] = st.session_state[key]


def render(df, c: dict, path: str) -> None:
    """`df` is the table with types, groups and missing values in place, before it is pivoted."""
    st.markdown("### 🔄 Pivot the Table", help=tip("Pivot"))
    if df.empty:
        st.info("The table has no rows to pivot.")
        return
    if "pivot" not in c:
        c["pivot"] = _suggest(df)
    names = list(df.columns)
    options = {"rows": names, "columns": names, "values": names, "how": list(pv.WAYS), "period": list(pv.PERIODS)}
    for k in PARTS:                        # columns can have been removed since the choice was made
        key = f"prepare_pivot_{k}_{path}"
        now = st.session_state.get(key, c["pivot"][k])
        st.session_state[key] = [x for x in now if x in options[k]] if isinstance(now, list) else now
    pick = dict(on_change=_keep, args=(c, path))
    a, b = st.columns(2)
    a.multiselect("Rows", names, key=f"prepare_pivot_rows_{path}", help=tip("prepare_pivot_rows"), **pick)
    b.multiselect("Columns", names, key=f"prepare_pivot_columns_{path}", help=tip("prepare_pivot_columns"), **pick)
    a, b = st.columns(2)
    a.multiselect("Values", names, key=f"prepare_pivot_values_{path}", help=tip("prepare_pivot_values"), **pick)
    b.multiselect("Aggregation", options["how"], key=f"prepare_pivot_how_{path}", help=tip("prepare_pivot_how"), **pick)
    dated = any(pd.api.types.is_datetime64_any_dtype(df[x]) for x in [*st.session_state[f"prepare_pivot_rows_{path}"], *st.session_state[f"prepare_pivot_columns_{path}"]])
    a, b, d = st.columns(3, vertical_alignment="bottom")
    if dated:
        a.selectbox("Gather dates by", options["period"], key=f"prepare_pivot_period_{path}", help=tip("prepare_pivot_period"), **pick)
    b.toggle("Show empty cells as 0", key=f"prepare_pivot_zero_{path}", help=tip("prepare_pivot_zero"), **pick)
    totals = d.toggle("Show totals", key=f"prepare_pivot_totals_{path}", help=tip("prepare_pivot_totals"))
    _keep(c, path)
    p = c["pivot"]
    try:
        plain = _made(df, c)
        shown = _made(df, c, True) if totals else plain
    except ValueError as e:
        st.warning(str(e))
        if c.get("pivot_on"):
            st.checkbox("Use the pivoted table in the whole app", value=True, key=f"pivot_use_{path}", on_change=_switch, args=(c, f"pivot_use_{path}"), help=tip("pivot_use"))
        return
    most, filled = _cells(df, tuple(p["rows"]), tuple(p["columns"]), p["period"])
    st.caption(f"{len(df):,} rows become {len(plain):,} rows and {len(plain.columns):,} columns. "
               + ("Each cell comes from a single row, so sum, average, minimum and maximum are the same." if most == 1 else f"A cell gathers up to {most:,} rows."))
    gaps = int(plain.isna().sum().sum())
    if gaps:
        st.caption(f"{gaps:,} cells are empty: no row, or no value, belongs there.")
    st.dataframe(shown.head(10_000), hide_index=True, width="stretch", column_config={x: st.column_config.Column(help="A group of rows, or what the group adds up to.") for x in shown.columns})
    if len(shown) > 10_000:
        st.caption("The first 10,000 rows are shown. The download has them all.")
    a, b = st.columns([3, 2], vertical_alignment="center")
    a.checkbox("Use the pivoted table in the whole app", value=bool(c.get("pivot_on")), key=f"pivot_use_{path}", on_change=_switch, args=(c, f"pivot_use_{path}"), help=tip("pivot_use"))
    stem = os.path.splitext(os.path.basename(path))[0]
    b.download_button("Download the pivot table", lambda: shown.to_csv(index=False).encode("utf-8-sig"), file_name=f"{stem}_pivot.csv", mime="text/csv", key="btn_dl_pivot", on_click="ignore", help=tip("btn_dl_pivot"))
