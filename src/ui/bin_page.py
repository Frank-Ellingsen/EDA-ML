"""Numbers into intervals under Data quality, Types & Groups. The new columns are used by every page."""
import pandas as pd
import streamlit as st

from src import binning as bn
from src.glossary import tip
from src.ui.cache import cache_data


@cache_data(show_spinner="Making the intervals...", max_entries=4)
def with_bins(df, bins: tuple):
    return bn.apply(df, bins)


@cache_data(show_spinner=False, max_entries=8)
def _cut(s, way, n, own, names):
    return bn.cut(s, way, n, own, names)


def _add(c, item):
    c.setdefault("bins", []).append(item)
    st.session_state["prepare_said"] = (True, f"The column “{item[-1]}” is added and can be used on all pages.")


def _remove(c, i):
    del c["bins"][i]


def _free(name: str, taken) -> str:
    new, n = name, 1
    while new in taken:
        n += 1
        new = f"{name} {n}"
    return new


def render(df, c: dict, path: str) -> None:
    """`df` is the table with types, groups and missing values in place, without the new columns. `c` holds the choices for the file."""
    st.markdown("### 📏 Turn Numbers into Intervals", help=tip("Binning"))
    key = lambda k: f"prepare_bin_{k}_{path}"
    used = c.get("bins", [])
    columns = bn.columns(df)
    if not columns:
        st.info("No number column has more than two different values, so there is nothing to gather.")
    else:
        a, b, d = st.columns(3)
        column = a.selectbox("Number column", columns, key=key("column"), help=tip("prepare_bin_column"))
        best = bn.suggest(df[column])
        ways = [best, *(w for w in bn.WAYS if w != best)]           # the suggested one first
        way = b.selectbox("How to divide", ways, key=key("way"), help=tip("prepare_bin_way"))
        own, problem = (), None
        if way == bn.OWN:
            try:
                own = bn.limits_from_text(d.text_input("Limits", key=key("own"), placeholder="10, 20, 30", help=tip("prepare_bin_own")))
            except ValueError as e:
                problem = str(e)
            n = len(own) + 1
        else:
            n = d.slider("Number of intervals", 2, 10, 4, key=key("n"), help=tip("prepare_bin_n"))
        a, b = st.columns([3, 2])
        written = a.text_input("Names (optional)", key=key("names"), placeholder=", ".join(bn.NAMES.get(n, ["First", "Second", "..."])), help=tip("prepare_bin_names"))
        names = bn.names_from_text(written)
        taken = {*map(str, df.columns), *(x[-1] for x in used)}
        new = b.text_input("Name of the new column", key=key("new"), placeholder=_free(f"{column} interval", taken), help=tip("prepare_bin_new")).strip() or _free(f"{column} interval", taken)
        if new in taken:
            problem = f"There is already a column called {new}. Choose another name."
        out = None
        if not problem:
            try:
                out = _cut(df[column], way, n, own, names)
            except ValueError as e:
                problem = str(e)
        if problem:
            st.warning(problem)
        else:
            count = out.value_counts(sort=False)
            st.dataframe(pd.DataFrame({"Interval": count.index.astype(str), "Values": bn.ranges(df[column], bn.limits(df[column], way, n, own)), "Rows": count.to_numpy(),
                                       "Share": [f"{x / len(df):.1%}" for x in count]}), hide_index=True, width="stretch", column_config={
                "Interval": st.column_config.TextColumn(help="What the rows get in the new column."), "Values": st.column_config.TextColumn(help="A value on a limit belongs to the interval above it."),
                "Rows": st.column_config.NumberColumn(help="Rows in the interval."), "Share": st.column_config.TextColumn(help="Share of all rows in the table.")})
            if len(count) < n:
                st.caption(f"{len(count)} intervals in place of {n}, since many rows have the same value.")
            if gaps := int(out.isna().sum()):
                st.caption(f"{gaps:,} rows have no value in {column}, and stay empty in the new column.")
        st.button("Add the column", type="primary", key="btn_prepare_bin", disabled=bool(problem), on_click=_add, args=(c, (column, way, n, own, names, new)), help=tip("btn_prepare_bin"))
    if used:
        st.markdown("**Interval columns in use**")
        for i, (column, way, n, own, names, new) in enumerate(used):
            a, b = st.columns([5, 1], vertical_alignment="center")
            a.write(f"**{new}** from {column}: {way.lower()}, {n} intervals" + (f" ({', '.join(names)})" if names else ""))
            b.button("Remove", key=f"btn_prepare_bin_remove_{i}", on_click=_remove, args=(c, i), help=tip("btn_prepare_bin_remove"))
        st.caption("The limits follow the data: they are worked out again when rows are deleted or values filled in. Your own limits stay as they are.")
