"""Data types and groups. The choices are kept per file and used by every page in the app."""
import io
import os

import pandas as pd
import streamlit as st

from src import missing
from src import prepare as pr
from src.glossary import tip
from src.ui import bin_page, pivot_page
from src.ui.cache import cache_data, table_key

MOST_CHOICES = 2_000
GROUPS_FROM, TEXT_FROM = "Machine learning", "Text analysis"        # the pages that make new columns


def _choices(path: str) -> dict:
    return st.session_state.setdefault("prepared", {}).setdefault(path, {"best": True, "types": {}, "groups": [], "missing": [], "blank": False, "ways": {}})


@cache_data(show_spinner="Setting the data types …", max_entries=3)
def _apply(df, use_best, types, groups):
    return pr.apply(df, use_best, types, groups)


@cache_data(show_spinner=False, max_entries=5)
def _best(df):
    return pr.best(df)


@cache_data(show_spinner=False, max_entries=6)
def _size(df) -> float:
    return df.memory_usage(deep=True).sum() / 1e6


@cache_data(show_spinner="Handling the missing values...", max_entries=3)
def _carry_out(df, columns, blank):
    return missing.carry_out(df, columns, blank)


def typed(df, path: str):
    """The table with types and groups in place, before anything is done with the missing values."""
    c = _choices(path)
    return _apply(df, c["best"], tuple(c["types"].items()), tuple(c["groups"]))


def handled(df, path: str) -> tuple:
    """(table, what was done) after the ticked advice on missing values. `df` comes from `typed`."""
    c = _choices(path)
    if not c["missing"] and not c["blank"]:
        return df, {"rows": 0, "filled": 0, "dropped": []}
    return _carry_out(df, tuple(c["missing"]), c["blank"])


def binned(df, path: str):
    """`df` with the columns made from intervals. After the missing values, so a filled-in value is gathered too."""
    bins = tuple(_choices(path).get("bins", ()))
    return bin_page.with_bins(df, bins) if bins else df


def _kept(df, path: str):
    """`df` without the rows that are deleted for missing values. Columns and empty fields are as before."""
    c = _choices(path)
    rows = tuple(t for t in c["missing"] if t[1] == missing.DELETE)
    return _carry_out(df, rows, c["blank"])[0] if rows or c["blank"] else df


def said(done: dict) -> str:
    """What was done with the missing values, in words. Empty when nothing was."""
    counts = [(done["rows"], "row", "deleted"), (done["filled"], "value", "filled in"), (len(done["dropped"]), "column", "deleted")]
    parts = [f"{n:,} {thing}{'' if n == 1 else 's'} {verb}" for n, thing, verb in counts if n]
    return ", ".join(parts)


def prepared(df, path: str, place):
    """The table with the user's choices in place, and lines in the menu that say what was done."""
    c = _choices(path)
    out, done = handled(typed(df, path), path)
    st.session_state["missing_done"] = said(done)
    if text := said(done):
        place.caption(f"🩹 Missing values: {text}. See Data quality.")
    if c["groups"]:
        place.caption(f"🧺 {sum(len(v) for _, v, _ in c['groups']):,} categories are grouped. See Data quality, Types & Groups.")
    out = binned(out, path)
    if c.get("bins"):
        place.caption(f"📏 New columns with intervals: {', '.join(b[-1] for b in c['bins'])}. See Data quality, Types & Groups.")
    return _labelled(pivot_page.used(out, c, place), c, table_name(path), place)


def described(path: str) -> list:
    """What has been done with the file, one line each, for those who get the prepared data."""
    c = _choices(path)
    out = [f"Missing values: {text}"] if (text := st.session_state.get("missing_done")) else []
    out += [f"{column}: {', '.join(map(str, values[:8]))}{' and more' if len(values) > 8 else ''} are gathered as {name}" for column, values, name in c["groups"]]
    out += [f"New column with intervals: {b[-1]}" for b in c.get("bins", [])]
    out += [f"New column {name}, made from {', '.join(map(str, made))}" for name, made in labels(path).items()]
    return out + (["The table is pivoted"] if c.get("pivot_on") else [])


def table_name(path: str) -> str:
    """Another name for the pivoted table, so choices made for the old columns are not carried over to the new ones."""
    c = _choices(path)
    return f"{path}|{pivot_page.in_words(c['pivot'])}" if c.get("pivot_on") else path


def _labelled(df, c: dict, table: str, place):
    """`df` with the groups found under Machine learning as columns. They are left out when the values they were made from have changed."""
    old = {}
    for mark in c.get("labels", []):
        if mark["table"] == table and all(x in df for x in mark["made_from"]) and table_key(df[mark["made_from"]]) == mark["key"]:
            df = df.assign(**{mark["name"]: mark["values"].reindex(df.index)})
        elif mark["table"] == table:
            old.setdefault(mark["page"], []).append(mark["name"])
    for page, what in ((GROUPS_FROM, "🏷️ Groups as columns"), (TEXT_FROM, "📝 Columns made from text")):
        if shown := [m["name"] for m in c.get("labels", []) if m["name"] in df and m["page"] == page]:
            place.caption(f"{what}: {', '.join(shown)}. See {page}.")
        if page in old:
            place.warning(f"{', '.join(old[page])} is not in use: the values it was made from have changed. Make it again under {page}.")
    return df


def add_label(path: str, name: str, df, values: pd.Series, made_from: list, page: str = GROUPS_FROM) -> None:
    """Adds one column that the app has made to all the pages, or replaces the one with the same name. Numbers stay numbers. `page` is where it was made."""
    c = _choices(path)
    c["labels"] = [m for m in c.get("labels", []) if m["name"] != name or m["table"] != table_name(path)]
    c["labels"].append({"name": name, "values": values if pd.api.types.is_numeric_dtype(values) else values.astype("category"), "page": page, "made_from": list(made_from), "key": table_key(df[list(made_from)]), "table": table_name(path)})


def remove_label(path: str, name: str) -> None:
    c = _choices(path)
    c["labels"] = [m for m in c.get("labels", []) if m["name"] != name]


def labels(path: str, page: str | None = None) -> dict:
    """name -> the columns it was made from. `page` gives only those made there."""
    return {m["name"]: tuple(m["made_from"]) for m in _choices(path).get("labels", []) if m["table"] == table_name(path) and page in (None, m["page"])}


def missing_choices(path: str) -> dict:
    """
    `missing` is what is ticked: the advice as (column, recommendation, how), or (column, way, within, order, value).
    `blank` is for the mostly empty rows, and `ways` is what someone picked per column, ticked or not.
    """
    c = _choices(path)
    c.setdefault("ways", {})
    return c


# ---- Changes ----------------------------------------------------------------
def _set_best(path, key):
    _choices(path)["best"] = st.session_state[key]


def _set_type(df, path, column_key, type_key):
    column, to = st.session_state[column_key], st.session_state[type_key]
    try:
        pr.convert(df[column], to)
        _choices(path)["types"][column] = to
        st.session_state["prepare_said"] = (True, f"{column} is now {to.lower()}.")
    except (ValueError, TypeError, OverflowError) as e:
        st.session_state["prepare_said"] = (False, f"{column} was not changed. {e}")


def _reset_types(path):
    _choices(path)["types"].clear()


def _add_group(path, column, values_key, name_key):
    values, name = st.session_state[values_key], st.session_state[name_key].strip() or pr.MISSING_NAME
    if values:
        _choices(path)["groups"].append((column, tuple(values), name))
        st.session_state["prepare_said"] = (True, f"{len(values):,} categories in {column} are now “{name}”.")


def _remove_group(path, i):
    del _choices(path)["groups"][i]


# ---- The tab ----------------------------------------------------------------
def render(original, df, path: str) -> None:
    """`original` is the table as it was read, `df` the one in use."""
    if message := st.session_state.pop("prepare_said", None):
        (st.success if message[0] else st.warning)(message[1])
    st.caption("The choices here apply to all pages while this file is open. The file itself is not changed.")
    before = typed(original, path)
    whole, done = handled(before, path)
    if text := said(done):
        st.info(f"Missing values: {text}. The table has {len(whole):,} rows now ({len(original):,} in the file).")
    kept = _kept(before, path)           # without the deleted rows, but deleted columns still have a type here
    _types(original, kept, path)
    st.divider()
    _groups(kept, path)
    st.divider()
    bin_page.render(whole, _choices(path), path)
    st.divider()
    pivot_page.render(binned(whole, path), _choices(path), path)
    st.divider()
    _download(df, path)


def _types(original, df, path) -> None:
    c = _choices(path)
    st.markdown("### 🧬 Data Types", help=tip("Data type"))
    key = f"prepare_best_{path}"
    st.toggle("Use the best data types", value=c["best"], key=key, on_change=_set_best, args=(path, key), help=tip("prepare_best"))
    a, b, d = st.columns(3)
    before, after = _size(original), _size(df)
    now = {x: pr.kind(df[x]) for x in df.columns}
    changed = sum(pr.kind(original[x]) != now[x] for x in df.columns)
    a.metric("Columns with a new type", changed, help="Compared with how the file was read.")
    b.metric("Memory before", f"{before:,.1f} MB", help="What the table takes in memory with the types from the file.")
    d.metric("Memory now", f"{after:,.1f} MB", delta=f"{after / before - 1:+.0%}" if before and changed else None, delta_color="inverse",
             help="Text that is repeated takes much less room as a category. Numbers are kept at full precision.")
    table = _best(original)
    st.dataframe(pd.DataFrame({"Column": table.Column.astype(str), "In the file": table.Now, "Best": table.Best, "In use": [now[x] for x in table.Column],
                               "Why": ["You chose this." if x in c["types"] else w for x, w in zip(table.Column, table.Why)]}), hide_index=True, width="stretch", column_config={
        "In the file": st.column_config.TextColumn(help="The type when the file was read. Text with numbers or dates is already turned into numbers and dates."),
        "Best": st.column_config.TextColumn(help="Suggested from the values, not from the column name."),
        "In use": st.column_config.TextColumn(help="The type all the pages use now."), "Why": st.column_config.TextColumn(width="large", help="The reason for the suggestion, counted in the file as it was read.")})
    a, b, d = st.columns([3, 2, 2], vertical_alignment="bottom")
    a.selectbox("Change the type of", list(original.columns), key=f"prepare_column_{path}", help=tip("prepare_column"))
    b.selectbox("To", pr.KINDS, key=f"prepare_to_{path}", help=tip("prepare_to"))
    d.button("Set the type", key="btn_prepare_type", on_click=_set_type, args=(original, path, f"prepare_column_{path}", f"prepare_to_{path}"), help=tip("btn_prepare_type"))
    if c["types"]:
        st.button("Remove my own types", key="btn_prepare_reset", on_click=_reset_types, args=(path,), help=tip("btn_prepare_reset"))


def _groups(df, path) -> None:
    c = _choices(path)
    st.markdown("### 🧺 Group Rare Categories", help=tip("Rare categories"))
    columns = [x for x in df.columns if pr.kind(df[x]) in (pr.CATEGORY, pr.TEXT) and df[x].nunique() > 2]
    if not columns:
        st.info("No text or category column has more than two different values, so there is nothing to group.")
    else:
        a, b = st.columns(2)
        column = a.selectbox("Column", columns, key=f"prepare_group_{path}", help=tip("prepare_group"))
        share = b.slider("Rare means fewer than this share of the rows", 0.5, 25.0, 5.0, 0.5, format="%.1f%%", key=f"prepare_share_{path}", help=tip("prepare_share")) / 100
        counts = df[column].astype(object).value_counts()
        few = pr.rare(df[column], share)
        everything = len(few) == len(counts)
        if everything:
            st.warning(f"All {len(counts):,} categories in {column} are below {share:.1%}, so grouping them would leave nothing to compare. Lower the limit, or pick the values yourself.")
        elif not few:
            st.caption(f"No category in {column} is below {share:.1%}. You can still pick values yourself.")
        stamp = f"{path}_{column}_{share}_{len(c['groups'])}"
        options = list(map(str, counts.index))[-MOST_CHOICES:]
        values = st.multiselect("Categories to group", options, default=[] if everything else [v for v in few if v in set(options)], key=f"prepare_values_{stamp}", help=tip("prepare_values"))
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        name = a.text_input("Name of the group", value=pr.MISSING_NAME, key=f"prepare_name_{path}", help=tip("prepare_name")).strip() or pr.MISSING_NAME
        b.button("Group them", type="primary", key="btn_prepare_group", disabled=not values, on_click=_add_group, args=(path, column, f"prepare_values_{stamp}", f"prepare_name_{path}"), help=tip("btn_prepare_group"))
        if values:
            after = pr.group(df[column], values, name)
            rows = int(df[column].astype(object).astype(str).isin(values).sum())
            st.caption(f"{len(counts):,} categories become {after.nunique():,}. “{name}” gets {int((after.astype(object) == name).sum()):,} rows ({rows / len(df):.1%} of the file is renamed)."
                       + (f" “{name}” is already a category, and the values are added to it." if name in options and name not in values else ""))
    if c["groups"]:
        st.markdown("**Groups in use**")
        for i, (column, values, name) in enumerate(c["groups"]):
            a, b = st.columns([5, 1], vertical_alignment="center")
            a.write(f"{column}: **{name}** = {', '.join(values[:12])}" + (f" and {len(values) - 12:,} more" if len(values) > 12 else ""))
            b.button("Remove", key=f"btn_prepare_remove_{i}", on_click=_remove_group, args=(path, i), help=tip("btn_prepare_remove"))
        st.caption("A model trained on grouped categories expects the same groups in new files. Prepare those files in the same way first.")


def _download(df, path) -> None:
    st.markdown("### 💾 Save the Prepared Data", help="The table with the types, groups and intervals above, and the missing values handled as you ticked, as a new file. Pivoted when that is ticked.")
    stem = os.path.splitext(os.path.basename(path))[0]
    a, b = st.columns(2)
    a.download_button("Download as CSV", lambda: df.to_csv(index=False).encode("utf-8-sig"), file_name=f"{stem}_prepared.csv", mime="text/csv", key="btn_dl_prepared_csv", on_click="ignore",
                      help="Opens in Excel. A CSV file has no data types, so they are worked out again when it is read.")
    b.download_button("Download as Parquet", lambda: _parquet(df), file_name=f"{stem}_prepared.parquet", key="btn_dl_prepared_parquet", on_click="ignore",
                      help="Keeps the data types. For Python, Power BI and DuckDB.")


def _parquet(df) -> bytes:
    out = io.BytesIO()
    df.to_parquet(out, index=False)
    return out.getvalue()
