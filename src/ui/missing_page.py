"""Carry out the advice on missing values, or pick another way for a column. The choices are kept per file."""
import re

import pandas as pd
import streamlit as st

from src import infer, missing
from src.ui import prepare_page
from src.ui.cache import cache_data

ROWS_AS_THEY_ARE = "The order of the rows in the file"
WHOLE = "The whole column"
OPEN = 3                 # with more columns than this, each one is folded together until it is used
HELP = {
    missing.DELETE: "Removes the rows where this column is empty.", missing.COLUMN: "Removes the whole column.",
    missing.MEAN: "The average of the filled fields. Extreme values pull it.", missing.MEDIAN: "The middle value. Not pulled by extreme values.",
    missing.COMMON: "The value that most rows have.", missing.LOWEST: "Pulls the mean and the totals down.", missing.HIGHEST: "Pulls the mean and the totals up.",
    missing.FORWARD: "The value before, in the order you choose. For things that stay the same until they change, such as a price.",
    missing.BACKWARD: "The value after, in the order you choose.", missing.BETWEEN: "A value on the line between the one before and the one after. For measurements over time.",
    missing.ZERO: "Only right when an empty field really means none.", missing.OWN: "You write the value.", missing.UNKNOWN: "Keeps the rows and shows what is not known.",
}


def _plain(text) -> str:
    """Names from the file shown as they are, not read as Markdown."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$:])", r"\\\1", str(text))


@cache_data(show_spinner=False, max_entries=5)
def _lists(df) -> tuple:
    """(columns to sort by, columns to group by)"""
    dates = [c for c in infer.date_columns(df)]
    order = dates + [c for c in df.columns if c not in dates and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    group = [c for c in df.columns if c not in dates and not pd.api.types.is_float_dtype(df[c]) and 2 <= df[c].nunique() <= 0.5 * len(df)]
    return dates, order, group


@cache_data(show_spinner=False, max_entries=60)
def _preview(df, item) -> dict:
    return missing.preview(df, item)


# ---- Changes ----------------------------------------------------------------
def _item(path, column, advised):
    """What is done for this column: the advice, or (column, way, within, order, value) when someone picked a way."""
    mine = prepare_page.missing_choices(path)["ways"].get(column, {})
    return (column, mine["way"], mine.get("within"), mine.get("order"), mine.get("value", "")) if mine.get("way") else advised


def _nothing(item) -> bool:
    return item[1] == missing.LEAVE or item[1] == missing.OWN and not str(item[4]).strip()


def _use(path, column, item=None):
    c = prepare_page.missing_choices(path)
    c["missing"] = [t for t in c["missing"] if t[0] != column] + ([item] if item and not _nothing(item) else [])


def _pick(path, key, column, advised, way):
    """One way per column: a new tick replaces the old one. `way` is None for the advice."""
    on = st.session_state[key]
    prepare_page.missing_choices(path)["ways"].setdefault(column, {})["way"] = way if on else None
    _use(path, column, _item(path, column, advised) if on else None)


def _change(path, key, column, advised, part, none=None):
    """Another group, order or value for the way that is ticked."""
    value = st.session_state[key]
    prepare_page.missing_choices(path)["ways"].setdefault(column, {})[part] = None if value == none else value
    _use(path, column, _item(path, column, advised))


def _tick_blank(path, key):
    prepare_page.missing_choices(path)["blank"] = st.session_state[key]


def _tick_all(path, key, items, blank):
    c = prepare_page.missing_choices(path)
    on = st.session_state[key]
    c["missing"], c["blank"], c["ways"] = list(items) if on else [], bool(on and blank), {}


# ---- The boxes --------------------------------------------------------------
def render(df, path, found, blank) -> None:
    """`df` before anything is done with the missing values, `found` the advice. The boxes are set from the saved choices."""
    c = prepare_page.missing_choices(path)
    advice = {r.Column: (r.Column, r.Recommendation, r.How) for r in found.itertuples()}
    # The advice may have changed with the types or groups. A way that someone picked is kept
    c["missing"] = [t for t in c["missing"] if t[0] in advice and (len(t) == 5 or t == advice[t[0]])]
    todo = [t for t in advice.values() if t[1] != missing.LEAVE]
    if not advice and not blank:
        return
    st.markdown("**Tick what the app should do**")
    if len(todo) + bool(blank) > 1:
        key = f"missing_do_all_{path}"
        st.session_state[key] = sorted(map(repr, c["missing"])) == sorted(map(repr, todo)) and c["blank"] == bool(blank)
        st.checkbox("Follow all the advice", key=key, on_change=_tick_all, args=(path, key, todo, blank), help="Ticks or clears all the boxes, with the recommended way for each column.")
    if blank:
        key = f"missing_do_blank_{path}"
        st.session_state[key] = c["blank"]
        st.checkbox(f"Delete the {blank:,} rows that are mostly empty", key=key, on_change=_tick_blank, args=(path, key), help="Rows where more than half of the columns are empty.")
    for i, r in enumerate(found.itertuples()):
        _column(df, path, i, r, advice[r.Column])
    out, done = prepare_page.handled(df, path)
    if text := prepare_page.said(done):
        st.success(f"Done: {text}. The table now has {len(out):,} rows and {len(out.columns):,} columns, on all pages. Clear a box to undo it.")
    elif c["missing"] or c["blank"]:
        st.warning("Nothing was changed: no value could be filled in, or no rows or columns would be left.")


def _column(df, path, i, r, advised) -> None:
    c = prepare_page.missing_choices(path)
    column, mine = r.Column, c["ways"].get(r.Column, {})
    end = f"{i}_{column}_{path}"
    item = _item(path, column, advised)
    advice_on = not mine.get("way") and any(t[0] == column for t in c["missing"])
    title = f"**{_plain(column)}** ({r.Missing:,} missing)"
    if i < OPEN or advice_on or mine.get("way"):
        box = st.container(border=True)
        box.markdown(title)
    else:
        box = st.expander(title)

    # The advice first, then every way that fits the values
    first = f"Recommended: {_plain(r.How or r.Recommendation)}"
    ways = [w for w in missing.ways(df[column]) if w not in (missing.LEAVE, advised[1])]
    grid = box.columns(3)
    for k, way in enumerate([None, *ways]):
        key = f"missing_do_{k}_{end}"
        st.session_state[key] = advice_on if way is None else mine.get("way") == way
        label = first if way is None else "Most common value (mode)" if way == missing.COMMON else way
        grid[k % 3].checkbox(label, key=key, on_change=_pick, args=(path, key, column, advised, way), disabled=way is None and _nothing(advised), help=_plain(r.Why) if way is None else HELP[way])
    if len(item) != 5 or item[1] in (missing.DELETE, missing.COLUMN):
        return

    dates, order, group = _lists(df)
    way = item[1]
    if way == missing.OWN:
        key = f"missing_value_{end}"
        st.session_state[key] = mine.get("value", "")
        box.text_input("Value to fill in", key=key, on_change=_change, args=(path, key, column, advised, "value"), help="The same value goes into all the empty fields.")
    if way in missing.BY_ORDER:
        key, options = f"missing_order_{end}", [ROWS_AS_THEY_ARE, *[x for x in order if x != column]]
        st.session_state[key] = mine["order"] if mine.get("order") in options else ROWS_AS_THEY_ARE
        box.selectbox("Sort by", options, key=key, on_change=_change, args=(path, key, column, advised, "order", ROWS_AS_THEY_ARE), help="Decides which value comes before and after, usually a date. The rows are not moved.")
    if way in missing.BY_GROUP:
        key, options = f"missing_within_{end}", [WHOLE, *[x for x in group if x != column]]
        st.session_state[key] = mine["within"] if mine.get("within") in options else WHOLE
        box.selectbox("Work within", options, key=key, on_change=_change, args=(path, key, column, advised, "within", WHOLE), help="Uses only values from the same group, such as the same customer or department.")
    if _nothing(item):
        box.caption("Write the value first.")
        return
    try:
        p = _preview(df, item)
    except ValueError as e:
        box.warning(str(e))
        return
    text = f"{p['filled']:,} of {p['missing']:,} fields get {_plain(p['values'])}."
    if p["before"] is not None:
        text += f" The mean goes from {p['before']:,.4g} to {p['after']:,.4g}."
    if p["filled"] < p["missing"]:
        text += f" {p['missing'] - p['filled']:,} stay empty, because there is no value to use."
    box.caption(text)
    if way in missing.BY_ORDER and not item[3]:
        near = f"the nearest rows in the same {_plain(item[2])}" if item[2] else "the nearest rows, which can belong to someone or something else"
        box.warning(f"No column to sort by, so this uses {near}." + ("" if dates else " This file has no date."))
    if way in (missing.LOWEST, missing.HIGHEST, missing.ZERO):
        box.warning("This pulls the mean and the totals to one side. Use it only when an empty field really means this value.")
