"""Data quality: findings from the quality checks."""
import re

import altair as alt
import pandas as pd
import streamlit as st

from src import missing, quality
from src.glossary import tip
from src.prepare import kind
from src.ui import prepare_page
from src.viz_style import INK, TEAL


@st.cache_data(show_spinner="Checking the data quality...", max_entries=5)
def _check(df):
    return quality.check(df), quality.row_key(df)


CARDS = 12               # column summaries shown before "Show all"
PER_ROW = 3


@st.cache_data(show_spinner="Summarising the columns...", max_entries=5)
def _summaries(df, count):
    """By position, so that two columns with the same name both work."""
    return [(str(df.columns[i]), kind(df.iloc[:, i]), quality.column_summary(df.iloc[:, i])) for i in range(count)]


def _histogram(bins):
    return alt.Chart(bins).mark_bar(color=TEAL).encode(
        x=alt.X("Bin:O", axis=None, scale=alt.Scale(paddingInner=0.08)), y=alt.Y("Rows:Q", axis=None),
        tooltip=[alt.Tooltip("Range:N"), alt.Tooltip("Rows:Q", format=",")]).properties(height=120)


def _top(top, rows):
    """Bars on a common scale (all rows), with the name above and the share to the right."""
    base = alt.Chart(top.assign(All=rows)).encode(y=alt.Y("Value:N", sort=None, axis=None, scale=alt.Scale(paddingInner=0.1)),
                                                  tooltip=[alt.Tooltip("Value:N"), alt.Tooltip("Rows:Q", format=","), alt.Tooltip("Share:N")])
    x = alt.X("Rows:Q", axis=None, scale=alt.Scale(domain=[0, rows], nice=False))
    bars = base.mark_bar(color=TEAL, height=6, yOffset=9).encode(x=x)
    names = base.mark_text(align="left", baseline="middle", dy=-5, limit=190, color=INK, fontSize=12).encode(x=alt.value(0), text="Value:N")
    shares = base.mark_text(align="right", baseline="middle", dy=-5, color=INK, fontSize=12).encode(x=alt.value("width"), text="Share:N")
    return alt.layer(bars, names, shares).properties(height=36 * len(top))


def render_columns(df, name):
    """One card per column: missing, distinct, and the shape or the most common values."""
    if df.empty or not len(df.columns):
        return
    st.markdown("### 🧾 Column Summaries", help="Each column at a glance. Numbers and dates show how the values are spread out. Other columns show the most common values.")
    total = len(df.columns)
    count = total
    if total > CARDS and not st.toggle(f"Show all {total:,} columns", key=f"radio_qa_all_columns_{name}", help=f"Off: only the first {CARDS} columns, which is faster."):
        count = CARDS
    found = _summaries(df, count)
    for start in range(0, count, PER_ROW):
        for i, (box, (column, type_, s)) in enumerate(zip(st.columns(PER_ROW), found[start:start + PER_ROW]), start):
            with box.container(border=True, height="stretch"):
                st.text(column, help=f"Data type: {type_}")
                a, b = st.columns(2)
                a.caption(f"Missing  \n**{s['missing']}**", help=tip("Missing values"))
                b.caption(f"Distinct  \n**{s['distinct']}**", help=tip("Unique values"))
                if s["bins"] is not None:
                    st.altair_chart(_histogram(s["bins"]), width="stretch", key=f"qa_card_{i}")
                    a, b = st.columns(2)
                    a.caption(f"Min **{s['min']}**", help="The lowest value.")
                    b.caption(f"Max **{s['max']}**", help="The highest value.")
                elif s["top"] is not None:
                    st.altair_chart(_top(s["top"], len(df)), width="stretch", key=f"qa_card_{i}")
                elif s["unique"]:
                    st.metric("Distinct values", f"{s['unique']:,}", help="No value is common enough to stand out, so only the number of them is shown.")
                else:
                    st.caption("The column is empty.")


PREVIEW = 1_000          # rows in the data preview


@st.cache_data(show_spinner="Counting missing and repeated rows...", max_entries=5)
def _totals(df):
    return quality.totals(df)


def render_totals(df):
    """Missing cells, rows with gaps and repeated rows for the whole table."""
    if df.empty:
        return
    found = _totals(df)
    for box, key, label, text in zip(st.columns(3), ("cells", "rows", "duplicates"), ("Missing Cells", "Rows with Missing Values", "Duplicate Rows"), (
            "Empty fields in the whole table, as a share of all fields.", "Rows where at least one column is empty.",
            "Rows that are the same as an earlier row in every column. The first one is not counted.")):
        n, of = found[key]
        box.metric(label, f"{n:,} ({quality.share_text(n, of)})", help=text)


@st.cache_data(show_spinner="Working out the statistics...", max_entries=20)
def _details(s):
    return quality.column_details(s)


def render_details(df, name):
    """The data itself, and every statistic for the column you pick."""
    if df.empty or not len(df.columns):
        return
    st.markdown("### 👁️ Data Preview", help=f"The first {PREVIEW:,} rows, with the data types and groups in use. Click a heading to sort these rows.")
    shown = df.head(PREVIEW)
    if not df.columns.is_unique:         # the table on screen needs different names
        shown = shown.set_axis([f"{c} ({i})" if twice else str(c) for i, (c, twice) in enumerate(zip(df.columns, df.columns.duplicated(keep=False)), 1)], axis=1)
    st.dataframe(shown, width="stretch", height=min(320, 38 + 35 * len(df)))
    if len(df) > PREVIEW:
        st.caption(f"Shows the first {PREVIEW:,} of {len(df):,} rows.")
    st.markdown("### 🔬 One Column in Detail", help="All the statistics that fit the values in the column you pick.")
    i = st.selectbox("Column to look at", range(len(df.columns)), format_func=lambda i: str(df.columns[i]), key=f"radio_qa_details_{name}", help="Numbers, dates and text get different statistics.")
    found = _details(df.iloc[:, i])
    st.dataframe(found, hide_index=True, width="stretch", height=38 + 35 * len(found), column_config={
        "Value": st.column_config.TextColumn(width="medium"), "What it means": st.column_config.TextColumn(width="large")})


MOST_SHOWN = 10_000      # rows in the table on screen. The download has them all
ALL = "All columns"


@st.cache_data(show_spinner="Counting the categories...", max_entries=5)
def _categories(df, columns):
    return quality.categories(df, columns)


def render_categories(df, columns, name):
    """How many categories each column has, and every value with its number of rows."""
    st.markdown("### 🏷️ Categories and Their Values", help=tip("Categorical"))
    if not columns:
        st.info("No columns with categories in this file.")
        return
    found = _categories(df, columns)
    unique = df[columns].nunique()
    a, b = st.columns(2)
    a.metric("Unique categories", f"{int(unique.sum()):,}", help="The number of different values in each category column, added together. Missing values are not counted.")
    b.metric("Columns with categories", len(columns), help="Text, yes/no, and numbers with only a few different values.")
    top = found[found.Value != "(missing)"].drop_duplicates("Column").set_index("Column")
    st.dataframe(pd.DataFrame({"Column": [str(c) for c in columns], "Unique Values": unique.to_numpy(),
                               "Most common": [top.Value.get(str(c), "") for c in columns],
                               "Share": [100 * top.Share.get(str(c), 0.0) for c in columns]}), hide_index=True, width="stretch", column_config={
        "Unique Values": st.column_config.NumberColumn(help=tip("Unique values")),
        "Most common": st.column_config.TextColumn(help="The value that most rows have."),
        "Share": st.column_config.NumberColumn(format="%.1f%%", help="How many of all the rows have the most common value.")})

    chosen = st.selectbox("Show the values in", [ALL, *map(str, columns)], key=f"radio_qa_categories_{name}", help="Every value with its number of rows. Click a heading to sort.")
    values = found if chosen == ALL else found[found.Column == chosen].drop(columns="Column")
    st.dataframe(values.head(MOST_SHOWN).assign(Share=lambda t: 100 * t.Share), hide_index=True, width="stretch", height=min(420, 38 + 35 * len(values)), column_config={
        "Value": st.column_config.TextColumn(width="large", help="The name as it is written in the file. (missing) means empty fields."),
        "Rows": st.column_config.NumberColumn(help="Number of rows with this value."),
        "Share": st.column_config.NumberColumn(format="%.1f%%", help="Share of all rows in the file, with missing values counted in.")})
    if len(values) > MOST_SHOWN:
        st.caption(f"Shows the first {MOST_SHOWN:,} of {len(values):,} values. The download has all of them.")
    st.download_button("Download the values (.csv)", values.to_csv(index=False).encode("utf-8-sig"), file_name=f"{name}_categories.csv", mime="text/csv", key="btn_dl_categories",
                       help="The values shown above, with rows and share, for Excel.")


@st.cache_data(show_spinner="Working out what to do with the missing values...", max_entries=5)
def advice(df):
    """(advice per column, rows deleted if it is followed, rows that are mostly empty)."""
    found = missing.advise(df)
    return found, missing.rows_deleted(df, found), int(missing.mostly_empty(df).sum())


def _tick(path, key, item):
    c = prepare_page.missing_choices(path)
    if item is None:
        c["blank"] = st.session_state[key]
    elif st.session_state[key]:
        c["missing"].append(item)
    else:
        c["missing"].remove(item)


def _tick_all(path, key, items, blank):
    c = prepare_page.missing_choices(path)
    on = st.session_state[key]
    c["missing"], c["blank"] = list(items) if on else [], bool(on and blank)


def _plain(text) -> str:
    """Names from the file shown as they are, not read as Markdown."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$:])", r"\\\1", str(text))


def _ticks(df, path, found, blank):
    """A box per piece of advice. The boxes are set from the saved choices, so they are right when the page is opened again."""
    c = prepare_page.missing_choices(path)
    items = [(r.Column, r.Recommendation, r.How) for r in found.itertuples() if r.Recommendation != missing.LEAVE]
    c["missing"] = [t for t in c["missing"] if t in items]            # the advice may have changed with the types or groups
    if not items and not blank:
        return
    st.markdown("**Tick what the app should do**")
    if len(items) + bool(blank) > 1:
        key = f"missing_do_all_{path}"
        st.session_state[key] = len(c["missing"]) == len(items) and c["blank"] == bool(blank)
        st.checkbox("Follow all the advice", key=key, on_change=_tick_all, args=(path, key, items, blank), help="Ticks or clears all the boxes below.")
    if blank:
        key = f"missing_do_blank_{path}"
        st.session_state[key] = c["blank"]
        st.checkbox(f"Delete the {blank:,} rows that are mostly empty", key=key, on_change=_tick, args=(path, key, None), help="Rows where more than half of the columns are empty.")
    for i, item in enumerate(items):
        column, what, how = item
        n = int(found.Missing[found.Column == column].iloc[0])
        label = {missing.DELETE: f"delete the {n:,} rows where it is empty", missing.COLUMN: "delete the column"}.get(what, f"fill in {n:,} values. {_plain(how)}")
        key = f"missing_do_{i}_{column}_{path}"
        st.session_state[key] = item in c["missing"]
        st.checkbox(f"**{_plain(column)}**: {label}", key=key, on_change=_tick, args=(path, key, item), help=_plain(found.Why[found.Column == column].iloc[0]))
    out, done = prepare_page.handled(df, path)
    if text := prepare_page.said(done):
        st.success(f"Done: {text}. The table now has {len(out):,} rows and {len(out.columns):,} columns, on all pages. Clear a box to undo it.")
    elif c["missing"] or c["blank"]:
        st.warning("Nothing was done, because no rows or columns would be left.")


def render_missing(df, path=None):
    """
    Delete or impute, column by column, with the reason. Nothing is shown when no values are missing.
    `df` is the table before anything is done with the missing values. With `path`, the advice can be ticked and carried out.
    """
    if not df.isna().any().any():
        return
    st.markdown("### 🩹 Missing Values: Delete or Impute?", help=tip("Imputation"))
    found, gone, blank = advice(df)
    if blank:
        st.warning(f"{blank:,} rows are mostly empty. Delete them first. The advice below is for the other rows.")
    if not found.empty:
        # "How" is only filled in for imputation. Without it there is room for the whole reason.
        shown = found if found.Recommendation.eq(missing.IMPUTE).any() else found.drop(columns="How")
        st.dataframe(shown.assign(Share=100 * shown.Share), hide_index=True, width="stretch", column_config={
            "Missing": st.column_config.NumberColumn(help=tip("Missing values")),
            "Share": st.column_config.NumberColumn(format="%.1f%%", help="Share of the rows where this column is empty."),
            "Recommendation": st.column_config.TextColumn(help="Delete the rows: few, and without a pattern. Impute: fill in a likely value and keep the row. Leave empty: the gap itself says something."),
            "How": st.column_config.TextColumn(width="medium", help="What to fill in when the advice is to impute."),
            "Why": st.column_config.TextColumn(width="large", help="Worked out from how much is missing, where, and what kind of values the column has.")})
    st.caption((f"Following this deletes {gone:,} of {len(df):,} rows ({gone / len(df):.1%}). " if gone else "") + missing.CAUTION + (" The file itself is never changed." if path else " The app only gives advice here and does not change the data."))
    if path:
        _ticks(df, path, found, blank)


def render(df):
    st.markdown("### 🔍 What should you look at first?", help="Automatic checks of all columns. The findings are suggestions: you know best what is right.")
    found, key = _check(df)
    if key:
        st.caption(f"One row per **{' + '.join(map(str, key))}**. Do not join with another table without taking this into account.")
    else:
        st.caption("No column, and no pair of columns, tells all the rows apart. Find out what one row stands for before you sum.")
    if found.empty:
        st.success("No missing values, outliers, censored measurements or inconsistent spellings found.")
        return
    st.dataframe(found, hide_index=True, width="stretch", column_config={
        "Severity": st.column_config.TextColumn(help="Should be fixed: probably gives wrong numbers. Consider: may be right. For information: good to know."),
        "Finding": st.column_config.TextColumn(help=f"Censored measurement: {tip('Censored measurement')} Outlier: {tip('Outlier')}"),
        "What you can do": st.column_config.TextColumn(width="large")})
