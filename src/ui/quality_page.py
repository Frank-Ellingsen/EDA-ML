"""Data quality: findings from the quality checks."""
import pandas as pd
import streamlit as st

from src import quality
from src.glossary import tip


@st.cache_data(show_spinner="Checking the data quality...", max_entries=5)
def _check(df):
    return quality.check(df), quality.row_key(df)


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
