"""The start page: what is in the file, what it is suited for, and where to go."""
import streamlit as st

from src import infer
from src.glossary import tip
from src.ui import facts
from src.ui.cache import cache_data
from src.ui.navigation import HOME, MENU, link


@cache_data(show_spinner="Looking at the file …", max_entries=8)
def suggestions(df) -> list:
    """(page, why) for the pages the data has a basis for, the most useful first. Judged from the values, not the names."""
    if df.empty:
        return [("Data quality", "The file has no rows. Check that the right file or sheet was read.")]
    out = []
    numbers, dates = facts.measures(df), infer.date_columns(df)
    empty = int(df.isna().any().sum())
    repeated = int(df.duplicated().sum())
    if empty or repeated:
        found = [f"{empty} {'column has' if empty == 1 else 'columns have'} missing values"] * bool(empty)
        found += [f"{repeated:,} repeated {'row' if repeated == 1 else 'rows'}"] * bool(repeated)
        out.append(("Data quality", " and ".join(found) + ". Check this before you calculate anything."))
    else:
        out.append(("Data quality", "No missing values or repeated rows. Still have a look at outliers and spelling."))
    budget = facts.budget_columns(df) if dates else None
    if budget:
        out.append(("Forecasting", f"{budget['budget']} and {budget['actual']} look like budget and actual. See the variance and the year-end forecast."))
    if dates and numbers:
        out.append(("Business analysis", f"With {dates[0]} and {numbers[0]} you can see what changed, and what moved it."))
        if not budget:
            out.append(("Forecasting", f"{numbers[0]} can be followed over time by {dates[0]}, and forecast."))
    texts = infer.text_columns(df)
    if texts:
        out.append(("Text analysis", f"{texts[0]} contains text. Find topics, mood and similar texts."))
    targets = facts.class_targets(df)
    if len(df) >= 50 and targets and len(numbers) >= 2:
        out.append(("Machine learning", f"{targets[0]} has few different values, so a model can learn to predict it."))
    elif len(df) >= 50 and len(numbers) >= 3:
        out.append(("Machine learning", "Several numeric columns: predict one from the others, or find groups of similar rows."))
    if numbers:
        out.append(("Explore data", f"Compare {numbers[0]} between groups, and draw the charts that fit."))
    return out[:4]


def render(df=None, name: str = "") -> None:
    if df is None:
        st.info("Choose a file under **Dataset** in the menu on the left, or upload your own CSV, Excel or Parquet file. It stays on this machine.")
    else:
        st.subheader(name, help="The open file. Choose another one under Dataset in the menu.")
        a, b, c, d = st.columns(4)
        a.metric("Rows", f"{len(df):,}", help=tip("Rows"))
        b.metric("Columns", len(df.columns), help=tip("Columns"))
        c.metric("Numeric columns", len(facts.measures(df)), help=tip("Numeric"))
        d.metric("Missing values", f"{df.isna().to_numpy().mean():.1%}" if df.size else "–", help=tip("Missing values"))
        st.subheader("Suggested for this file", help="Based on the values in the columns, not on their names.")
        ideas = suggestions(df)
        for column, (page, why) in zip(st.columns(len(ideas)), ideas):
            with column.container(border=True, height="stretch"):
                link(page, f"idea_{page}", type="primary")
                st.write(why)

    st.subheader("What do you want to do?", help="The same pages as in the menu. Rest the pointer on a term or a ? anywhere in the app for an explanation.")
    for group, pages in MENU.items():
        rest = [p for p in pages if p != HOME]
        if not rest:
            continue
        st.markdown(f"**{group}**")
        for column, page in zip(st.columns(4), rest):
            with column:
                link(page, f"home_{page}")
                st.caption(pages[page][1])
