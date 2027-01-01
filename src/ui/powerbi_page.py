"""Power BI specialist: the prepared data as a Power BI project with a model, measures and scripts."""
import os

import streamlit as st

from src import excel_book as xb
from src import powerbi_project as pb
from src.glossary import tip
from src.ui import facts, prepare_page
from src.ui.cache import cache_data

PARTS = {
    "Power BI project (.pbip)": "A star schema with a fact table, one table per category, a date table, relationships and measures. It is text, so it works with Git",
    "Data": "Parquet files, which keep the data types and load fast. CSV too if you want it",
    "measures.dax": "All the measures as text, for a model you already have",
    "python": "A script for Get data, and one for a step in Power Query",
    "README.md": "How to open it, the relationships, and which visual and fields to use",
}


@cache_data(show_spinner="Making the Power BI project …", max_entries=2)
def _project(df, title: str, folder: str, budget, question: str, csv: bool, prepared: list) -> bytes:
    return pb.build(df, title, folder, budget, question, csv, prepared)


@cache_data(show_spinner="Making the model …", max_entries=2)
def _model(df, budget) -> tuple:
    """(measures as text, relationships, rows per table)."""
    m = pb.model(df, budget)
    return pb.dax(m), [f"{pb.FACT}[{a}] → {t}[{k}]" for a, t, k in m.links], {t: len(d) for t, d in m.tables.items()}, len(m.measures)


def render(df, path: str) -> None:
    name = pb.file_name(os.path.splitext(os.path.basename(path))[0])
    st.caption("Makes a Power BI project from the prepared data: the files, a data model and measures, ready to open in Power BI Desktop. Variance = actual − budget, so overspend is positive.")
    a, b = st.columns(2)
    question = a.text_input("What do you want to find out? (optional)", key="pbi_question", placeholder="For example: which department spends the most?", help=tip("pbi_question"))
    folder = b.text_input("Folder where you will unzip it", value=f"C:\\PowerBI\\{name}", key=f"pbi_folder_{name}", help=tip("pbi_folder"))
    csv = st.checkbox("Add the data as CSV too", key="pbi_csv", help=tip("pbi_csv"))
    if len(df) > xb.MOST_ROWS or df.size > xb.MOST_CELLS:
        st.error(f"The table has {len(df):,} rows and {df.size:,} cells, which is more than the app can prepare here. Download it as Parquet under Data quality, Types & Groups, and read that file in Power BI.")
        return
    wanted = (path, question, folder, csv)
    if st.button("Make the project", type="primary", key="btn_pbi_make", help=tip("btn_pbi_make")):
        st.session_state["pbi_made"] = wanted
    if st.session_state.get("pbi_made") == wanted:
        budget = facts.budget_columns(df)
        try:
            made = _project(df, name, folder, budget, question, csv, prepare_page.described(path))
            text, links, rows, measures = _model(df, budget)
        except ValueError as e:
            st.error(str(e))
            return
        st.success(f"Ready: {len(rows)} tables, {len(links)} relationships and {measures} measures.")
        x, y = st.columns(2)
        x.download_button("Download the project (zip)", made, file_name=f"{name}_powerbi.zip", mime="application/zip", key="btn_dl_pbi", on_click="ignore", help=tip("btn_dl_pbi"))
        y.download_button("Download only the measures", text, file_name=f"{name}.dax", key="btn_dl_pbi_dax", on_click="ignore", help=tip("btn_dl_pbi_dax"))
        st.markdown("**To open it:** unzip to the folder above, open the `.pbip` file, and press **Refresh**.")
        with st.expander("The model"):
            st.markdown("\n".join(f"- {t}" for t in links) or "The file has one table and no relationships.")
            st.markdown(", ".join(f"{t}: {n:,} rows" for t, n in rows.items()))
        with st.expander("The measures"):
            st.code(text, language="sql")
    with st.expander("What is in the project", expanded=True):
        st.markdown("\n".join(f"- **{k}**: {v}" for k, v in PARTS.items()))
    with st.expander("Parquet, DuckDB or SQLite?"):
        st.markdown("- **Parquet** is used here. Power BI reads it without any extra driver, the types are kept, and scheduled refresh works through an ordinary gateway.\n"
                    "- **DuckDB and SQLite** need a driver on every machine that refreshes the report. Choose them when the data is a shared database that changes all the time.\n"
                    "- **CSV** has no types and is slower. Use it only when somebody else needs the file.\n"
                    "- **Python visuals** are left out, since Microsoft is retiring them. The scripts here only prepare data.")
