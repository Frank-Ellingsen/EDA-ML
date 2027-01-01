"""Excel specialist: the prepared data as a workbook with charts, formulas and ready ranges for the tools in Excel."""
import os

import streamlit as st

from src import chart_finder as cf
from src import excel_book as xb
from src import infer
from src.glossary import tip
from src.ui import facts, prepare_page
from src.ui.cache import cache_data

AUTO = "Let the app choose"
SHEETS = {
    "Start here": "What was prepared, what each sheet is for, and what to do next",
    "Data": "The prepared rows as one table, ready for PivotTables, slicers and Power Query",
    "Visuals": "Excel charts that suit this file. Click one to change it",
    "Summary": "Key figures as live formulas. Actual − budget when the file has both",
    "ToolPak": "Numbers only and no gaps, with the exact ranges for correlation, regression, ANOVA and t-test",
    "Python": "Code to paste into Python in Excel",
    "Copilot": "Questions to ask Copilot about this file",
}


@cache_data(show_spinner="Making the workbook …", max_entries=2)
def _book(df, title: str, budget, question: str, target, prepared: list) -> bytes:
    return xb.build(df, title, budget, question, target, prepared)


def render(df, path: str) -> None:
    name = os.path.splitext(os.path.basename(path))[0]
    st.caption("Makes one workbook from the prepared data: a clean table, charts you can change, live formulas, and a start on the Analysis ToolPak, Python in Excel and Copilot.")
    a, b = st.columns([3, 2])
    question = a.text_input("What do you want to find out? (optional)", key="xl_question", placeholder="For example: which department spends the most?", help=tip("xl_question"))
    numbers = [c for c in cf.column_roles(df)["num"] if not infer.is_year(df[c])]
    target = b.selectbox("Number to explain", [AUTO, *numbers], key="xl_target", help=tip("xl_target"))
    target = None if target == AUTO else target

    if len(df) > xb.MOST_ROWS or df.size > xb.MOST_CELLS:
        st.error(f"The table has {len(df):,} rows and {df.size:,} cells. That is too much for one workbook. Group the rows under Data quality, or leave out columns.")
        return
    if df.size > xb.MANY_CELLS:
        st.warning(f"The table has {df.size:,} cells. The workbook takes some minutes to make, and can be slow in Excel.")
    wanted = (path, question, target)
    if st.button("Make the workbook", type="primary", key="btn_xl_make", help=tip("btn_xl_make")):
        st.session_state["xl_made"] = wanted
    if st.session_state.get("xl_made") == wanted:
        try:
            made = _book(df, name, facts.budget_columns(df), question, target, prepare_page.described(path))
        except ValueError as e:
            st.error(str(e))
            return
        st.success(f"Ready: {len(df):,} rows and {len(df.columns)} columns.")
        st.download_button("Download for Excel", made, file_name=f"{name}_excel.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="btn_dl_xl", on_click="ignore", help=tip("btn_dl_xl"))
    with st.expander("What is in the workbook", expanded=True):
        st.markdown("\n".join(f"- **{k}**: {v}" for k, v in SHEETS.items()))
    with st.expander("What you need in Excel"):
        st.markdown("- **Analysis ToolPak** must be switched on once: File > Options > Add-ins > Excel Add-ins.\n"
                    "- **Python in Excel** needs a Microsoft 365 plan that has it. A file from outside cannot fill in Python cells, so you paste the code.\n"
                    "- **Copilot** needs a licence, and the file must be saved in OneDrive or SharePoint.\n"
                    "- **PivotTables and slicers** are made in Excel, with two clicks from the table.")
        st.warning(xb.CLOUD)
