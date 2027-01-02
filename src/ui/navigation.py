"""The menu: pages grouped by what the user wants to do. Every choice explains itself when the pointer rests on it."""
import os

import streamlit as st

HOME = "Home"
# group -> page -> (icon, what it does and when to use it)
MENU = {
    "": {
        HOME: ("home", "Start here. Says what the open file is suited for, and takes you to the right page."),
    },
    "Prepare": {
        "Connect files": ("hub", "Joins several files, such as sales, products and customers, into one table. Skip it when you only have one file."),
        "Data quality": ("fact_check", "Finds missing values, outliers and odd spellings, and describes each column. Do this first with a new file."),
        "Documents": ("picture_as_pdf", "Shows PDF pages and images as pictures, with the text beside them. Find a word and see it marked on the page. Works without a file."),
        "Regex tools": ("regular_expression", "Finds, cleans and pulls out text with patterns, from pasted text, uploaded files or the open file. Runs on this machine."),
    },
    "Explore": {
        "Dashboard": ("dashboard", "Key figures and charts that build themselves from the open file. Click a bar to filter the rest. Needs a numeric column."),
        "Explore data": ("bar_chart", "Group and sum the rows, draw charts, ask with SQL, and prepare columns for models."),
        "Maps": ("map", "Puts the open file on a map: points, countries, or areas from a map file such as municipalities. Needs coordinates, countries or area codes."),
        "Business analysis": ("insights", "What changed, what moved it and who buys. Needs a date and an amount."),
        "Statistics": ("functions", "Tells real differences from chance: averages, intervals, tests and sample size."),
        "A/B testing": ("science", "Did the new version work? Plan a test, check that it can be trusted, and read the result. Needs a column that says who got what."),
    },
    "Model": {
        "ML workflow": ("route", "Guides you from a question to a model in use, one step at a time. Start here if you are new to machine learning."),
        "Machine learning": ("model_training", "Predicts a category or a number, or finds groups in the rows. Needs a column to predict, or several numeric columns."),
        "Forecasting": ("trending_up", "Budget against actual, year-end forecast and future values. Needs a date and an amount."),
        "Text analysis": ("article", "Finds common words, mood, topics and similar texts. Needs a column with sentences."),
        "Recommenders": ("recommend", "Suggests what each person may like, and finds items that are alike. Needs ratings, purchases or a list of items."),
        "Optimization": ("tune", "Finds the best plan within your limits: budgets, costs, staffing, schedules and investments. Shows what holds you back. Works without a file."),
        "Financial modeling": ("account_balance", "Profit, cash and balance sheet from your own assumptions. Also reads company statements and finds mistakes in workbooks. Works without a file."),
        "Kaggle": ("emoji_events", "From a competition's train and test files to a file ready to submit. You can also practise on your own file."),
    },
    "Deliver": {
        "Decide": ("gavel", "Turns the open file into a recommendation: the point, why, what comes, what you can do and what it may give. Keeps a log of what you decide."),
        "Report": ("summarize", "Turns the findings into a report in HTML or PowerPoint that you can edit. Needs a date and an amount."),
        "Excel specialist": ("table_view", "Makes a workbook from the prepared data: a clean table, charts, live formulas, and a start on the ToolPak, Python in Excel and Copilot."),
        "Power BI specialist": ("monitoring", "Makes a Power BI project from the prepared data: files, a star schema with a date table, DAX measures, Python scripts and suggested visuals."),
        "Monitoring": ("monitor_heart", "Approve saved models, see whether new data has drifted, and read the audit trail. Needs a saved model."),
    },
    "Learn": {
        "Courses": ("school", "Your course folder: read the lessons, practise with hints, ask questions, and open the course data in the app."),
    },
    "Help": {
        "AI assistant": ("forum", "Ask about methods or about your own numbers. Runs on this machine, or fast on the internet when you choose Claude or Gemini."),
        "Glossary": ("menu_book", "Short explanations of the terms in the app, in alphabetical order."),
    },
}
PAGES = [p for pages in MENU.values() for p in pages]
ABOUT = {p: about for pages in MENU.values() for p, about in pages.items()}
NO_DATA_NEEDED = {HOME, "Courses", "Documents", "Regex tools", "Maps", "Optimization", "Financial modeling", "Connect files", "Monitoring", "AI assistant", "Glossary"}


# Fingers need larger targets than a mouse pointer. Only on narrow screens, so a laptop keeps its compact menu
TOUCH = """<style>@media (max-width: 768px) {
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button, [data-testid="stPopover"] button, [data-testid="stTab"], [data-testid="stExpander"] summary,
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stMultiSelect"] [data-baseweb="select"] > div, [data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button {min-height: 48px;}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] button {min-width: 48px; min-height: 48px;}
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label {align-items: center;}
}</style>"""
# The number makes the text new each time. Otherwise the browser does not run it again
CLOSE = """<script>/* %d */ if (window.innerWidth <= 768) {
const b = document.querySelector('[data-testid="stSidebarCollapseButton"] button'); if (b) b.click(); }</script>"""


def touch() -> None:
    st.html(TOUCH)


def go(page: str) -> None:
    """Opens a page. Used as a button callback, so the new page is drawn in the same click."""
    st.session_state["page"] = page
    st.session_state["page_chosen"] = st.session_state.get("page_chosen", 0) + 1


def from_address(files: list, reopen) -> None:
    """The page and the file from the address, so that a refresh, a bookmark and the back button work. Call before the menu is drawn."""
    page, file, upload = (st.query_params.get(k) for k in ("page", "file", "upload"))
    first = "in_address" not in st.session_state
    if page in ABOUT and page != st.session_state.get("in_address"):
        st.session_state["page"] = page
    if first and file in files:
        st.session_state.setdefault("select_dataset_sidebar", file)
    if first and upload:
        reopen(upload)


def to_address(page: str, path) -> None:
    """An upload has its own name in the address: it can be called the same as a file in data/."""
    st.session_state["in_address"] = page
    name, own = (os.path.basename(path), os.path.dirname(path) == "data") if path else (None, True)
    for name, value in (("page", page), ("file", name if own else None), ("upload", None if own else name)):
        if value is None:
            st.query_params.pop(name, None)
        elif st.query_params.get(name) != value:
            st.query_params[name] = value


def open_tab(name: str, label: str) -> None:
    """The tab that is open the next time the page is drawn. The number makes it open again after someone has clicked on another one."""
    st.session_state[name] = label
    st.session_state[f"{name}_times"] = st.session_state.get(f"{name}_times", 0) + 1


def link(page: str, key: str, **options) -> None:
    """A button that opens a page and explains it on hover."""
    icon, text = ABOUT[page]
    st.button(page, key=key, icon=f":material/{icon}:", help=text, on_click=go, args=(page,), **options)


def menu() -> str:
    """Draws the menu in the sidebar and returns the open page."""
    page = st.session_state.get("page", HOME)
    if page not in ABOUT:
        page = HOME
    with st.sidebar.container(gap=None):      # tight, so the whole menu fits on a laptop screen
        for group, pages in MENU.items():
            if group:
                st.caption(group.upper())
            for p in pages:
                link(p, f"menu_{p}", type="primary" if p == page else "tertiary")      # as wide as the text, so the open page stays in line with the others
    if times := st.session_state.pop("page_chosen", 0):
        st.session_state["pages_opened"] = st.session_state.get("pages_opened", 0) + times
        st.html(CLOSE % st.session_state["pages_opened"], unsafe_allow_javascript=True)      # on a phone the menu covers the page
    return page


def heading(page: str) -> None:
    icon, text = ABOUT[page]
    st.title(f":material/{icon}: {page}")
    st.caption(text)
