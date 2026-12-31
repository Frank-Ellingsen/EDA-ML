"""The menu: pages grouped by what the user wants to do. Every choice explains itself when the pointer rests on it."""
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
    },
    "Explore": {
        "Explore data": ("bar_chart", "Group and sum the rows, draw charts, ask with SQL, and prepare columns for models."),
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
        "Kaggle": ("emoji_events", "From a competition's train and test files to a file ready to submit. You can also practise on your own file."),
    },
    "Deliver": {
        "Report": ("summarize", "Turns the findings into a report in HTML or PowerPoint that you can edit. Needs a date and an amount."),
        "Monitoring": ("monitor_heart", "Approve saved models, see whether new data has drifted, and read the audit trail. Needs a saved model."),
    },
    "Learn": {
        "Courses": ("school", "Your course folder: read the lessons, practise with hints, ask questions, and open the course data in the app."),
    },
    "Help": {
        "AI assistant": ("forum", "Ask about methods or about your own numbers. Runs on this machine, and shows its sources."),
        "Glossary": ("menu_book", "Short explanations of the terms in the app, in alphabetical order."),
    },
}
PAGES = [p for pages in MENU.values() for p in pages]
ABOUT = {p: about for pages in MENU.values() for p, about in pages.items()}
NO_DATA_NEEDED = {HOME, "Courses", "Connect files", "Monitoring", "AI assistant", "Glossary"}


def go(page: str) -> None:
    """Opens a page. Used as a button callback, so the new page is drawn in the same click."""
    st.session_state["page"] = page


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
                link(p, f"menu_{p}", type="primary" if p == page else "tertiary", width="stretch" if p == page else "content")
    return page


def heading(page: str) -> None:
    icon, text = ABOUT[page]
    st.title(f":material/{icon}: {page}")
    st.caption(text)
