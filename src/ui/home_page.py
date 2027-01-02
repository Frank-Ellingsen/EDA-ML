"""The start page: what is in the file, a suggested path to what it can tell, and where to go."""
import threading

import psutil
import streamlit as st

from src import assistant as ai
from src import infer, interpret, scan, suited
from src.glossary import tip
from src.ui import courses_page, facts, local_ai, suited_box, workflow_page
from src.ui.cache import cache_data
from src.ui.interpret_box import show
from src.ui.navigation import HOME, MENU, go, link
from src.ui.tables import dates

_READING = {}         # (model, facts) -> the answer, so that the page can be used while the language model works
_LOCK = threading.Lock()


@cache_data(show_spinner="Scanning the file for what stands out …", max_entries=8)
def path(df) -> list:
    """The suggested path. Judged from the values, not from the names."""
    dates = infer.date_columns(df)
    return scan.scan(df, facts.measures(df), facts.class_targets(df), dates, facts.budget_columns(df) if dates else None, infer.text_columns(df))


def new_upload() -> None:
    """A new file is scanned at once: the start page opens with the path."""
    courses_page.close_file()
    if st.session_state.get("uploader_sidebar") is not None:
        st.session_state["new_upload"] = True
        go(HOME)


PREVIEW = 5          # rows shown on the start page
STEPS = 3            # steps in the path that are shown at once


def _preview(df) -> None:
    """The first rows, so that a file that is read the wrong way is seen at once."""
    shown = df.head(PREVIEW)
    if not df.columns.is_unique:         # the table on screen needs different names
        shown = shown.set_axis([f"{c} ({i})" for i, c in enumerate(df.columns, 1)], axis=1)
    st.dataframe(shown, width="stretch", hide_index=True, column_config=dates(shown), alt="The first rows of the open file")
    st.caption(f"The first {len(shown)} of {len(df):,} rows. Do the columns look wrong? Correct it under **How the file is read** in the menu.")


def _pages() -> None:
    for group, pages in MENU.items():
        rest = [p for p in pages if p != HOME]
        if not rest:
            continue
        st.markdown(f"**{group}**")
        for start in range(0, len(rest), 4):
            row = rest[start:start + 4]
            for column, page in zip(st.columns(4), row):
                with column.container(border=True, height="stretch"):
                    link(page, f"home_{page}", width="stretch")
                    st.caption(pages[page][1])


def _open(step, table, df) -> None:
    if step.goal.get("kind"):
        workflow_page.from_scan(table, step.goal, facts.class_targets(df), facts.measures(df))
        return
    if step.goal.get("pivot"):
        st.session_state["part1_tab"] = "5️⃣ Types & Groups"
    go(step.page)


def _ask(key: tuple) -> None:
    model, about = key
    try:
        _READING[key] = interpret.read("".join(ai.chat(model, scan.RULES, about, 320)), about, True)
    except Exception as e:
        _READING[key] = e


def _start(key: tuple) -> None:
    with _LOCK:
        if key in _READING:
            return
        while len(_READING) >= 20:
            _READING.pop(next(iter(_READING)))
        _READING[key] = None
    threading.Thread(target=_ask, args=(key,), daemon=True).start()


def _in_words(steps: list, df, best: str) -> None:
    """The language model reads the scan. By itself after an upload, otherwise on request. The page can be used meanwhile."""
    found = local_ai.models()
    model = ai.suggest_model(found, psutil.virtual_memory().available, local_ai.loaded()) if found else None
    about = scan.facts(steps, len(df), list(df.columns), best)
    known = next((k for k in reversed(list(_READING)) if k[1] == about), None)
    if model is None and known is None:
        st.caption("Start Ollama to have the AI assistant explain the path in words. The path itself does not need it." if not found else "Too little free memory for the AI assistant to explain the path in words. The path itself does not need it.")
        return
    key = known or (model, about)
    fresh = st.session_state.pop("new_upload", False)
    if fresh or st.button("✨ Let the AI assistant explain the path", key="btn_scan_ai", disabled=known is not None, help=tip("btn_scan_ai")):
        _start(key)
    if key not in _READING:
        return

    @st.fragment(run_every=2 if _READING[key] is None else None)
    def answer():
        got = _READING.get(key)
        if got is None:
            st.info(f"{key[0]} is reading the scan. You can go on meanwhile; the answer is here when you come back.")
        elif isinstance(got, Exception):
            local_ai.failed()
            st.warning(f"The language model did not answer ({got}). The path below does not need it.")
        else:
            show(*got, key[0])
    answer()


def render(df=None, name: str = "", table: str = "") -> None:
    if df is None:
        st.info("Choose a file under **Dataset** in the menu on the left, or upload your own CSV, Excel or Parquet file. It stays on this machine.")
    else:
        st.subheader(name, help="The open file. Choose another one under Dataset in the menu.")
        a, b, c, d = st.columns(4)
        a.metric("Rows", f"{len(df):,}", border=True, height="stretch", help=tip("Rows"))
        b.metric("Columns", len(df.columns), border=True, height="stretch", help=tip("Columns"))
        c.metric("Numeric columns", len(facts.measures(df)), border=True, height="stretch", help=tip("Numeric"))
        d.metric("Missing values", f"{df.isna().to_numpy().mean():.1%}" if df.size else "–", border=True, height="stretch", help=tip("Missing values"))
        if len(df) and len(df.columns):
            _preview(df)
        steps = path(df)
        advice = suited_box.render(df, table, steps)
        st.subheader("Suggested path for this file", help=tip("H: Suggested path"))
        _in_words(steps, df, suited.facts(advice))
        top = st.container()
        more = st.expander(f"{len(steps) - STEPS} more steps", icon=":material/more_horiz:") if len(steps) > STEPS + 1 else top      # one step is not worth hiding
        for i, step in enumerate(steps):
            with (top if i < STEPS else more).container(border=True):
                a, b = st.columns([6, 2], vertical_alignment="center")
                a.markdown(f"**{i + 1}. {step.title}** — {step.learn}")
                a.caption(step.found)
                b.button(step.page, key=f"idea_{i}", type="primary" if i == 0 else "secondary", width="stretch", on_click=_open, args=(step, table, df), help=tip("idea"))

    if df is None:
        st.subheader("What do you want to do?", help="The same pages as in the menu. Rest the pointer on a term or a ? anywhere in the app for an explanation.")
        _pages()
    else:                                # the menu has the same pages, so here they only take room
        with st.expander("All the pages, and what they do", icon=":material/apps:"):
            _pages()


def unreadable(name: str, why: Exception, reset=None) -> None:
    """The file holds no table, or could not be read. Says what to do next, so that the page is not a dead end."""
    if isinstance(why, ValueError):
        st.warning(f"{why} Choose another file under **Dataset** in the menu on the left, or upload one.", title=f"There is no table to show in {name}", icon=":material/table_view:")
    else:
        st.error(f"{why}", title=f"{name} could not be read", icon=":material/error:")
    if reset:
        st.button("Let the app choose the sheet and the header", key="btn_unreadable_reset", type="primary", on_click=reset, help="Removes your choices for this file, and reads it again.")
