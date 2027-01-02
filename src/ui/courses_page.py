"""The course folder: read, practise with hints, ask, and open the course data in the app. Reads the folder, never changes it."""
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src import assistant as ai
from src import courses as co
from src.glossary import tip
from src.ui import local_ai
from src.ui.assistant_page import pick_model
from src.ui.cache import cache_data, cache_resource
from src.ui.lazy_tabs import lazy_tabs
from src.ui.navigation import HOME, go

LESSONS, PRACTISE, ASK, DATA = "📚 Lessons", "✏️ Practise", "💬 Ask about the course", "📂 Data files"
WHERE = {"python": "Python", "sql": "SQL", "excel": "Excel formulas"}


# ---- The data file that is open in the rest of the app ----------------------
UPLOADS = os.path.join("data", "uploads")


def close_file() -> None:
    st.session_state.pop("course_file", None)
    st.session_state.pop("file_again", None)


def reopen(name: str) -> None:
    """Opens an uploaded file again after the browser was refreshed. Only by name, and only from the folder for uploads."""
    if os.path.isdir(UPLOADS) and name in os.listdir(UPLOADS) and os.path.isfile(os.path.join(UPLOADS, name)):
        st.session_state["course_file"], st.session_state["file_again"] = os.path.join(UPLOADS, name), True


def open_file(place):
    """The copied course file when one is open, with a button that closes it. Otherwise None."""
    path = st.session_state.get("course_file")
    if not path or not os.path.exists(path):
        return None
    again = st.session_state.get("file_again")
    place.info(f"{'Opened again' if again else 'Open from a course'}: **{_plain(Path(path).name)}**")
    place.button("Close the file" if again else "Close the course file", icon=":material/close:", key="course_close", on_click=close_file, help=tip("course_close"))
    return path


def _open_in_app(path, course) -> None:
    try:
        st.session_state["course_file"] = co.copy_to_app(path, course)
        st.session_state.pop("file_again", None)
        go(HOME)
    except (OSError, ValueError) as e:
        st.session_state["course_problem"] = f"The file could not be opened: {e}"


# ---- Reading, kept in memory only -------------------------------------------
@cache_data(show_spinner="Looking through the course folder …", ttl=600, max_entries=2)
def _scan(root: str) -> pd.DataFrame:
    return co.scan(Path(root))


@cache_data(show_spinner="Looking for a course folder …", ttl=600, max_entries=1)
def _find(knowledge: str, home: str):
    found = co.find_root()
    return str(found) if found else ""


@cache_data(show_spinner="Matching exercises with solutions …", max_entries=4)
def _pairs(files: pd.DataFrame) -> list:
    return co.pair(files)


@cache_data(show_spinner="Reading the file …", max_entries=12)
def _read(path: str, changed: float) -> list:
    return co.read(path)


@cache_data(show_spinner="Reading the exercise …", max_entries=12)
def _tasks(path: str, changed: float) -> list:
    return co.tasks(path)


@cache_data(show_spinner=False, max_entries=20)
def _page(path: str, changed: float, page: int):
    return ai.pdf_page(path, page)


@cache_resource(show_spinner="Reading the course (first time only) …", max_entries=2)
def _search(files: pd.DataFrame):
    return co.search(files)


def _when(path: str) -> float:
    return os.path.getmtime(path)


def _plain(text: str) -> str:
    """Prices in course texts are not formulas, and file names are not formatting."""
    return re.sub(r"(?<!\\)\$(?=\d)|(?<!\\)\$(?=\s)", r"\\$", text)


def _name_first(file: str) -> str:
    """Long folder names would push the file name out of the box."""
    p = Path(file)
    return f"{p.name}  ·  {p.parent.name}" if p.parent.name else p.name


def _markdown(text: str) -> None:
    st.markdown(_plain(text))


def _steps(steps: list, language: str) -> None:
    for what, text in steps:
        if text:
            st.code(text, language=language) if what == "code" else _markdown(text)


# ---- The page ---------------------------------------------------------------
def render() -> None:
    root = _folder()
    if not root:
        return
    try:
        files = _scan(root)
    except (OSError, ValueError) as e:
        st.warning(f"The folder could not be read: {e}")
        return
    if files.empty:
        st.info("No courses found here. The folder should hold one folder per course, or subjects with course folders in them.")
        return
    if problem := st.session_state.pop("course_problem", None):
        st.warning(problem)
    names = list(files.groupby(["subject", "course"], sort=False, observed=True).groups)
    chosen = st.selectbox("Course", names, key="course_name", format_func=lambda n: " › ".join(x for x in n if x), help=tip("course_name"))
    mine = files[(files.subject == chosen[0]) & (files.course == chosen[1])].reset_index(drop=True)
    exercises = _pairs(mine)
    solutions = {x for e in exercises for x in [e.solution, *e.also] if x}
    where = "/".join(chosen)
    lessons, practise, ask, data = lazy_tabs("course_tab", {LESSONS: ("course_l_",), PRACTISE: ("course_p_",), ASK: ("course_a_",), DATA: ("course_d_",)}, where)
    if lessons.open:
        with lessons:
            _lessons(mine[~mine.path.isin(solutions) & (mine.kind != "Data")], len(solutions), where)
    if practise.open:
        with practise:
            _practise(mine, exercises, where)
    if ask.open:
        with ask:
            _ask(mine, solutions, where)
    if data.open:
        with data:
            _data(mine[mine.path.str.lower().str.endswith((".csv", ".xlsx", ".parquet"))], solutions, chosen[1], where)


def _folder() -> str:
    root = _find(os.environ.get("EDA_ML_KNOWLEDGE", ""), str(ai.home()))
    with st.expander("Course folder" + (f": {root}" if root else ""), expanded=not root):
        st.caption("The app only reads the folder. It never runs or changes anything in it, and nothing is sent out. Private files such as keys and settings are skipped.")
        new = st.text_input("Folder on this machine", value=root, key="course_folder", help=tip("course_folder")).strip().strip('"')
        if st.button("Use this folder", key="course_use", help=tip("course_use")):
            if not os.path.isdir(new):
                st.warning("There is no such folder. Copy the path from the address bar in File Explorer.")
            else:
                co.save_root(new)
                _find.clear()
                _scan.clear()
                st.rerun()
    if not root:
        st.info("Say where your courses are, and they show up here.")
    return root


def _lessons(files, hidden: int, where: str) -> None:
    if hidden:
        st.caption(f"{hidden} solution {'file is' if hidden == 1 else 'files are'} left out here. You find them under Practise.")
    if files.empty:
        st.info("This course has no lessons to read, only data or exercises.")
        return
    order = {"Slides or text": 0, "Notebook": 1, "Code": 2, "Workbook": 3, "Power BI": 4}
    files = files.sort_values("kind", key=lambda k: k.map(order), kind="stable")
    kinds = dict(zip(files.path, files.kind))
    label = dict(zip(files.path, files.file))
    path = st.selectbox("File", list(files.path), key=f"course_l_file_{where}", format_func=lambda p: f"{_name_first(label[p])}  ·  {kinds[p]}", help=tip("course_file"))
    suffix = Path(path).suffix.lower()
    if suffix == ".pbix":
        st.info("Power BI files can only be opened in Power BI Desktop. This is where the file is:")
        st.code(path, language=None)
        return
    try:
        if suffix == ".ipynb":
            _steps(co.cells(path), "python")
            return
        parts = _read(path, _when(path))
    except Exception as e:
        st.warning(f"The file could not be read ({e}). Open it in its own program:")
        st.code(path, language=None)
        return
    if not parts:
        st.info("The app cannot show this file, because it is empty or too large. Open it in its own program:")
        st.code(path, language=None)
    elif suffix in (".pdf", ".pptx"):
        page = st.number_input(f"Page (1 to {len(parts)})", 1, len(parts), key=f"course_l_page_{path}", help=tip("course_page")) if len(parts) > 1 else 1
        if suffix == ".pdf":
            st.image(_page(path, _when(path), page), width="stretch")
        else:
            st.text(parts[page - 1][1] or "This slide has only pictures.")
    elif suffix in (".sql", ".py"):
        st.code(parts[0][1][:60_000], language=co.CODE[suffix])
    elif suffix == ".md":
        _markdown(parts[0][1])
    else:
        st.text("\n\n".join(t for _, t in parts)[:60_000])


# ---- Practise ---------------------------------------------------------------
def _practise(files, exercises: list, where: str) -> None:
    if not exercises:
        st.info("No exercise files found in this course. The slides can still have exercises: look under Lessons, or ask about them.")
        return
    a, b = st.columns(2)
    n = a.selectbox("Exercise", range(len(exercises)), key=f"course_p_exercise_{where}", format_func=lambda i: _name_first(exercises[i].file), help=tip("course_exercise"))
    e = exercises[n]
    if e.path is None:
        st.info("The course has a solution to this, but no exercise file. The task itself is usually in the slides.")
        with b:
            st.caption("Only the solution exists")
        _solution_file(e, f"{where}_{n}")
        return
    try:
        todo = _tasks(e.path, _when(e.path))
        done = _tasks(e.solution, _when(e.solution)) if e.solution else []
    except Exception as problem:
        todo, done = [], []
        st.caption(f"The file could not be read ({problem}).")
    if not todo:
        st.info("This exercise has to be done in its own program. This is where the file is:")
        st.code(e.path, language=None)
        _solution_file(e, f"{where}_{n}")
        return
    t = b.selectbox("Task", range(len(todo)), key=f"course_p_task_{where}_{n}", format_func=lambda i: todo[i].title or f"Task {i + 1}", help=tip("course_task"))
    task, key = todo[t], f"{where}_{n}_{t}"
    language = co.CODE.get(Path(e.path).suffix.lower())
    shared = sum(x.solution == e.solution for x in exercises) > 1
    solution, sure = co.solve(task, todo, done, shared)
    with st.container(border=True):
        if language == "excel":
            st.text(task.text or "This sheet has no text.")
            st.caption("Do the exercise in Excel. Paste the formulas here if you want comments on them. The workbook:")
            st.code(e.path, language=None)
        elif task.steps:
            _steps(task.steps, language)
        else:
            _markdown(task.text)
            if task.code:
                st.code(task.code, language=language)
    if solution and not sure:
        st.caption("One solution file covers several exercises here, or it is divided differently. The hints and the solution are therefore for the whole file.")
    if language is None:
        _solution_file(e, key)
        return

    model = pick_model(st, local_ai.models(), "course_model", "the hints and checks are made by rules only")
    _hints(files, task, solution, language, key, model)
    _comments(task, solution, language, key, model)
    if solution is None:
        st.caption("The course has no solution file for this exercise.")
    elif st.toggle("Show the course solution", key=f"course_p_solution_{key}", help=tip("course_solution")):
        if language == "excel":
            if solution.code:
                st.code(solution.code, language=None)
            else:
                st.info("The solution has no new formulas on this sheet. The difference is in charts, layout or typed values. Open the finished workbook to compare:")
            st.code(e.solution, language=None)
        elif solution.steps:
            _steps(solution.steps, language)
        else:
            st.code(solution.code, language=language)


def _solution_file(e, key: str) -> None:
    """For exercises without code: the whole solution, or where it is."""
    if e.solution and st.toggle("Show the course solution", key=f"course_p_solution_{key}", help=tip("course_solution")):
        for path in [e.solution, *e.also]:
            st.markdown(f"**{_plain(Path(path).name)}**")
            suffix = Path(path).suffix.lower()
            try:
                if suffix == ".md":
                    _markdown(_read(path, _when(path))[0][1])
                elif suffix == ".docx":
                    st.text(_read(path, _when(path))[0][1])
                elif suffix == ".ipynb":
                    _steps(co.cells(path), "python")
                elif suffix in (".sql", ".py"):
                    st.code(co.text_of(path), language=co.CODE[suffix])
                else:
                    st.code(path, language=None)
            except Exception as problem:
                st.caption(f"The file could not be read ({problem}).")
                st.code(path, language=None)


def _hints(files, task, solution, language: str, key: str, model) -> None:
    """One step at a time: where to read, a nudge, the functions, the outline."""
    store = st.session_state.setdefault("course_hints", {})
    shown = store.setdefault(key, [])
    code = solution.code if solution else ""
    plan = ["read", *(["nudge"] if model else []), *(["functions", "outline"] if co.functions(code, language) else [])]
    left = [k for k in plan if k not in [x for x, _ in shown]]
    if st.button("Give me a hint" if not shown else "Another hint", icon=":material/lightbulb:", key=f"course_hint_{key}", disabled=not left, help=tip("course_hint")):
        shown.append((left[0], _hint(left[0], files, task, solution, code, language, model)))
        st.rerun()
    for i, (_, text) in enumerate(shown):
        st.info(f"**Hint {i + 1}.** {text}")
    if shown and not left:
        st.caption("There are no more hints. Try to write something and get comments, or look at the solution.")


def _hint(kind: str, files, task, solution, code: str, language: str, model) -> str:
    if kind == "read":
        reading = files[files.kind.eq("Slides or text")]
        found = _search(reading)[0].ask(f"{task.title} {' '.join(co.functions(code, language)[:6])}", 3) if len(reading) else pd.DataFrame()
        pages = [f"- {_plain(Path(r.document).name)}" + (f", page {r.page}" if r.page else "") for r in found.itertuples() if r.document != ai.GLOSSARY]
        return "Read about it here first:\n" + "\n".join(pages) if pages else "The lessons have no page that clearly fits. Read the task again, and write down in your own words what comes in and what should come out."
    if kind == "functions":
        return f"The course solution in {WHERE[language]} uses " + ", ".join(f"`{f}`" for f in co.functions(code, language)[:12]) + "."
    if kind == "outline":
        text = co.outline(code, language)
        return "This is the shape of the solution. Fill in what is missing:\n```" + language + "\n" + text[:2500] + "\n```"
    try:
        with st.spinner("Thinking about a hint. This can take a minute …"):
            text = co.without_spoilers("".join(ai.chat(model, co.HINT_RULES, co.hint_prompt(task, solution), 160)), code)
        return _plain(text) or "Start with the smallest part of the task that you can check on its own."
    except Exception as e:
        local_ai.failed()
        return f"The language model did not answer ({e}). Press again for the next hint."


def _comments(task, solution, language: str, key: str, model) -> None:
    code = st.text_area(f"Your {WHERE[language]}", key=f"course_p_code_{key}", height=180, help=tip("course_code"))
    store = st.session_state.setdefault("course_comments", {})
    if st.button("Comment on my code", icon=":material/rate_review:", key=f"course_comment_{key}", help=tip("course_comment")):
        answer = co.solve_text(solution)
        notes, text = co.check(code, answer, language), ""
        if model and code.strip():
            try:
                with st.spinner("Reading your code. This can take a minute …"):
                    text = co.without_spoilers("".join(ai.chat(model, co.COMMENT_RULES, co.comment_prompt(task, code, solution, notes), 260)), answer, code)
            except Exception as e:
                local_ai.failed()
                text = f"The language model did not answer ({e})."
        store[key] = (code, notes, text)
    if key in store:
        old, notes, text = store[key]
        with st.container(border=True):
            st.markdown("**Checked by rules**\n" + "\n".join(f"- {n}" for n in notes))
            if text:
                st.markdown(f"**Comments from {model or 'the language model'}**")
                _markdown(text)
                st.caption("A small language model can be wrong about code. The course solution is what counts.")
            if old != code:
                st.caption("You have changed the code since these comments.")


# ---- Ask --------------------------------------------------------------------
def _ask(files, solutions: set, where: str) -> None:
    a, b = st.columns([3, 2])
    spoil = a.toggle("Include the solutions", key=f"course_a_solutions_{where}", help=tip("course_include"))
    use = files if spoil else files[~files.path.isin(solutions)]
    use = use[use.kind != "Power BI"].reset_index(drop=True)
    model = pick_model(b, local_ai.models(), "course_model")
    search, failed = _search(use)
    if failed:
        st.caption(f"Could not be read: {', '.join(failed)}.")
    paths = dict(zip(use.file, use.path))
    log = st.session_state.setdefault("course_log", {}).setdefault(where, [])
    question = st.chat_input("Ask about this course", key="course_question")
    if question:
        found = search.ask(question)
        answer = note = ""
        if found.empty:
            answer = "This course does not cover it, as far as the search can see. Try other words, or ask the AI assistant, which searches all the documents."
        elif model:
            try:
                with st.spinner(f"Reading {min(4, len(found))} sources. This can take a minute …"):
                    answer = ai.clean_sources("".join(ai.chat(model, ai.KNOWLEDGE_RULES, ai.knowledge_prompt(question, found.head(4)))), min(4, len(found)))
                note = f"Written by {model}. Small models can be wrong: the sources below are what counts."
            except Exception as e:
                local_ai.failed()
                note = f"The language model did not answer ({e}). Here are the sources."
        log.append((question, answer, note, found))
        del log[:-6]
    if not log:
        st.markdown("Ask in your own words, for example *What should I learn first in this course?* or *Explain the difference between two terms from the slides*.")
    for i, (question, answer, note, found) in enumerate(log):
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            if answer:
                _markdown(answer)
            if note:
                st.caption(note)
            for n, s in enumerate(found.itertuples()):
                with st.expander(f"[{n + 1}] {_plain(s.document)}" + (f", page {s.page}" if s.page else "")):
                    path = paths.get(s.document, "")
                    if s.page and path.lower().endswith(".pdf") and st.toggle("Show the page", key=f"course_show_{where}_{i}_{n}", help=tip("course_show")):
                        st.image(_page(path, _when(path), s.page))
                    elif path.lower().endswith((".ipynb", ".md")) or s.document == ai.GLOSSARY:
                        _markdown(s.text)
                    else:
                        st.text(s.text)
    if log:
        st.button("Clear the conversation", key="course_clear", on_click=log.clear, help=tip("course_clear"))


# ---- Data files -------------------------------------------------------------
def _data(files, solutions: set, course: str, where: str) -> None:
    files = files[~files.path.isin(solutions)]
    if files.empty:
        st.info("This course has no CSV, Excel or Parquet files.")
        return
    st.dataframe(pd.DataFrame({"File": files.file, "Type": files.kind, "Size": (files["size"] / 1e6).map(lambda m: f"{m:,.1f} MB" if m >= 0.1 else "under 0.1 MB")}),
                 hide_index=True, width="stretch", height=min(420, 38 + 35 * len(files)))
    label = dict(zip(files.path, files.file))
    path = st.selectbox("Data file", list(files.path), key=f"course_d_file_{where}", format_func=label.get, help=tip("course_data"))
    st.button("Open in the app", type="primary", icon=":material/open_in_new:", key="course_open", on_click=_open_in_app, args=(path, course), help=tip("course_open"))
