"""The course page works from structure and content, reads without changing, and never runs code or gives answers away by itself."""
import json
import os
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src import assistant as ai
from src import courses as co
from test_app import clean, open_app


def book(*steps):
    return json.dumps({"cells": [{"cell_type": k, "source": t.splitlines(True), **({"outputs": [{"text": "RESULT"}]} if k == "code" else {})} for k, t in steps]})


TASK_1 = ("markdown", "# Assignment 1: Totals per shop\n\nFind the total sales for each shop. The budget is $5 or $10.")
TASK_2 = ("markdown", "# Assignment 2: Best month\n\nWhich month had the highest sales of them all?")
EXERCISE = book(("code", "import pandas as pd"), TASK_1, ("code", ""), ("code", ""), TASK_2, ("code", ""), ("code", ""))
ANSWER_1 = 'totals = sales.groupby("shop")["amount"].sum().sort_values(ascending=False)'
SOLUTION = book(("code", "import pandas as pd"), TASK_1, ("code", ANSWER_1), ("code", "totals.head(3)"), TASK_2, ("code", 'sales.groupby("month")["amount"].sum().idxmax()'), ("code", "print('done')"))


@pytest.fixture
def folder(tmp_path):
    """Two subjects with names the app has never seen, a second sorting of the same files, and things to stay away from."""
    root = tmp_path / "kurs"
    def put(name, text):
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p
    a, b = "Tema A/Zebra 101", "Tema B/Giraffe"
    put(f"{a}/oppg/01_shops_assignments.ipynb", EXERCISE)
    put(f"{a}/oppg/01_shops_solutions.ipynb", SOLUTION)
    put(f"{a}/data/sales.csv", "shop,amount,month\nA,1,1\nB,2,2\n")
    put(f"{a}/notes.md", "# Grouping\n\nUse groupby to split the rows by shop, and then sum the sales in each group. This gives the total sales per shop.")
    put(f"{b}/q.sql", "/*\n1. List all the staff members by name.\n*/\n\n/*\n2. Count the films in each store.\n*/\n")
    put(f"{b}/q_solution.sql", "/*\n1. List all the staff members by name.\n*/\nSELECT first_name FROM staff;\n/*\n2. Count the films in each store.\n*/\nSELECT store_id, COUNT(film_id) AS films\nFROM inventory\nGROUP BY store_id;\n")
    put(f"{b}/setup_project.sql", "CREATE TABLE x (a INT);")
    put(f"{b}/more/week.md", "Welcome to the course about giraffes, where we count long necks and tall trees every week.")
    for f in list(root.rglob("*.*")):                       # the same files once more, sorted by type and renamed
        if f.is_file():
            put(f"Sorted/{f.suffix[1:]}/{f.stem} [{f.parent.name}]{f.suffix}", f.read_text(encoding="utf-8"))
    for secret in (f"{a}/.env", f"{a}/credentials_x.csv", f"{a}/.hidden/x.md", f"{a}/.ipynb_checkpoints/01.ipynb", "_Archive/old/x.md", f"{a}/mail.eml", f"{a}/key.pem"):
        put(secret, "SECRET")
    put("program/requirements.txt", "x")
    put("program/readme.md", "x")
    return root


def course(files, name):
    return files[files.course == name].reset_index(drop=True)


def state(root):
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")}


def test_courses_are_found_without_copies_and_private_files(folder):
    d = co.scan(folder)
    assert set(zip(d.subject, d.course)) == {("Tema A", "Zebra 101"), ("Tema B", "Giraffe")}
    assert set(course(d, "Zebra 101").file) == {"notes.md", "data/sales.csv", "oppg/01_shops_assignments.ipynb", "oppg/01_shops_solutions.ipynb"}


def test_a_folder_of_courses_without_subjects(folder):
    assert set(co.scan(folder / "Tema A").course) == {"Zebra 101"}


def test_empty_and_strange_folders(tmp_path):
    assert co.scan(tmp_path).empty
    (tmp_path / "x" / "y").mkdir(parents=True)
    (tmp_path / "x" / "y" / "broken.ipynb").write_text("{not json")
    d = co.scan(tmp_path)
    assert co.pair(d) == [] and co.tasks(d.path[0])[0].steps == []
    search, failed = co.search(d)
    assert not failed and search.ask("groupby totals").empty


def test_exercises_get_their_solutions(folder):
    d = co.scan(folder)
    (e,) = co.pair(course(d, "Zebra 101"))
    assert e.file.endswith("assignments.ipynb") and e.solution.endswith("solutions.ipynb")
    (q,) = co.pair(course(d, "Giraffe"))                    # the script that makes the tables is not an exercise
    assert q.file == "q.sql" and q.solution.endswith("q_solution.sql")


def test_pairs_are_found_when_the_names_say_nothing(folder):
    at = folder / "Tema A/Zebra 101/oppg"
    (at / "01_shops_assignments.ipynb").rename(at / "alpha.ipynb")
    (at / "01_shops_solutions.ipynb").rename(at / "omega.ipynb")
    (e,) = co.pair(course(co.scan(folder), "Zebra 101"))
    assert e.file == "oppg/alpha.ipynb" and e.solution.endswith("omega.ipynb")


def test_each_task_gets_its_own_part_of_the_solution(folder):
    d = co.scan(folder)
    for name, titles, part in (("Zebra 101", ["Assignment 1: Totals per shop", "Assignment 2: Best month"], "idxmax"), ("Giraffe", ["1. List all the staff members by name.", "2. Count the films in each store."], "COUNT")):
        (e,) = co.pair(course(d, name))
        todo, done = co.tasks(e.path), co.tasks(e.solution)
        assert [t.title for t in todo] == titles
        found, sure = co.solve(todo[1], todo, done)
        assert sure and part in found.code and part not in co.solve(todo[0], todo, done)[0].code
        assert "RESULT" not in str(done)


def test_workbooks_show_only_the_new_formulas(tmp_path):
    import openpyxl
    for name, extra in (("a.xlsx", {}), ("a_COMPLETE.xlsx", {"C2": "=SUM(A2:B2)"})):
        w = openpyxl.Workbook()
        for c, v in {"A1": "Add the numbers", "A2": 1, "B2": 2, "D2": "=A2", **extra}.items():
            w.active[c] = v
        (tmp_path / "s" / "c").mkdir(parents=True, exist_ok=True)
        w.save(tmp_path / "s" / "c" / name)
    (e,) = co.pair(co.scan(tmp_path))
    todo, done = co.tasks(e.path), co.tasks(e.solution)
    assert co.solve(todo[0], todo, done)[0].code == "C2: =SUM(A2:B2)" and "Add the numbers" in todo[0].text
    assert co.functions("C2: =SUM(A2:B2)", "excel") == ["SUM"]


def test_hints_show_the_shape_and_not_the_answer():
    assert co.functions(ANSWER_1, "python") == ["groupby", "sum", "sort_values"]
    shape = co.outline(ANSWER_1 + "  # best shop", "python")
    assert "groupby" in shape and not any(x in shape for x in ("totals", "amount", '"shop"', "best"))
    sql = "SELECT store, COUNT(film) FROM stock -- secret\nLEFT JOIN shop ON a = 'x' GROUP BY store"
    assert {"LEFT JOIN", "GROUP BY", "COUNT"} <= set(co.functions(sql, "sql")) and "JOIN" not in co.functions(sql, "sql")
    assert not any(x in co.outline(sql, "sql") for x in ("film", "store", "stock", "secret", "'x'"))


def test_code_is_checked_but_never_run(tmp_path):
    trap = tmp_path / "ran"
    code = f"%matplotlib inline\nopen({str(trap)!r}, 'w').write('x')"
    assert "no syntax errors" in co.check(code, "", "python")[0] and not trap.exists()
    assert "line 2" in co.check("a = 1\nb = = 2", "", "python")[0]
    assert "parentheses" in co.check("SELECT COUNT(a FROM b", "", "sql")[0]
    assert any("`groupby`" in n for n in co.check("sales.sum()", ANSWER_1, "python"))
    assert co.check(" ", ANSWER_1, "python") == ["There is no code yet."]


def test_the_model_cannot_give_the_answer_away():
    said = f"Good start.\n```python\n{ANSWER_1}\n```\nWrite `{ANSWER_1}` instead.\nCheck the sorting."
    clean_text = co.without_spoilers(said, ANSWER_1)
    assert "groupby" not in clean_text and "Good start." in clean_text and "Check the sorting." in clean_text
    assert "groupby" in co.without_spoilers(f"`{ANSWER_1}` is right.", ANSWER_1, own=ANSWER_1)        # quoting the user's own line is fine


def test_word_and_slides_can_be_read(tmp_path):
    from pptx import Presentation
    with zipfile.ZipFile(tmp_path / "a.docx", "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello </w:t></w:r><w:r><w:t>world</w:t></w:r></w:p></w:body></w:document>')
    deck = Presentation()
    deck.slides.add_slide(deck.slide_layouts[0]).shapes.title.text = "Star schema"
    deck.save(tmp_path / "b.pptx")
    assert co.read(tmp_path / "a.docx") == [(0, "Hello world")] and co.read(tmp_path / "b.pptx") == [(1, "Star schema")]


def test_the_folder_is_suggested_from_the_documents_in_use(folder, tmp_path, monkeypatch):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path / "home"))
    assert co.find_root() is None
    monkeypatch.setenv("EDA_ML_KNOWLEDGE", str(folder / "Sorted" / "md"))
    assert co.find_root() == folder
    co.save_root(str(folder / "Tema A"))
    assert co.find_root() == folder / "Tema A"


# ---- The page ---------------------------------------------------------------
@pytest.fixture
def page(folder, tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("EDA_ML_HOME", str(home))
    monkeypatch.setattr(ai, "models", lambda: [])
    co.save_root(str(folder))
    def start(tab=None, course_name=("Tema A", "Zebra 101")):
        import streamlit as st
        st.cache_data.clear()
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file("../app.py", default_timeout=120)
        at.session_state["select_dataset_sidebar"] = "financial_test_data.csv"
        at.session_state["page"] = "Courses"
        at.session_state["course_name"] = course_name
        if tab:
            at.session_state["course_tab"] = tab
        return clean(at.run())
    return start


def button(at, start):
    return next(b for b in at.button if (b.key or "").startswith(start))


def words(at):
    return " ".join(str(x.value) for k in ("markdown", "info", "caption", "code", "text") for x in at.get(k))


def test_every_tab_opens_for_every_course(page, folder):
    before = state(folder)
    for name in (("Tema A", "Zebra 101"), ("Tema B", "Giraffe")):
        for tab in ("📚 Lessons", "✏️ Practise", "💬 Ask about the course", "📂 Data files"):
            at = page(tab, name)
            for kind in ("selectbox", "button", "toggle", "text_area", "text_input", "number_input"):
                assert all(w.proto.help for w in at.get(kind)), (tab, kind)
    assert state(folder) == before


def test_hints_come_one_at_a_time_and_the_solution_only_on_request(page):
    at = page("✏️ Practise")
    assert "sort_values" not in words(at)
    for n in range(1, 4):
        at = clean(button(at, "course_hint_").click().run())
        assert sum("Hint" in i.value for i in at.info) == n
    hints = [i.value for i in at.info if "Hint" in i.value]
    assert "notes.md" in hints[0] and "groupby" in hints[1] and "totals" not in hints[2]
    assert button(at, "course_hint_").disabled and ANSWER_1 not in words(at)
    at.toggle[0].set_value(True)
    assert ANSWER_1 in words(clean(at.run()))


def test_comments_use_the_model_when_there_is_one(page, monkeypatch):
    asked = []
    monkeypatch.setattr(ai, "models", lambda: [("m:3b", 2_000_000_000)])
    monkeypatch.setattr(ai, "thinks_aloud", lambda m: False)
    monkeypatch.setattr(ai, "chat", lambda model, rules, text, longest=0: asked.append(text) or iter(["Looks fine.\n", ANSWER_1]))
    at = page("✏️ Practise")
    at.selectbox(key="course_model").set_value("m:3b").run()
    at.text_area[0].set_value("sales.sum(").run()
    at = clean(button(at, "course_comment_").click().run())
    assert "Syntax error" in words(at) and "Looks fine." in words(at) and ANSWER_1 not in words(at)
    assert "sales.sum(" in asked[-1]


def test_questions_do_not_search_the_solutions_unless_asked(page):
    at = page("💬 Ask about the course")
    at = clean(at.chat_input[0].set_value("total sales per shop groupby").run())
    names = [e.label for e in at.expander]
    assert any("notes.md" in n for n in names) and not any("solutions" in n for n in names)


def test_a_data_file_opens_in_the_app(page, folder, monkeypatch):
    before, target = state(folder), Path("data/uploads/sales (Zebra 101).csv")
    try:
        at = page("📂 Data files")
        at = clean(button(at, "course_open").click().run())
        assert at.session_state["page"] == "Home" and any("sales (Zebra 101).csv" in s.value for s in at.subheader)
        at = clean(button(at, "course_close").click().run())
        assert any("financial_test_data.csv" in s.value for s in at.subheader)
        assert state(folder) == before
    finally:
        target.unlink(missing_ok=True)
        for f in Path("data/uploads/cache").glob("sales (Zebra 101).csv.*"):
            f.unlink()


def test_the_page_without_a_folder(monkeypatch, tmp_path):
    import streamlit as st
    st.cache_data.clear()
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Courses"))
    at.text_input(key="course_folder").set_value(str(tmp_path / "missing")).run()
    at = clean(at.button(key="course_use").click().run())
    assert "no such folder" in at.warning[0].value


def test_parts_with_tasks_inside_are_divided_by_part(tmp_path):
    f = tmp_path / "x.sql"
    f.write_text("-- PART I: Schools\n\n-- TASK 1: a\nSELECT 1;\n\n-- TASK 2: b\nSELECT 2;\n\n-- PART II: Pay\n\n-- TASK 1: c\nSELECT 3;\n")
    assert [t.title for t in co.tasks(f)] == ["PART I: Schools", "PART II: Pay"] and "SELECT 2" in co.tasks(f)[0].code
