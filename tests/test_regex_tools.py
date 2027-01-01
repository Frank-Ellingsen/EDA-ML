"""Regex tools: the patterns find what they say, cleaning is exact, and a bad pattern gives a message instead of a stop."""
import io

import numpy as np
import pandas as pd
import pytest

from src import regex_tools as rx
from test_app import clean, open_app

HITS = {
    "Email address": (["write to a.b+c@ex-ample.co.no."], ["a.b+c@ex-ample.co.no"], "no at sign here"),
    "Phone number (Norway)": (["tel +47 22 33 44 55 or 912 34 567"], ["+47 22 33 44 55", "912 34 567"], "invoice 1234567890"),
    "Organisation number (Norway)": (["org 912 345 678"], ["912 345 678"], "712345678 9123456789"),
    "Date, day first": (["on 31.12.2026"], ["31.12.2026"], "32.12.2026"),
    "Date, year first": (["on 2026-12-31"], ["2026-12-31"], "2026-13-31"),
    "Amount (1 234,50)": (["paid 1 234,50 and 12,5 and 1.000"], ["1 234,50", "12,5", "1.000"], "in 2026"),
    "Amount (1,234.50)": (["paid 1,234.50 and 12.5"], ["1,234.50", "12.5"], "in 2026"),
    "Percent": (["12,5 % and 7%"], ["12,5 %", "7%"], "12 of 100"),
    "Web address": (["see https://x.no/a?b=1."], ["https://x.no/a?b=1"], "x.no"),
    "Hashtag": (["a #tag"], ["#tag"], "a#tag"),
    "HTML tags": (["<p class='a'>x</p>"], ["<p class='a'>", "</p>"], "1 < 2 > 0"),
    "Repeated words": (["it is is so"], ["is is"], "this is"),
    "Text in quotes": (["he said «yes»"], ["«yes»"], "no quotes"),
}


@pytest.mark.parametrize("name", HITS)
def test_ready_made_patterns(name):
    texts, want, miss = HITS[name]
    assert [m[0] for m in rx.find(texts[0], rx.LIBRARY[name][0])] == want and not rx.find(miss, rx.LIBRARY[name][0])


def test_every_ready_made_pattern_is_valid_and_explained():
    for name, (pattern, new, about) in rx.LIBRARY.items():
        parts = rx.explain(pattern)
        assert "".join(p for p, _ in parts) == pattern and all(said for _, said in parts), name
        rx.clean("some text 1 234,50", [rx.Step(rx.REPLACE, pattern, new)])


def test_the_explanation_says_what_the_parts_mean():
    said = dict(rx.explain(r"^(?P<y>\d{4})-(\w+?)[^ab]\1?$"))
    assert said[r"\d"] == "a digit" and said["{4}"].endswith("exactly 4 times") and "“y”" in said["(?P<y>"] and "group 2" in said["("] and "as few as possible" in said["+?"] and "not one of: ab" in said["[^ab]"] and "group 1" in said[r"\1"]


def test_cleaning_runs_the_steps_in_order():
    text = "<p>a   b</p>\n\nc  \n"
    steps = [rx.Step(rx.REPLACE, *rx.LIBRARY[n][:2]) for n in ("HTML tags", "Repeated spaces", "Spaces at the start and end of lines", "Empty lines")]
    got, counts = rx.clean(text, steps)
    assert got == "a b\nc\n" and counts[0] == 2 and len(counts) == 4
    assert rx.clean("a1\nb\nc2", [rx.Step(rx.KEEP, r"\d")])[0] == "a1\nc2" and rx.clean("a1\nb\nc2", [rx.Step(rx.DROP, r"\d")])[0] == "b\n"
    assert rx.clean("a1b22", [rx.Step(rx.EXTRACT, r"\d+")]) == ("1\n22", [2])
    assert rx.clean("Ola Nord", [rx.Step(rx.REPLACE, r"(?P<a>\w+) (\w+)", r"\2, \g<a>")])[0] == "Nord, Ola"


def test_bad_patterns_give_a_message():
    with pytest.raises(ValueError, match="not valid"):
        rx.find("a", "(a")
    with pytest.raises(ValueError, match="not valid"):
        rx.clean("a", [rx.Step(rx.REPLACE, "a", r"\3")])
    with pytest.raises(ValueError, match="first"):
        rx.find("a", "")


def test_a_pattern_that_never_ends_is_stopped(monkeypatch):
    monkeypatch.setattr(rx, "SECONDS", 0.3)
    for run in (lambda: rx.find("a" * 60 + "!", r"^(a|aa)+$(?<=b)"), lambda: rx.clean("a" * 60 + "!", [rx.Step(rx.REPLACE, r"^(a|aa)+$(?<=b)", "")])):
        try:
            run()
        except ValueError as e:
            assert "stopped" in str(e)


def test_matches_become_a_table_with_lines_and_groups():
    got = rx.as_table("x\nkey=1\nkey=2", r"(?P<name>\w+)=(\d)")
    assert got.Line.tolist() == [2, 3] and list(got.columns) == ["Line", "Match", "name", "Group 2"] and got["Group 2"].tolist() == ["1", "2"]
    assert list(rx.as_table("a", r"(?P<line>a)").columns) == ["Line", "Match", "line (group)"]


def test_the_marked_text_cannot_run_code():
    text = "<script>alert(1)</script> a"
    page = rx.marked(text, rx.find(text, "script|a"))
    assert "<script" not in page and page.count("<mark") == 5 - 1 and "&lt;" in page


def test_tables_keep_their_empty_cells_and_types():
    d = pd.DataFrame({"k": [" a ", None, "b  c", "zz"], "n": [1.5, 2.0, np.nan, 4.0]}, index=[5, 6, 7, 8])
    got, counts = rx.clean_table(d, ["k", "n"], [rx.Step(rx.REPLACE, r"^\s+|\s+$", ""), rx.Step(rx.REPLACE, r"\s+", " ")])
    assert got.k.tolist() == ["a", None, "b c", "zz"] and got.n.dtype == float and counts == [2, 1] and d.k.iloc[0] == " a "
    assert rx.clean_table(d, ["k"], [rx.Step(rx.DROP, "z")])[0].index.tolist() == [5, 6, 7]
    out = rx.columns_from(d.assign(**{"k w": 1}), "k", r"(?P<w>[a-c])")
    assert list(out.columns) == ["k", "n", "k w", "k w (2)"] and out["k w (2)"].tolist() == ["a", None, "b", None]


def test_files_with_norwegian_letters_are_read():
    for code in ("utf-8", "utf-8-sig", "cp1252", "utf-16"):
        assert rx.text_of("a.txt", "blåbær og øl".encode(code)) == "blåbær og øl"
    with pytest.raises(ValueError, match="PDF"):
        rx.text_of("a.pdf", b"not a pdf")
    assert pd.read_excel(io.BytesIO(rx.excel(pd.DataFrame({"a": ["=1+1", "x"]})))).a.tolist() == ["=1+1", "x"]


def test_recipes_are_saved_and_deleted(monkeypatch, tmp_path):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    steps = [rx.Step(rx.REPLACE, r"\d", "#", ("Ignore case",)), rx.Step(rx.KEEP, "a")]
    rx.save(" mine ", steps)
    assert rx.saved() == {"mine": steps}
    rx.remove("mine")
    assert rx.saved() == {}
    rx._store().write_text("broken", encoding="utf-8")
    assert rx.saved() == {}


def test_the_page(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Regex tools"))
    clean(at.selectbox(key="rx_t_ready").select("Email address").run())
    assert at.metric[0].value == "1" and "post@example.com" in at.dataframe[0].value.Match.tolist()
    clean(at.segmented_control(key="rx_what").set_value("🧹 Clean").run())
    clean(at.selectbox(key="rx_c_ready").select("Repeated spaces").run())
    clean(at.button(key="btn_rx_add").click().run())
    assert any("matches" in m.value for m in at.markdown) and at.get("download_button")
    clean(at.radio(key="rx_from").set_value("The open file").run())
    clean(at.segmented_control(key="rx_what").set_value("📤 Extract to a table").run())
    clean(at.text_input(key="rx_x_pattern_Write my own").set_value(r"(?P<first>\w)").run())
    assert any("New columns" in m.value for m in at.markdown)
