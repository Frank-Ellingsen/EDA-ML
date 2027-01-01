"""Files nobody has seen before: the layout is worked out from the content, and nothing is lost without a note."""
import pandas as pd
import pytest

from src import reader
from src.data_pipeline import read_and_clean, run_cleaning_pipeline

HEAD = ("sted", "beløp", "dato", "aktiv")
ROWS = [("Oslo", "1 234,50", "01.02.2024", "ja"), ("Bodø", "987,00", "15.02.2024", "nei"), ("Tromsø", "12,25", "28.02.2024", "ja")] * 10


def write(path, separator=";", head=HEAD, rows=ROWS, before="", encoding="utf-8"):
    path.write_bytes((before + "\n".join(separator.join(r) for r in ([head] if head else []) + list(rows)) + "\n").encode(encoding))
    return path


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16", "utf-16-le"])
@pytest.mark.parametrize("separator", [";", "\t", "|"])
def test_encoding_and_separator(tmp_path, encoding, separator):
    d = read_and_clean(write(tmp_path / "a.csv", separator, encoding=encoding))
    assert list(d) == list(HEAD) and len(d) == 30 and d["beløp"].sum() == pytest.approx(22337.5)
    assert pd.api.types.is_datetime64_any_dtype(d.dato) and d.sted[1] == "Bodø"


def test_title_lines_are_passed_over(tmp_path):
    f = write(tmp_path / "a.csv", before="Report 2024;;;\nPrinted 01.03.2024;;;\n;;;\n")
    assert reader.layout(f).header == 4 and "row 4" in reader.layout(f).notes()[0]
    pd.testing.assert_frame_equal(read_and_clean(f), read_and_clean(write(tmp_path / "b.csv")))


def test_no_column_names(tmp_path):
    f = write(tmp_path / "a.csv", head=None)
    d = read_and_clean(f)
    assert list(d) == ["Column 1", "Column 2", "Column 3", "Column 4"] and len(d) == 30 and reader.layout(f).notes()
    f.write_text("yes,red\nno,blue\n" * 5)
    assert reader.layout(f).header == 0 and len(read_and_clean(f)) == 10


@pytest.mark.parametrize("text", ["place,2021,2022,2023\nOslo,5,6,7\nBergen,8,9,10\nBodø,1,2,3\nMoss,4,4,4\n", "1,2,3\n0.5,7,8\n0.1,9,9\n0.2,5,6\n0.3,5,5\n",
                                  "x,y\n1,a\n1,b\n2,c\n3,d\n", "v\n1\n2\n3\n4\n", "a,b,c\n", "first,last\nAnn,Li\nBo,Ek\nCy,Oh\n", ",a\n0,5\n1,6\n2,7\n3,8\n"])
def test_an_ordinary_header_is_kept(tmp_path, text):
    f = tmp_path / "a.csv"
    f.write_text(text, encoding="utf-8")
    plan = reader.layout(f)
    assert plan.header == 1 and plan.plain and not plan.notes()
    pd.testing.assert_frame_equal(reader.read(f), pd.read_csv(f, encoding="utf-8"))


def test_lines_with_too_many_fields_are_counted(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text('a,b,c\n1,2,3\n4,5,6,7\n8,9\n"x\ny",1,2\n1,2,3,\n1,1,1,1\n')
    plan = reader.layout(f)
    d = reader.read(f, plan)
    assert plan.skipped == [3, 8] and len(d) == 4 and d.b.tolist() == [2, 9, 1, 2] and "line 3, 8" in plan.notes()[0]


def test_one_column_of_decimals_is_not_split(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("x\n1,5\n2,5\n3,5\n")
    assert read_and_clean(f).x.sum() == 7.5


def book(path):
    big = pd.DataFrame({"by": ["Oslo", "Bodø"] * 20, "n": range(40)})
    with pd.ExcelWriter(path) as x:
        pd.DataFrame({"About": ["Read me first"]}).to_excel(x, sheet_name="Info", index=False)
        big.to_excel(x, sheet_name="Data", index=False, startrow=3)
        pd.DataFrame({"k": range(5), "v": list("abcde")}).to_excel(x, sheet_name="Small", index=False)
    return path


def test_the_sheet_with_the_table_and_its_header(tmp_path):
    f = book(tmp_path / "a.xlsx")
    plan = reader.layout(f)
    d = reader.read(f, plan)
    assert (plan.sheet, plan.header) == ("Data", 4) and list(d) == ["by", "n"] and d.n.sum() == 780 and pd.api.types.is_integer_dtype(d.n)
    assert list(reader.read(f, reader.layout(f, sheet="Small"))) == ["k", "v"]
    assert list(reader.read(f, reader.layout(f, header=0))) == ["Column 1", "Column 2"]


def test_the_cache_keeps_the_sheets_apart(tmp_path):
    f = str(book(tmp_path / "a.xlsx"))
    small = reader.layout(f, sheet="Small")
    for _ in range(2):
        assert len(run_cleaning_pipeline(f)[0]) == 40 and len(run_cleaning_pipeline(f, small)[0]) == 5


def test_a_column_saved_as_the_index_comes_back(tmp_path):
    pd.DataFrame({"by": ["a", "b"], "n": [1, 2]}).set_index("by").to_parquet(tmp_path / "a.parquet")
    assert list(read_and_clean(tmp_path / "a.parquet")) == ["by", "n"]


def test_empty_files_say_so(tmp_path):
    for text in ("", "\n\n  \n"):
        (tmp_path / "a.csv").write_text(text)
        with pytest.raises(ValueError, match="empty"):
            read_and_clean(tmp_path / "a.csv")


def test_a_total_in_the_last_row():
    d = pd.DataFrame({"who": list("abcd") + ["Whatever"], "x": [1, 2, 3, 4, 10], "y": [0.1, 0.2, 0.3, 0.4, 1.0]})
    assert reader.total_row(d) and not reader.total_row(d.iloc[:-1]) and not reader.total_row(d.head(2))
    assert not reader.total_row(pd.DataFrame({"flag": [0, 0, 0, 1, 1], "x": [5, 3, 8, 1, 2]}))


def test_the_menu_shows_and_corrects_how_a_file_is_read(tmp_path):
    from streamlit.testing.v1 import AppTest

    def draw():
        import streamlit as st
        from src.data_pipeline import read_and_clean
        from src.ui import reading
        plan, key = reading.choose(st.session_state["file"], st.sidebar)
        st.session_state["seen"] = (list(read_and_clean(st.session_state["file"], plan)), key)
    at = AppTest.from_function(draw, default_timeout=60)
    at.session_state["file"] = f = str(book(tmp_path / "a.xlsx"))
    at.run()
    assert not at.exception and at.session_state["seen"] == (["by", "n"], f) and "sheet “Data” of 3; column names from row 4" in at.caption[0].value
    at.selectbox[0].set_value("Small").run()
    assert not at.exception and at.session_state["seen"][0] == ["k", "v"] and at.session_state["seen"][1] != f and at.number_input[0].value == 1
    at.number_input[0].set_value(0).run()
    assert at.session_state["seen"][0] == ["Column 1", "Column 2"]
    at.button[0].click().run()
    assert not at.exception and at.session_state["seen"] == (["by", "n"], f)


def test_brotli_is_refused_until_pyarrow_is_safe(tmp_path, monkeypatch):
    import pyarrow
    d = pd.DataFrame({"a": range(50), "b": list("xy") * 25})
    for kind in ("snappy", "zstd", "gzip", None):
        d.to_parquet(tmp_path / "ok.parquet", compression=kind)
        assert read_and_clean(tmp_path / "ok.parquet").equals(d)
    d.to_parquet(tmp_path / "bad.parquet", compression={"a": "snappy", "b": "brotli"})       # one column is enough
    monkeypatch.setattr(pyarrow, "__version__", "23.0.1")
    with pytest.raises(ValueError, match="Brotli"):
        read_and_clean(tmp_path / "bad.parquet")
    monkeypatch.setattr(pyarrow, "__version__", "26.0.1")
    assert len(read_and_clean(tmp_path / "bad.parquet")) == 50


def test_a_workbook_with_macros_is_read_like_any_other(tmp_path, monkeypatch):
    import openpyxl
    from src import data_model
    book = openpyxl.Workbook()
    for row in [["zq", "mm"], *[[i, f"r{i}"] for i in range(12)]]:
        book.active.append(row)
    for name in ("plain.xlsx", "macro.xlsm", "LOUD.XLSM"):
        book.save(tmp_path / name)
    same = reader.read(tmp_path / "plain.xlsx")
    assert len(same) == 12 and all(reader.read(tmp_path / n).equals(same) for n in ("macro.xlsm", "LOUD.XLSM"))
    tables, notes = data_model.read_tables([tmp_path / "macro.xlsm"])
    assert not notes and [len(t) for t in tables.values()] == [12]


def test_a_hidden_sheet_is_not_opened_first_but_can_be_chosen(tmp_path):
    """Workbooks with macros often keep menus and translations in a hidden sheet that is larger than the data."""
    import openpyxl
    book = openpyxl.Workbook()
    for row in [["zq", "mm"], *[[i, i * 2] for i in range(12)]]:
        book.active.append(row)
    book.active.title = "seen"
    other = book.create_sheet("unseen")
    for i in range(200):
        other.append([f"t{i}", f"u{i}", f"v{i}", i])
    book.save(tmp_path / "a.xlsm")
    assert reader.layout(tmp_path / "a.xlsm").sheet == "unseen"            # the largest, while it can be seen
    other.sheet_state = "hidden"
    book.save(tmp_path / "b.xlsm")
    plan = reader.layout(tmp_path / "b.xlsm")
    assert plan.sheet == "seen" and "unseen" in plan.sheets
    assert reader.layout(tmp_path / "b.xlsm", sheet="unseen").sheet == "unseen"
    book["seen"].delete_rows(1, 20)
    book.save(tmp_path / "c.xlsm")
    assert reader.layout(tmp_path / "c.xlsm").sheet == "unseen"            # nothing else to show
