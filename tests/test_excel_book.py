"""Excel specialist: types, formulas, ranges and code are right for any file, whatever the columns are called."""
import io
import re

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src import excel_book as xb
from src import infer
from test_app import clean, open_app


def sales(n=400):
    r = np.random.default_rng(3)
    g = r.choice(["north", "south", "east"], n, p=[0.5, 0.3, 0.2])
    a = r.normal(50, 8, n)
    return pd.DataFrame({"q1": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"), "q2": g, "q3": a.round(2), "q4": (3 * a + np.where(g == "north", 60, 0) + r.normal(0, 5, n)).round(2), "q5": r.choice(["x", "y"], n)})


def plan_file(n=360):
    r = np.random.default_rng(4)
    b = r.integers(100, 900, n).astype(float)
    return pd.DataFrame({"k1": np.tile(pd.date_range("2024-01-01", periods=12, freq="MS"), n // 12), "k2": np.repeat(["a", "b", "c"], n // 3), "Budsjett": b, "Regnskap": (b * r.normal(1.05, 0.1, n)).round(0)})


def opened(data: bytes, values=True):
    return openpyxl.load_workbook(io.BytesIO(data), data_only=values)


def frame(ws) -> pd.DataFrame:
    rows = list(ws.values)
    return pd.DataFrame(rows[1:], columns=rows[0])


def block(ws, title) -> pd.DataFrame:
    rows = [list(r) for r in ws.values]
    at = next(i for i, r in enumerate(rows) if str(r[0]).startswith(title)) + 1
    end = next((i for i in range(at + 1, len(rows)) if rows[i][0] is None or rows[i][0] == "Total shown"), len(rows))
    return pd.DataFrame(rows[at + 1:end], columns=rows[at]).set_index(rows[at][0])


def test_the_data_is_one_clean_table():
    d = sales()
    book = opened(xb.build(d, "t"))
    ws = book["Data"]
    assert list(ws.tables) == [xb.TABLE] and ws.tables[xb.TABLE].ref == "A1:E401"
    got = frame(ws)
    assert pd.api.types.is_datetime64_any_dtype(got.q1) and np.allclose(got.q4, d.q4) and got.q2.tolist() == d.q2.tolist()
    assert book.sheetnames[0] == "Start here" and len(book["Visuals"]._charts) >= 4


def test_the_summary_is_formulas_with_the_right_values():
    d = sales()
    data = xb.build(d, "t")
    got, want = block(opened(data)["Summary"], "By q2"), d.groupby("q2").q4
    assert np.allclose(got["Sum of q4"], want.sum()[got.index]) and np.allclose(got["Average of q4"], want.mean()[got.index])
    texts = [c.value for row in opened(data, values=False)["Summary"].iter_rows() for c in row if isinstance(c.value, str) and c.value.startswith("=")]
    assert len(texts) > 15 and any("SUMIFS(tblData[q4]" in t for t in texts)


def test_overspend_is_positive_and_first():
    d = plan_file()
    found = infer.budget_columns(d)
    assert found
    got = block(opened(xb.build(d, "t", found))["Summary"], "By k2")
    want = (d.Regnskap - d.Budsjett).groupby(d.k2).sum()
    assert np.allclose(got["Variance (actual − budget)"], want[got.index]) and got["Variance (actual − budget)"].is_monotonic_decreasing and want.sum() > 0


def test_names_that_are_hard_for_excel():
    d = sales().rename(columns={"q2": "a[b]#'c", "q4": "=1+1", "q3": "Name", "q5": "name"})
    data = xb.build(d, "t")
    heads = [c.value for c in opened(data)["Data"][1]]
    assert len({h.casefold() for h in heads}) == len(heads) == 5 and "=1+1" in heads
    texts = " ".join(str(c.value) for row in opened(data, values=False)["Summary"].iter_rows() for c in row)
    assert "tblData[a'[b']'#''c]" in texts


def test_wildcards_in_the_groups_are_written_as_values():
    d = sales()
    d["q2"] = d.q2.map({"north": "a*", "south": "ab", "east": "AB"})
    data = xb.build(d, "t")
    got = block(opened(data, values=False)["Summary"], "By q2")
    assert all(not isinstance(v, str) for v in got["Sum of q4"]) and np.allclose(got["Sum of q4"].astype(float), d.groupby("q2").q4.sum()[got.index])


def test_types_that_excel_does_not_have():
    n = 30
    d = pd.DataFrame({"a": pd.date_range("2024-01-01", periods=n, tz="Europe/Oslo"), "b": [float("inf"), *range(n - 1)], "c": [True, False] * 15, "d": [10 ** 17 + i for i in range(n)], "e": ["=SUM(A1)", "http://x.no"] * 15,
                      "f": pd.cut(range(n), 3), "g": [[1], [2]] * 15, "h": ["x" * 40_000] + ["y"] * (n - 1), "i": pd.Series([1, None] * 15, dtype="Int64"), "j": [None] * n, "k": pd.to_timedelta(range(n), unit="h")})
    got = frame(opened(xb.build(d, "t"), values=False)["Data"])
    assert got.d.iloc[1] == str(10 ** 17 + 1) and got.e.iloc[0] == "=SUM(A1)" and pd.isna(got.b.iloc[0]) and got.c.iloc[0] == "Yes" and len(got.h.iloc[0]) == xb.LONGEST_TEXT and got.j.isna().all()


def test_too_much_for_excel_is_said():
    with pytest.raises(ValueError, match="rows"):
        xb.build(pd.DataFrame({"a": np.zeros(xb.MOST_ROWS + 1, dtype="int8")}), "t")
    with pytest.raises(ValueError, match="no rows"):
        xb.build(pd.DataFrame({"a": []}), "t")


def test_the_toolpak_sheet_can_be_used_as_it_is():
    d = sales()
    d["double"] = d.q3 * 2 + 1                          # follows from q3, and would stop the regression
    d.loc[3:9, "q3"] = np.nan
    ws = opened(xb.build(d, "t", target="q4"))["ToolPak"]
    text = {r[0].value: r[1].value for r in ws.iter_rows(min_col=1) for r in [[c for c in r if isinstance(c.value, str)][:2]] if len(r) == 2}
    end, last = re.search(r"Input X Range: \$B\$1:\$([A-Z]+)\$(\d+)", text["Regression"]).groups()
    rows = [[c.value for c in r] for r in ws[f"A1:{end}{last}"]]
    x = np.array(rows[1:], float)
    assert rows[0][0] == "q4" and not np.isnan(x).any() and len(x) == 393 and ws[f"A{int(last) + 1}"].value is None
    assert np.linalg.matrix_rank(np.hstack([np.ones((len(x), 1)), x[:, 1:]])) == x.shape[1] and {"double", "q3"} - set(rows[0])


def test_the_python_code_runs():
    import matplotlib
    matplotlib.use("Agg")
    for d in (sales(), plan_file()):
        ws = opened(xb.build(d, "t", infer.budget_columns(d)))["Python"]
        codes = [r[1].value for r in ws.iter_rows(min_row=4) if r[1].value]
        assert len(codes) >= 3
        table, _ = xb.tidy(d)
        for code in codes:
            *first, last = code.split("\n")
            if last.startswith((" ", ")")):              # an expression over several lines
                i = next(i for i, line in enumerate(code.split("\n")) if line.startswith("(df"))
                first, last = code.split("\n")[:i], "\n".join(code.split("\n")[i:])
            space = {"xl": lambda ref, headers: table.copy(), "pd": pd, "np": np}
            exec("\n".join(first), space)
            assert eval(last, space) is not None


def test_the_question_decides_what_the_summary_is_about():
    d = sales().rename(columns={"q3": "Height", "q5": "Colour"})
    ws = opened(xb.build(d, "t", question="height by colour"))["Summary"]
    assert "Average of Height" in block(ws, "By Colour") and "q4" not in block(ws, "By Colour")


@pytest.mark.parametrize("d", [pd.DataFrame({"a": ["x", "y", "z"]}), pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [None, None]}), pd.DataFrame({"a": pd.date_range("2024", periods=5)}), pd.DataFrame({1: [1, 2, 3], 2: [3, 4, 9]})])
def test_small_and_odd_files_give_a_workbook(d):
    assert opened(xb.build(d, "t"))["Data"].max_row == len(d) + 1 or d.isna().all().all()


def test_the_page_makes_and_offers_the_file(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Excel specialist"))
    assert not at.get("download_button")
    clean(at.button(key="btn_xl_make").click().run())
    assert at.success and at.get("download_button")
    clean(at.text_input(key="xl_question").set_value("Actual by Department").run())
    assert not at.get("download_button")                # another question needs another file
