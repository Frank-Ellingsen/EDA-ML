"""Worksheets with data, notes and results side by side. Ordinary files must be read as before."""
import numpy as np
import pandas as pd
import pytest

from src import reader
from src.data_pipeline import run_cleaning_pipeline


def sheet(n=40, seed=0):
    """Two columns of data, an empty column, a list of results, an empty column, and a small table."""
    r = np.random.default_rng(seed)
    a, b = r.normal(50, 9, n).round(1), r.integers(100, 900, n)
    rows = [["Did q1 rise?"] + [""] * 8, [""] * 9, ["q1", "q2", "", "RESULT", "", "", "bin", "count", ""]]
    notes = [("Mean:", "50.1"), ("Median:", "49.8"), ("Std Dev:", "9.2"), ("Skew:", "0.1"), ("P-Value:", "0.03")]
    for i in range(n):
        rows.append([a[i], b[i], "", *(notes[i] if i < 5 else ("", "")), "", *((10 * i, i + 3) if i < 6 else ("", "")), ""])
    return rows, a, b


def save(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, header=False) if str(path).endswith("csv") else pd.DataFrame([[None if v == "" else v for v in r] for r in rows]).to_excel(path, index=False, header=False)
    return path


@pytest.mark.parametrize("kind", ["csv", "xlsx"])
def test_the_data_is_found_and_another_table_can_be_chosen(tmp_path, kind):
    rows, a, b = sheet()
    f = save(rows, tmp_path / f"w.{kind}")
    plan = reader.layout(f)
    df = reader.read(f, plan)
    assert list(df.columns) == ["q1", "q2"] and df.q1.tolist() == pytest.approx(a) and df.q2.tolist() == b.tolist() and pd.api.types.is_numeric_dtype(df.q2)
    assert len(plan.tables) == 2 and "table 1 of 2" in " ".join(plan.notes())
    small = reader.read(f, reader.layout(f, table=1))
    assert list(small.columns) == ["bin", "count"] and len(small) == 6
    whole = reader.read(f, reader.layout(f, table=-1))
    assert whole.shape[1] > 5 and reader.layout(f, table=-1).table is None
    clean, _, _ = run_cleaning_pipeline(str(f), plan)
    other, _, _ = run_cleaning_pipeline(str(f), reader.layout(f, table=1))
    assert clean.shape == (40, 2) and other.shape == (6, 2)


def test_tables_beside_each_other_with_the_same_rows_are_one(tmp_path):
    n = 30
    rows = [["id", "x", "", "id", "y", "", "day", "room"]] + [[i, i * 2, "", i, i * 3, "", *((i, 8) if i < 5 else ("", ""))] for i in range(n)]
    plan = reader.layout(save(rows, tmp_path / "a.csv"))
    assert plan.tables[0].names == ("id", "x", "y") and plan.tables[1].names == ("day", "room")


def test_columns_of_different_length_are_kept_together(tmp_path):
    rows = [["A", "", "B", "", "STATS", ""]] + [[i if i < 20 else "", "", 90 - i, "", *(("Mean:", 4) if i == 0 else ("", ""))] for i in range(40)]
    df = reader.read(save(rows, tmp_path / "a.csv"))
    assert list(df.columns) == ["A", "B"] and df.A.count() == 20 and df.B.count() == 40


@pytest.mark.parametrize("make", [
    lambda n, r: pd.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n), "c": r.choice(["x", "y"], n)}),
    lambda n, r: pd.DataFrame({"a": r.normal(size=n), "empty": [None] * n, "c": r.choice(["x", "y"], n)}),
    lambda n, r: pd.DataFrame({c: np.where(r.random(n) < 0.8, np.nan, r.normal(size=n)) for c in "abcdef"}),
    lambda n, r: pd.DataFrame({"Unnamed: 0": range(n), "b": r.normal(size=n), "c": r.normal(size=n)}),
], ids=["ordinary", "an empty column", "mostly missing", "saved with row numbers"])
def test_an_ordinary_file_is_one_table(tmp_path, make):
    df = make(60, np.random.default_rng(1))
    df.rename(columns={"Unnamed: 0": ""}).to_csv(tmp_path / "a.csv", index=False)
    assert reader.layout(tmp_path / "a.csv").tables == [] and reader.read(tmp_path / "a.csv").shape == df.shape


def test_the_sheet_with_the_data_is_chosen_among_many(tmp_path):
    rows, a, _ = sheet(60)
    with pd.ExcelWriter(tmp_path / "b.xlsx") as w:
        big = [["Title"] + [None] * 25] + [[None] * 26] + [[("Mean:" if i == j else None) for j in range(26)] for i in range(70)]
        pd.DataFrame(big).to_excel(w, sheet_name="Notes", index=False, header=False)
        pd.DataFrame({"k": range(60), "v": a, "u": a * 2}).to_excel(w, sheet_name="Raw", index=False)
        pd.DataFrame([[None if v == "" else v for v in r] for r in rows]).to_excel(w, sheet_name="Work", index=False, header=False)
    assert reader.layout(tmp_path / "b.xlsx").sheet in ("Raw", "Work")
    assert reader.layout(tmp_path / "b.xlsx", sheet="Notes").sheet == "Notes"
