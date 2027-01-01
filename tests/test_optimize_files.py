"""Saving a model in DuckDB, and the Excel and Power BI files."""
import io
import json
import zipfile

import openpyxl
import pandas as pd
import pytest

from src import optimize as op
from src import optimize_export as ox
from src import optimize_store as store


def model(kind=op.NUMBER):
    return op.Problem(op.MAX, (op.Decision("=north", 3, 0, None, kind), op.Decision("south 'x'", 5, 1, 9, kind)), (op.Limit("Hours", {"=north": 3, "south 'x'": 2}, op.AT_MOST, 18), op.Limit("Floor", {"south 'x'": 1}, op.AT_LEAST, 2), op.Limit("Mix", {"=north": 1, "south 'x'": -1}, op.EXACTLY, -1)), "Margin")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))


def test_a_model_comes_back_as_it_was_saved(home):
    scenarios = {"More": {"Hours": 30.0}}
    assert store.names("A") == []
    store.save(" Plan ", "A", model(), scenarios, op.compare(model(), scenarios)[1])
    store.save("Plan", "A", model(), scenarios, op.compare(model(), scenarios)[1])
    assert store.names("A") == ["Plan"] and store.names("B") == []
    assert store.load("Plan") == (model(), scenarios)
    assert len(store.query("SELECT * FROM result WHERE model = ?", ["Plan"])) == 4
    typed = {"t": pd.DataFrame({"a": ["x", None], "b": [1.5, None], "c": [True, False]}), "total": 300.0, "what": "A"}
    store.save("Plan", "A", model(), scenarios, {}, typed)
    got = store.typed("Plan")
    pd.testing.assert_frame_equal(got.pop("t"), typed.pop("t"))
    assert got == typed
    store.remove("Plan")
    assert store.names("A") == [] and store.query("SELECT * FROM term").empty
    with pytest.raises(ValueError, match="no saved model"):
        store.load("Plan")
    with pytest.raises(ValueError, match="name"):
        store.save("  ", "A", model(), {}, {})


@pytest.mark.parametrize("kind", [op.NUMBER, op.WHOLE])
def test_the_workbook_has_live_formulas_and_the_plan(kind):
    table, found = op.compare(model(kind), {"More": {"Hours": 30}, "Too little": {"Hours": 1}})
    s = found["As it is"]
    data = ox.excel(s, table, "My plan")
    book, values = openpyxl.load_workbook(io.BytesIO(data)), openpyxl.load_workbook(io.BytesIO(data), data_only=True)
    assert book.sheetnames == ["Plan", "Model", "Scenarios"] and book["Plan"]["D7"].value == "=SUM(D5:D6)" and values["Plan"]["D7"].value == pytest.approx(s.total)
    assert book["Plan"]["A5"].value == "=north" and book["Plan"]["A5"].data_type == "s"
    assert [values["Plan"].cell(r, 7).value for r in (10, 11, 12)] == ["Yes"] * 3
    assert [r[0] for r in values["Scenarios"].iter_rows(min_row=2, values_only=True)] == ["As it is", "More", "Too little"]


def test_a_model_without_limits_or_answer_still_gives_a_workbook():
    for p in (op.Problem(op.MIN, (op.Decision("a", 2, 1, 9),), ()), model().with_amounts({"Hours": 1})):
        table, found = op.compare(p, {})
        assert ox.excel(found["As it is"], table, "t")[:2] == b"PK"


def test_the_power_bi_project_has_the_plan_the_limits_and_the_scenarios():
    _, found = op.compare(model(), {"More": {"Hours": 30}, "Too little": {"Hours": 1}})
    with zipfile.ZipFile(io.BytesIO(ox.power_bi(found, "My plan"))) as z:
        names = z.namelist()
        text = "\n".join(z.read(n).decode("utf-8") for n in names if n.endswith((".tmdl", ".md", ".txt")))
        facts = [pd.read_parquet(io.BytesIO(z.read(n))) for n in names if n.endswith(".parquet")]
        for n in names:
            if n.endswith((".pbip", ".pbir", ".pbism", ".json")):
                json.loads(z.read(n))
    assert "fromColumn: Limits.Scenario" in text and "Change from as it is" in text and not [n for n in names if n.endswith(".py")] and "python/source.py" not in text and "[Rows]" not in text
    assert sorted(len(f) for f in facts if len(f.columns) >= 4 and "Scenario" in f)[:1] == [4]


def test_names_power_bi_sees_as_the_same_are_stopped():
    p = op.Problem(op.MAX, (op.Decision("North", 1, 0, 1), op.Decision("north ", 1, 0, 1)), ())
    with pytest.raises(ValueError, match="capital letters"):
        ox.power_bi(op.compare(p, {})[1], "x")
