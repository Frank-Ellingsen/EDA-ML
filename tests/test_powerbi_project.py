"""Power BI specialist: the model is a valid star, and the measures follow what the numbers are, whatever the columns are called."""
import io
import json
import re
import zipfile

import numpy as np
import pandas as pd
import pytest

from src import infer
from src import powerbi_project as pb
from test_app import clean, open_app
from test_excel_book import plan_file, sales


def files(data: bytes) -> dict:
    z = zipfile.ZipFile(io.BytesIO(data))
    return {n: z.read(n) for n in z.namelist()}


def ledger():
    """Accounts with a name each, a running total, and no accounts for the last four months."""
    r = np.random.default_rng(5)
    rows = []
    for code in (101, 205, 309, 412):
        plan = actual = 0.0
        for month in range(1, 13):
            plan += 1000
            actual += r.uniform(900, 1300)
            rows.append((pd.Timestamp(2025, month, 28), code, f"name {code}", plan, round(actual) if month <= 8 else 0))
    return pd.DataFrame(rows, columns=["z1", "z2", "z3", "Budget", "Actual"])


def check_star(m):
    for a, t, k in m.links:
        d, f = m.tables[t][k], m.tables[pb.FACT][a]
        assert d.is_unique and d.notna().all() and set(f.dropna()) <= set(d)


def test_the_categories_become_dimensions():
    d = sales()
    m = pb.model(d)
    check_star(m)
    assert {a for a, _, _ in m.links} == {"q2", "q5", pb.DAY_KEY} and len(m.tables[pb.FACT]) == len(d)
    days = m.tables[pb.DATES].Date
    assert days.iloc[0] == pd.Timestamp("2024-01-01") and days.iloc[-1] == pd.Timestamp("2025-12-31") and (days.diff().dropna().dt.days == 1).all()


def test_a_name_goes_with_its_code_and_a_code_is_not_summed():
    m = pb.model(ledger(), infer.budget_columns(ledger()))
    check_star(m)
    dim = next(t for a, t, _ in m.links if a in ("z2", "z3"))
    assert {"z2", "z3"} == set(m.tables[dim].columns) and len({"z2", "z3"} & set(m.tables[pb.FACT].columns)) == 1
    assert not any("z2" in x.name for x in m.measures)


def test_a_running_total_is_read_on_the_last_reported_day():
    d = ledger()
    found = infer.budget_columns(d)
    m = pb.model(d, found)
    by = {x.name: x.dax for x in m.measures}
    assert "DATE ( 2025, 8, 28 )" in by["Last reported day"] and not any(x.name.startswith("Total Actual") for x in m.measures)
    assert "Actual - Budget" in by["Variance"] and "year to date" not in " ".join(by)


def test_every_reference_in_the_measures_exists():
    for d in (sales(), plan_file(), ledger()):
        m = pb.model(d, infer.budget_columns(d))
        names = {x.name for x in m.measures}
        for x in m.measures:
            for t, c in re.findall(r"'([^']+)'\[([^\]]+)\]", x.dax):
                assert c in m.tables[t].columns, (x.name, t, c)
            assert set(re.findall(r"(?<!')\[([^\]]+)\]", x.dax)) <= names, x.name
        guide = " ".join(" ".join(v) for v in pb.visuals(m, d, pb.ve.suggest(d, pb.cf.column_roles(d), infer.budget_columns(d), "")[0]))
        assert set(re.findall(r"(?<!')\[([^\]]+)\]", guide)) <= names


def test_the_zip_is_a_whole_project():
    d = sales()
    got = files(pb.build(d, "my file", "D:/x y", csv=True))
    project = json.loads(got["my_file.pbip"])
    assert project["artifacts"][0]["report"]["path"] == "my_file.Report" and "my_file.Report/definition.pbir" in got
    for name, raw in got.items():
        if name.endswith((".json", ".pbip", ".pbir", ".pbism", ".platform")):
            json.loads(raw)
    model = "my_file.SemanticModel/definition/"
    assert '"D:\\x y\\data\\"' in got[model + "expressions.tmdl"].decode()
    for name, raw in got.items():
        if name.startswith(model + "tables/") and (source := re.search(r'DataFolder & "([^"]+)"', raw.decode())):
            table = pd.read_parquet(io.BytesIO(got["data/" + source[1]]))
            columns = re.findall(r"sourceColumn: (.+)", raw.decode())
            assert columns == list(table.columns) and "csv/" + source[1].replace(".parquet", ".csv") in got


def test_hard_names_are_quoted():
    d = sales().rename(columns={"q2": "it's [a] b", "q4": "x.y: z", "q3": "Date key"})
    m = pb.model(d)
    text = "\n".join(pb.tmdl(m, "C:\\x").values())
    assert "column 'it''s [a] b'" in text and "[it's [a]] b]" not in text.split("relationship")[0] and "'Fact'[x.y: z]" in text and m.tables[pb.FACT][pb.DAY_KEY].dtype.kind == "M"


def test_values_that_are_the_same_key_in_power_bi_do_not_make_a_dimension():
    d = sales()
    d["q2"] = d.q2.map({"north": "ab", "south": "AB", "east": "c"})
    assert "q2" not in {a for a, _, _ in pb.model(d).links}


def test_the_scripts_run():
    d = sales()
    m = pb.model(d)
    space = {"dataset": m.tables[pb.FACT].copy()}
    exec(pb.scripts(m, "C:\\x")["python/step.py"], space)
    assert {"Yes", "No"} >= set(space["dataset"]["q4 unusual"]) and "q3 unusual" in space["dataset"]


@pytest.mark.parametrize("d", [pd.DataFrame({"a": ["x", "y", "z"]}), pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [None, None]}), pd.DataFrame({"a": pd.date_range("2024", periods=5)})])
def test_small_and_odd_files_give_a_project(d):
    assert "README.md" in files(pb.build(d, "t"))


def test_the_page_makes_and_offers_the_project(monkeypatch, tmp_path):
    at = clean(open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Power BI specialist"))
    assert not at.get("download_button")
    clean(at.button(key="btn_pbi_make").click().run())
    assert at.success and len(at.get("download_button")) == 2 and "Variance" in at.code[0].value
