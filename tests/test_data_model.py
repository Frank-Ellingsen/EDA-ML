"""Several tables become one model. Column names are neutral or renamed, so the values must carry the result."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import data_model as dm
from src.data_pipeline import read_and_clean, run_sql


def shop(rows=600, names=("vare_nr", "kunde_nr", "dag", "stk")):
    r = np.random.default_rng(1)
    goods = pd.DataFrame({"vare_nr": range(101, 141), "navn": [f"V{i}" for i in range(40)], "pris": r.uniform(10, 90, 40).round(2), "gruppe_nr": np.arange(40) % 4 + 1})
    groups = pd.DataFrame({"gruppe_nr": [1, 2, 3, 4], "gruppe": list("ABCD")})
    people = pd.DataFrame({"kunde_nr": range(1, 81), "by": r.choice(["Oslo", "Bergen", "Moss"], 80)})
    days = pd.date_range("2025-01-01", periods=300)
    sales = pd.DataFrame({names[0]: r.choice(goods.vare_nr, rows), names[1]: r.choice(people.kunde_nr, rows), names[2]: r.choice(days, rows), names[3]: r.integers(1, 5, rows)})
    return {"varer": goods, "grupper": groups, "kunder": people, "salg": sales}


def test_star_and_snowflake_are_found_and_joined_without_new_rows():
    t = shop()
    links = dm.relationships(t)
    assert {k.text for k in links} == {"salg.vare_nr → varer.vare_nr", "salg.kunde_nr → kunder.kunde_nr", "varer.gruppe_nr → grupper.gruppe_nr"}
    assert dm.main_table(t, links) == "salg"
    out, notes = dm.join(t, links, "salg")
    assert len(out) == len(t["salg"]) and not notes
    expected = t["salg"].merge(t["varer"]).merge(t["grupper"])
    assert out.groupby("gruppe").stk.sum().to_dict() == expected.groupby("gruppe").stk.sum().to_dict()


def test_renamed_keys_are_found_from_the_values_and_marked_as_uncertain():
    t = shop(names=("x1", "x2", "x3", "x4"))
    links = {(k.column, k.to): k for k in dm.relationships(t) if k.table == "salg"}
    assert not links["x1", "varer"].sure and not links["x2", "kunder"].sure
    assert ("x4", "grupper") not in links       # 1-4 pieces is not a group number


def test_unknown_keys_are_kept_and_reported():
    t = shop()
    t["varer"] = t["varer"].iloc[:-3]
    links = dm.relationships(t)
    out, notes = dm.join(t, links, "salg")
    lost = (~t["salg"].vare_nr.isin(t["varer"].vare_nr)).sum()
    assert len(out) == 600 and out.navn.isna().sum() == lost and str(lost) in notes[0]


def test_equal_tables_are_stacked_and_different_ones_are_not():
    a = pd.DataFrame({"Dag": [1, 2], "Sum kr": [5, 6]})
    out, notes = dm.stack({"salg_2024": a, "salg_2025": a.rename(columns={"Dag": "DAG", "Sum kr": "sum_kr"}), "annet": pd.DataFrame({"z": [1]})})
    assert set(out) == {"salg", "annet"} and len(out["salg"]) == 4 and list(out["salg"]) == ["Dag", "Sum kr", dm.SOURCE] and notes


def test_a_footer_in_the_key_is_removed_with_a_note():
    t = shop()
    people = t["kunder"].astype({"kunde_nr": object})
    big = pd.concat([people, *[people.assign(kunde_nr=people.kunde_nr + 80 * i) for i in range(1, 5)], pd.DataFrame({"kunde_nr": ["Eksportert 2025"]})], ignore_index=True)
    out, notes = dm.repair_keys({**t, "kunder": big})
    assert len(out["kunder"]) == 400 and "Eksportert 2025" in notes[0] and len(out["salg"]) == 600


def test_wide_periods_sheets_and_titles_are_read(tmp_path):
    wide = pd.DataFrame({"Avdeling": ["A", "B"], "jan 2025": [1.0, 2], "feb 2025": [3.0, 4], "mar 2025": [5.0, 6]})
    with pd.ExcelWriter(tmp_path / "bok.xlsx", engine="openpyxl") as w:
        wide.to_excel(w, sheet_name="Bred", index=False)
        pd.DataFrame({"Navn": ["Ola", "Kari", "Per"], "Antall": [1, 2, 3], "By": ["X", "Y", "Z"]}).to_excel(w, sheet_name="Rot", index=False, startrow=3)
        w.sheets["Rot"]["A1"] = "Rapport for ledelsen"
    with sqlite3.connect(tmp_path / "b.db") as con:
        wide.to_sql("fra_db", con, index=False)
    con.close()
    (tmp_path / "feil.xlsx").write_text("ikke excel")
    t, notes = dm.read_tables([tmp_path / "bok.xlsx", tmp_path / "b.db", tmp_path / "feil.xlsx"])
    assert t["Bred"].Verdi.sum() == 21 and t["Bred"].Periode.nunique() == 3
    assert list(t["Rot"]) == ["Navn", "Antall", "By"] and t["Rot"].Antall.sum() == 6
    assert "fra_db" in t and any("feil.xlsx" in n for n in notes)


def test_one_column_file_is_not_split_on_a_letter(tmp_path):
    (tmp_path / "d.csv").write_text("date\n2025-01-01\n2025-01-02\n")
    assert list(read_and_clean(tmp_path / "d.csv")) == ["date"]
    (tmp_path / "s.csv").write_text("navn;sum\na;1,5\nb;2,5\n")
    assert read_and_clean(tmp_path / "s.csv")["sum"].sum() == 4


def test_examples_run_and_agree_with_pandas():
    t = shop()
    links = dm.relationships(t)
    results = {k: run_sql(t, q) for k, q in dm.sql_examples(t, links, "salg", "stk", "dag").items()}
    assert len(results) == 5
    assert results["Koble på et oppslag og summer"].total.sum() == t["salg"].stk.sum()
    assert results["Sum per måned, løpende total og endring"].hittil_i_ar.max() == t["salg"].stk.sum()


def test_dax_names_the_real_columns():
    t = shop()
    links = dm.relationships(t)
    parts = dm.amount_parts(dm.join(t, links, "salg")[0])
    text = dm.dax(t, links, "salg", "dag", "stk", "pris")
    assert parts["price"] == "pris"
    assert "SUMX ( 'salg', 'salg'[stk] * RELATED ( 'varer'[pris] ) )" in text and "SAMEPERIODLASTYEAR" in text and text.count("(") == text.count(")")


@pytest.mark.parametrize("name,expected", [("2025", "2025-01-01"), ("jul 2025", "2025-07-01"), ("Wk 06-Jul-26", "2026-07-06"), ("okt 2025", "2025-10-01"), ("Sum", None), ("12.5", None), ("Q1", None)])
def test_dates_in_column_names(name, expected):
    got = dm._as_date(name)
    assert (got is None) if expected is None else got == pd.Timestamp(expected)
