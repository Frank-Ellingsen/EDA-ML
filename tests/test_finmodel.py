"""The model adds up, agrees with numbers worked out elsewhere, survives Excel and the database, and workbooks are read and reviewed."""
import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src import finmodel as fm
from src import finmodel_excel as fx
from src import finmodel_read as fr
from src import finmodel_store as store
from src.finmodel_review import _hidden_numbers, pattern, review

SHOP = fm.STARTS["Coffee shop"]
SEASON = fm.STARTS["Seasonal shop"]
OLD = replace(SEASON, start="2026-07-01", price=(300.0, 490.0, 500.0), receivable_days=75, payable_days=45, open_cash=100_000.0, open_receivables=80_000.0, open_inventory=50_000.0, open_assets=120_000.0, open_life=2.5, open_payables=40_000.0, open_loan=90_000.0, life=1.5, dividends=(0, 0, 50_000), unit_cost_rises=False)
SIMPLE = fm.Inputs(price=(10.0, 10.0), volume=(1200.0, 2400.0), unit_cost=4.0, fixed=(("Rent", 2400.0),), capex=(3600.0,), equity=(5000.0,), life=3, tax=0.25)


@pytest.mark.parametrize("x", [*fm.STARTS.values(), OLD], ids=[*fm.STARTS, "with a past"])
def test_the_statements_hang_together(x):
    t = fm.run(x)
    c = fm.checks(x, t)
    assert c.OK[c.Kind == "Must hold"].all()
    assert np.allclose(t.total_assets, t.total_funding)
    for name in fm.BALANCES:
        b = fm.balance(t, name)
        assert np.allclose(b.iloc[:-1].sum(), b.loc["At the end"]) and np.allclose(b.loc["At the start"].iloc[1:], b.loc["At the end"].iloc[:-1])


def test_a_model_worked_out_by_hand():
    a = fm.annual(fm.run(SIMPLE))
    # Year 1: sales 12,000 - goods 4,800 - rent 2,400 - depreciation 1,200 = 3,600, and a quarter of it is tax
    assert a.net.tolist() == pytest.approx([2700, 8100]) and a.assets.tolist() == pytest.approx([2400, 1200])
    assert a.cash.tolist() == pytest.approx([5000 - 3600 + 2700 + 1200, 5300 + 8100 + 1200])


def test_losses_lower_the_tax_later():
    x = replace(SIMPLE, fixed=(("Rent", 10_000.0),), inflation=(0, 0), capex=(), price=(10.0, 20.0))
    a = fm.annual(fm.run(x))        # a loss of 2,800, then a profit of 28,400
    assert a.tax.tolist() == pytest.approx([0, -0.25 * (28_400 - 2_800)])


def test_a_bad_start_of_the_year_gives_no_tax_in_total():
    x = replace(SIMPLE, season=(0,) * 11 + (1,), fixed=(("Rent", 7_200.0),), capex=())
    assert fm.annual(fm.run(x)).tax.iloc[0] == pytest.approx(0)


def test_days_are_counted_back_through_the_months():
    length, end = np.array([31.0, 28.0, 31.0]), np.array([0.0, 28.0, 59.0])
    sales = np.array([310.0, 280.0, 310.0])                       # 10 a day
    assert fm.owed(sales, 10, length, end).tolist() == pytest.approx([100, 100, 100])
    assert fm.owed(sales, 45, length, end).tolist() == pytest.approx([310, 450, 450])      # never more than what is sold
    assert fm.owed(sales, 0, length, end).tolist() == [0, 0, 0]


def test_wrong_numbers_are_explained():
    for bad, words in ((replace(SIMPLE, repaid=(100.0,)), "More is repaid"), (replace(SIMPLE, season=(0.5,) * 12), "100%"), (replace(SIMPLE, price=(10.0, float("nan"))), "missing"), (replace(SIMPLE, unit_cost=-1.0), "below 0"), (replace(SIMPLE, tax=1.0), "tax rate")):
        with pytest.raises(ValueError, match=words):
            fm.run(bad)


def test_what_if_and_where_it_turns():
    t = fm.weigh(SHOP, "Lowest cash", 0.1)
    assert t.Number[0] == "Price" and set(t.Number) == set(fm.used(SHOP)) and t.loc[t.Number == "Fixed costs", "Higher"].item() < 0
    for driver in ("Volume", "Price", "Fixed costs"):
        by = fm.break_even(SHOP, "Profit after tax, year 5", driver)
        assert fm.outputs(SHOP)["Profit after tax, year 5"](fm.run(fm.moved(SHOP, {driver: by}))) == pytest.approx(0, abs=5)
    found = fm.compare(SHOP, {"Dear": {"Fixed costs": 0.1}})
    assert found.Costs[1] > found.Costs[0] and found["Profit after tax"][1] < found["Profit after tax"][0]


def test_money_runs_out_is_said_first():
    x = fm.STARTS["Software by subscription"]
    t = fm.run(x)
    assert t.cash.min() < 0 and fm.words(x, t)[0][0] == "bad"
    more = replace(x, equity=(x.equity[0] - t.cash.min(),))
    assert fm.run(more).cash.min() == pytest.approx(0, abs=0.01)


def test_building_blocks():
    t = fm.received(np.full(6, 100.0), (0.5, 0.3, 0.2))
    assert t["Paid by customers"].tolist() == pytest.approx([50, 80, 100, 100, 100, 100]) and t["Owed at the end"].iloc[-1] == pytest.approx(70)
    e = fm.equipment(4800, 3, 48, 60)
    assert e.Depreciation.sum() == pytest.approx(4800) and e["At the end"].iloc[1] == 0 and e["At the end"].iloc[49] == pytest.approx(0)
    assert fm.from_growth(200_000, (0.2, 0.5)) == pytest.approx((240_000, 360_000))
    amounts = dict(owners=5, bank=4, machine=3, goods=2, sale=3, sold=1, wear=0.5)
    for i in range(len(fm.STORY) + 1):
        now, _, income, cash = fm.story(amounts, i)
        assert sum(now[k] for k in fm.ASSETS) == pytest.approx(sum(now[k] for k in fm.FUNDING))
        assert sum(income.values()) == pytest.approx(now["Retained earnings"]) and sum(cash.values()) == pytest.approx(now["Cash"])


def test_saved_and_opened(monkeypatch, tmp_path):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    store.save(" Plan ", OLD)
    assert store.names() == ["Plan"] and fm.run(store.load("Plan")).cash.tolist() == fm.run(OLD).cash.tolist()
    store.remove("Plan")
    assert store.names() == []
    with pytest.raises(ValueError):
        store.load("Plan")


# ---- Excel -----------------------------------------------------------------------------
@pytest.mark.parametrize("x", [*fm.STARTS.values(), OLD], ids=[*fm.STARTS, "with a past"])
def test_the_workbook_can_be_read_back_and_passes_its_own_review(x):
    file = fx.excel(x, "Plan")
    found = fr.assumptions(io.BytesIO(file))
    assert fm.run(found.inputs).cash.tolist() == pytest.approx(fm.run(x).cash.tolist())
    r = review(io.BytesIO(file))
    assert not len(r.findings[~r.findings.Row.eq("Cash never goes below zero")]) and r.sheets.Formulas.sum() > 1500
    book = openpyxl.load_workbook(io.BytesIO(file))
    for row in book["Model"].iter_rows(min_row=5, min_col=4):         # one formula per row
        made = {pattern(getattr(c.value, "text", c.value), c.row, c.column) for c in row if c.value is not None}
        assert len(made) <= 1, row[0].row


# ---- Workbooks made by others, with other words, places and languages -----------------------------
def _book(rows: dict) -> io.BytesIO:
    book, out = openpyxl.Workbook(), io.BytesIO()
    book.remove(book.active)
    for name, lines in rows.items():
        s = book.create_sheet(name)
        for line in lines:
            s.append(line)
    book.save(out)
    return out


def test_assumptions_are_found_wherever_they_are():
    f = fr.assumptions(_book({"Forutsetninger": [["Plan"], [], [None, "Salgspris", 50], [None, "Volum", 100, 200, 300], [None, "Skattesats", 0.22], ["Driftskostnader"], [None, "Husleie", 1000], [None, "Konsulent", 500], ["Annet"], [None, "Parkeringsplasser", 7]]}))
    assert f.inputs.price == (50, 50, 50) and f.inputs.volume == (100, 200, 300) and dict(f.inputs.fixed) == {"Husleie": 1000, "Konsulent": 500} and f.inputs.tax == 0.22
    assert f.left == ["Parkeringsplasser (Forutsetninger, row 10)"]
    f = fr.assumptions(_book({"x": [["Sales price", 20], ["Monthly volume - 2024", 10], ["Monthly volume - 2025", 20], ["Equipment useful life", 36, "months"], ["Marketing", 90]]}))
    assert f.inputs.volume == (120, 240) and f.inputs.life == 3 and dict(f.inputs.fixed) == {"Marketing": 90}
    assert fr.assumptions(_book({"x": [["Something", 1]]})).inputs is None


STATEMENT = [["Group in millions"], [None, 2024, 2023], ["Net revenue", 200, 100], ["Operating profit", 40, 10], ["Interest expense", -4, -5], ["Net income", 30, 5], [], [None, "31.12.2024", "31.12.2023"], ["Cash and cash equivalents", 20, 10], ["Total current assets", 60, 40], ["Total assets", 300, 200],
             ["Total current liabilities", 50, 50], ["Long-term debt", 100, 90], ["Total shareholders' equity", 150, 60], ["Total liabilities and shareholders' equity", 300, 200]]


def test_statements_and_ratios():
    t = fr.statements(_book({"Notes": [["Year", 2024, 2023], ["Hours", 1, 2]], "Accounts": STATEMENT}))["Accounts"]
    assert list(t.columns) == ["2023", "2024"]
    r = fr.ratios(t, fr.guess(t))
    want = {"Operating margin": 0.2, "Profit margin": 0.15, "Current ratio": 1.2, "Cash ratio": 0.4, "Loans of total assets": 1 / 3, "Debt to equity": 2 / 3, "Interest cover": 10, "Return on assets": 0.1, "Return on equity": 0.2}
    assert r["2024"].to_dict() == pytest.approx(want)
    assert fr.off_balance(t).tolist() == [0, 0]


def test_negative_equity_gives_no_ratio():
    t = pd.DataFrame({"2024": [10.0, -5.0]}, index=["Net income", "Total equity"])
    assert fr.ratios(t, {"Profit after tax": "Net income", "Equity": "Total equity"}).loc["Return on equity"].isna().all()


def test_a_review_finds_what_is_wrong():
    book = openpyxl.Workbook()
    s = book.active
    s.title = "Calc"
    for c in range(2, 10):
        a = openpyxl.utils.get_column_letter(c)
        s.cell(1, c, 10)
        s.cell(2, c, f"={a}1*$B$9")
        s.cell(3, c, f"={a}2+{a}1")
        s.cell(4, c, f"={a}3*1.25")
        s.cell(6, c, f"=SUM({a}3:{a}5)")
    for r, name in enumerate(("Units", "Sales", "Sum", "With VAT", "Freight", "Total"), 1):
        s.cell(r, 1, name)
    s["A9"], s["B9"], s["A10"], s["B10"] = "Price", 3, "Old price", 2
    s["E2"] = 99
    s["F3"] = "=F2-F1"
    out = io.BytesIO()
    book.save(out)
    found = review(out).findings
    at = {k: v.Cells.tolist() for k, v in found.groupby("Finding")}
    assert at == {"A number typed over a formula": ["E2"], "A formula that breaks the pattern": ["F3"], "A number inside a formula": ["B4:I4"], "An empty row in a sum": ["B5:I5"], "An input nobody uses": ["B10"]}
    assert found.Seriousness.tolist() == sorted(found.Seriousness, key=["High", "Medium", "Low"].index)


def test_patterns_and_hidden_numbers():
    assert pattern("=A1+$B$2", 1, 3) == pattern("=B1+$B$2", 1, 4) != pattern("=B1+C2", 1, 4)
    assert pattern("='My sheet'!C5*2", 5, 3) == pattern("='My sheet'!D5*2", 5, 4)
    assert _hidden_numbers("=A1*0.25+EOMONTH(B1,3)") == ["0.25"] and _hidden_numbers("=A1*12/100-1") == [] and _hidden_numbers('=IF(A1="7",B7,0)') == [] and _hidden_numbers("=A1*25%") == ["25%"]


# ---- The user's own workbooks, when they are on this machine -----------------------------------------
DATA = Path(__file__).resolve().parents[1] / "data"


def _own(name):
    path = DATA / name
    if not path.exists():
        pytest.skip("the workbook is not on this machine")
    return path


@pytest.mark.parametrize("name,sheet,rises", [("AnnualThreeStatementModel.xlsx", "FinStats", True), ("MonthlyThreeStatementModel_BUILD_SOL.xlsx", "FinStats_Ann", False)])
def test_the_same_answer_as_a_finished_workbook(name, sheet, rises):
    path = _own(name)
    want, x = fr.statements(path)[sheet], replace(fr.assumptions(path).inputs, unit_cost_rises=rises)
    a = fm.annual(fm.run(x))
    for row, key in (("Net Income", "net"), ("Cash and Equivalents", "cash"), ("Total Assets", "total_assets"), ("Accounts Receivable", "receivables"), ("Retained Earnings", "retained")):
        assert a[key].tolist() == pytest.approx(want.loc[row].tolist(), abs=0.01)


def test_ratios_match_a_finished_workbook():
    path = _own("Amazon-2021-Annual-Report-FinancialStatements.xlsx")
    t = fr.statements(path)["Amazon"]
    r = fr.ratios(t, fr.guess(t))["2021"]
    s = openpyxl.load_workbook(path, data_only=True)["Amazon"]
    for name, cell in {"Current ratio": "E112", "Cash ratio": "E114", "Loans of total assets": "E118", "Debt to equity": "E120", "Interest cover": "E122", "Return on assets": "E126", "Return on equity": "E128"}.items():
        assert r[name] == pytest.approx(s[cell].value)


def test_the_review_shows_what_an_unfinished_workbook_lacks():
    f = review(_own("MonthlyThreeStatementModel.xlsx")).findings
    assert {"Cash and Equivalents", "Retained Earnings"} <= set(f.Row[f.Finding == "An empty row in a sum"])
