"""
Reads financial workbooks made by others: assumptions for the model, and statements with one column per period.
The text in the rows decides what a number is, wherever it is on the sheet. Everything that is found says where it was, and can be changed by the user.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

from src import finmodel as fm
from src import finmodel_excel as fx

MOST_ROWS, MOST_COLUMNS = 2000, 200
_YEAR = re.compile(r"(?<!\d)(19[5-9]\d|20\d\d)(?!\d)")
_NTH = re.compile(r"(?:\byear|\bår|\by)\s*(\d{1,2})\b", re.I)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def sheets(path, formulas: bool = False) -> dict:
    """Visible sheet -> rows of values (or formulas)."""
    import openpyxl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        book = openpyxl.load_workbook(path, data_only=not formulas, read_only=False)
        try:
            return {s.title: [list(r) for r in s.iter_rows(max_row=min(s.max_row, MOST_ROWS), max_col=min(s.max_column, MOST_COLUMNS), values_only=True)] for s in book.worksheets if s.sheet_state == "visible"}
        finally:
            book.close()


# ---- Assumptions ----------------------------------------------------------------------
# field -> what the text in the row must match, and must not. The first that fits wins
RULES = (
    ("tax", r"\btax.*rate|\btax\b.*%|skattesats", r"deferred"),
    ("interest", r"interest.*rate|\brente", r"cover"),
    ("receivable_days", r"(receivable|debtor|kundefordring).*day|\bdso\b|kredittid.*kunde", None),
    ("inventory_days", r"(inventory|stock|varelager).*day|\bdio\b", None),
    ("payable_days", r"(payable|creditor|leverandør).*day|\bdpo\b", None),
    ("life", r"(depreciation|useful).*(year|month|life|period)|avskrivning.*(år|måned)", None),
    ("inflation", r"inflation|cost growth|prisvekst|lønnsvekst", r"factor"),
    ("capex", r"\bcapex\b|capital expenditure|fixed assets? spend|investering", r"date|flag|day"),
    ("unit_cost", r"(cost|raw material|material|varekost).*(unit|enhet|sale\b)|raw material", r"price"),
    ("price", r"\bprice|(salgs|enhets|\b)pris\b", r"cost"),
    ("volume", r"volume|units? sold|unit sales|\bvolum\b|antall solgt", r"price"),
    ("equity", r"^(new )?(equity|share capital|owner.*(paid|money|invest)|egenkapital)\b", r"ratio"),
    ("loan", r"^(new )?(debt|loans?|borrowing|lån)\b", r"ratio|repay|repaid"),
    ("repaid", r"repay|repaid|avdrag", None),
    ("dividends", r"dividend|utbytte", None),
    ("start", r"^first month$|(first|start|1st).*(date|year|month|period)|startdato", r"flag|end"),
)
_COST = re.compile(r"\b(rent|utilit|staff|salar|wage|payroll|insur|marketing|admin|overhead|other cost|husleie|lønn|strøm)|forsikring|operating cost|fixed cost|faste kostnader", re.I)
_COST_HEADING = re.compile(r"operating (cost|expens)|fixed cost|overhead|faste kostnader|driftskost", re.I)
_MONTH = re.compile(r"(jan(uary|uar)?|feb(ruary|ruar)?|mar(ch|s)?|apr(il)?|may|mai|june?|juni|july?|juli|aug(ust)?|sept?(ember)?|o[ck]t(ober)?|nov(ember)?|de[cs](ember)?)\.?", re.I)
OWN = {label: key for key, label in fx.FIELDS.items()} | {label: key for key, label, _ in fx.NUMBERS}      # a workbook that was made here
SERIES = {"price", "volume", "inflation", "capex", "equity", "loan", "repaid", "dividends"}
PER_YEAR_SUM = {"volume", "capex", "equity", "loan", "repaid", "dividends"}      # monthly numbers are added up, the others are averaged


@dataclass
class Found:
    inputs: fm.Inputs | None
    where: pd.DataFrame                    # Number, Value, Text in the workbook, Sheet, Row
    left: list = field(default_factory=list)       # texts with a number that were not used
    missing: list = field(default_factory=list)


def _text(row: list, before: int) -> str:
    words = [str(v).strip() for v in row[:before] if isinstance(v, str) and v.strip() and not v.startswith("=")]
    return max(words, key=len) if words else ""


def assumptions(path) -> Found:
    """The assumptions that are typed in the workbook, as a model. Cells with formulas are results and are not read."""
    got, where, left, costs, season, rises = {}, [], [], {}, (), True
    for sheet, rows in sheets(path, formulas=True).items():
        heading, months = "", []
        for r, row in enumerate(rows, 1):
            if row and row[0] == fx.RISES and "No" in row[1:3]:
                rises = False
            at = [i for i, v in enumerate(row) if _is_number(v) or isinstance(v, (datetime, date))]
            label = _text(row, at[0]) if at else ""
            if not at:
                if (alone := _text(row, len(row))) and sum(v is not None for v in row) == 1:
                    heading = alone
                continue
            if not label:
                continue
            values = [row[i] for i in at]
            if _MONTH.fullmatch(label) and _is_number(values[0]):
                months = [*months, float(values[0])][-12:]
                if not season and len(months) == 12 and min(months) >= 0 and abs(sum(months) - 1) < 1e-6:
                    season = tuple(months)
                    where.append(("Share of each month", 1.0, f"The twelve months to {label}", sheet, r))
                continue
            if label.startswith("Share of the year") or len(values) >= 12 and all(_is_number(v) and v >= 0 for v in values[:12]) and abs(sum(values[:12]) - 1) < 1e-6 and len(values) <= 13:
                season = season or tuple(float(v) for v in values[:12])
                where.append(("Share of each month", 1.0, label, sheet, r))
                continue
            key = OWN.get(label) or next((k for k, yes, no in RULES if re.search(yes, label, re.I) and not (no and re.search(no, label, re.I))), None)
            if key is None and any(isinstance(v, str) and v.strip().casefold() in ("units", "enheter", "stk") for v in row):
                key = "volume"                 # the unit says what it is, whatever the row is called
            if key is None and (_COST.search(label) or _COST_HEADING.search(heading)) and _is_number(values[0]):
                if label not in costs:
                    costs[label] = float(values[0])
                    where.append((f"Fixed cost: {label}", values[0], label, sheet, r))
                continue
            if key is None:
                if _is_number(values[0]):
                    left.append(f"{label} ({sheet}, row {r})")
                continue
            owner = got.setdefault(key, {"sheet": sheet, "values": {}, "text": label})
            if owner["sheet"] != sheet:
                continue                       # a practice sheet and its solution: the first one counts
            if key == "start":
                if not owner["values"]:
                    v = values[0]
                    owner["values"][0] = f"{v:%Y-%m-%d}" if hasattr(v, "year") else f"{int(v)}-01-01" if 1950 <= v <= 2100 else None
                    where.append(("First month", owner["values"][0], label, sheet, r))
                continue
            numbers = [float(v) for v in values if _is_number(v)]
            if not numbers:
                continue
            if key not in SERIES:
                if not owner["values"]:
                    v = numbers[0] / 12 if key == "life" and re.search(r"month|måned", label if re.search(r"year|\bår", label, re.I) else " ".join(str(c) for c in row if isinstance(c, str)), re.I) else numbers[0]
                    owner["values"][0] = v
                    where.append((_NAMES[key], v, label, sheet, r))
                continue
            if len(numbers) > 15:                 # one number per month
                parts = [numbers[i:i + 12] for i in range(0, len(numbers), 12)]
                new = {i: float(np.sum(p) if key in PER_YEAR_SUM else np.mean(p)) for i, p in enumerate(parts)}
            elif len(numbers) > 1:
                new = dict(enumerate(numbers))
            else:
                nth, year = _NTH.search(label), _YEAR.search(label)
                new = {int(nth[1]) - 1 if nth else int(year[0]) if year else 0: numbers[0]}
            if key == "volume" and len(numbers) <= 15 and re.search(r"monthly|per month|månedlig", label, re.I):
                new = {k: v * 12 for k, v in new.items()}
            if owner["values"] and (min(new) >= 50) != (min(owner["values"]) >= 50):
                continue                       # the same numbers once more, set up in another way
            new = {k: v for k, v in new.items() if k not in owner["values"]}
            owner["values"].update(new)
            where += [(_NAMES[key] + (f", year {k + 1}" if k < 50 and (len(new) > 1 or k) else f", {k}" if k >= 50 else ""), v, label, sheet, r) for k, v in new.items()]
    data = {}
    for key, o in got.items():
        v = o["values"]
        if not v:
            continue
        if key in SERIES:
            first = min(v)
            shift = first if first >= 50 else 0
            n = max(v) - shift + 1
            data[key] = [v.get(i + shift, 0.0) for i in range(n)] if n <= 15 else []
        else:
            data[key] = v[0]
    table = pd.DataFrame(where, columns=["Number", "Value", "Text in the workbook", "Sheet", "Row"])
    missing = [_NAMES[k] for k in ("price", "volume") if not data.get(k)]
    if missing:
        return Found(None, table, left, missing)
    years = max(1, min(15, max(len(data["volume"]), len(data["price"]))))
    for k in ("price", "volume"):
        data[k] = (data[k] + [data[k][-1]] * years)[:years]
    if "life" in data and data["life"] <= 0:
        data.pop("life")
    data |= {k: data[k][:years] for k in SERIES if k in data}
    inputs = fm.rebuild({**{k: v for k, v in data.items() if v is not None}, "fixed": [(k, v) for k, v in costs.items()], **({"season": season} if season else {}), "unit_cost_rises": rises})
    return Found(inputs, table, left, [_NAMES[k] for k in ("unit_cost", "tax", "life") if k not in data] + ([] if costs else ["Fixed costs"]))


_NAMES = {"tax": "Tax rate", "interest": "Interest", "receivable_days": "Days until customers pay", "inventory_days": "Days in stock", "payable_days": "Days until you pay suppliers", "life": "Years equipment lasts", "inflation": "Cost growth", "capex": "Investments",
          "unit_cost": "Cost per unit", "price": "Price", "volume": "Volume", "equity": "Money from owners", "loan": "New loans", "repaid": "Repaid on loans", "dividends": "Dividends", "start": "First month"} | {key: label for key, label, _ in fx.NUMBERS if key.startswith("open_")}


# ---- Statements -------------------------------------------------------------------------
def _period(v) -> str | None:
    """2021, "2021A", "Dec 31,\\n2021" and dates are periods. An amount is not."""
    if isinstance(v, (datetime, date)):
        return f"{v:%Y-%m}"
    if _is_number(v):
        return str(int(v)) if float(v).is_integer() and 1950 <= v <= 2100 else None
    if isinstance(v, str) and len(v) <= 24:
        found = _YEAR.findall(v)
        return found[0] if len(found) == 1 else None
    return None


def _header(row: list) -> dict:
    """{column: period} when a row names at least two different periods next to each other, in order, and has no amounts."""
    found = {i: _period(v) for i, v in enumerate(row)}
    kinds = [len(p) for p in found.values() if p]           # years or months: a row can hold both, and the most common one counts
    found = {i: p for i, p in found.items() if p and len(p) == max(set(kinds), key=kinds.count)}
    if len(found) < 2 or len(set(found.values())) != len(found) or any(_is_number(v) and i not in found and _period(v) is None for i, v in enumerate(row)):
        return {}
    names = list(found.values())
    return found if names in (sorted(names), sorted(names, reverse=True)) else {}


def statements(path) -> dict:
    """Sheet -> a table with the texts down and the periods across, the sheet that looks most like statements first. A sheet can have several below each other."""
    out = {}
    for sheet, rows in sheets(path).items():
        columns, parts, seen = {}, {}, {}
        for row in rows:
            if head := _header(row):
                columns = head
                continue
            if not columns:
                continue
            values = {p: float(row[i]) for i, p in columns.items() if i < len(row) and _is_number(row[i])}
            label = " ".join(_text(row, min(columns)).split())
            if not values or not label:
                continue
            seen[label] = seen.get(label, 0) + 1
            parts[label if seen[label] == 1 else f"{label} ({seen[label]})"] = values
        if len(parts) >= 3:
            t = pd.DataFrame.from_dict(parts, orient="index")
            out[sheet] = t[sorted(t.columns)]
    fits = {s: sum(v is not None for v in guess(t).values()) for s, t in out.items()}
    return {s: out[s] for s in sorted(out, key=lambda s: (-fits[s], out[s].shape[1])) if fits[s] >= 2}


# name -> (what the text must match, in order of preference; what it must not)
LINES = {
    "Sales": ((r"^total (net )?(sales|revenue)", r"^(net )?(sales|revenues?|turnover)\b", r"driftsinntekt|omsetning"), r"cost|growth|unearned|marketing|price|volume|tax"),
    "Operating profit": ((r"^(operating (income|profit)|ebit)\b(?!da)", r"driftsresultat"), r"margin|%"),
    "Interest expense": ((r"^interest (expense|cost)", r"^interest\b", r"rentekost"), r"income|rate|cover"),
    "Profit after tax": ((r"^net (income|profit|earnings)", r"profit after tax", r"årsresultat"), r"%|margin"),
    "Current assets": ((r"^total current assets", r"omløpsmidler"), None),
    "Cash": ((r"^cash and (cash )?equivalents", r"^cash\b(?!.*flow)", r"bankinnskudd"), r"period|beginning|change|increase|used|from|restricted|receipt|check|opening|start"),
    "Securities": ((r"marketable securities|short.term investments",), r"purchase|sale"),
    "Stock": ((r"^(inventory|inventories|stock)\b", r"varelager"), r"day|based|change"),
    "Owed by customers": ((r"receivable", r"kundefordring"), r"day|change|movement"),
    "Total assets": ((r"^total assets", r"sum eiendeler"), r"current"),
    "Current debt": ((r"^total current liabilities", r"kortsiktig gjeld"), None),
    "Loans": ((r"^(total )?(long.term )?(debt|loans?)\b", r"^long.term debt", r"rentebærende"), r"proceed|repay|ratio|issu|equity|new"),
    "Equity": ((r"^total (stockholders|shareholders|owners)?.{0,3}\s?equity", r"^(stock|share)holder.{0,3}s?.{0,2} equity", r"sum egenkapital"), r"liabilit|debt and|ratio|paid"),
    "Cash from operations": ((r"(net )?cash.*operat", r"kontantstrøm.*drift"), r"adjust|reconcile|change"),
    "Investments": ((r"purchases? of property|^capital expenditure|^investments$|\bcapex\b",), None),
}


def guess(t: pd.DataFrame) -> dict:
    """Line -> the row that fits, or None. Rows that only have numbers of 0 are used last. In a tie the largest wins for balances."""
    out = {}
    for name, (wanted, never) in LINES.items():
        out[name] = None
        for pattern in wanted:
            hits = [l for l in t.index if re.search(pattern, l.replace("’", "'"), re.I) and not (never and re.search(never, l, re.I))]
            # the change in a balance has the same name in the cash flow. It is negative or much smaller
            hits = sorted(hits, key=lambda l: (not t.loc[l].fillna(0).any(), bool((t.loc[l] < 0).any()) and name not in ("Interest expense", "Investments", "Operating profit", "Profit after tax", "Cash from operations", "Equity")))
            if hits:
                out[name] = hits[0]
                break
    return out


RATIOS = {      # name -> (top, bottom, how to read it, the format, is more better)
    "Operating margin": ("Operating profit", "Sales", "What is left of each 100 in sales before interest and tax.", "%", True),
    "Profit margin": ("Profit after tax", "Sales", "What is left of each 100 in sales after everything.", "%", True),
    "Current ratio": ("Current assets", "Current debt", "Above 1: what can become cash within a year covers what must be paid within a year.", "x", True),
    "Cash ratio": ("Ready cash", "Current debt", "How much of what must be paid within a year there is money for today.", "x", True),
    "Loans of total assets": ("Loans", "Total assets", "How much of the company is paid for with loans.", "%", False),
    "Debt to equity": ("Loans", "Equity", "Loans for each 1 from the owners.", "x", False),
    "Interest cover": ("Operating profit", "Interest paid", "How many times the profit covers the interest. Below 2 is thin.", "x", True),
    "Return on assets": ("Profit after tax", "Total assets", "Profit for each 100 the company owns.", "%", True),
    "Return on equity": ("Profit after tax", "Equity", "Profit for each 100 from the owners. Much debt also makes it high.", "%", True),
    "Cash from operations of profit": ("Cash from operations", "Profit after tax", "Above 100%: the profit turns into cash. Far below, year after year: ask why.", "%", True),
}


def ratios(t: pd.DataFrame, chosen: dict) -> pd.DataFrame:
    """One row per ratio and one column per period. Empty when a line is missing or the bottom is not above 0."""
    line = {k: t.loc[v].astype(float) for k, v in chosen.items() if v is not None and v in t.index}
    if "Cash" in line:
        line["Ready cash"] = line["Cash"] + (line["Securities"].fillna(0) if "Securities" in line else 0)
    if "Interest expense" in line:
        line["Interest paid"] = line["Interest expense"].abs()
    rows = {}
    for name, (top, bottom, *_) in RATIOS.items():
        if top in line and bottom in line:
            rows[name] = line[top] / line[bottom].where(line[bottom] > 0)
    return pd.DataFrame.from_dict(rows, orient="index", columns=t.columns) if rows else pd.DataFrame(columns=t.columns)


def off_balance(t: pd.DataFrame) -> pd.Series | None:
    """Total assets less total debt and equity for each period, when both are there."""
    one = next((l for l in t.index if re.search(r"^total assets|^sum eiendeler", l, re.I)), None)
    other = next((l for l in t.index if re.search(r"^total (liabilities|debt) and .*equity|^sum egenkapital og gjeld", l.replace("’", "'"), re.I)), None)
    return None if one is None or other is None else (t.loc[one] - t.loc[other]).dropna()


def from_model(t: pd.DataFrame) -> pd.DataFrame:
    """The statements of the model in this app, in the same form as the ones from a workbook."""
    a = fm.annual(t)
    rows = {"Total sales": a.revenue, "EBIT": a.ebit, "Interest expense": a.interest, "Net profit": a.net, "Cash": a.cash, "Stock": a.inventory, "Receivables": a.receivables, "Total current assets": a.cash + a.receivables + a.inventory, "Total assets": a.total_assets, "Total current liabilities": a.payables,
            "Loans": a.loan_end, "Total equity": a.paid_in + a.retained, "Total debt and equity": a.total_funding, "Cash from operations": a.cfo, "Capital expenditure": a.cfi}
    return pd.DataFrame([v.to_numpy(float) for v in rows.values()], index=list(rows), columns=a.label.tolist())
