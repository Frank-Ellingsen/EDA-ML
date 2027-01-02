"""
A three-statement model, month by month: sales, costs, equipment, working capital, loans and tax become an income statement, a cash flow
statement and a balance sheet that hang together. Costs and payments are negative in the statements, as in the accounts.

Timing: money from owners, new loans and investments come in the first month of a year. Loan repayments and dividends come in the last one.
Tax is paid as the result is earned, and losses are used against later profit. Interest is on the loan at the start of the month.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache

import numpy as np
import pandas as pd

YEARLY = ("price", "volume", "inflation", "capex", "equity", "loan", "repaid", "dividends")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
TOLERANCE = 0.01


@dataclass(frozen=True)
class Inputs:
    """One number per year in the fields of YEARLY. Shares and rates are fractions: 0.22 is 22%."""
    price: tuple
    volume: tuple
    inflation: tuple = ()
    capex: tuple = ()
    equity: tuple = ()
    loan: tuple = ()
    repaid: tuple = ()
    dividends: tuple = ()
    unit_cost: float = 0.0
    fixed: tuple = ()                      # (name, amount per year)
    season: tuple = (1 / 12,) * 12         # share of the year's volume from January to December
    start: str = "2026-01-01"
    unit_cost_rises: bool = True
    receivable_days: float = 0.0
    inventory_days: float = 0.0
    payable_days: float = 0.0
    life: float = 5.0                      # years
    interest: float = 0.0
    tax: float = 0.22
    open_cash: float = 0.0
    open_receivables: float = 0.0
    open_inventory: float = 0.0
    open_assets: float = 0.0
    open_life: float = 5.0
    open_payables: float = 0.0
    open_loan: float = 0.0

    @property
    def years(self) -> int:
        return len(self.price)

    def yearly(self, name: str) -> np.ndarray:
        """The numbers of a field, with 0 for the years that have none."""
        v = np.zeros(self.years)
        given = np.asarray(getattr(self, name), float)[:self.years]
        v[:len(given)] = given
        return v

    @property
    def open_equity(self) -> float:
        """What is left for the owners at the start, so that the opening balance sheet balances."""
        return self.open_cash + self.open_receivables + self.open_inventory + self.open_assets - self.open_payables - self.open_loan


def check(x: Inputs) -> None:
    """Raises ValueError with words the user can act on."""
    if not 1 <= x.years <= 15:
        raise ValueError("The model needs from 1 to 15 years.")
    if len(x.volume) != x.years:
        raise ValueError("Price and volume need one number for every year.")
    numbers = [*(v for n in YEARLY for v in getattr(x, n)), *(a for _, a in x.fixed), *x.season, *(getattr(x, f.name) for f in fields(x) if f.type == "float")]
    if not np.isfinite(np.asarray(numbers, float)).all():
        raise ValueError("A number is missing. Fill it in, or type 0.")
    if len(x.season) != 12 or min(x.season) < 0 or abs(sum(x.season) - 1) > 1e-6:
        raise ValueError(f"The months must add up to 100%. They are {sum(x.season):.1%} now.")
    for name, label in (("receivable_days", "Days until customers pay"), ("inventory_days", "Days in stock"), ("payable_days", "Days until you pay suppliers"), ("open_receivables", "Owed by customers at the start"), ("open_inventory", "Stock at the start"),
                        ("open_assets", "Equipment at the start"), ("open_payables", "Owed to suppliers at the start"), ("open_loan", "Loan at the start"), ("interest", "Interest"), ("unit_cost", "Cost per unit")):
        if getattr(x, name) < 0:
            raise ValueError(f"{label} cannot be below 0.")
    for name, label in (("price", "Price"), ("volume", "Volume"), ("capex", "Investment"), ("equity", "Money from owners"), ("loan", "New loan"), ("repaid", "Repaid on loan"), ("dividends", "Dividends")):
        if min(getattr(x, name), default=0) < 0:
            raise ValueError(f"{label} cannot be below 0.")
    if min(x.inflation, default=0) <= -1:
        raise ValueError("Cost growth must be above -100%.")
    if x.life < 1 / 12 or x.open_life < 1 / 12:
        raise ValueError("Equipment must last at least one month.")
    if not 0 <= x.tax < 1:
        raise ValueError("The tax rate must be from 0% to below 100%.")
    owed = x.open_loan + np.cumsum(x.yearly("loan")) - np.cumsum(x.yearly("repaid"))
    if owed.min() < -TOLERANCE:
        raise ValueError(f"More is repaid than is owed in year {int(np.argmax(owed < -TOLERANCE)) + 1}.")


@dataclass(frozen=True)
class Line:
    key: str
    label: str
    how: str                   # in words
    excel: str = ""            # {x} is the same month, {x-} the month before, {x@} a fixed input
    balance: bool = False      # a balance is read at the end of the year, a flow is added up
    total: bool = False


INCOME, CASH, BALANCE = "Income statement", "Cash flow statement", "Balance sheet"
STATEMENTS = {
    INCOME: (
        Line("revenue", "Sales", "Price × volume", "={price}*{volume}"),
        Line("cogs", "Cost of goods sold", "Cost per unit × volume", "=-{unit}*{volume}"),
        Line("gross", "Gross profit", "Sales − cost of goods sold", "={revenue}+{cogs}", total=True),
        Line("opex", "Fixed costs", "The fixed costs of the year ÷ 12, with cost growth", "=-{fixed@}*{factor}/12"),
        Line("ebitda", "EBITDA", "Gross profit − fixed costs", "={gross}+{opex}", total=True),
        Line("depreciation", "Depreciation", "What equipment costs ÷ the months it lasts", "=-({dep_new}+{dep_old})"),
        Line("ebit", "EBIT", "EBITDA − depreciation", "={ebitda}+{depreciation}", total=True),
        Line("interest", "Interest", "Loan at the start of the month × interest ÷ 12", "=-{loan_end-}*{interest@}/12"),
        Line("ebt", "Profit before tax", "EBIT − interest", "={ebit}+{interest}", total=True),
        Line("tax", "Tax", "Tax rate × profit so far this year, after earlier losses, less what is already charged", "=-({tax_ytd}-IF({first}=1,0,{tax_ytd-}))"),
        Line("net", "Profit after tax", "Profit before tax − tax", "={ebt}+{tax}", total=True)),
    CASH: (
        Line("cf_net", "Profit after tax", "From the income statement", "={net}"),
        Line("cf_dep", "Depreciation added back", "Lowers the profit, but no money leaves", "=-{depreciation}"),
        Line("cf_receivables", "Change in owed by customers", "Before − now. Sales that are not paid yet take cash", "={receivables-}-{receivables}"),
        Line("cf_inventory", "Change in stock", "Before − now. More stock takes cash", "={inventory-}-{inventory}"),
        Line("cf_payables", "Change in owed to suppliers", "Now − before. Paying later keeps cash", "={payables}-{payables-}"),
        Line("cfo", "Cash from operations", "The lines above added up", "=SUM({cf_net}:{cf_payables})", total=True),
        Line("cfi", "Investments", "Paid for equipment", "=-{capex}", total=True),
        Line("cf_equity", "Money from owners", "Paid in", "={equity_in}"),
        Line("cf_loan", "New loans − repaid", "Borrowed less paid back", "={loan_in}-{loan_out}"),
        Line("cf_dividends", "Dividends", "Paid to the owners", "=-{dividends_out}"),
        Line("cff", "Cash from financing", "Owners, loans and dividends", "=SUM({cf_equity}:{cf_dividends})", total=True),
        Line("change", "Change in cash", "Operations + investments + financing", "={cfo}+{cfi}+{cff}", total=True)),
    BALANCE: (
        Line("cash", "Cash", "Cash before + change in cash", "={cash-}+{change}", True),
        Line("receivables", "Owed by customers", "The sales of the last days, as many as customers take to pay", "AGE:revenue:receivable_days", True),
        Line("inventory", "Stock", "The cost of goods for the days they are in stock", "AGE:cogs:inventory_days", True),
        Line("assets", "Equipment", "Before + investments − depreciation", "={assets-}+{capex}+{depreciation}", True),
        Line("total_assets", "Total assets", "Cash, owed by customers, stock and equipment", "=SUM({cash}:{assets})", True, True),
        Line("payables", "Owed to suppliers", "The cost of goods for the days until you pay", "AGE:cogs:payable_days", True),
        Line("loan_end", "Loans", "Before + new − repaid", "={loan_end-}+{loan_in}-{loan_out}", True),
        Line("paid_in", "Paid in by owners", "Before + paid in", "={paid_in-}+{equity_in}", True),
        Line("retained", "Retained earnings", "Before + profit after tax − dividends", "={retained-}+{net}-{dividends_out}", True),
        Line("total_funding", "Total debt and equity", "Suppliers, loans, paid in and retained earnings", "=SUM({payables}:{retained})", True, True)),
}
LINES = {x.key: x for s in STATEMENTS.values() for x in s}
# What each balance is made of: name -> (the balance, [(text, line, sign)])
BALANCES = {
    "Cash": ("cash", [("Cash from operations", "cfo", 1), ("Investments", "cfi", 1), ("Cash from financing", "cff", 1)]),
    "Owed by customers": ("receivables", [("Sales", "revenue", 1), ("Paid by customers", "received", -1)]),
    "Equipment": ("assets", [("Investments", "capex", 1), ("Depreciation", "depreciation", 1)]),
    "Owed to suppliers": ("payables", [("Bought", "bought", 1), ("Paid to suppliers", "paid", -1)]),
    "Stock": ("inventory", [("Bought", "bought", 1), ("Used in sales", "cogs", 1)]),
    "Loans": ("loan_end", [("New loans", "loan_in", 1), ("Repaid", "loan_out", -1)]),
    "Retained earnings": ("retained", [("Profit after tax", "net", 1), ("Dividends", "dividends_out", -1)]),
}


def months(years: float) -> int:
    """Whole months, rounded as Excel does it."""
    return max(1, int(years * 12 + 0.5))


def owed(flow: np.ndarray, days: float, length: np.ndarray, end: np.ndarray) -> np.ndarray:
    """What is not settled yet: the flow of the last `days` days. Counts back through the months, so that 45 days is this month and half the one before."""
    gap = end[:, None] - end[None, :]                     # days from the end of a month (column) to the end of a later one (row)
    part = np.clip(days - gap, 0, length[None, :]) / length[None, :]
    return (np.where(gap >= 0, part, 0) * flow[None, :]).sum(axis=1)


class _Lines(dict):
    """Arrays with a name, one number per month. Much faster than a table when the model is calculated hundreds of times."""
    __getattr__, __setattr__ = dict.__getitem__, dict.__setitem__


@lru_cache(maxsize=32)
def _calendar(start: str, n: int) -> tuple:
    begin = pd.date_range(pd.Timestamp(start).replace(day=1), periods=n, freq="MS")
    return begin, begin + pd.offsets.MonthEnd(0)


def _before(v: np.ndarray, start: float) -> np.ndarray:
    """The value of the month before, with the opening value first."""
    return np.r_[start, v[:-1]]


def calculate(x: Inputs) -> tuple:
    """(every line of the model as arrays, the opening balances)."""
    check(x)
    n = x.years * 12
    begin, end = _calendar(x.start, n)
    y = np.repeat(np.arange(x.years), 12)
    length, day = end.day.to_numpy(float), (end - end[0]).days.to_numpy(float)
    first, last = np.arange(n) % 12 == 0, np.arange(n) % 12 == 11
    t = _Lines(begin=begin, end=end, month=np.arange(1, n + 1), year=y + 1, first=first.astype(int))
    t.price = x.yearly("price")[y]
    t.volume = x.yearly("volume")[y] * np.asarray(x.season, float)[begin.month.to_numpy() - 1]
    t.factor = np.cumprod(1 + x.yearly("inflation"))[y]
    t.unit = x.unit_cost * (t.factor if x.unit_cost_rises else np.ones(n))
    for key, name, when in (("capex", "capex", first), ("equity_in", "equity", first), ("loan_in", "loan", first), ("loan_out", "repaid", last), ("dividends_out", "dividends", last)):
        t[key] = np.where(when, x.yearly(name)[y], 0.0)
    life, old = months(x.life), months(x.open_life)
    t.dep_new = np.convolve(t.capex, np.ones(life))[:n] / life
    t.dep_old = np.where(t.month <= old, x.open_assets / old, 0.0)

    t.revenue = t.price * t.volume
    t.cogs = -t.unit * t.volume
    t.gross = t.revenue + t.cogs
    t.opex = -sum(a for _, a in x.fixed) * t.factor / 12
    t.ebitda = t.gross + t.opex
    t.depreciation = -(t.dep_new + t.dep_old)
    t.ebit = t.ebitda + t.depreciation
    t.loan_end = x.open_loan + np.cumsum(t.loan_in - t.loan_out)
    t.interest = -_before(t.loan_end, x.open_loan) * x.interest / 12
    t.ebt = t.ebit + t.interest
    t.ebt_ytd = np.cumsum(t.ebt.reshape(-1, 12), axis=1).ravel()
    losses, unused = [], 0.0
    for v in t.ebt_ytd[last]:
        losses.append(unused)
        unused = max(unused - v, 0.0)
    t.losses = np.asarray(losses)[y]
    t.tax_ytd = x.tax * np.maximum(t.ebt_ytd - t.losses, 0)
    t.tax = -(t.tax_ytd - np.where(first, 0.0, _before(t.tax_ytd, 0.0)))
    t.net = t.ebt + t.tax

    opening = {"cash": x.open_cash, "receivables": x.open_receivables, "inventory": x.open_inventory, "assets": x.open_assets, "payables": x.open_payables, "loan_end": x.open_loan, "paid_in": x.open_equity, "retained": 0.0}
    for key, flow, days in (("receivables", t.revenue, x.receivable_days), ("inventory", -t.cogs, x.inventory_days), ("payables", -t.cogs, x.payable_days)):
        t[key] = owed(flow, days, length, day)
        move = t[key] - _before(t[key], opening[key])
        t[f"cf_{key}"] = move if key == "payables" else -move
    t.assets = x.open_assets + np.cumsum(t.capex + t.depreciation)
    t.cf_net, t.cf_dep = t.net, -t.depreciation
    t.cfo = t.cf_net + t.cf_dep + t.cf_receivables + t.cf_inventory + t.cf_payables
    t.cfi = -t.capex
    t.cf_equity, t.cf_loan, t.cf_dividends = t.equity_in, t.loan_in - t.loan_out, -t.dividends_out
    t.cff = t.cf_equity + t.cf_loan + t.cf_dividends
    t.change = t.cfo + t.cfi + t.cff
    t.cash = x.open_cash + np.cumsum(t.change)
    t.total_assets = t.cash + t.receivables + t.inventory + t.assets
    t.paid_in = opening["paid_in"] + np.cumsum(t.equity_in)
    t.retained = np.cumsum(t.net - t.dividends_out)
    t.total_funding = t.payables + t.loan_end + t.paid_in + t.retained
    t.received = t.revenue + t.cf_receivables
    t.bought = -t.cogs - t.cf_inventory
    t.paid = t.bought - t.cf_payables
    opening["total_assets"] = opening["total_funding"] = x.open_cash + x.open_receivables + x.open_inventory + x.open_assets
    return t, opening


def run(x: Inputs) -> pd.DataFrame:
    """Every line of the model, one row per month. The opening balances are in attrs["opening"]."""
    lines, opening = calculate(x)
    t = pd.DataFrame(dict(lines))
    t.attrs["opening"] = opening
    return t


def annual(t: pd.DataFrame) -> pd.DataFrame:
    """Flows added up and balances at the end, one row per model year. The label is the calendar year, or both when the year does not start in January."""
    g = t.groupby("year")
    keys = [k for k in t.columns if k not in ("begin", "end", "month", "year", "first", "price", "factor", "unit", "ebt_ytd", "losses", "tax_ytd")]
    out = pd.DataFrame({k: g[k].last() if k in LINES and LINES[k].balance else g[k].sum() for k in keys})
    out["label"] = [str(a.year) if a.year == b.year else f"{a.year}/{b.year % 100:02d}" for a, b in zip(g.begin.first(), g.end.last())]
    out["lowest_cash"] = g.cash.min()
    return out


def statement(t: pd.DataFrame, which: str, by_month: bool = False) -> pd.DataFrame:
    """One statement with the lines down and the periods across."""
    a = t if by_month else annual(t)
    names = a.end.dt.strftime("%b %Y") if by_month else a.label
    return pd.DataFrame([a[x.key].to_numpy(float) for x in STATEMENTS[which]], index=[x.label for x in STATEMENTS[which]], columns=list(names))


def balance(t: pd.DataFrame, which: str, by_month: bool = False) -> pd.DataFrame:
    """Opening balance, what comes in and goes out, closing balance."""
    key, parts = BALANCES[which]
    a = t if by_month else annual(t)
    names = a.end.dt.strftime("%b %Y") if by_month else a.label
    close = a[key].to_numpy(float)
    rows = {"At the start": np.r_[t.attrs["opening"][key], close[:-1]], **{text: sign * a[k].to_numpy(float) for text, k, sign in parts}, "At the end": close}
    return pd.DataFrame(rows, index=list(names)).T


def checks(x: Inputs, t: pd.DataFrame) -> pd.DataFrame:
    """What must hold, and what you should know about. `Off by` is 0 when it holds."""
    a = annual(t)
    size = max(1.0, float(t.total_assets.abs().max()))
    rows = [("Assets equal debt and equity every month", float((t.total_assets - t.total_funding).abs().max()), True),
            ("Cash in the balance sheet follows the cash flow", float(abs(t.cash.iloc[-1] - x.open_cash - t.change.sum())), True),
            ("The months add up to the years", float(max(abs(a[k].sum() - t[k].sum()) for k in ("revenue", "net", "change"))), True),
            ("Retained earnings follow the profit", float(abs(t.retained.iloc[-1] - t.net.sum() + t.dividends_out.sum())), True),
            ("All balances open and close correctly", max(float(np.abs(balance(t, n, True).iloc[:-1].sum() - balance(t, n, True).iloc[-1]).max()) for n in BALANCES), True),
            ("Cash never goes below zero", float(max(0.0, -t.cash.min())), False),
            ("The owners' equity never goes below zero", float(max(0.0, -(t.paid_in + t.retained).min())), False)]
    return pd.DataFrame([(name, "Must hold" if must else "Worth knowing", 0.0 if off <= TOLERANCE + 1e-9 * size else off, off <= TOLERANCE + 1e-9 * size) for name, off, must in rows], columns=["Check", "Kind", "Off by", "OK"])


# ---- What if ------------------------------------------------------------------------
DRIVERS = {"Price": "price", "Volume": "volume", "Cost per unit": "unit_cost", "Fixed costs": "fixed", "Investments": "capex", "Interest rate": "interest",
           "Days until customers pay": "receivable_days", "Days in stock": "inventory_days", "Days until you pay suppliers": "payable_days"}


def moved(x: Inputs, by: dict) -> Inputs:
    """The same model with some of the numbers higher or lower. {"Price": -0.1} is a price 10% lower in every year."""
    new = {}
    for name, share in by.items():
        if share:
            key = DRIVERS[name]
            old = getattr(x, key)
            new[key] = tuple((n, a * (1 + share)) for n, a in old) if key == "fixed" else tuple(v * (1 + share) for v in old) if isinstance(old, tuple) else old * (1 + share)
    return replace(x, **new)


def outputs(x: Inputs) -> dict:
    """The results people ask about. Name -> function of a finished run."""
    last = x.years
    def profit(year):
        return lambda t: float(np.asarray(t["net"])[np.asarray(t["year"]) == year].sum())
    return {"Lowest cash": lambda t: float(np.min(t["cash"])), "Cash at the end": lambda t: float(np.asarray(t["cash"])[-1]), "Profit after tax, year 1": profit(1),
            **({f"Profit after tax, year {last}": profit(last)} if last > 1 else {}), "Profit after tax, all years": lambda t: float(np.sum(t["net"]))}


def used(x: Inputs) -> list:
    """The drivers that have a number, so that changing them by a percentage does something."""
    def size(v):
        return sum(abs(a[1]) if isinstance(a, tuple) else abs(a) for a in v) if isinstance(v, tuple) else abs(v)
    return [n for n, k in DRIVERS.items() if size(getattr(x, k)) > 0 and (k != "interest" or x.open_loan or sum(x.loan))]


def weigh(x: Inputs, output: str, share: float) -> pd.DataFrame:
    """How much the result changes when one number at a time is `share` lower and higher. The largest first."""
    get = outputs(x)[output]
    base = get(calculate(x)[0])
    rows = []
    for n in used(x):
        v = getattr(x, DRIVERS[n])
        now = sum(a for _, a in v) if DRIVERS[n] == "fixed" else sum(v) if DRIVERS[n] == "capex" else v[0] if isinstance(v, tuple) else v
        rows.append((n, float(now), *(get(calculate(moved(x, {n: s}))[0]) - base for s in (-share, share))))
    t = pd.DataFrame(rows, columns=["Number", "Now", "Lower", "Higher"])
    return t.iloc[np.argsort(-t[["Lower", "Higher"]].abs().max(axis=1).to_numpy(), kind="stable")].reset_index(drop=True)


def break_even(x: Inputs, output: str, driver: str) -> float | None:
    """How much the driver must change, as a share, for the result to be exactly 0. None when no change from -100% to +900% does it."""
    from scipy.optimize import brentq
    get = outputs(x)[output]
    f = lambda s: get(calculate(moved(x, {driver: s}))[0])
    grid = [-1.0, -0.75, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 9.0]
    values = [f(s) for s in grid]
    hits = [brentq(f, a, b, xtol=1e-7) for a, b, u, v in zip(grid, grid[1:], values, values[1:]) if u * v < 0] + [s for s, v in zip(grid, values) if v == 0]
    return min(hits, key=abs) if hits else None


def compare(x: Inputs, scenarios: dict) -> pd.DataFrame:
    """Key figures for the model as it is and for each scenario. Costs are positive here, so that more cost is a positive difference."""
    rows = []
    for name, by in {"As it is": {}, **scenarios}.items():
        t = run(moved(x, by))
        rows.append({"Scenario": name, "Sales": float(t.revenue.sum()), "Costs": float(-(t.cogs + t.opex).sum()), "Profit after tax": float(t.net.sum()), "Lowest cash": float(t.cash.min()), "Cash at the end": float(t.cash.iloc[-1])})
    return pd.DataFrame(rows)


# ---- In words -----------------------------------------------------------------------
def _say(v: float) -> str:
    return f"{v:,.0f}"


def words(x: Inputs, t: pd.DataFrame) -> list:
    """(good, bad or plain, the sentence). What the owner should know, the most urgent first."""
    a, out = annual(t), []
    low = t.cash.idxmin()
    when = t.end[low].strftime("%B %Y")
    if t.cash[low] < -TOLERANCE:
        below = t.cash < -TOLERANCE
        at = f"is lowest in {when}, at {_say(t.cash[low])}"
        out.append(("bad", f"**The cash runs out.** It {at}, and is below zero in {int(below.sum())} of {len(t)} months. {_say(-t.cash[low])} more from the owners at the start would just cover it."))
        if t.net[t.year == t.year[low]].sum() > 0:
            out.append(("plain", "The business makes a profit in the same year. Profit and cash are not the same: investments and unpaid sales take cash before the profit brings it in."))
    else:
        out.append(("good", f"The cash never runs out. It is lowest in {when}, at {_say(t.cash[low])}."))
    loss = a.label[a.net < 0].tolist()
    if loss:
        out.append(("bad", f"Loss after tax in {', '.join(loss)}."))
    elif len(a) > 1 and a.net.iloc[0]:
        out.append(("good", f"Profit after tax every year, from {_say(a.net.iloc[0])} in {a.label.iloc[0]} to {_say(a.net.iloc[-1])} in {a.label.iloc[-1]}."))
    if len(a) > 1 and a.revenue.iloc[0] and a.revenue.iloc[-1]:
        m0, m1 = a.ebitda.iloc[0] / a.revenue.iloc[0], a.ebitda.iloc[-1] / a.revenue.iloc[-1]
        out.append(("plain", f"EBITDA goes from {m0:.0%} to {m1:.0%} of sales" + (", since the fixed costs are spread over more sales." if m1 > m0 + 0.005 and a.revenue.iloc[-1] > a.revenue.iloc[0] else ".")))
    gap = a.change.iloc[0] - a.net.iloc[0]
    parts = {LINES[k].label: a[k].iloc[0] for k in ("cf_dep", "cf_receivables", "cf_inventory", "cf_payables", "cfi", "cf_equity", "cf_loan", "cf_dividends")}
    if abs(gap) > TOLERANCE:
        top = max(parts, key=lambda k: abs(parts[k]))
        out.append(("plain", f"In {a.label.iloc[0]} the cash changes by {_say(a.change.iloc[0])} and the profit is {_say(a.net.iloc[0])}. The largest reason for the difference is {top.lower()} ({parts[top]:+,.0f})."))
    idle = a.cash.iloc[-1] / max(1.0, -(a.cogs + a.opex).iloc[-1])
    if idle > 2 and a.cash.iloc[-1] > 0:
        out.append(("plain", f"The cash at the end covers {idle:.1f} years of costs. Decide what it is for: loans, new investments or dividends."))
    return out


def describe(x: Inputs) -> dict:
    return asdict(x)


def rebuild(d: dict) -> Inputs:
    """The opposite of describe, also after a trip through JSON, where tuples are lists."""
    known = {f.name for f in fields(Inputs)}
    def tight(v):
        return tuple(tight(i) for i in v) if isinstance(v, (list, tuple)) else v
    return Inputs(**{k: tight(v) for k, v in d.items() if k in known})


# ---- Building blocks -----------------------------------------------------------------
def from_growth(last: float, growth: tuple) -> tuple:
    """Sales per year from last year's sales and the growth of each year."""
    return tuple(float(v) for v in last * np.cumprod(1 + np.asarray(growth, float)))


def received(sales: np.ndarray, shares: tuple) -> pd.DataFrame:
    """Money from customers when shares[k] of a month's sales is paid k months later."""
    sales = np.asarray(sales, float)
    got = np.convolve(sales, np.asarray(shares, float))[:len(sales)]
    close = np.cumsum(sales - got)
    return pd.DataFrame({"Owed at the start": np.r_[0.0, close[:-1]], "Sales": sales, "Paid by customers": got, "Owed at the end": close}, index=pd.RangeIndex(1, len(sales) + 1, name="Month"))


def equipment(cost: float, bought: int, life: int, months: int) -> pd.DataFrame:
    """Book value and depreciation of one thing that is bought in month `bought` and lasts `life` months."""
    m = np.arange(1, months + 1)
    spend = np.where(m == bought, cost, 0.0)
    wear = np.where((m >= bought) & (m < bought + life), cost / life, 0.0)
    close = np.cumsum(spend - wear)
    return pd.DataFrame({"At the start": np.r_[0.0, close[:-1]], "Bought": spend, "Depreciation": wear, "At the end": close}, index=pd.RangeIndex(1, months + 1, name="Month"))


@dataclass(frozen=True)
class Event:
    name: str
    amount: str                  # the amount it uses
    what: str
    moves: dict = field(default_factory=dict)    # account -> how many times the amount


# Assets are positive when they grow. Debt and equity too. Profit goes through the income statement into retained earnings
STORY = (
    Event("The owners pay in", "owners", "Cash and equity grow. This is not income.", {"Cash": 1, "Paid in by owners": 1}),
    Event("The bank lends money", "bank", "Cash and debt grow. This is not income either.", {"Cash": 1, "Loans": 1}),
    Event("You buy a machine", "machine", "Cash becomes equipment. No cost yet: it comes as the machine wears out.", {"Cash": -1, "Equipment": 1}),
    Event("Goods arrive, to be paid later", "goods", "Stock grows, and so does what you owe. No cash and no cost yet.", {"Stock": 1, "Owed to suppliers": 1}),
    Event("You sell on credit", "sale", "Income now, even though nobody has paid. This is why profit and cash differ.", {"Owed by customers": 1, "Retained earnings": 1}),
    Event("The goods you sold become a cost", "sold", "The cost comes in the same period as the sale, not when you paid for the goods.", {"Stock": -1, "Retained earnings": -1}),
    Event("You pay the supplier", "goods", "Cash and debt go down. The profit does not change.", {"Cash": -1, "Owed to suppliers": -1}),
    Event("The customers pay", "sale", "What they owed becomes cash. No new income.", {"Cash": 1, "Owed by customers": -1}),
    Event("The machine is a year older", "wear", "Equipment and profit go down. No cash leaves.", {"Equipment": -1, "Retained earnings": -1}),
)
ASSETS, FUNDING = ("Cash", "Owed by customers", "Stock", "Equipment"), ("Owed to suppliers", "Loans", "Paid in by owners", "Retained earnings")
_INCOME = {"sale": "Sales", "sold": "Cost of goods sold", "wear": "Depreciation"}
_CASH = {"owners": "Financing", "bank": "Financing", "machine": "Investments"}


def story(amounts: dict, steps: int) -> tuple:
    """(accounts after the first `steps` events, what the last event changed, income statement, cash flow) with the amounts that were typed."""
    now, last = dict.fromkeys((*ASSETS, *FUNDING), 0.0), {}
    income, cash = dict.fromkeys(_INCOME.values(), 0.0), dict.fromkeys(("Operations", "Investments", "Financing"), 0.0)
    for e in STORY[:steps]:
        last = {k: v * amounts[e.amount] for k, v in e.moves.items()}
        for k, v in last.items():
            now[k] += v
        if "Retained earnings" in e.moves:
            income[_INCOME[e.amount]] += last["Retained earnings"]
        if "Cash" in e.moves:
            cash[_CASH.get(e.amount, "Operations")] += last["Cash"]
    return now, last, income, cash


# ---- Models to start from: made-up numbers --------------------------------------------
STARTS = {
    "Coffee shop": Inputs(price=(65.0,) * 5, volume=(38_000, 46_000, 52_000, 55_000, 57_000), inflation=(0.0, 0.03, 0.03, 0.03, 0.03), capex=(900_000, 0, 0, 150_000, 0), equity=(500_000,), loan=(600_000,), repaid=(0, 150_000, 150_000, 150_000, 150_000),
                          unit_cost=21.0, fixed=(("Rent", 420_000), ("Staff", 950_000), ("Other", 180_000)), receivable_days=3, inventory_days=10, payable_days=25, life=6, interest=0.07),
    "Seasonal shop": Inputs(price=(480.0, 490.0, 500.0), volume=(5_200, 6_000, 6_500), inflation=(0.0, 0.03, 0.03), capex=(300_000,), equity=(350_000,), loan=(250_000,), repaid=(50_000, 100_000, 100_000), unit_cost=260.0, fixed=(("Rent", 300_000), ("Staff", 520_000), ("Marketing", 90_000)),
                            season=(0.04, 0.04, 0.05, 0.05, 0.06, 0.08, 0.07, 0.06, 0.06, 0.09, 0.15, 0.25), receivable_days=5, inventory_days=50, payable_days=30, life=5, interest=0.08),
    "Software by subscription": Inputs(price=(2_400.0, 2_500.0, 2_600.0, 2_700.0, 2_800.0), volume=(600, 1_500, 2_900, 4_500, 6_200), inflation=(0.0, 0.04, 0.04, 0.03, 0.03), capex=(400_000, 200_000, 200_000, 200_000, 200_000), equity=(5_000_000,), unit_cost=300.0,
                                       fixed=(("Developers", 3_200_000), ("Sales", 900_000), ("Other", 500_000)), receivable_days=45, payable_days=30, life=3),
}
