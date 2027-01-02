"""
Made-up invoices from a ledger, with known errors, to test the models on data with text, dates and codes.

    python -m src.simulate_invoices                      # the simulated ERP file -> reports/invoices/
    python -m src.simulate_invoices ledger.csv --accounts 120000 135000 --errors 120

The correct invoices add up to the ledger, month by month. The errors come on top. The kind of each error is in a file of its own (key.csv), or it would give the answer away.
This shows that the method works. It says nothing about how well real errors are found, since the errors are the ones put in here.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from src import infer, rare_model  # noqa: E402

log = logging.getLogger("invoices")
SEED, LIMIT, TYPICAL = 42, 100_000, 3_000       # LIMIT: what one person may approve alone. TYPICAL: the average invoice
KINDS = ("Paid twice", "Just under the limit", "Wrong account", "Round sum, new supplier", "Too high for the supplier")
START = ("Nord", "Fjord", "Vest", "Sund", "Tind", "Elv", "Skog", "Kyst", "Lys", "Berg")
END = ("kontor AS", "data AS", "renhold AS", "bygg AS", "mat AS", "transport AS")


def monthly(ledger: pd.DataFrame, accounts: list | None = None, amount: str | None = None) -> pd.DataFrame:
    """What was booked in each month for each line (department, account and so on). Columns: Line..., Date, Amount."""
    d = infer.convert_dates(ledger)
    dates = [c for c in d.columns if pd.api.types.is_datetime64_any_dtype(d[c]) and d[c].nunique() > 1]
    if not dates:
        raise ValueError("The ledger has no column with dates.")
    found = infer.budget_columns(d) if amount is None else None
    date = found["date"] if found else max(dates, key=lambda c: d[c].nunique())
    codes = [c for c in d.columns if c not in (date, amount) and d[c].nunique() > 1 and rare_model.is_code(d[c])]
    codes = [c for c in codes if d.groupby(date)[c].nunique().min() > 1]
    if found:
        amount = found["actual"]
    elif amount is None:                                     # no budget to compare with, so there must be only one column with amounts
        left = [c for c in infer.measures(d) if c not in codes and c not in dates and d[c].nunique() > 2]
        if len(left) != 1:
            raise ValueError("Say which column has the actual amounts with --amount.")
        amount = left[0]
    if amount not in d.columns:
        raise ValueError(f"There is no column called {amount}.")
    if not codes:
        raise ValueError("The ledger has no codes, such as department and account.")
    d = d[[*codes, date, amount]].sort_values([*codes, date])
    if accounts:
        d = d[d[codes].astype(str).isin([str(a) for a in accounts]).any(axis=1)]
        if d.empty:
            raise ValueError(f"None of the accounts {', '.join(map(str, accounts))} are in the ledger.")
    d = d.groupby([*codes, date], as_index=False)[amount].sum()
    d = d[d[amount].ne(0)]                                   # months that are not booked yet
    if infer.measure_kind(d, date, amount, codes).how == "last":                 # so far this year, not per month
        d[amount] = d.groupby(codes)[amount].diff().fillna(d[amount])
    return d[d[amount] > 0].rename(columns={date: "Date", amount: "Amount"}).reset_index(drop=True)


def invoices(lines: pd.DataFrame, errors: int = 120, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(invoices with the outcome Error, the key with the kind of each error)."""
    rng = np.random.default_rng(seed)
    codes = [c for c in lines.columns if c not in ("Date", "Amount")]
    account = min(codes, key=lambda c: lines[c].nunique() if lines[c].nunique() > 1 else np.inf)
    names = [f"{a}{b}" for a in START for b in END]
    usual = dict(zip(names, rng.lognormal(0, 0.7, len(names))))
    places = lines[account].unique()
    home = {n: places[i % len(places)] for i, n in enumerate(names)}          # each supplier sells to one account
    rows = []
    for i, line in lines.iterrows():
        k = max(1, round(line.Amount / TYPICAL))
        who = rng.choice([n for n in names[:-10] if home[n] == line[account]], k)
        share = np.array([usual[w] for w in who]) * rng.lognormal(0, 0.35, k)
        kroner = np.floor(share / share.sum() * line.Amount)
        kroner[-1] += line.Amount - kroner.sum()             # adds up to the ledger exactly
        start = line.Date.replace(day=1)
        for w, v, day in zip(who, kroner, rng.integers(0, line.Date.days_in_month, k)):
            if v > 0:
                rows.append({**{c: line[c] for c in codes}, "Date": start + pd.Timedelta(days=int(day)), "Supplier": w, "Amount": float(v), "Kind": ""})
    d = pd.DataFrame(rows)
    if len(d) < errors * 3:
        raise ValueError(f"The ledger gives only {len(d)} invoices, too few for {errors} errors.")
    wrong = []
    for n, i in enumerate(rng.choice(len(d), errors, replace=False)):
        e, kind = d.loc[i].to_dict(), KINDS[n % len(KINDS)]
        if kind == "Paid twice":
            e["Date"] += pd.Timedelta(days=int(rng.integers(1, 20)))
        elif kind == "Just under the limit":
            e["Amount"] = float(LIMIT - rng.integers(1, 2500))
        elif kind == "Wrong account":                        # a supplier on an account it never uses elsewhere
            e[account] = rng.choice([a for a in places if a != e[account]] or [e[account]])
            e["Amount"] = float(round(e["Amount"] * rng.uniform(0.7, 1.4)))
        elif kind == "Round sum, new supplier":
            e |= {"Supplier": str(rng.choice(names[-10:])), "Amount": float(rng.integers(2, 18) * 5000)}
        else:
            e["Amount"] = float(round(e["Amount"] * rng.uniform(6, 12)))
        wrong.append({**e, "Kind": kind})
    d = pd.concat([d, pd.DataFrame(wrong)]).sort_values("Date", kind="stable", ignore_index=True)
    d.insert(0, "Invoice", [f"F{100000 + i}" for i in rng.permutation(len(d))])
    key = d.loc[d.Kind.ne(""), ["Invoice", "Kind"]].reset_index(drop=True)
    d["Error"] = np.where(d.pop("Kind").ne(""), "yes", "no")
    return d, key


def rules(d: pd.DataFrame) -> pd.Series:
    """Checks that need no training: the same supplier and amount again within 30 days, and just under the approval limit."""
    s = d.sort_values("Date", kind="stable")
    again = s.groupby(["Supplier", "Amount"]).Date.diff().dt.days.le(30)
    return again.reindex(d.index) | d.Amount.between(LIMIT * 0.97, LIMIT, inclusive="left")


def by_kind(d: pd.DataFrame, key: pd.DataFrame, r: dict, part: pd.Series) -> pd.DataFrame:
    """What the model and the rules find of each kind, in the test rows."""
    test = d[part == "test"]
    t = pd.DataFrame({"Kind": test.Invoice.map(key.set_index("Invoice").Kind).fillna("(no error)"), "model": r["scores"][r["chosen"]] >= r["limits"][r["chosen"]], "rules": rules(d)[test.index]})
    t["both"] = t["model"] | t["rules"]
    return t.groupby("Kind").agg(Invoices=("model", "size"), **{"Alarms from the model": ("model", "sum"), "Alarms from the rules": ("rules", "sum"), "Alarms from either": ("both", "sum")}).reset_index()


def main(given: list | None = None) -> int:
    from src import eda_creditcard as eda
    p = argparse.ArgumentParser(description="Made-up invoices with known errors, from a ledger.")
    p.add_argument("source", nargs="?", default=ROOT / "data" / "simulated_erp_oppvekst_2026.csv")
    p.add_argument("--out", default=ROOT / "reports" / "invoices")
    p.add_argument("--accounts", nargs="*", default=["120000", "135000"], help="codes for purchases. Salaries are not invoiced")
    p.add_argument("--amount", help="the column with the actual amounts")
    p.add_argument("--errors", type=int, default=120)
    a = p.parse_args(given)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(a.out)
    try:
        d, key = invoices(monthly(rare_model.load(a.source), a.accounts, a.amount), a.errors)
        out.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / "invoices.csv", index=False, encoding="utf-8")
        key.to_csv(out / "key.csv", index=False, encoding="utf-8")
        log.info("%s invoices, %s with errors", f"{len(d):,}", len(key))
        r = rare_model.run(out / "invoices.csv", out)["Random test rows"]
        again = rare_model.load(out / "invoices.csv")
        t = by_kind(again, key, r, eda.split(again, eda.roles(again)))
    except (OSError, ValueError) as e:
        log.error("%s", e)
        return 1
    t.to_csv(out / "by_kind.csv", index=False, encoding="utf-8-sig")
    log.info("In the test rows:\n%s", t.to_string(index=False))
    return 0


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    sys.exit(main())
