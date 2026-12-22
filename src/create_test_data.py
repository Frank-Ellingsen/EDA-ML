"""Generate synthetic demo datasets into data/.

    python -m src.create_test_data            # writes both files
    python src/create_test_data.py            # same

Outputs
-------
data/financial_test_data.csv          generic budget/actual/spend rows (250)
data/erp_budget_actuals_synthetic.csv ERP-style YTD budget vs. actuals fact table
                                      (same schema as a municipal ERP extract;
                                      ';'-separated, UTF-8 with BOM). All codes
                                      and amounts are randomly generated.
"""
import logging
import os

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = "data"
SEED = 42


def make_financial_test_data(n_rows: int = 250, seed: int = SEED) -> pd.DataFrame:
    # Legacy RandomState + fixed call order keeps the committed CSV reproducible
    rng = np.random.RandomState(seed)
    dates = pd.date_range(start="2026-01-01", periods=n_rows, freq="D")
    departments = ["IT", "Marketing", "Sales", "HR", "Finance", "Operations"]
    vendors = ["Cloud Services AS", "Office Depot", "Ad Agency Ltd", "Consulting Group", "Hardware Inc"]

    dept_list = rng.choice(departments, size=n_rows)
    vendor_list = rng.choice(vendors, size=n_rows)
    budget = rng.uniform(5000, 50000, size=n_rows).round(2)
    actual = np.maximum(budget + rng.normal(loc=500, scale=4000, size=n_rows).round(2), 1000)
    # Planted anomalies for Isolation Forest
    actual[15] = 185000.00
    actual[82] = 240000.00
    # Skewed amounts for the Benford test
    spend = rng.exponential(scale=12000, size=n_rows).round(2) + 10.0

    return pd.DataFrame({
        "Date": dates,
        "Department": dept_list,
        "Vendor": vendor_list,
        "Budget": budget,
        "Actual": actual,
        "Spend": spend,
        "Quantity": rng.randint(1, 50, size=n_rows),
    })


def make_erp_budget_actuals(year: int = 2026, closed_through_month: int = 8,
                            seed: int = SEED) -> pd.DataFrame:
    """ERP fact table: one row per (responsibility unit, function, account, month).

    Budgets are periodised evenly (annual / 12) and accumulated year-to-date.
    Actuals accumulate monthly with noise up to ``closed_through_month``; later
    months are frozen at the last closed value and flagged 'Ubehandlet'.
    """
    rng = np.random.default_rng(seed)
    # Synthetic unit codes; functions/accounts follow public KOSTRA/standard chart style
    units = {u: rng.choice([201, 202, 211, 221, 244], size=rng.integers(1, 3), replace=False)
             for u in range(90110, 91210, 100)}
    accounts = [101000, 105000, 109000, 120000, 135000]
    account_scale = {101000: 6_000_000, 105000: 1_200_000, 109000: 1_500_000,
                     120000: 800_000, 135000: 400_000}

    # Month-ends built explicitly: freq="M"/"ME" differs between pandas 2.1 and 2.2+
    month_ends = pd.date_range(f"{year}-02-01", periods=12, freq="MS") - pd.Timedelta(days=1)
    cutoff = month_ends[closed_through_month - 1]
    snapshot = cutoff + pd.Timedelta(days=1)

    rows = []
    for unit, funcs in units.items():
        for func in funcs:
            for acct in accounts:
                annual = int(round(account_scale[acct] * rng.uniform(0.2, 2.8), -3))
                monthly_budget = annual // 12
                # Cost-line behaviour: mean burn rate and month-to-month noise
                burn = rng.normal(1.0, 0.08)
                ytd_actual = 0
                for m, dato in enumerate(month_ends, start=1):
                    ytd_budget = monthly_budget * m
                    closed = m <= closed_through_month
                    if closed:
                        ytd_actual += int(monthly_budget * max(0.0, rng.normal(burn, 0.15)))
                    avvik = ytd_budget - ytd_actual
                    rows.append({
                        "Ansvar": unit,
                        "Funksjon": int(func),
                        "Prosjekt": 0,
                        "Aktivitet": 0,
                        "Konto": acct,
                        "Periodisert_Budsjett": monthly_budget,
                        "Budsjett_HIA": ytd_budget,
                        "Arsbudsjett": annual,
                        "Dato": dato.date().isoformat(),
                        f"Rev.bud. hiå. {year}": ytd_budget,
                        f"Regnskap hiå. {year}": ytd_actual,
                        "Avvik hiå.": avvik,
                        "Forbruks % hiå.": round(100 * ytd_actual / ytd_budget, 1) if ytd_budget else 0.0,
                        f"Rev.bud. {year} Avvik i kr (Budsjett - Regnskap)": avvik,
                        "Regnskap_tilgjengelig_tom": cutoff.date().isoformat(),
                        "Regnskap_HIA_Status": f"Komplett per {cutoff.strftime('%b').lower()}" if closed else "Ubehandlet",
                        "SnapshotDato": snapshot.date().isoformat(),
                    })
    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        fin = make_financial_test_data()
        fin_path = os.path.join(DATA_DIR, "financial_test_data.csv")
        fin.to_csv(fin_path, index=False)
        logger.info("Wrote %d rows to %s", len(fin), fin_path)

        erp = make_erp_budget_actuals()
        erp_path = os.path.join(DATA_DIR, "erp_budget_actuals_synthetic.csv")
        erp.to_csv(erp_path, index=False, sep=";", encoding="utf-8-sig")
        logger.info("Wrote %d rows to %s", len(erp), erp_path)
    except OSError:
        logger.exception("Could not write synthetic data to %s", DATA_DIR)
        raise


if __name__ == "__main__":
    main()
