"""
Year-end forecast of actuals against budget, per unit and month.

Variance = actual - budget, so overspend is positive. Variance columns in the source
file are not used, since ERP extracts often have the opposite sign.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = {
    "remaining_budget": "Resten av året følger budsjettet",
    "run_rate": "Snitt per måned hittil fortsetter",
    "spend_ratio": "Forbruksgraden hittil gjelder resten av året",
}
Z80 = 1.2816    # 80 % interval
MIN_ORIGIN = 3  # months of actuals needed before a forecast is tested
TOTAL = "Totalt"


def detect_columns(df: pd.DataFrame) -> dict | None:
    """Recognizes the municipal ERP extract; None for other files."""
    find = lambda start: next((c for c in df.columns if str(c).lower().startswith(start)), None)
    cols = {"date": find("dato"), "budget": find("rev.bud. hiå"), "actual": find("regnskap hiå"),
            "through": find("regnskap_tilgjengelig_tom")}
    if not all((cols["date"], cols["budget"], cols["actual"])):
        return None
    cols["units"] = [c for c in ("Ansvar", "Konto") if c in df.columns]
    return cols if cols["units"] else None


def monthly_budget_actual(df: pd.DataFrame, date: str, budget: str, actual: str, units: list[str],
                          cumulative: bool, through=None) -> pd.DataFrame:
    """
    Long table: unit columns, period (month start), budget, actual - as amounts per month.
    Actuals after `through` are empty, not 0. The data must cover one budget year.
    """
    d = df[units].astype(str)
    d["period"] = pd.to_datetime(df[date], errors="coerce").dt.to_period("M").dt.to_timestamp()
    d["budget"], d["actual"] = pd.to_numeric(df[budget], errors="coerce"), pd.to_numeric(df[actual], errors="coerce")
    d = d.dropna(subset=["period"])
    if d.empty:
        raise ValueError(f"No valid dates in '{date}'.")
    if d.period.dt.year.nunique() > 1:
        raise ValueError("The data covers more than one year. Select one budget year.")

    wide = d.groupby(units + ["period"])[["budget", "actual"]].sum(min_count=1).unstack("period")
    months = wide["budget"].columns
    if cumulative and len(months) != months[-1].month:
        raise ValueError("Cumulative amounts need every month from January, otherwise months cannot be separated.")
    b, a = wide["budget"].fillna(0.0), wide["actual"]
    last = pd.Timestamp(through).to_period("M").to_timestamp() if through is not None else months[a.notna().any()][-1]
    known = months <= last
    a = a.loc[:, known].ffill(axis=1).fillna(0.0) if cumulative else a.loc[:, known].fillna(0.0)
    if cumulative:
        b, a = (x.diff(axis=1).fillna(x.iloc[:, [0]]) for x in (b, a))
    out = pd.concat({"budget": b, "actual": a.reindex(columns=months)}, axis=1)
    return out.stack("period", future_stack=True).reset_index()


def _wide(monthly: pd.DataFrame, units: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    w = monthly.pivot_table(index=units, columns="period", values=["budget", "actual"], aggfunc="sum",
                            dropna=False, sort=True)
    b, a = w["budget"], w["actual"]
    known = monthly.groupby("period").actual.apply(lambda s: s.notna().any())
    return b, a.loc[:, known[known].index]


def _project(method: str, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Monthly forecast for the months after the actuals. b: units x all months, a: units x known months."""
    k = a.shape[1]
    rest = b[:, k:]
    if method == "remaining_budget":
        return rest.copy()
    if method == "run_rate":
        return np.repeat(a.mean(axis=1, keepdims=True), rest.shape[1], axis=1)
    ytd_b = b[:, :k].sum(axis=1)
    ratio = np.divide(a.sum(axis=1), ytd_b, out=np.ones(len(b)), where=ytd_b != 0)
    return rest * ratio[:, None]


def backtest(b: np.ndarray, a: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Forecasts from every earlier month and compares with what happened. Error in % of actual amounts, per unit."""
    k = a.shape[1]
    rows, next_month = [], {}
    for m in METHODS:
        err = base = 0.0
        steps = []
        for origin in range(MIN_ORIGIN, k):
            diff = a[:, origin:] - _project(m, b[:, :k], a[:, :origin])
            err += np.abs(diff.sum(axis=1)).sum()
            base += np.abs(a[:, origin:].sum(axis=1)).sum()
            steps.append(diff[:, 0])
        next_month[m] = np.array(steps)     # origins x units
        rows.append({"method": m, "description": METHODS[m], "error_pct": 100 * err / base if base else np.nan,
                     "origins": max(0, k - MIN_ORIGIN)})
    return pd.DataFrame(rows).sort_values("error_pct", ignore_index=True), next_month


def forecast_year(monthly: pd.DataFrame, units: list[str], method: str | None = None) -> dict:
    """
    Returns monthly (long, with forecast), summary per unit, total and backtest.
    Units are forecast one by one and summed, so the total always matches the units.
    The interval grows linearly with the horizon (errors assumed to be in the same direction) and is
    indicative only: it rests on a handful of months.
    """
    b_df, a_df = _wide(monthly, units)
    b, a = b_df.to_numpy(float), a_df.fillna(0.0).to_numpy(float)
    k, n = a.shape[1], b.shape[1]
    if k == 0 or k == n:
        raise ValueError("A forecast needs at least one month with actuals and one month without.")
    test, steps = backtest(b, a)
    if method is None:
        method = test.method[0] if test.error_pct.notna().any() else "spend_ratio"
    fc = _project(method, b, a)
    e = steps[method]
    unit_rmse = np.sqrt((e ** 2).mean(axis=0)) if len(e) else np.full(len(b), np.nan)
    total_rmse = np.sqrt((e.sum(axis=1) ** 2).mean()) if len(e) else np.nan
    horizon = np.arange(1, n - k + 1)

    names = [" · ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in b_df.index]
    summary = pd.DataFrame({
        "unit": names, "budget_ytd": b[:, :k].sum(axis=1), "actual_ytd": a.sum(axis=1),
        "budget_year": b.sum(axis=1), "forecast_year": a.sum(axis=1) + fc.sum(axis=1), "margin": Z80 * unit_rmse * (n - k)})
    total = summary.drop(columns=["unit", "margin"]).sum()
    total["margin"] = Z80 * total_rmse * (n - k)
    for t in (summary, total):
        t["variance_ytd"] = t["actual_ytd"] - t["budget_ytd"]
        t["variance_year"] = t["forecast_year"] - t["budget_year"]
        t["lower"], t["upper"] = t["forecast_year"] - t["margin"], t["forecast_year"] + t["margin"]

    periods = b_df.columns
    cum_fc = a.sum() + fc.sum(axis=0).cumsum()
    path = pd.DataFrame({"period": periods, "budget": b.sum(axis=0).cumsum()})
    path["actual"] = np.append(a.sum(axis=0).cumsum(), [np.nan] * (n - k))
    path["forecast"] = np.append([np.nan] * k, cum_fc)
    path["lower"] = np.append([np.nan] * k, cum_fc - Z80 * total_rmse * horizon)
    path["upper"] = np.append([np.nan] * k, cum_fc + Z80 * total_rmse * horizon)

    # Rows for the forecast table: amount per month and unit, plus the total
    long = pd.DataFrame(fc, index=names, columns=periods[k:]).rename_axis("unit").reset_index() \
        .melt("unit", var_name="period", value_name="value")
    tot = pd.DataFrame({"unit": TOTAL, "period": periods[k:], "value": fc.sum(axis=0)})
    margin = dict(zip(names, Z80 * unit_rmse)) | {TOTAL: Z80 * total_rmse}
    long = pd.concat([long, tot], ignore_index=True)
    long["lower"], long["upper"] = long.value - long.unit.map(margin), long.value + long.unit.map(margin)
    long["origin"], long["method"] = periods[k - 1].strftime("%Y-%m"), method
    long["period"] = pd.to_datetime(long.period).dt.strftime("%Y-%m")
    return {"method": method, "backtest": test, "summary": summary, "total": total, "path": path, "rows": long,
            "origin": periods[k - 1]}
