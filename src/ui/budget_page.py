"""Forecasting tab: budget against actuals, year-end forecast and time charts."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.glossary import tip
from src import demo
from src import forecasting as fc
from src import infer
from src import viz_style as ft
from src import viz_time as vt
from src.registry import Registry, sha256_file
from src.ui import facts

MAX_UNITS = 16


def _columns(df: pd.DataFrame):
    dates, nums = infer.date_columns(df), facts.measures(df)
    if len(nums) < 2 or not dates:
        return None
    found = facts.budget_columns(df)
    if found is None:
        st.info("Found no two numeric columns that follow each other the way budget and actual do. Choose the columns yourself.")
    elif not found["sure"]:
        st.info("Budget and actual are guessed from the numbers. Check the choice.")
    found = found or {"date": dates[0], "budget": nums[0], "actual": nums[1], "units": [], "cumulative": False, "through": None}
    pick = lambda box, label, options, value, key: box.selectbox(label, options, index=options.index(value), key=key,
                                                                help=tip(key))
    a, b, c = st.columns(3)
    date = pick(a, "Date column", dates, found["date"], "bud_date")
    budget = pick(b, "Budget", nums, found["budget"], "bud_budget")
    actual = pick(c, "Actual", nums, found["actual"], "bud_actual")
    used = (date, budget, actual)
    lines = [c for c in found["units"] if c not in used]
    texts = lines + [c for c in df.columns if c not in (*used, *lines) and infer.is_text(df[c]) and 2 <= df[c].nunique() <= 50]
    unit = st.selectbox("Unit", texts, key="bud_unit", help=tip("bud_unit")) if texts else None
    cumulative = st.checkbox("The amounts are accumulated year to date", value=found["cumulative"], key="bud_cumulative",
                             help="The suggestion is based on whether the numbers grow from zero through the year. Accumulated numbers are turned into amounts per month.")
    through = infer.unreported(df, date).get(actual) if actual != found["actual"] else found["through"]
    if through is not None:
        use = st.checkbox(f"Actuals are posted through {through:%d %b %Y}", value=True, key="bud_through",
                          help="After this date the actual is 0 in every row. Turn off if the zeros are real.")
        through = through if use else infer.parse_dates(df[date]).max()
    # The forecast is made per line and shown per unit
    return (date, budget, actual, unit, [c for c in lines if c != unit], cumulative, through) if unit else None


def render(df: pd.DataFrame, path: str):
    st.subheader("Budget, actual and year-end forecast", help=tip("Variance"))
    st.caption("Variance = actual − budget. Overspend is positive and red.")
    chosen = _columns(df)
    if chosen is None:
        st.info("The dataset needs two numeric columns (budget and actual), a date and a unit to group by. For a file without a budget, use the other tabs.")
        return
    date, budget, actual, unit, rest, cumulative, through = chosen
    try:
        units = [unit, *rest]
        monthly = fc.monthly_budget_actual(df, date, budget, actual, units, cumulative, through)
    except ValueError as e:
        st.warning(f"Cannot calculate monthly numbers: {e}")
        return

    by_unit = monthly.groupby([unit, "period"], observed=True)[["budget", "actual"]].sum(min_count=1)
    known = monthly.groupby("period", observed=True).actual.apply(lambda s: s.notna().any())
    known = known[known].index
    b, a = (by_unit[c].unstack("period") for c in ("budget", "actual"))
    order = b.sum(axis=1).nlargest(MAX_UNITS).index
    bt, at = b.sum(), a[known].sum().reindex(b.columns)
    bk, ak = b[known], a[known].fillna(0.0)
    var_total = float(ak.sum().sum() - bk.sum().sum())
    word = "overspend" if var_total > 0 else "underspend"
    period = f"{vt.MONTHS[known[0].month - 1]}–{vt.MONTHS[known[-1].month - 1]} {known[-1].year}"

    forecast = None
    if len(known) < len(b.columns):
        label = {None: "Choose automatically (lowest error in test)", **fc.METHODS}
        method = st.selectbox("Forecast method", list(label), format_func=label.get, key="bud_method", help=tip("bud_method"))
        forecast = fc.forecast_year(monthly, units, method)

    m = st.columns(4)
    m[0].metric("Actual to date", vt.compact(ak.sum().sum()), help=tip("Actual to date"))
    m[1].metric("Variance to date", vt.signed(var_total), help=tip("Variance"))
    if forecast:
        t = forecast["total"]
        m[2].metric("Year-end forecast", vt.compact(t.forecast_year), help=tip("Year-end forecast"))
        m[3].metric("Expected variance at year end", vt.signed(t.variance_year), help=tip("Expected variance at year end"))

    charts = {}
    if forecast:
        t = forecast["total"]
        charts["Year-end forecast with uncertainty"] = lambda: vt.forecast_fan(
            forecast["path"], f"The forecast gives {vt.signed(t.variance_year)} vs budget at year end",
            f"Accumulated · {fc.METHODS[forecast['method']].lower()} · band = indicative 50% and 80% interval"
            if pd.notna(t.margin) else "Accumulated · too few months to estimate uncertainty")
    charts["Accumulated vs budget"] = lambda: vt.cumulative_vs_budget(
        b.columns, bt.cumsum(), at.cumsum(), f"{vt.compact(abs(var_total))} in {word} to date", f"Accumulated, {period}")
    def band():
        fig = ft.surplus_deficit_lines(
            range(len(known)), at[known], bt[known], "Actual", "Budget",
            f"{int((at[known] > bt[known]).sum())} of {len(known)} months over budget",
            f"Amount per month, {period} · red = overspend, green = underspend", positive_is_good=False)
        vt._months(fig.axes[0], known)
        vt._money(fig.axes[0])
        return fig

    if len(known) > 1:
        charts["When did we go over budget?"] = band
    charts["Actual vs budget per month"] = lambda: vt.bar_in_bar(
        b.columns, bt, at, f"Actual vs budget, {period}", "Grey = budget · blue = actual · red = over budget")
    charts["Variance per month"] = lambda: vt.variance_columns(
        known, at[known] - bt[known], f"Largest variance in {vt.MONTHS[(at[known] - bt[known]).abs().idxmax().month - 1]}",
        "Actual − budget per month · red = overspend")
    var_unit = (ak - bk).sum(axis=1)
    charts["Variance per unit"] = lambda: vt.connected_dots(
        bk.sum(axis=1)[order], ak.sum(axis=1)[order], f"{unit} {var_unit.idxmax()} has the largest overspend"
        if var_unit.max() > 0 else "No units have an overspend", f"Grey = budget · coloured = actual, {period}")
    if len(known) > 1:
        half = len(known) // 2
        charts["Who changed most?"] = lambda: vt.slope_graph(
            ak[known[:half]].mean(axis=1)[order], ak[known[-half:]].mean(axis=1)[order],
            f"First {half} mo.", f"Last {half} mo.", "Largest changes in spending",
            "Mean per month · red = increase, green = decrease")
        charts["Ranking by overspend"] = lambda: vt.bump_chart(
            (ak - bk).cumsum(axis=1).loc[order], f"{unit} with the largest accumulated overspend", "1 = highest variance year to date")
        charts["Overview per unit"] = lambda: vt.sparkline_table(
            ak.loc[order], bk.loc[order], f"Development per {unit.lower()}", f"{period} · sorted by variance")
        charts["The same chart per unit"] = lambda: vt.small_multiples(
            ak.loc[order], bk.loc[order], f"Actual vs budget per {unit.lower()}", "Dashed = budget · shared scale")

    days = infer.parse_dates(df[date])
    if not cumulative and days.nunique() > 40:      # calendar and weekday pattern need daily data
        daily = (df[actual] - df[budget]).groupby(days, observed=True).sum()
        charts["Calendar: variance per day"] = lambda: vt.calendar_heatmap(
            daily, f"Highest overspend {daily.idxmax():%d %b %Y}", "Actual − budget per day · red = overspend, blue = underspend")
        spend = df[actual].groupby(days, observed=True).sum()
        charts["Weekday pattern"] = lambda: vt.cycle_plot(
            spend, "Actual per weekday", "Line = development over time · black bar = mean for the day")

    choice = st.selectbox("Diagram", list(charts), key="bud_chart", help=tip("bud"))
    st.pyplot(charts[choice]())
    if len(b) > MAX_UNITS:
        st.caption(f"Charts per unit show the {MAX_UNITS} largest of {len(b)}.")

    if not forecast:
        st.info("A year-end forecast needs months with a budget where the actual is not ready yet.")
        return
    left, right = st.columns([3, 2])
    left.write("#### Forecast per unit")
    names = {"budget_year": "Annual budget", "actual_ytd": "Actual to date", "forecast_year": "Forecast",
             "variance_year": "Expected variance"}
    s = forecast["summary"].assign(unit=lambda d: d.unit.str.split(" · ").str[0]).groupby("unit", observed=True)[list(names)].sum()
    left.dataframe(s.sort_values("variance_year", ascending=False).rename(columns=names).style.format("{:,.0f}"),
                   width="stretch")
    right.write("#### Test of the methods")
    right.dataframe(forecast["backtest"][["description", "error_pct", "origins"]].rename(columns={
        "description": "Method", "error_pct": "Error in %", "origins": "Number of tests"}).style.format({"Error in %": "{:.2f}"}),
        width="stretch", hide_index=True)
    right.caption("The methods were tried on earlier months this year. Few months give an uncertain answer, and season is not included.")
    if not demo.on() and st.button("Save the forecast in the log", key="btn_save_forecast", help=tip("btn_save_forecast")):
        reg = Registry()
        with reg.run("forecast", input_name=Path(path).name, input_hash=sha256_file(path)) as run:
            reg.save_forecast(run["run_id"], forecast["rows"])
            run.update(row_count=len(df), message=forecast["method"])
        st.success(f"Saved as run {run['run_id']}.")
