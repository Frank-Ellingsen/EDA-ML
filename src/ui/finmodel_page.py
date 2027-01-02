"""Financial modeling: build a three-statement model, practise its parts, read a company's statements, and review a workbook."""
import os
import re

import pandas as pd
import streamlit as st

from src import finmodel as fm
from src import finmodel_excel as fx
from src import finmodel_read as fr
from src import finmodel_store as store
from src import viz_finmodel as vf
from src import viz_optimize as vo
from src.glossary import tip
from src.ui import finmodel_learn
from src.ui.cache import cache_data
from src.ui.keep import keep, restore
from src.ui.lazy_tabs import lazy_tabs
from src.ui.optimize_page import _number, _set, _table

BUILD, BLOCKS, READ, REVIEW, HOW = "🏗️ Three statements", "🧱 Building blocks", "🔎 Read a company", "🧪 Review a workbook", "🎓 How it works"
OVERVIEW, STATEMENTS, BALANCES, WHAT_IF, CHECKS, KEEP = "Overview", "Statements", "Balances", "What-if", "Checks", "Save and export"
UNITS, GROWTH = "Price × volume", "Last year's sales and growth"
WORKBOOK, SAVED = "Assumptions in a workbook", "Saved: "
SIGNS = {"good": ":material/check_circle:", "bad": ":material/warning:", "plain": ":material/arrow_right:"}
# number on the page -> (the field, how many times larger it is on the page)
SCALARS = {"fm_b_unit": ("unit_cost", 1), "fm_b_dso": ("receivable_days", 1), "fm_b_dio": ("inventory_days", 1), "fm_b_dpo": ("payable_days", 1), "fm_b_life": ("life", 1), "fm_b_interest": ("interest", 100), "fm_b_tax": ("tax", 100), "fm_b_o_cash": ("open_cash", 1),
           "fm_b_o_receivables": ("open_receivables", 1), "fm_b_o_inventory": ("open_inventory", 1), "fm_b_o_assets": ("open_assets", 1), "fm_b_o_life": ("open_life", 1), "fm_b_o_payables": ("open_payables", 1), "fm_b_o_loan": ("open_loan", 1)}
KEPT = (*SCALARS, "fm_b_years", "fm_b_start", "fm_b_rises", "fm_b_how", "fm_b_last", "fm_b_share", "fm_b_case")


# ---- Calculations that are kept --------------------------------------------------------
@cache_data(show_spinner=False, max_entries=64)
def _run(x: fm.Inputs) -> pd.DataFrame:
    return fm.run(x)


@cache_data(show_spinner="Moving each number lower and higher …", max_entries=12)
def _weighed(x: fm.Inputs, output: str, share: float) -> pd.DataFrame:
    return fm.weigh(x, output, share)


@cache_data(show_spinner="Finding where it turns …", max_entries=12)
def _turns(x: fm.Inputs, output: str) -> dict:
    return {n: fm.break_even(x, output, n) for n in fm.used(x)}


@cache_data(show_spinner="Writing the workbook …", max_entries=4)
def _excel(x: fm.Inputs, title: str) -> bytes:
    return fx.excel(x, title)


@cache_data(show_spinner="Reading the workbook …", max_entries=6)
def _assumed(path: str, changed: float) -> fr.Found:
    return fr.assumptions(path)


@cache_data(show_spinner="Reading the statements …", max_entries=6)
def _statements(path: str, changed: float) -> dict:
    return fr.statements(path)


@cache_data(show_spinner="Reading every formula …", max_entries=6)
def _reviewed(path: str, changed: float):
    from src.finmodel_review import review
    return review(path)


def _show(fig, key: str) -> None:
    st.plotly_chart(fig, theme=None, key=f"fm_fig_{key}", config=vo.CONFIG)


def money(v: float) -> str:
    return "–" if pd.isna(v) else f"{v:,.0f}" if abs(v) >= 100 or float(v).is_integer() else f"{v:,.2f}"


def _plain(t: pd.DataFrame, bold: list = ()) -> None:
    """A table of amounts where the sums stand out."""
    style = t.style.format(lambda v: money(v) if isinstance(v, (int, float)) else v).apply(lambda r: ["font-weight: 700; background-color: rgba(127,127,127,.12)" if r.name in bold else ""] * len(r), axis=1)
    st.dataframe(style, width="stretch", height="content")


# ---- Choosing a workbook -----------------------------------------------------------------
def workbook(key: str, path: str) -> tuple | None:
    """(path, when it was changed) of a workbook in data/ or one that is uploaded here. Starts with the open file when that is a workbook."""
    found = []
    for folder in ("data", os.path.join("data", "uploads")):
        try:
            found += [os.path.join(folder, f) for f in sorted(os.listdir(folder), key=str.casefold) if f.lower().endswith((".xlsx", ".xlsm")) and not f.startswith("~$")]
        except OSError:
            pass
    a, b = st.columns([3, 2])
    start = next((i for i, f in enumerate(found) if path and os.path.abspath(f) == os.path.abspath(path)), None)
    chosen = a.selectbox("Workbook", found, index=start, format_func=os.path.basename, placeholder="Choose a workbook" if found else "No workbooks in the data folder", key=f"{key}_file", help=tip("fm_file"))
    sent = b.file_uploader("Or upload one", type=["xlsx", "xlsm"], key=f"up_{key}", help=tip("fm_upload"))
    if sent is not None:
        folder = os.path.join("data", "uploads", "models")
        os.makedirs(folder, exist_ok=True)
        chosen = os.path.join(folder, re.sub(r"[^\w .()+-]", "_", os.path.basename(sent.name)))
        content = sent.getvalue()
        if not os.path.exists(chosen) or open(chosen, "rb").read() != content:
            with open(chosen, "wb") as f:
                f.write(content)
    return (chosen, os.path.getmtime(chosen)) if chosen and os.path.exists(chosen) else None


def _read(make, *source):
    """The result, or None with the reason on the page."""
    try:
        return make(*source)
    except Exception as e:             # a broken or protected file can fail in many ways inside openpyxl
        st.warning(f"The workbook could not be read: {e}. Open it in Excel, save it as .xlsx without a password, and try again.")
        return None


# ---- The assumptions -----------------------------------------------------------------------
def _sales(x: fm.Inputs) -> pd.DataFrame:
    return pd.DataFrame({"Year": [f"Year {i + 1}" for i in range(x.years)], "Price": list(x.price), "Volume": list(x.volume), "Cost growth (%)": (x.yearly("inflation") * 100).round(6)}).astype({c: float for c in ("Price", "Volume", "Cost growth (%)")})


def _growth(n: int) -> pd.DataFrame:
    return pd.DataFrame({"Year": [f"Year {i + 1}" for i in range(n)], "Growth (%)": 10.0, "Cost growth (%)": 3.0})


MONEY = {"Investments": "capex", "From owners": "equity", "New loan": "loan", "Loan repaid": "repaid", "Dividends": "dividends"}


def _money_table(x: fm.Inputs) -> pd.DataFrame:
    return pd.DataFrame({"Year": [f"Year {i + 1}" for i in range(x.years)], **{label: x.yearly(k) for label, k in MONEY.items()}})


def _season(x: fm.Inputs) -> pd.DataFrame:
    return pd.DataFrame([[round(v * 100, 6) for v in x.season]], columns=fm.MONTHS)


def fill(x: fm.Inputs) -> None:
    """Puts a model into the fields on the page."""
    s = st.session_state
    for key, (name, times) in SCALARS.items():
        s[key] = round(float(getattr(x, name)) * times, 6)
    s["fm_b_years"], s["fm_b_start"], s["fm_b_rises"], s["fm_b_how"] = x.years, pd.Timestamp(x.start).date(), x.unit_cost_rises, UNITS
    for key, t in (("fm_sales", _sales(x)), ("fm_growth", _growth(x.years)), ("fm_money", _money_table(x)), ("fm_season", _season(x)), ("fm_fixed", pd.DataFrame({"Cost": [n for n, _ in x.fixed], "Per year": [float(v) for _, v in x.fixed]}).astype({"Cost": object, "Per year": float}))):
        _set(key, t)


def _start() -> None:
    name = st.session_state["fm_b_case"]
    try:
        if name in fm.STARTS:
            fill(fm.STARTS[name])
        elif name.startswith(SAVED):
            fill(store.load(name[len(SAVED):]))
    except ValueError as e:
        st.session_state["fm_said"] = str(e)


def _length() -> None:
    """More or fewer years: the new ones are like the last, without new money."""
    n = st.session_state["fm_b_years"]
    for key in ("fm_sales", "fm_growth", "fm_money"):
        t = st.session_state.get(f"opt_now_{key}", st.session_state[f"opt_base_{key}"]).reset_index(drop=True)
        new = t.iloc[[-1]].copy()
        if key == "fm_money":
            new.iloc[:, 1:] = 0.0
        t = pd.concat([t.iloc[:n], *[new] * max(0, n - len(t))], ignore_index=True)
        t["Year"] = [f"Year {i + 1}" for i in range(n)]
        _set(key, t)


def _from_workbook(path: str) -> None:
    source = workbook("fm_b", path)
    if not source:
        st.caption("Choose a workbook where the assumptions are typed in, with a text in the same row. Cells with formulas are results, so they are not read.")
        return
    found = _read(_assumed, *source)
    if found is None:
        return
    if found.inputs is None:
        st.info(f"No model could be made: {' and '.join(found.missing).lower()} is not found as typed numbers in the workbook. They must have a text in the same row, such as “Sales price” and “Sales volume”.")
    else:
        st.success(f"{len(found.where)} numbers found. Check the list, and put them into the fields below.")
        st.button("Use these numbers", key="btn_fm_use", type="primary", on_click=fill, args=(found.inputs,), help=tip("btn_fm_use"))
        if found.missing:
            st.caption(f"Not found, so the usual start value is used: {', '.join(found.missing).lower()}.")
    with st.expander("What was found, and where", expanded=found.inputs is not None and "fm_sales_seen" not in st.session_state):
        st.dataframe(found.where.assign(Value=found.where.Value.map(lambda v: v if isinstance(v, str) else f"{v:,.4g}" if abs(v) < 1000 else f"{v:,.0f}")), hide_index=True, width="stretch")
        if found.left:
            st.caption("Numbers that were not used: " + "; ".join(found.left[:15]) + (" …" if len(found.left) > 15 else ""))


def _typed() -> fm.Inputs:
    """Draws the fields and returns the model."""
    s = st.session_state
    zero = {"min_value": 0.0, "format": "localized"}
    with st.container(border=True):
        st.markdown(":material/calendar_month: **Time and sales**", help=tip("fm_time"))
        a, b, c = st.columns([1, 1, 3])
        begin = a.date_input("First month", key="fm_b_start", format="YYYY-MM-DD", help=tip("fm_start"))
        b.number_input("Years", 1, 15, key="fm_b_years", on_change=_length, help=tip("fm_years"))
        how = c.radio("How do you know the sales?", [UNITS, GROWTH], horizontal=True, key="fm_b_how", help=tip("fm_how"))
        rising = {"Cost growth (%)": _number("Cost growth (%)", "How much the costs go up this year, before changes in volume."), "Year": st.column_config.TextColumn("Year", disabled=True, help="Counted from the first month.")}
        if how == UNITS:
            left, right = st.columns([3, 2])
            with left:
                t = _table("fm_sales", s["opt_base_fm_sales"], rising | {"Price": _number("Price", "What you get for one unit, without VAT.", **zero), "Volume": _number("Volume", "Units sold in the whole year.", **zero)}, "fixed")
            unit = right.number_input("Cost per unit", 0.0, None, key="fm_b_unit", format="%g", help=tip("fm_unit"))
            rises = right.checkbox("It follows the cost growth", key="fm_b_rises", help=tip("fm_rises"))
            price, volume = tuple(t.Price), tuple(t.Volume)
        else:
            left, right = st.columns([3, 2])
            with left:
                t = _table("fm_growth", s["opt_base_fm_growth"], rising | {"Growth (%)": _number("Growth (%)", "How much the sales go up or down from the year before.")}, "fixed")
            last = right.number_input("Sales last year", 0.0, None, key="fm_b_last", format="%g", help=tip("fm_last"))
            unit = right.number_input("Cost of goods, % of sales", 0.0, 100.0, key="fm_b_share", format="%g", help=tip("fm_share")) / 100
            rises, volume = False, fm.from_growth(last, tuple(t["Growth (%)"] / 100))
            price = (1.0,) * len(volume)
        with st.expander("Busy and quiet months"):
            st.caption("The share of the year's sales in each month, in percent. They must add up to 100.")
            season = _table("fm_season", s["opt_base_fm_season"], {m: _number(m, "Percent of the year's sales.", min_value=0.0) for m in fm.MONTHS}, "fixed").iloc[0]
            total = float(season.sum())
            x, y = st.columns([1, 3], vertical_alignment="center")
            x.button("Same every month", key="btn_fm_even", on_click=_set, args=("fm_season", pd.DataFrame([[round(100 / 12, 6)] * 12], columns=fm.MONTHS)), help=tip("btn_fm_even"))
            y.caption(f"Sum: {total:.4g}%" + ("" if abs(total - 100) < 0.01 else ". The shares are scaled so that they add up to 100%."))
            season = tuple(season / total) if total > 0 else (0.0,) * 12
    left, right = st.columns([2, 5])
    with left.container(border=True):
        st.markdown(":material/receipt_long: **Fixed costs**", help=tip("fm_fixed"))
        fixed = _table("fm_fixed", s["opt_base_fm_fixed"], {"Cost": st.column_config.TextColumn("Cost", help="A name, such as rent."), "Per year": _number("Per year", "The cost of the first year, before cost growth.", **zero)}).dropna(how="all")
    with right.container(border=True):
        st.markdown(":material/account_balance: **Investments and money**", help=tip("fm_money"))
        told = {"Investments": "Equipment you buy in the first month of the year.", "From owners": "Paid in during the first month of the year.", "New loan": "Paid out in the first month of the year.", "Loan repaid": "Paid back in the last month of the year.", "Dividends": "Paid to the owners in the last month of the year."}
        flows = _table("fm_money", s["opt_base_fm_money"], {"Year": st.column_config.TextColumn("Year", disabled=True, width=56, help="Counted from the first month."), **{k: _number(k, v, width=w, **zero) for (k, v), w in zip(told.items(), (112, 118, 98, 112, 98))}}, "fixed")
    with st.container(border=True):
        st.markdown(":material/schedule: **Days, years, interest and tax**", help=tip("fm_days"))
        c = [*st.columns(3), *st.columns(3)]
        for box, key, label, low, high in zip(c, ("fm_b_dso", "fm_b_dio", "fm_b_dpo", "fm_b_life", "fm_b_interest", "fm_b_tax"), ("Days until customers pay", "Days in stock", "Days until you pay suppliers", "Years equipment lasts", "Interest per year (%)", "Tax on profit (%)"), (0.0, 0.0, 0.0, 0.1, 0.0, 0.0), (730.0, 730.0, 730.0, 50.0, 100.0, 99.0)):
            box.number_input(label, low, high, key=key, format="%g", help=tip(key))
        with st.expander("The business already exists: what it has at the start"):
            c = st.columns(4)
            for i, (key, label) in enumerate((("fm_b_o_cash", "Cash"), ("fm_b_o_receivables", "Owed by customers"), ("fm_b_o_inventory", "Stock"), ("fm_b_o_assets", "Equipment"), ("fm_b_o_life", "Years it has left"), ("fm_b_o_payables", "Owed to suppliers"), ("fm_b_o_loan", "Loans"))):
                c[i % 4].number_input(label, None if key == "fm_b_o_cash" else 0.1 if key == "fm_b_o_life" else 0.0, None, key=key, format="%g", help=tip(key))
    values = {name: s[key] / times for key, (name, times) in SCALARS.items()} | {"unit_cost": unit}
    return fm.Inputs(price=price, volume=volume, inflation=tuple(t["Cost growth (%)"].fillna(0) / 100), fixed=tuple((str(r.Cost) if pd.notna(r.Cost) else "Cost", float(v) if pd.notna(v := r[2]) else 0.0) for r in fixed.itertuples()), season=season,
                     start=str(begin), unit_cost_rises=rises, **{k: tuple(flows[label].fillna(0)) for label, k in MONEY.items()}, **values)


# ---- Three statements ------------------------------------------------------------------------
def current() -> fm.Inputs:
    """The model that was last built, for the other tabs."""
    return st.session_state.get("fm_last_model", next(iter(fm.STARTS.values())))


def _build(path: str) -> None:
    s = st.session_state
    restore("fm", KEPT, "fm", {"fm_b_last": 2_000_000.0, "fm_b_share": 40.0})
    if "opt_base_fm_sales" not in s:
        fill(next(iter(fm.STARTS.values())))
    options = [*fm.STARTS, WORKBOOK, *(SAVED + n for n in store.names())]
    if s.get("fm_b_case") not in options:
        s["fm_b_case"] = options[0]
    st.selectbox("Start from", options, key="fm_b_case", on_change=_start, help=tip("fm_case"))
    if said := s.pop("fm_said", None):
        st.info(said)
    if s["fm_b_case"] == WORKBOOK:
        _from_workbook(path)
    with st.expander("**Assumptions**", expanded=True, icon=":material/tune:"):
        x = _typed()
    keep("fm", KEPT, "fm")
    try:
        t = _run(x)
    except ValueError as e:
        st.warning(str(e))
        return
    s["fm_last_model"] = x
    a, tests = fm.annual(t), fm.checks(x, t)
    holds = bool(tests.OK[tests.Kind == "Must hold"].all())
    c = st.columns(4)
    c[0].metric(f"Sales in {a.label.iloc[-1]}", money(a.revenue.iloc[-1]), f"{a.revenue.iloc[-1] / a.revenue.iloc[0] - 1:+.0%} since {a.label.iloc[0]}" if len(a) > 1 and a.revenue.iloc[0] else None, delta_color="off", help=tip("fm_m_sales"))
    c[1].metric(f"Profit after tax in {a.label.iloc[-1]}", money(a.net.iloc[-1]), help=tip("fm_m_profit"))
    c[2].metric("Lowest cash", money(t.cash.min()), t.end[t.cash.idxmin()].strftime("%b %Y"), delta_color="off", delta_arrow="off", help=tip("fm_m_low"))
    c[3].metric("The statements hang together", "Yes" if holds else "No", help=tip("fm_m_checks"))
    report = st.segmented_control("Report", [OVERVIEW, STATEMENTS, BALANCES, WHAT_IF, CHECKS, KEEP], default=OVERVIEW, required=True, key="fm_b_report", help=tip("fm_report"))
    {OVERVIEW: lambda: _overview(x, t, a), STATEMENTS: lambda: _three(t), BALANCES: lambda: _balances(t), WHAT_IF: lambda: _what_if(x, t), CHECKS: lambda: _checks(tests), KEEP: lambda: _keep(x)}[report]()


def _overview(x: fm.Inputs, t: pd.DataFrame, a: pd.DataFrame) -> None:
    for kind, text in fm.words(x, t):
        st.markdown(f"{SIGNS[kind]} {text}")
    left, right = st.columns(2)
    with left:
        _show(vf.columns(a.label.tolist(), {"Sales": a.revenue, "EBITDA": a.ebitda, "Profit after tax": a.net}, "From sales to profit", "Each year"), "profit")
    with right:
        low = t.cash.min()
        _show(vf.cash(t.end, t.cash, "The cash runs out" if low < 0 else "The cash lasts", "At the end of each month"), "cash")
    which = st.select_slider("Why is the change in cash not the same as the profit?", a.label.tolist(), key="fm_b_bridge", help=tip("fm_bridge")) if len(a) > 1 else a.label.iloc[0]
    r = a[a.label == which].iloc[0]
    parts = [k for k in ("cf_dep", "cf_receivables", "cf_inventory", "cf_payables", "cfi", "cf_equity", "cf_loan", "cf_dividends") if abs(r[k]) > 0.5]
    lines = [fm.LINES[k] for k in parts]
    _show(vf.steps(["Profit after tax", *(x.label for x in lines), "Change in cash"], [r.net, *(r[k] for k in parts), r.change], {0, len(parts) + 1}, f"From profit to cash in {which}", "Blue: profit and change in cash · green: gives cash · grey: takes cash",
                   [f"{r.net:,.0f}", *(f"{r[x.key]:+,.0f}<br>{x.how}" for x in lines), f"{r.change:+,.0f}"]), "bridge")


def _three(t: pd.DataFrame) -> None:
    a, b, c = st.columns([3, 1, 1], vertical_alignment="bottom")
    which = a.radio("Statement", list(fm.STATEMENTS), horizontal=True, key="fm_b_which", help=tip("fm_which"))
    by_month = b.toggle("Month by month", key="fm_b_month", help=tip("fm_month"))
    explain = c.toggle("Show how", key="fm_b_explain", help=tip("fm_explain"))
    table = fm.statement(t, which, by_month)
    if explain:
        table.insert(0, "How", [x.how for x in fm.STATEMENTS[which]])
    _plain(table, [x.label for x in fm.STATEMENTS[which] if x.total])
    st.caption({fm.INCOME: "What was earned and used in the period, whether it is paid or not. Costs are negative.", fm.CASH: "Money in and out. It ends in the change in cash, which goes to the balance sheet.",
                fm.BALANCE: "What the business owns and who paid for it, at the end of the period. The profit goes into retained earnings, and the change in cash into cash."}[which])


def _balances(t: pd.DataFrame) -> None:
    a, b = st.columns([4, 1], vertical_alignment="bottom")
    which = a.radio("Balance", list(fm.BALANCES), horizontal=True, key="fm_b_balance", help=tip("fm_balance"))
    table = fm.balance(t, which, b.toggle("Month by month", key="fm_b_balance_month", help=tip("fm_month")))
    flows = {n: table.loc[n] for n in table.index[1:-1]}
    _show(vf.columns(list(table.columns), flows, f"{which}: what comes in and goes out", "Columns: in the period · line: what is left at the end", ("At the end", table.loc["At the end"])), "balance")
    _plain(table, ["At the end"])
    st.caption("What there is at the end is what there is at the start of the next period. Nearly every financial model is built from rows like these.")


def _what_if(x: fm.Inputs, t: pd.DataFrame) -> None:
    st.markdown("**Pull a number, and see what happens**", help=tip("fm_pull"))
    drivers, c = fm.used(x), st.columns(4)
    by = {n: c[i % 4].slider(n, -50, 50, 0, 5, format="%+d%%", key=f"fm_b_pull_{i}_{n}", help=tip("fm_pull_one")) / 100 for i, n in enumerate(drivers)}
    if any(by.values()):
        new = _run(fm.moved(x, by))
        c = st.columns(3)
        for box, label, f in zip(c, ("Profit after tax, all years", "Lowest cash", "Cash at the end"), (lambda d: d.net.sum(), lambda d: d.cash.min(), lambda d: d.cash.iloc[-1])):
            box.metric(label, money(f(new)), f"{f(new) - f(t):+,.0f}", help=tip("fm_pulled"))
        _show(vo.lines(t.end, {"Cash with your changes": new.cash, "Cash as it is": t.cash}, "The cash follows" if new.cash.min() >= 0 else "The cash runs out with these changes", "At the end of each month").add_hline(y=0, line=dict(color=vo.INK, width=1)), "pull")
    st.divider()
    a, b = st.columns([2, 1])
    output = a.selectbox("Which result matters to you?", list(fm.outputs(x)), key="fm_b_output", help=tip("fm_output"))
    share = b.slider("Move each number by", 5, 50, 10, 5, format="%d%%", key="fm_b_share_of", help=tip("fm_share_of")) / 100
    left, right = st.columns([3, 2])
    with left:
        _show(vo.tornado(_weighed(x, output, share), share, output), "tornado")
    with right:
        st.markdown(f"**How much can each change before this is 0?**  \n:small[{output}]", help=tip("fm_turn"))
        now = fm.outputs(x)[output](t)
        rows = [(n, "No change is enough" if v is None else f"{v:+.1%}") for n, v in _turns(x, output).items()]
        st.dataframe(pd.DataFrame(rows, columns=["Number", "Change"]), hide_index=True, width="stretch")
        st.caption(f"It is {money(now)} now. One number is moved at a time, in every year.")
    st.divider()
    st.markdown("**Scenarios**", help=tip("fm_scenarios"))
    first = pd.DataFrame({"Scenario": ["Slow start", "Costs rise", "Costs rise", "Good years"], "Number": ["Volume", "Cost per unit", "Fixed costs", "Volume"], "Change (%)": [-20.0, 10.0, 10.0, 15.0]})
    table = _table("fm_scenarios", first, {"Scenario": st.column_config.TextColumn("Scenario", help="Use the same name on several rows to change several numbers."), "Number": st.column_config.SelectboxColumn("Number", options=list(fm.DRIVERS), help="What changes, in every year."), "Change (%)": _number("Change (%)", "-20 is a fifth less.", min_value=-100.0)})
    scenarios = {}
    for r in table.dropna().to_dict("records"):
        scenarios.setdefault(str(r["Scenario"]), {})[r["Number"]] = r["Change (%)"] / 100
    try:
        found = fm.compare(x, scenarios)
    except ValueError as e:
        st.info(str(e))
        return
    found["More cost (+) or less (−)"] = found.Costs - found.Costs.iloc[0]
    found["Change in profit"] = found["Profit after tax"] - found["Profit after tax"].iloc[0]
    st.dataframe(found.style.format({c: "{:,.0f}" if "hange" not in c and "cost" not in c else "{:+,.0f}" for c in found.columns[1:]}), hide_index=True, width="stretch")
    st.caption("All years together. Costs are shown as positive amounts here, so a positive difference means that more is spent.")


def _checks(tests: pd.DataFrame) -> None:
    for r in tests.to_dict("records"):
        st.markdown(f"{SIGNS['good' if r['OK'] else 'bad']} {r['Check']}" + ("" if r["OK"] else f". Off by {money(r['Off by'])}") + (f" :gray[· {r['Kind'].lower()}]" if r["Kind"] != "Must hold" else ""))
    st.caption("The first five are about the arithmetic, and must hold in any model. The last two are about the business: the model can be right and the plan still be a bad one.")


def _save(name: str, x: fm.Inputs) -> None:
    try:
        store.save(name, x)
        st.session_state["fm_b_case"], st.session_state["fm_said"] = SAVED + name.strip(), f"Saved as {name.strip()}. Find it again under Start from."
    except ValueError as e:
        st.session_state["fm_said"] = str(e)


def _remove(name: str) -> None:
    store.remove(name)
    st.session_state["fm_said"] = f"{name} is deleted. The numbers are still in the fields."


def _keep(x: fm.Inputs) -> None:
    left, right = st.columns(2)
    case = st.session_state["fm_b_case"]
    saved = case[len(SAVED):] if case.startswith(SAVED) else ""
    with left.container(border=True):
        st.markdown(":material/save: **Save in the app**")
        name = st.text_input("Name", saved or (case if case in fm.STARTS else "My model"), key=f"fm_b_name_{case}", help=tip("fm_name"))
        a, b = st.columns(2)
        a.button("Save", key="btn_fm_save", type="primary", on_click=_save, args=(name, x), width="stretch", help=tip("btn_fm_save"))
        b.button("Delete", key="btn_fm_delete", disabled=not saved, on_click=_remove, args=(saved,), width="stretch", help=tip("btn_fm_delete"))
    with right.container(border=True):
        st.markdown(":material/table_view: **Excel with live formulas**")
        st.caption("Inputs, the model month by month, the years and the checks on separate sheets. Change a yellow cell, and everything follows.")
        st.download_button("Download the workbook", _excel(x, name or "Financial model"), f"{re.sub(r'[^A-Za-z0-9_-]+', '_', name or 'model')}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="btn_fm_excel", type="primary", help=tip("btn_fm_excel"))


# ---- Read a company ----------------------------------------------------------------------------
def _company(path: str) -> None:
    mine, other = "The model in the first tab", "A workbook with statements"
    source = st.radio("Which numbers?", [mine, other], horizontal=True, key="fm_r_source", help=tip("fm_r_source"))
    if source == mine:
        t, name = fr.from_model(_run(current())), "model"
    else:
        chosen = workbook("fm_r", path)
        if not chosen:
            st.caption("Choose a workbook with an income statement, a balance sheet or a cash flow statement: a text in each row, and a column for each year or month.")
            return
        sheets = _read(_statements, *chosen)
        if not sheets:
            if sheets is not None:
                st.info("No statements were found. There must be a row with at least two years or months next to each other, and texts such as “Total assets” and “Net income” to the left.")
            return
        sheet = st.selectbox("Sheet", list(sheets), key=f"fm_r_sheet_{os.path.basename(chosen[0])}", help=tip("fm_r_sheet"))
        t, name = sheets[sheet], f"{os.path.basename(chosen[0])}_{sheet}"
    guess = fr.guess(t)
    with st.expander(f"Which row is what? {sum(v is not None for v in guess.values())} of {len(guess)} found", icon=":material/rule:"):
        c, rows = st.columns(3), list(t.index)
        picked = {k: c[i % 3].selectbox(k, rows, index=rows.index(v) if v is not None else None, placeholder="Not in the statements", key=f"fm_r_row_{name}_{k}", help=tip("fm_r_row")) for i, (k, v) in enumerate(guess.items())}
    off = fr.off_balance(t)
    if off is not None and len(off):
        if off.abs().max() > max(1.0, 1e-5 * t.abs().max().max()):
            st.warning(f"The balance sheet does not balance. In {off.abs().idxmax()} total assets are {off[off.abs().idxmax()]:+,.0f} against debt and equity. Find out why before you use the ratios. “Review a workbook” can help.")
        else:
            st.markdown(f"{SIGNS['good']} The balance sheet balances in every period.")
    got = fr.ratios(t, picked).dropna(how="all")
    sales = t.loc[picked["Sales"]].dropna() if picked["Sales"] else pd.Series(dtype=float)
    profit = t.loc[picked["Profit after tax"]].dropna() if picked["Profit after tax"] else pd.Series(dtype=float)
    if len(sales) > 1:
        left, right = st.columns(2)
        with left:
            _show(vf.columns(list(sales.index), {"Sales": sales, **({"Profit after tax": profit.reindex(sales.index)} if len(profit) else {})}, _moved("Sales", sales), "In the unit of the workbook"), "company")
        with right:
            grow = pd.DataFrame({n: v.pct_change(fill_method=None).where(v.shift() > 0) for n, v in {"Sales": sales, "Profit after tax": profit}.items() if len(v)}).iloc[1:]
            _show(vf.columns(list(grow.index), {c: grow[c] for c in grow}, "Growth from the period before", "Empty when the period before was not above zero", percent=True), "growth")
    if got.empty:
        st.info("No ratios can be calculated yet. Choose the rows above.")
        return
    st.markdown("**Ratios**", help=tip("fm_r_ratios"))
    shown = got.apply(lambda r: r.map(lambda v: "–" if pd.isna(v) else f"{v:.1%}" if fr.RATIOS[r.name][3] == "%" else f"{v:.2f}"), axis=1)
    shown = shown if got.shape[1] <= 12 else shown.iloc[:, -12:]
    shown["How to read it"] = [fr.RATIOS[n][2] for n in shown.index]
    st.dataframe(shown, width="stretch", height="content")
    if any(len(str(c)) > 4 and "/" not in str(c) for c in t.columns):
        st.caption("The columns are months, so the margins and returns are for one month and not for a year." + (" The last twelve are shown." if got.shape[1] > 12 else ""))
    which = st.selectbox("See one of them over time", list(got.index), key="fm_r_ratio", help=tip("fm_r_ratio"))
    row = got.loc[which].dropna()
    top, bottom, text, unit, more = fr.RATIOS[which]
    _show(vf.columns(list(row.index), {which: row}, _better(which, row, more), f"{top} ÷ {bottom.lower()}", percent=unit == "%") if unit == "%" else vo.bars(row, _better(which, row, more), f"{top} ÷ {bottom.lower()}"), "ratio")


def _moved(name: str, v: pd.Series) -> str:
    return f"{name} went from {money(v.iloc[0])} to {money(v.iloc[-1])}"


def _better(name: str, v: pd.Series, more: bool) -> str:
    if len(v) < 2 or abs(v.iloc[-1] - v.iloc[0]) < 0.005:
        return f"{name} is about the same"
    return f"{name} is {'stronger' if (v.iloc[-1] > v.iloc[0]) == more else 'weaker'} than in {v.index[0]}"


# ---- Review a workbook ---------------------------------------------------------------------------
def _review(path: str) -> None:
    from src.finmodel_review import HIGH, KINDS, LOW, MEDIUM
    chosen = workbook("fm_v", path)
    if not chosen:
        st.caption("Choose a workbook with formulas. Every formula is compared with the others in its row, and the file is not changed.")
        return
    r = _read(_reviewed, *chosen)
    if r is None:
        return
    f = r.findings
    c = st.columns(4)
    for box, level in zip(c, (HIGH, MEDIUM, LOW)):
        box.metric(f"{level} seriousness", int((f.Seriousness == level).sum()), help=tip(f"fm_v_{level.lower()}"))
    c[3].metric("Formulas", f"{int(r.sheets.Formulas.sum()):,}", f"{int(r.sheets['Different formulas'].sum()):,} different", delta_color="off", delta_arrow="off", help=tip("fm_v_formulas"))
    if not r.sheets.Formulas.sum():
        st.info("The workbook has no formulas, so there is no model to review.")
    elif f.empty:
        st.success("Nothing was found. That does not prove that the model is right: the review reads the formulas, not whether the assumptions make sense.")
    for kind, rows in f.groupby("Finding", sort=False):
        level, why = KINDS[kind]
        with st.expander(f"**{kind}** · {len(rows)} · {level.lower()}", expanded=level == HIGH, icon=":material/error:" if level == HIGH else ":material/info:"):
            st.caption(why)
            st.dataframe(rows.drop(columns=["Seriousness", "Finding"]), hide_index=True, width="stretch")
    if len(f):
        st.download_button("Download the findings", f.to_csv(index=False, sep=";").encode("utf-8-sig"), "review.csv", "text/csv", key="btn_fm_findings", help=tip("btn_fm_findings"))
    with st.expander("What is on each sheet"):
        st.dataframe(r.sheets, hide_index=True, width="stretch")
        st.caption("A clear model keeps typed numbers on their own sheets, and has few different formulas compared with the number of formulas.")


def render(path: str) -> None:
    st.caption("The model shows what follows from your assumptions. It is support for a decision, not advice, and a person decides.")
    tabs = lazy_tabs("fm_tabs", {BUILD: ("fm_b_",), BLOCKS: ("fm_c_",), READ: ("fm_r_",), REVIEW: ("fm_v_",), HOW: ("fm_h_",)}, "fm")
    for tab, draw in zip(tabs, (lambda: _build(path), finmodel_learn.blocks, lambda: _company(path), lambda: _review(path), finmodel_learn.how)):
        if tab.open:
            with tab:
                draw()
