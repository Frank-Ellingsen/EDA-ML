"""The parts of a financial model one at a time, and how one event moves through the three statements."""
import numpy as np
import pandas as pd
import streamlit as st

from src import finmodel as fm
from src import viz_finmodel as vf
from src import viz_optimize as vo
from src.glossary import tip

SALES, PAID, THINGS = "Forecast the sales", "When the customers pay", "Buy equipment"


def _show(fig, key: str) -> None:
    st.plotly_chart(fig, theme=None, key=f"fm_fig_l_{key}", config=vo.CONFIG)


def _table(t: pd.DataFrame) -> None:
    st.dataframe(t.style.format("{:,.0f}"), width="stretch")


def blocks() -> None:
    what = st.radio("What do you want to practise?", [SALES, PAID, THINGS], horizontal=True, key="fm_c_what", help=tip("fm_c_what"))
    {SALES: _sales, PAID: _paid, THINGS: _things}[what]()


# ---- Sales ---------------------------------------------------------------------------------
SHAPES = {"The same every month": (1,) * 12, "Busy summer": (5, 5, 6, 7, 9, 12, 15, 13, 9, 7, 6, 6), "Busy before Christmas": (6, 5, 6, 6, 7, 7, 6, 7, 8, 9, 14, 19), "School year": (10, 10, 10, 9, 9, 5, 2, 6, 11, 11, 10, 7)}


def _sales() -> None:
    st.caption("The same question answered in two ways. When they disagree, one of the assumptions is wrong, and that is worth knowing early.")
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**From the bottom: price × volume**", help=tip("fm_c_bottom"))
        a, b, c = st.columns(3)
        price = a.number_input("Price", 0.0, None, 250.0, 10.0, key="fm_c_price", format="%g", help=tip("fm_c_price"))
        volume = b.number_input("Units in year 1", 0.0, None, 8000.0, 500.0, key="fm_c_volume", format="%g", help=tip("fm_c_volume"))
        more = c.number_input("More units each year (%)", -50.0, 200.0, 15.0, 1.0, key="fm_c_more", format="%g", help=tip("fm_c_more")) / 100
    with right.container(border=True):
        st.markdown("**From the top: last year and growth**", help=tip("fm_c_top"))
        a, b = st.columns(2)
        last = a.number_input("Sales last year", 0.0, None, 1_800_000.0, 50_000.0, key="fm_c_last", format="%g", help=tip("fm_last"))
        grow = b.number_input("Growth each year (%)", -50.0, 200.0, 12.0, 1.0, key="fm_c_grow", format="%g", help=tip("fm_c_grow")) / 100
    years = ["Year 1", "Year 2", "Year 3", "Year 4"]
    bottom = price * volume * (1 + more) ** np.arange(4)
    top = np.asarray(fm.from_growth(last, (grow,) * 4))
    apart = bottom[-1] / top[-1] - 1 if top[-1] else np.nan
    _show(vf.columns(years, {"Price × volume": bottom, "Last year and growth": top}, "The two are close" if abs(apart) < 0.05 else f"In year 4 price × volume is {abs(apart):.0%} {'higher' if apart > 0 else 'lower'}" if not np.isnan(apart) else "Sales in two ways", "Sales per year"), "ways")
    need = top[-1] / (1 + more) ** 3 / price if price else np.nan
    if not np.isnan(need):
        st.markdown(f"To reach the sales in year 4 that the growth says, you must sell **{need:,.0f}** units in year 1. Is that possible with the people, the shop and the market you have?")
    shape = st.selectbox("How are the sales spread over the year?", list(SHAPES), key="fm_c_shape", help=tip("fm_c_shape"))
    share = np.asarray(SHAPES[shape], float) / sum(SHAPES[shape])
    month = bottom[0] * share
    _show(vf.columns(list(fm.MONTHS), {"Sales": month}, f"The best month is {month.max() / month.min():.1f} times the weakest" if month.min() > 0 and month.max() > month.min() * 1.001 else "Every month is the same", f"Year 1, from price × volume · the twelve months add up to {vo.say(round(month.sum()))}"), "season")


# ---- Payments ---------------------------------------------------------------------------------
def _paid() -> None:
    st.caption("A sale is income when the customer gets the goods. The money comes later. Until then the customer owes it, and that is part of the balance sheet.")
    a, b, c = st.columns(3)
    sales = a.number_input("Sales in the first month", 0.0, None, 100_000.0, 10_000.0, key="fm_c_sales", format="%g", help=tip("fm_c_sales"))
    grow = b.slider("Growth each month", -10, 30, 5, format="%d%%", key="fm_c_monthly", help=tip("fm_c_monthly")) / 100
    cost = c.slider("Costs, paid at once", 0, 120, 85, 5, format="%d%% of sales", key="fm_c_cost", help=tip("fm_c_cost")) / 100
    a, b, c = st.columns(3)
    now = a.slider("Pay at once", 0, 100, 30, 5, format="%d%%", key="fm_c_now", help=tip("fm_c_now"))
    one = b.slider("Pay a month later", 0, 100, 50, 5, format="%d%%", key="fm_c_one", help=tip("fm_c_one"))
    two = 100 - now - one
    c.metric("Pay two months later", f"{two}%", help=tip("fm_c_two"))
    if two < 0:
        st.warning("The shares add up to more than 100%. Lower one of them.")
        return
    flow = sales * (1 + grow) ** np.arange(12)
    t = fm.received(flow, (now / 100, one / 100, two / 100))
    cash = (t["Paid by customers"] - flow * cost).cumsum()
    profit = (flow * (1 - cost)).cumsum()
    a, b, c = st.columns(3)
    a.metric("Profit after 12 months", vo.say(round(profit[-1])), help=tip("fm_c_profit"))
    b.metric("Cash after 12 months", vo.say(round(cash.iloc[-1])), f"{cash.iloc[-1] - profit[-1]:+,.0f} against the profit", help=tip("fm_c_cash"))
    c.metric("Lowest cash on the way", vo.say(round(cash.min())), help=tip("fm_c_low"))
    left, right = st.columns(2)
    with left:
        _show(vf.columns([f"{i}" for i in t.index], {"Sales": t.Sales, "Paid by customers": t["Paid by customers"]}, "The money comes after the sale", "Month by month", ("Owed at the end", t["Owed at the end"])), "paid")
    with right:
        _show(vo.lines(t.index, {"Cash": cash, "Profit": profit}, "Growth takes cash" if grow > 0 and cash.iloc[-1] < profit[-1] else "Profit and cash", "Added up since the start", "Month").add_hline(y=0, line=dict(color=vo.INK, width=1)), "gap")
    _table(t.T)
    st.caption("At the start + sales − paid = at the end. And the end of one month is the start of the next. The difference between profit and cash is exactly what the customers owe.")


# ---- Equipment ---------------------------------------------------------------------------------
def _things() -> None:
    st.caption("The money leaves on the first day, but the cost is spread over the time the thing is used. What is left of it is its book value.")
    a, b, c = st.columns(3)
    cost = a.number_input("What it costs", 0.0, None, 240_000.0, 10_000.0, key="fm_c_buy", format="%g", help=tip("fm_c_buy"))
    bought = b.slider("Bought in month", 1, 24, 4, key="fm_c_when", help=tip("fm_c_when"))
    years = c.slider("Years it lasts", 1, 8, 4, key="fm_c_life", help=tip("fm_c_life"))
    t = fm.equipment(cost, bought, years * 12, 60)
    a, b, c = st.columns(3)
    a.metric("Paid in the month it is bought", vo.say(round(cost)), help=tip("fm_c_paid"))
    b.metric("Cost each month", vo.say(round(cost / years / 12)), help=tip("fm_c_wear"))
    gone = (bought - 1 + years * 12)
    c.metric("Book value after 60 months", vo.say(round(t["At the end"].iloc[-1])), None if gone > 60 else f"Zero after month {gone}", delta_color="off", delta_arrow="off", help=tip("fm_c_value"))
    left, right = st.columns(2)
    with left:
        _show(vo.lines(t.index, {"Book value": t["At the end"]}, "Worth a little less every month", "In the balance sheet", "Month", step=True), "book")
    with right:
        by = t.groupby((t.index - 1) // 12)[["Bought", "Depreciation"]].sum()
        _show(vf.columns([f"Year {i + 1}" for i in by.index], {"Cash paid": by.Bought, "Cost in the income statement": by.Depreciation}, "Paid once, a cost for years", "The two add up to the same when the thing is used up"), "spread")
    _table(t.groupby((t.index - 1) // 12).agg({"At the start": "first", "Bought": "sum", "Depreciation": "sum", "At the end": "last"}).rename(index=lambda i: f"Year {i + 1}").T)


# ---- How the statements hang together ---------------------------------------------------------------
QUESTIONS = (("Who?", "Who decides with it, who changes the numbers, and who only reads it?"), ("Why?", "Which decision is it for? Write down what it will not answer as well."),
             ("What?", "Which results are needed, per month or per year, for how long, and from which assumptions?"), ("How?", "Typed numbers, calculations and results in separate places, and checks that shout when something is wrong."))
HABITS = ("The same formula in the whole row. Exceptions are where the mistakes hide.", "A number is typed in one place only, and has a unit.", "No numbers inside formulas. An assumption must be seen to be discussed.",
          "One step per row. Five short rows are easier to check than one long formula.", "Add a check for everything that must be equal, and one that gathers them all.", "Put in strange numbers before you share it: zero sales, double price, customers who pay after a year.")


def how() -> None:
    st.markdown("**One event at a time.** Pull the slider and see what each event does to the three statements.")
    with st.expander("Change the amounts", icon=":material/tune:"):
        c = st.columns(4)
        amount = {k: c[i % 4].number_input(label, 0.0, None, float(v), key=f"fm_h_{k}", format="%g", help=tip(f"fm_h_{k}")) for i, (k, label, v) in enumerate((("owners", "From the owners", 300_000), ("bank", "From the bank", 200_000), ("machine", "The machine", 240_000), ("goods", "Goods bought", 90_000),
                                                                                                                                                         ("sale", "Goods sold for", 150_000), ("sold", "What they had cost", 70_000), ("wear", "Wear in a year", 60_000)))}
    step = st.slider("Event", 1, len(fm.STORY), 1, key="fm_h_step", format="Event %d", help=tip("fm_h_step"))
    now, last, income, cash = fm.story(amount, step)
    e = fm.STORY[step - 1]
    st.markdown(f"##### {step} · {e.name}")
    st.markdown(e.what)
    left, right = st.columns([3, 2])
    with left:
        total = sum(now[k] for k in fm.ASSETS)
        _show(vf.sheet(now, fm.ASSETS, fm.FUNDING, f"Both sides are {vo.say(total)}", last), "sheet")
    with right:
        st.markdown("**Income statement**", help=tip("fm_h_income"))
        _table(pd.DataFrame({"So far": {**income, "Profit": sum(income.values())}}))
        st.markdown("**Cash flow**", help=tip("fm_h_flow"))
        _table(pd.DataFrame({"So far": {**cash, "Change in cash": sum(cash.values())}}))
    profit, money = sum(income.values()), sum(cash.values())
    st.caption(f"Profit so far {vo.say(profit)}, and it is in retained earnings. Change in cash so far {vo.say(money)}, and it is in cash. These two connect the statements.")
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Before you build: four questions**")
        st.markdown("\n".join(f"- **{q}** {a}" for q, a in QUESTIONS))
    with right.container(border=True):
        st.markdown("**While you build: good habits**")
        st.markdown("\n".join(f"- {h}" for h in HABITS))
        st.caption("“Review a workbook” looks for most of this in your own files.")
