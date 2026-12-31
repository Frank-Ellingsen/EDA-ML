"""Business analysis: how did it go, what moved it, what matters most, who buys, what goes together."""
from types import SimpleNamespace

import pandas as pd
import streamlit as st

from src import business as b
from src import report as rp
from src import time_profile as tp
from src import viz_business as viz
from src import viz_style as ft
from src.glossary import tip
from src.ui.tables import headings
from src.ui import facts
from src.ui.cache import cache_data
from src.ui.lazy_tabs import lazy_tabs
from src.viz_time import compact, signed

FREQ = {"Week": "Week", "Month": "Month", "Quarter": "Quarter", "Year": "Year"}
_cache = cache_data(show_spinner=False, max_entries=12)


@cache_data(show_spinner="Working out what the columns mean …", max_entries=12)
def _roles(df):
    o = b.options(df)
    return o, b.suggest_roles(df, o)


@cache_data(show_spinner="Calculating …", max_entries=6)
def _prepared(df, roles):
    note = b.to_flow(df, roles.date, roles.amount)[1] if roles.date and roles.amount else ""
    return b.prepare(df, roles), note


@_cache
def _budget(df, date, budget):
    return pd.DataFrame({"t": facts.parsed(df[date]), "v": b.to_flow(df, date, budget)[0]}).dropna()


_explain, _contributions, _abc = _cache(b.best_explanation), _cache(b.contributions), _cache(b.abc)
_rfm, _cohorts, _pairs = _cache(b.rfm), _cache(b.cohorts), _cache(b.pairs)


def show(fig):
    st.pyplot(fig)
    ft.close_all()


def setup(df, dataset: str):
    """Roles, period and calculated key figures, shared by the analysis and the report. None when there is nothing to analyse."""
    o, found = _roles(df)
    if st.session_state.get("biz_dataset") != dataset:          # the columns are new, so old choices are dropped
        for k in [k for k in st.session_state if str(k).startswith("biz_") and k != "biz_tab"]:
            del st.session_state[k]
        st.session_state["biz_dataset"] = dataset
    with st.expander("What the columns mean" + ("" if found.date else " – found no date"), expanded=False):
        st.caption("Suggested from the values. Correct what is wrong, and everything is recalculated.")
        cols = st.columns(6)

        def pick(i, label, role, options, none):
            options = [None, *dict.fromkeys(x for x in options)]
            default = getattr(found, role)
            return cols[i].selectbox(label, options, index=options.index(default) if default in options else 0, format_func=lambda c: none if c is None else str(c), key=f"biz_{role}", help=tip(f"biz_{role}"))
        roles = b.Roles(pick(0, "Date", "date", o["date"], "None"), pick(1, "Amount", "amount", o["number"], "Count rows"), pick(2, "Units", "quantity", o["number"], "None"),
                        pick(3, "Customer", "customer", o["name"], "None"), pick(4, "Purchase or order", "order", o["name"], "One per customer and day"), pick(5, "Product", "product", o["name"], "None"))
        c1, c2 = st.columns([1, 2])
        high = c1.toggle("Higher amounts are good", value=not b.is_cost(roles.amount), key="biz_high", help=tip("biz_high"))
        name = c2.text_input("What the amount is called in text and charts", str(roles.amount or "Number of rows"), key=f"biz_name_{roles.amount}", help="Used in headings and in the report.")
    if roles.date:
        df = facts.leave_out_unreported(df, roles.date, "biz_unreported")
    d, note = _prepared(df, roles)
    if note:
        st.info(note)
    x = SimpleNamespace(df=df, d=d, roles=roles, name=name, high=high, note=note, dims=b.dimensions(df, roles), status=None, periods=None, incomplete=[], freq=None, budget=None, budget_name=None)
    if d.empty:
        st.warning("No rows have both a date and an amount.")
        return None
    if roles.date:
        c1, c2 = st.columns(2)
        names, best = list(FREQ), b.frequency(d.t)
        label = c1.selectbox("Period", names, index=list(FREQ.values()).index(best) if best in FREQ.values() else 0, key="biz_freq", help=tip("biz_freq"))
        x.freq = FREQ[label]
        x.periods, x.incomplete = b.by_period(d, x.freq)
        whole = [p for p in x.periods.index[::-1] if p not in x.incomplete and pd.notna(x.periods.Sum[p])]
        if whole:
            at = c2.selectbox("Look at", whole, format_func=rp.name_of, key=f"biz_at_{x.freq}", help=tip("biz_at"))
            x.status = b.status(x.periods, x.incomplete, at)
            found_budget = facts.budget_columns(df)
            if found_budget and found_budget["actual"] == roles.amount and found_budget["date"] == roles.date:
                v = _budget(df, roles.date, found_budget["budget"])
                x.budget, x.budget_name = float(v.v[b.slice_period(v, at)].sum()), found_budget["budget"]
        else:
            st.info("The data covers no whole period of this length. Choose a shorter period.")
    return x


def cards(figures: list, high: bool):
    for col, (label, value, compare, tone) in zip(st.columns(len(figures)), figures):
        col.metric(label, value, compare or None, delta_color="off" if tone == rp.PLAIN else "normal" if (tone == rp.GOOD) == compare.startswith("+") else "inverse", delta_arrow="off", help=tip(f"kpi_{label}") if f"kpi_{label}" in _KPI else tip("kpi_amount"))


_KPI = {"kpi_Variance vs budget", "kpi_Year to date", "kpi_Customers", "kpi_Purchases", "kpi_Amount per purchase", "kpi_Units"}


def render(df, dataset: str):
    x = setup(df, dataset)
    if x is None:
        return
    tabs = lazy_tabs("biz_tab", {"1️⃣ Status": ("bz1_",), "2️⃣ What moved the number": ("bz2_",), "3️⃣ What matters most": ("bz3_",), "4️⃣ Customers": ("bz4_",),
                                 "5️⃣ Bought together": ("bz5_",), "6️⃣ Funnel": ("bz6_",)}, dataset)
    for tab, draw in zip(tabs, (_status, _moved, _matters, _customers, _together, _funnel)):
        if tab.open:
            with tab:
                draw(x)


def _status(x):
    if x.status is None:
        st.info("Choose a date column with at least one whole period to see the development.")
        return
    st.subheader(rp.headline(x.name, x.status), help="Made from the numbers below. Changes when you choose another period.")
    cards(rp.key_figures(x.name, x.status, x.high, x.budget), x.high)
    if x.budget is not None:
        st.caption(f"Budget is the column {x.budget_name}. Variance = actual − budget, so a positive variance means more than budgeted.")
    options = [c for c in x.periods if x.periods[c].notna().any()]
    c = st.selectbox("Show the development of", options, format_func=lambda c: x.name if c == "Sum" else c, key="bz1_column", help="All the key figures can be followed over time.")
    show(viz.trend(x.periods, x.incomplete, x.status.period, x.name if c == "Sum" else c, c))
    with st.expander("The numbers behind"):
        st.dataframe(x.periods.rename(columns={"Sum": x.name}).rename(index=rp.name_of).iloc[::-1], width="stretch", column_config=headings(x.periods))


def _moved(x):
    if x.status is None or (x.status.before is None and x.status.last_year is None):
        st.info("Needs at least two whole periods to compare.")
        return
    s = x.status
    kinds = ([f"The period before"] if s.before is not None else []) + (["Same period last year"] if s.last_year is not None else [])
    against = st.radio("Compare with", kinds, horizontal=True, key="bz2_against", help=tip("bz2_against"))
    a = s.period - 1 if against == kinds[0] and s.before is not None else pd.Period(s.period.start_time - pd.DateOffset(years=1) + pd.Timedelta(days=3 if x.freq == "Week" else 0), freq=s.period.freq)
    diff = x.periods.Sum[s.period] - x.periods.Sum[a]
    st.markdown(f"**{x.name} changed by {signed(diff)}** from {rp.name_of(a)} to {rp.name_of(s.period)}.")
    if x.dims:
        best = _explain(x.df, x.d, x.dims, a, s.period)
        if best:
            st.caption("Stands out most from the rest: " + "; ".join(f"**{v}** ({c}) {signed(r.Change)}" for c, v, r in best[:4]) + ". The numbers overlap, since the same row is part of several columns.")
        order = [c for c, *_ in best] + [c for c in x.dims if c not in [b_[0] for b_ in best]]
        c = st.selectbox("Split the change by", order, key="bz2_dim", help=tip("bz2_dim"))
        t = _contributions(x.d, x.df[c], a, s.period)
        show(viz.bridge(t, x.periods.Sum[a], f"Change per {c}", rp.name_of(a), rp.name_of(s.period), x.high))
        with st.expander("The numbers behind"):
            st.dataframe(t, width="stretch", column_config={"Beyond the average": st.column_config.NumberColumn(help="Change beyond what the group would have had if it followed the rest.")})
    c1, c2 = st.columns(2)
    tree = b.driver_tree(x.d, a, s.period)
    with c1:
        st.markdown("**Drivers**", help=tip("Driver tree"))
        if tree is None:
            st.caption("Cannot be split by driver: one of them is zero, negative or has missing values.")
        else:
            show(viz.steps(tree.set_index("Driver").Contribution, " × ".join(tree.Driver), x.high))
            st.dataframe(tree, hide_index=True, width="stretch", column_config={"Change %": st.column_config.NumberColumn(format="percent")})
    with c2:
        st.markdown("**Price, volume and mix**", help=tip("Price, volume and mix"))
        pvm = b.price_volume_mix(x.d, a, s.period)
        if pvm is None:
            st.caption("Needs amount, units and product. Choose them under “What the columns mean”.")
        else:
            show(viz.steps(pvm, "Price, volume and mix", x.high))
            st.caption("Volume: more or fewer units. Mix: more of the dear or the cheap. Price: amount per unit for the same product.")


def _matters(x):
    options = ([x.roles.product] if x.roles.product else []) + ([x.roles.customer] if x.roles.customer else []) + [c for c in x.dims if c not in (x.roles.product, x.roles.customer)][::-1]
    if not options:
        st.info("Found no column that splits the amount into groups.")
        return
    c = st.selectbox("Rank by", options, key="bz3_by", help=tip("bz3_by"))
    t = _abc(x.d, x.df[c])
    if t.empty:
        st.info("No groups have a positive amount.")
        return
    top = t[t.Class == "A"]
    st.markdown(f"**{len(top)} of {len(t)} make up {top.Share.sum():.0%} of the amount.**")
    show(viz.pareto(t, c))
    lost = x.d.amount.sum() - t.Sum.sum()
    st.caption("The whole period in the file." + (f" Groups with a negative sum ({compact(lost)}) are left out." if lost < -0.5 else ""))
    with st.expander("All groups"):
        st.dataframe(t, width="stretch", column_config={k: st.column_config.NumberColumn(format="percent") for k in ("Share", "Running share")})


def _customers(x):
    if not x.roles.customer or not x.roles.date:
        st.info("Choose a date and a column that identifies the customer under “What the columns mean”.")
        return
    r = _rfm(x.d)
    if len(r) < 5:
        st.info("Too few customers to split into segments.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(r):,}", help="Customers with at least one purchase in the file.")
    c2.metric("Repeat purchase rate", f"{b.repeat_rate(x.d):.1%}", help=tip("Repeat purchase rate"))
    c3.metric("Median amount per customer", compact(r.Sum.median()), help="Half of the customers have bought for less than this.")
    show(viz.segments(r))
    with st.expander("What the segments mean, and who is in them"):
        st.markdown("\n".join(f"- **{k}:** {v}" for k, v in b.SEGMENTS.items()))
        st.caption("The scores 1–5 are fifths of the customers: R = recent, F = often, M = much.")
        seg = st.selectbox("Segment", sorted(r.Segment.unique(), key=list(b.SEGMENTS).index), key="bz4_segment", help="Shows the customers in the segment, largest amount first.")
        rows = r[r.Segment == seg]
        st.dataframe(rows.head(1000), width="stretch")
        st.download_button("Download the segment", rows.to_csv(sep=";", decimal=",").encode("utf-8-sig"), f"{seg}.csv", key="btn_biz_segment", help=tip("btn_biz_segment"))
    label = st.radio("Start groups per", ["Month", "Quarter"], horizontal=True, key="bz4_cohort", help=tip("Cohort"))
    share, size = _cohorts(x.d, FREQ[label])
    if share.shape[1] < 2:
        st.caption("Too short a period to see who comes back.")
    else:
        show(viz.cohort_map(share, size))
        st.caption("The first groups also contain customers who bought before the file starts.")


def _together(x):
    if "order" not in x.d or not x.roles.product:
        st.info("Needs a product and either an order number or a customer. Choose them under “What the columns mean”.")
        return
    n = int(x.d.dropna(subset=["order"]).order.nunique())
    least = st.slider("Fewest purchases together", 2, 200, max(5, min(200, n // 1000)), key="bz5_least", help=tip("bz5_least"))
    t = _pairs(x.d, least)
    if t.empty:
        st.info("No pairs are bought together this often. Lower the limit, or choose a broader product column.")
        return
    top = t.iloc[0]
    if top.Lift > 1.1:
        st.markdown(f"**{top['Buys']}** and **{top['Also buys']}** are bought together {top.Lift:.1f} times as often as by chance.".replace(".", ",", 1))
    else:
        st.markdown("**No pairs are bought together clearly more often than by chance.**")
    pct = st.column_config.NumberColumn
    st.dataframe(t.head(500), hide_index=True, width="stretch", column_config={"Share of all purchases": pct(format="percent", help=tip("Support")), "Share that take both": pct(format="percent", help=tip("Confidence")), "Lift": pct(format="%.2f", help=tip("Lift"))})
    if not x.roles.order:
        st.caption("Without an order number, everything a customer buys on the same day counts as one purchase.")


def _funnel(x):
    names = [c for c in x.df.columns if x.df[c].nunique() >= 2]
    steps = [c for c in names if 2 <= x.df[c].nunique() <= 60 and not pd.api.types.is_float_dtype(x.df[c])]
    cases = [c for c in names if x.df[c].nunique() > 60 and not pd.api.types.is_float_dtype(x.df[c]) and not pd.api.types.is_datetime64_any_dtype(x.df[c]) and x.df[c].nunique() < len(x.df)]
    if not steps or not cases:
        st.info("Needs a column with steps (page, status, phase) and an ID that recurs on several rows (session, case, customer).")
        return
    # The step column is the one that takes several values within the same case
    c1, c2 = st.columns(2)
    case = c1.selectbox("Case or session", cases, index=0, key="bz6_case", help=tip("bz6_case"))
    varies = lambda c: (x.df.iloc[:20_000].groupby(case, observed=True)[c].nunique() > 1).mean()
    step = c2.selectbox("Step", sorted(steps, key=varies, reverse=True), key="bz6_step", help=tip("bz6_step"))
    order = x.df.sort_values(x.roles.date, kind="stable") if x.roles.date else x.df
    chosen = st.multiselect("Order", list(x.df[step].dropna().unique()), default=b.suggest_steps(order[case], order[step]), key=f"bz6_order_{case}_{step}", help=tip("bz6_order"))
    if len(chosen) < 2:
        st.info("Choose at least two steps.")
        return
    t = b.funnel(x.df[case], x.df[step], chosen)
    worst = t.iloc[1:]["Of previous step"].idxmin() if t["Of previous step"].notna().any() else None
    if worst is not None:
        st.markdown(f"**The largest drop-off is between {t.Step[worst - 1]} and {t.Step[worst]}: {1 - t['Of previous step'][worst]:.0%} drop out.**")
    show(viz.funnel(t))
    st.caption("A step counts only those who have also been through all the steps before.")
