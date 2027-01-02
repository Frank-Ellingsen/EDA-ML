"""The Solver workspace: the model in cards (objective, variables, constraints, uncertain numbers, engine) and one report at a time below."""
import time

import pandas as pd
import streamlit as st

from src import optimize as op
from src import optimize_cases as oc
from src import optimize_lessons as ol
from src import optimize_uncertain as un
from src import viz_optimize as vo
from src.glossary import tip
from src.ui.cache import cache_data

ANSWER, SENSITIVITY, WHAT_IF, FUTURES, MODEL, KEEP = "Answer", "Sensitivity", "What-if", "Simulation", "Model", "Save and export"
BLANK = "Empty model"
GAPS = {"Exact": 1e-6, "Within 1%": 0.01, "Within 5%": 0.05}


# ---- Calculations that are kept ------------------------------------------------
@cache_data(show_spinner="Solving …", max_entries=16)
def _solved(p: op.Problem, engine: str, seconds: int, gap: float) -> tuple:
    start = time.perf_counter()
    s = op.solve(p, seconds=seconds, gap=gap, engine=engine)
    return s, time.perf_counter() - start


@cache_data(show_spinner=False, max_entries=16)
def notes(p: op.Problem) -> list:
    return op.notes(op.solve(p, seconds=5, value_of_limits=False))


@cache_data(show_spinner="Trying each number lower and higher …", max_entries=8)
def _weighed(p: op.Problem, share: float) -> pd.DataFrame:
    return op.weigh(op.solve(p, seconds=5, value_of_limits=False), share)


@cache_data(show_spinner="Trying 5,000 futures …", max_entries=8)
def _futures(p: op.Problem, uncertain: dict, sure: float) -> tuple:
    now, safe = op.solve(p, seconds=5, value_of_limits=False), op.solve(un.safe(p, uncertain, sure), seconds=5, value_of_limits=False)
    return un.futures(p, now.plan, uncertain), safe, un.futures(p, safe.plan, uncertain) if safe.solved else None, un.prices_of_safety(p, uncertain)


@cache_data(show_spinner="Running the engines …", max_entries=8)
def _race(p: op.Problem) -> pd.DataFrame:
    rows = []
    for e in op.ENGINES:
        start = time.perf_counter()
        s = op.solve(p, engine=e)
        rows.append((e, s.total, (time.perf_counter() - start) * 1000))
    return pd.DataFrame(rows, columns=["Engine", p.measure, "Milliseconds"])


def _blank() -> op.Problem:
    return op.Problem(op.MAX, (op.Decision("A", 1.0), op.Decision("B", 1.0)), (op.Limit("Hours", {"A": 1.0, "B": 1.0}, op.AT_MOST, 10.0),), "Margin")


# ---- The workspace ------------------------------------------------------------------
def solver(df) -> None:
    from src.ui import optimize_page as page
    starts = [*oc.CASES, BLANK]
    name = st.selectbox("Start from", starts, key="op_v_case", help=tip("op_v_case"))
    key, case = f"v_{starts.index(name)}", oc.CASES.get(name)
    if case:
        for place, label, text in zip(st.columns(4), ("You decide", "The goal", "What stops you", "Data you need"), (case.decide, case.goal, case.limits, case.data)):
            place.markdown(f"**{label}**  \n:small[{text}]")
    title = f"Solver: {name}"
    page._saved(title, key)
    page._fill(key, df)
    first = (case.make if case else _blank)()
    left, right = st.columns([2, 5])
    with left.container(border=True):
        st.markdown(":material/target: **Objective**", help=tip("op_v_objective"))
        goal = st.radio("The total should be", [op.MAX, op.MIN], index=[op.MAX, op.MIN].index(first.goal), horizontal=True, key=f"op_{key}_goal", help=tip("op_goal"))
        measure = st.text_input("What is the total called?", first.measure, key=f"op_{key}_measure", help=tip("op_measure")).strip() or "Total"
    with right.container(border=True):
        st.markdown(":material/tune: **Variables**", help=tip("op_v_variables"))
        options = page._choices(key, page._options(first), "Worth or cost per unit")
    with right.container(border=True):
        a, b, c, d = st.columns([2, 3, 3, 3], vertical_alignment="center")
        a.markdown(":material/settings: **Engine**", help=tip("op_v_engine_card"))
        engine = b.selectbox("Method", list(op.ENGINES), key="op_v_engine", help=tip("op_v_engine"))
        gap = GAPS[c.selectbox("Precision", list(GAPS), key="op_v_gap", help=tip("op_v_gap"))]
        seconds = d.number_input("Most seconds", 1, 120, 20, key="op_v_seconds", help=tip("op_v_seconds"))
    with st.container(border=True):
        st.markdown(":material/rule: **Constraints**", help=tip("op_v_constraints"))
        limits = page._uses(key, page._limits(first), options)
    p = page._try(lambda: page.om.from_tables(goal, measure, options, limits))
    if not p:
        return
    for t in oc.doubts(p):
        st.warning(t)
    s, took = _solved(p, engine, seconds, gap)
    if not s.solved:
        st.subheader("No answer")
        st.warning(op.words(s)[0])
        for t in op.words(s)[1:]:
            st.markdown(f"- {t}")
        return
    open_ = op.open_limits(s)
    st.subheader("Results")
    a, b, c, d = st.columns(4)
    a.metric(measure, page._money(s.total), help=tip("op_total"))
    b.metric("Bottlenecks", int(open_.Bottleneck.sum()), help=tip("op_bottlenecks"))
    c.metric("Furthest from the best possible", f"{s.gap:.1%}", help=tip("op_gap"))
    d.metric("Time", f"{took * 1000:,.0f} ms", help=tip("op_v_took"))
    report = st.segmented_control("Report", [ANSWER, SENSITIVITY, WHAT_IF, FUTURES, MODEL, KEEP], default=ANSWER, required=True, key="op_v_report", help=tip("op_v_report"))
    typed = page._typed([f"{key}_o", f"{key}_l"], [f"op_{key}_goal", f"op_{key}_measure"])
    {ANSWER: lambda: _answer(p, s, key), SENSITIVITY: lambda: _sensitivity(p, s, key), WHAT_IF: lambda: _what_if(p, s, key), FUTURES: lambda: _simulation(p, s, key), MODEL: lambda: _model(p, key), KEEP: lambda: page._keep(p, key, s, title, typed)}[report]()


def _answer(p: op.Problem, s: op.Solution, key: str) -> None:
    from src.ui import optimize_page as page
    st.markdown("\n".join(f"- {t}" for t in [*op.words(s)[1:], *notes(p)]))
    left, right = st.columns(2)
    with left:
        if (s.plan.abs() > 1e-7).any():
            page._show(vo.plan(s), f"{key}_plan")
    with right:
        if (fig := vo.limits(op.open_limits(s))) is not None:
            page._show(fig, f"{key}_limits")
    if len(p.decisions) == 2 and not p.whole:
        page._show(vo.area(p, ol.corners(p), s.plan), f"{key}_area")
    page._limit_table(s)


def _sensitivity(p: op.Problem, s: op.Solution, key: str) -> None:
    from src.ui import optimize_page as page
    share = st.slider("Move each number by", 5, 50, 10, 5, format="%d%%", key="op_v_share", help=tip("op_v_share")) / 100
    t = _weighed(p, share)
    if len(t):
        page._show(vo.tornado(t, share, p.measure), f"{key}_tornado")
        never = [f"{r['Number']} {way}" for r in t.to_dict("records") for way, c in (("lower", "Lower"), ("higher", "Higher")) if pd.isna(r[c])]
        if never:
            st.warning(f"No plan is possible with {', '.join(never[:6])}. Check {'this number' if len(never) == 1 else 'these numbers'} first.")
        st.caption("A new best plan is found each time. Check the numbers at the top before you act. The ones at the bottom can be rough estimates.")
    if p.whole:
        st.info("Ranges need a model without whole numbers.")
    elif len(p.decisions) <= 30:
        page._range_charts(p, key)


def _what_if(p: op.Problem, s: op.Solution, key: str) -> None:
    from src.ui import optimize_page as page
    sliders(p, s, key)
    page._what_if_table(p, key, s)
    page._step_by_step(p, key, op.open_limits(s))


def sliders(p: op.Problem, s: op.Solution, key: str) -> None:
    """Pull the most important numbers, and see the plan move."""
    from src.ui import optimize_page as page
    limits = op.open_limits(s).sort_values("Bottleneck", ascending=False, kind="stable")
    limits = limits[limits.Available != 0].Limit.head(4).tolist()
    worth = [d.name for d in sorted(p.decisions, key=lambda d: -abs(d.worth * s.plan[d.name])) if d.worth][:4]
    st.markdown("**Pull a number, and see the plan move**", help=tip("op_v_pull"))
    left, right = st.columns(2)
    move = {n: left.slider(n, -50, 50, 0, 5, format="%+d%%", key=f"op_{key}_pull_l_{n}", help=tip("op_v_pull_limit")) for n in limits}
    price = {n: right.slider(f"Worth of {n}", -50, 50, 0, 5, format="%+d%%", key=f"op_{key}_pull_w_{n}", help=tip("op_v_pull_worth")) for n in worth}
    if not any(move.values()) and not any(price.values()):
        st.caption("All the numbers are as in the model.")
        return
    now = {x.name: x.amount for x in p.limits}
    q = op.Problem(p.goal, tuple(op.Decision(d.name, d.worth * (1 + price.get(d.name, 0) / 100), d.low, d.high, d.kind) for d in p.decisions), p.with_amounts({n: now[n] * (1 + v / 100) for n, v in move.items() if v}).limits, p.measure)
    new, _ = _solved(q, op.AUTO, 10, 1e-6)
    if not new.solved:
        st.warning(op.words(new)[0])
        return
    a, b = st.columns([1, 3])
    a.metric(p.measure, page._money(new.total), f"{new.total - s.total:+,.4g}", delta_color="normal" if p.goal == op.MAX else "inverse", help=tip("op_v_pull_total"))
    same = bool((new.plan - s.plan).abs().max() < 1e-6)
    a.markdown("The plan is the same." if same else "The plan is different.")
    change = (new.plan - s.plan)[lambda v: v.abs() > 1e-7]
    with b:
        if len(change):
            told = [f"Before: {vo.say(s.plan[n])}<br>Now: {vo.say(new.plan[n])}" for n in change.index]
            page._show(vo.bars(change, "What you do differently", "Change in the amount of each decision", told, [vo.TEAL if v > 0 else vo.GREY for v in change], [f"{v:+,.4g}" for v in change]), f"{key}_pull")


def _simulation(p: op.Problem, s: op.Solution, key: str) -> None:
    """Uncertain numbers: how the plan does in many futures, and a plan that is safe enough."""
    from src.ui import optimize_page as page
    known = list(un.numbers(p))
    if not known:
        st.info("The model has no numbers above zero that can be uncertain.")
        return
    st.markdown("**Uncertain numbers**", help=tip("op_v_uncertain"))
    held = op.open_limits(s)
    first = [*(f"{un.WORTH}{n}" for n in s.plan.abs().sort_values(ascending=False).index if f"{un.WORTH}{n}" in known)][:1] + [n for n in held[held.Bottleneck].Limit if n in known][:1]
    start = pd.DataFrame({"Number": first or known[:1], "Shape": un.TRIANGLE, "Low (%)": -10.0, "High (%)": 10.0})
    table = page._table(f"{key}_u", start, {"Number": st.column_config.SelectboxColumn("Number", options=known, help="What is not certain: what a decision is worth, or the amount of a limit."),
                                           "Shape": st.column_config.SelectboxColumn("Shape", options=un.KINDS, help="Triangle: the number in the model is the most likely. Bell curve: 9 of 10 fall between low and high."),
                                           "Low (%)": page._number("Low (%)", "How far below the number in the model it can be, such as -10."), "High (%)": page._number("High (%)", "How far above it can be, such as 20.")})
    sure = st.slider("Each limit should hold in", 50, 99, 90, format="%d%% of the futures", key="op_v_sure", help=tip("op_v_sure")) / 100
    try:
        uncertain = un.shapes(p, table)
    except ValueError as e:
        st.info(str(e))
        return
    if not uncertain:
        st.info("Choose at least one number that is uncertain.")
        return
    now, safe, then, prices = _futures(p, uncertain, sure)
    a, b, c = st.columns(3)
    a.metric("Chance that the best plan breaks a limit", f"{now.any:.0%}", help=tip("op_v_break"))
    if then is None:
        b.metric("The same for the safe plan", "None", help=tip("op_v_break_safe"))
        st.warning(f"No plan keeps the limits in {sure:.0%} of the futures.")
    else:
        b.metric("The same for the safe plan", f"{then.any:.0%}", f"{then.any - now.any:+.0%}", delta_color="inverse", help=tip("op_v_break_safe"))
        lost = (then.totals.mean() - now.totals.mean()) * (1 if p.goal == op.MIN else -1)
        c.metric("What the safety costs", page._money(lost), help=tip("op_v_safety"))
    low, high = pd.Series(now.totals).quantile([0.05, 0.95])
    if high - low > 1e-9 * max(1, abs(high)):
        groups = {"Best plan": now.totals, **({"Safe plan": then.totals} if then is not None and (safe.plan - s.plan).abs().max() > 1e-6 else {})}
        page._show(vo.spread(groups, f"{p.measure} is between {vo.say(round(low, 2))} and {vo.say(round(high, 2))} in 9 of 10 futures", "5,000 futures · rest on a bar to see how likely it is", p.measure, zero=True), f"{key}_spread")
    else:
        st.caption(f"{p.measure} of the plan is the same in every future, since only limits are uncertain.")
    broken = now.broken.assign(Safe=then.broken["Chance to break"] if then is not None else None)
    left, right = st.columns(2)
    with left:
        worst = broken[broken["Chance to break"] > 0]
        if len(worst):
            told = [f"Used: {vo.say(r.Used)}<br>{r.Rule} {vo.say(r.Amount)}<br>The best plan breaks it in {v:.0%}" + ("" if pd.isna(r.Safe) else f"<br>The safe plan in {r.Safe:.0%}") for r, v in zip(worst.itertuples(), worst["Chance to break"])]
            page._show(vo.bars(pd.Series(worst["Chance to break"].to_numpy() * 100, worst.Limit), "The limits that can break", "Percent of the futures with the best plan", told, vo.NEGATIVE, [f"{v:.0%}" for v in worst["Chance to break"]]), f"{key}_broken")
        else:
            st.success("The best plan keeps all the limits in every future.")
    with right:
        if prices.Total.notna().sum() > 1 and prices.Total.max() - prices.Total.min() > 1e-9:
            at = prices.dropna()
            fig = vo.lines(at["Safe in"] * 100, {p.measure: at.Total}, "What more safety costs", "The expected total when each limit holds more often", "Percent of the futures where each limit holds")
            page._show(fig, f"{key}_price")
    if then is not None:
        st.markdown("**The two plans**")
        st.dataframe(pd.DataFrame({"Best plan": s.plan, "Safe plan": safe.plan, "Difference": safe.plan - s.plan}).rename_axis("Decision").round(3), width="stretch")
    if [x.name for x in p.limits if x.sense == op.EXACTLY and x.name in uncertain]:
        st.caption("A limit of exactly breaks in nearly every future when its amount is uncertain. Use at least or at most if you can.")


def _model(p: op.Problem, key: str) -> None:
    if len(p.decisions) <= 12 and len(p.limits) <= 15:
        st.markdown("**The model as mathematics**")
        st.latex(ol.as_math(p))
    st.markdown("**Does it have the data it needs?**")
    st.dataframe(oc.has(p), hide_index=True, width="stretch")
    with st.expander("When is a linear model wrong?"):
        st.table(oc.WRONG.set_index(oc.WRONG.columns[0]))
    if not p.whole and st.toggle("Compare the engines", key="op_v_race", help=tip("op_v_race")):
        st.dataframe(_race(p).round(2), hide_index=True, width="stretch")
        st.caption("The total is the same. On a small model the time is mostly start-up, so the differences only mean something on large ones.")
    elif p.whole:
        st.caption("The model has whole numbers, so it is solved with branch and bound, whatever method is chosen.")
    with st.expander("The model as Python code"):
        st.code(op.code(p), language="python")
