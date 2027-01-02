"""The eight lessons. The first four use one model that you type yourself, with a chart that answers when the pointer rests on it."""
import pandas as pd
import streamlit as st

from src import optimize as op
from src import optimize_lessons as ol
from src import viz_optimize as vo
from src.glossary import tip
from src.ui import optimize_solver

AT = "op_l_m_"
MOST = 6


def _write(name: str) -> None:
    """Fill the fields with one of the models."""
    p, now = ol.STARTS[name](), st.session_state
    now[f"{AT}goal"], now[f"{AT}measure"], now[f"{AT}rows"] = p.goal, p.measure, len(p.limits)
    for j, d in enumerate(p.decisions):
        now[f"{AT}n{j}"], now[f"{AT}w{j}"] = d.name, float(d.worth)
    for i in range(MOST):
        x = p.limits[i] if i < len(p.limits) else op.Limit(f"Limit {i + 1}", dict.fromkeys((d.name for d in p.decisions), 1.0), op.AT_MOST, 10.0)
        now[f"{AT}l{i}"], now[f"{AT}r{i}"], now[f"{AT}a{i}"] = x.name, x.sense, float(x.amount)
        for j, d in enumerate(p.decisions):
            now[f"{AT}u{i}_{j}"] = float(x.terms.get(d.name, 0.0))


def _fields() -> op.Problem | None:
    """Input fields for the decisions, the goal and the limits."""
    from src.ui import optimize_page as page
    if f"{AT}goal" not in st.session_state:
        _write(next(iter(ol.STARTS)))
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    name = a.selectbox("Start from", list(ol.STARTS), key=f"{AT}start", on_change=lambda: _write(st.session_state[f"{AT}start"]), help=tip("op_l_m_start"))
    b.button("Start again", key="btn_opt_learn_again", on_click=_write, args=(name,), width="stretch", help=tip("btn_opt_learn_again"))
    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.markdown(":material/tune: **Decisions:** what can you choose?")
        names, worth = [], []
        for j, letter in enumerate("xy"):
            a, b = st.columns([3, 2])
            names.append(a.text_input(f"Name of ${letter}$", key=f"{AT}n{j}", max_chars=40, help=tip("op_l_m_name")).strip())
            worth.append(b.number_input("One gives or costs", key=f"{AT}w{j}", step=10.0, format="%g", help=tip("op_l_m_worth")))
    with right.container(border=True):
        st.markdown(":material/target: **Goal:** what is best?")
        goal = st.radio("The total should be", [op.MAX, op.MIN], horizontal=True, key=f"{AT}goal", help=tip("op_goal"))
        measure = st.text_input("What is the total called?", key=f"{AT}measure", max_chars=40, help=tip("op_measure")).strip() or "Total"
    with st.container(border=True):
        a, b = st.columns([4, 1], vertical_alignment="center")
        a.markdown(":material/rule: **Limits:** what stops you?")
        rows = b.number_input("How many limits", 1, MOST, key=f"{AT}rows", help=tip("op_l_m_rows"))
        limits = []
        for i in range(rows):
            shown = "visible" if not i else "collapsed"
            c = st.columns([3, 2, 2, 2, 2], vertical_alignment="bottom")
            label = c[0].text_input("Limit", key=f"{AT}l{i}", max_chars=40, label_visibility=shown, help=tip("op_l_m_limit")).strip()
            uses = [c[j + 1].number_input(f"One of {names[j] or 'xy'[j]} uses", key=f"{AT}u{i}_{j}", step=1.0, format="%g", label_visibility=shown, help=tip("op_l_m_uses")) for j in range(2)]
            rule = c[3].selectbox("Rule", [op.AT_MOST, op.AT_LEAST, op.EXACTLY], key=f"{AT}r{i}", label_visibility=shown, help=tip("op_l_m_rule"))
            amount = c[4].number_input("Amount", key=f"{AT}a{i}", step=1.0, format="%g", label_visibility=shown, help=tip("op_l_m_amount"))
            limits.append((label, uses, rule, amount))
    return page._try(lambda: _problem(goal, measure, names, worth, limits))


def _problem(goal, measure, names, worth, limits) -> op.Problem:
    if len(set(names)) < 2 or not all(names):                     # before the limits are made, since they are kept by name
        raise ValueError("Give the two decisions each their own name.")
    return op.Problem(goal, tuple(op.Decision(n, float(w)) for n, w in zip(names, worth)), tuple(op.Limit(n, {k: float(v) for k, v in zip(names, u) if v}, r, float(a)) for n, u, r, a in limits), measure)


def _area(p: op.Problem, s: op.Solution, key: str) -> None:
    """The chart, and a plan to try yourself."""
    from src.ui import optimize_page as page
    names = [d.name for d in p.decisions]
    st.markdown("**Try a plan yourself.** Can you beat the best one?", help=tip("op_l_try"))
    a, b, c = st.columns([1, 1, 2], vertical_alignment="bottom")
    mine = tuple(place.number_input(n, 0.0, None, 1.0, 1.0, format="%g", key=f"op_l_try_{key}_{i}", help=tip("op_l_try_n")) for i, (place, n) in enumerate(zip((a, b), names)))
    total, off = sum(d.worth * v for d, v in zip(p.decisions, mine)), vo.breaks(p, *mine)
    c.markdown(f":red[**Not possible.**] Breaks {off[0]}." if off else f"**{p.measure} {vo.say(total)}.** " + (f"The best plan is {vo.say(abs(s.total - total))} {'higher' if p.goal == op.MAX else 'lower'}." if s.solved and abs(s.total - total) > 1e-6 * max(1, abs(s.total)) else "This is the best possible." if s.solved else ""))
    t, endless = ol.corners(p), s.status == op.UNLIMITED
    if len(t) < 3 or endless:
        far = max([1.0, *(abs(x.amount / v) for x in p.limits for v in x.terms.values() if v), *(s.plan.abs() if s.solved else [])]) * 1.15
        t = ol.corners(p, far)
    page._show(vo.area(p, t, s.plan if s.solved else None, mine, endless), f"learn_{key}_area")


def _said(s: op.Solution, p: op.Problem) -> None:
    st.markdown("**The answer**\n" + "\n".join(f"- {t}" for t in [*op.words(s), *(optimize_solver.notes(p) if s.solved else [])]))


def _first(p: op.Problem, s: op.Solution) -> None:
    st.latex(ol.as_math(p))
    _said(s, p)
    _area(p, s, "typed")


def _second(p: op.Problem, s: op.Solution) -> None:
    st.latex(ol.standard(p))
    _said(s, p)
    t = ol.corners(p)
    if len(t):
        st.dataframe(t.style.highlight_max(subset=[p.measure], color="#cfe6e6") if p.goal == op.MAX else t.style.highlight_min(subset=[p.measure], color="#cfe6e6"), hide_index=True, width="stretch")
        st.caption(f"All the corners. The best plan is the one with the {p.goal.lower()} {p.measure.lower()}.")
    _area(p, s, "typed")


def _third(p: op.Problem, s: op.Solution) -> None:
    """What one more is worth: first what the shadow price says, then what happens."""
    from src.ui import optimize_page as page
    if not s.solved:
        return _said(s, p)
    st.latex(ol.dual(p))
    page._limit_table(s)
    st.markdown("**Test the shadow price**")
    a, b = st.columns([1, 2])
    name = a.selectbox("Limit", s.limits.Limit.tolist(), key="op_l_more_limit", help=tip("op_l_more_limit"))
    now = float(s.limits.set_index("Limit").Available[name])
    size = float(max(5, round(abs(now))))
    extra = b.slider("How many more", -size, size, 1.0, 1.0, format="%+g", key=f"op_l_more_{name}_{size:g}", help=tip("op_l_more"))
    price = float(s.limits.set_index("Limit")["Worth of one more"][name])
    new = op.solve(p.with_amounts({name: now + extra}), value_of_limits=False)
    a, b, c = st.columns(3)
    a.metric("The shadow price says", f"{price * extra:+,.4g}", help=tip("op_l_more_says"))
    if not new.solved:
        b.metric("What happens", "No plan", help=tip("op_l_more_is"))
        return
    b.metric("What happens", f"{new.total - s.total:+,.4g}", help=tip("op_l_more_is"))
    right = abs(new.total - s.total - price * extra) <= 1e-6 * max(1, abs(s.total))
    c.markdown(":material/check_circle: The shadow price still holds." if right else ":material/block: **Too far.** Another limit has taken over, so the shadow price no longer holds.")
    page._step_by_step_chart(p, name, now, 1.0, "learn")


def _fourth(p: op.Problem, s: op.Solution) -> None:
    from src.ui import optimize_page as page
    if not s.solved:
        return _said(s, p)
    page._range_charts(p, "learn")


def learn() -> None:
    from src.ui import optimize_page as page
    titles = [t for t, _, _ in ol.LESSONS]
    n = titles.index(st.selectbox("Lesson", titles, key="op_l_lesson", help=tip("op_l_lesson")))
    _, text, make = ol.LESSONS[n]
    st.markdown(text)
    p = _fields() if n < 4 else make()
    if p is None:
        return
    if n == 6:
        a, b = st.columns(2)
        price = a.slider("Price of one hour of overtime", 0, 400, 50, 10, key="op_l_price", help=tip("op_l_price"))
        share = b.slider("Share of the best margin to keep", 80, 100, 95, 1, format="%d%%", key="op_l_share", help=tip("op_l_share")) / 100
        p = ol.two_goals(price)
    s = page._compared(p, {})[1]["As it is"]
    if n < 4:
        (_first, _second, _third, _fourth)[n](p, s)
    elif n == 4:
        _said(s, p)
        loose = op.solve(op.Problem(p.goal, tuple(op.Decision(d.name, d.worth, d.low, d.high) for d in p.decisions), p.limits, p.measure))
        rows = [("Without whole numbers", *loose.plan, loose.total, "Yes"), ("Rounded to the nearest", *loose.plan.round(), None, "No, 46 hours and only 45"), ("The best whole numbers", *s.plan, s.total, "Yes")]
        st.dataframe(pd.DataFrame(rows, columns=["Plan", *loose.plan.index, p.measure, "Possible?"]), hide_index=True, width="stretch")
    elif n == 5:
        _said(s, p)
        st.dataframe(s.conflict, hide_index=True, width="stretch")
        st.caption("Under lessons 1 to 4 you can start from a model without an answer, with a missing limit, or with several best plans, and change the numbers.")
    elif n == 6:
        first, second = ol.one_at_a_time(share)
        margin = lambda plan: 300 * plan["Chairs"] + 500 * plan["Tables"]
        rows = [("Highest margin alone", *first.plan, margin(first.plan)), (f"Overtime priced at {price}", *s.plan, margin(s.plan)), (f"At least {share:.0%} of the margin", *second.plan, margin(second.plan))]
        st.dataframe(pd.DataFrame(rows, columns=["Way", "Chairs", "Tables", "Overtime", "Margin"]).round(2), hide_index=True, width="stretch")
    elif n == 7:
        _said(s, p)
        _area(p, s, "words")
    with st.expander("The same in Python"):
        st.code(op.code(p), language="python")
