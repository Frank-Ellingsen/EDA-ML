"""More on the Optimization page: uncertain costs, jobs to days and people, curves, and how solvers work."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from types import SimpleNamespace

from src import decide_store, demo
from src import optimize as op
from src import optimize_assign as oa
from src import optimize_curve as oc
from src import optimize_lessons as ol
from src import optimize_models as om
from src import optimize_risk as ri
from src import optimize_solvers as so
from src import viz_style as ft
from src.glossary import tip
from src.ui.cache import cache_data

CURVE, HOW = "Curves and prices", "How solvers work"
JOBS = "Assign jobs"
VOLUME, PRICE = "The best volume when costs rise", "The best price when demand falls"


@cache_data(show_spinner="Trying 2,000 futures …", max_entries=12)
def _futures(p: op.Problem, plan: pd.Series, low: tuple, high: tuple, together: float, sure: float) -> tuple:
    f = ri.draws(low, high, together=together)
    return ri.measure(p, plan, f), *ri.safe(p, f, sure), ri.often(p, f)


@cache_data(show_spinner="Placing the jobs …", max_entries=12)
def _placed(p: op.Problem, seconds: int) -> op.Solution:
    return op.solve(p, seconds=seconds, value_of_limits=False)


@cache_data(show_spinner="Finding the smallest swings …", max_entries=12)
def _steady(returns: pd.DataFrame, target: float, most: float):
    return oc.least_variance(returns, target, most)


# ---- The same log as the Decide page ----------------------------------------------
def _log(key: str, title: str, measure: str, total: float, plan: str) -> None:
    now = st.session_state
    try:
        n = decide_store.save(title, SimpleNamespace(kind="Optimization", point=f"{measure}: {_say(total)}", measure=measure), SimpleNamespace(name=plan, rests_on="a model with limits", gain=total, low=None, high=None, cost=None),
                              now[f"op_{key}_choice"], now[f"op_{key}_why"], now[f"op_{key}_when"])
        now[f"opt_logged_{key}"] = (True, f"Written down as decision number {n}. See all of them on the Decide page.")
    except ValueError as e:
        now[f"opt_logged_{key}"] = (False, str(e))


def decision(key: str, title: str, measure: str, s: op.Solution) -> None:
    """Write down what was decided about the plan."""
    if demo.on():
        return
    done = s.plan[s.plan.abs() > 1e-7]
    plan = ", ".join(str(n) if s.problem.whole and v == 1 else f"{n} {_say(v)}" for n, v in done.head(12).items()) + (f" and {len(done) - 12} more" if len(done) > 12 else "")
    with st.expander("Write down the decision"):
        a, b = st.columns(2)
        a.radio("What is decided?", decide_store.CHOICES, key=f"op_{key}_choice", help=tip("op_choice"))
        b.date_input("Look at it again", None, key=f"op_{key}_when", help=tip("op_when"))
        st.text_input("Why?", key=f"op_{key}_why", help=tip("op_why"))
        st.button("Save in the decision log", key=f"btn_opt_log_{key}", on_click=_log, args=(key, title, measure, float(s.total), plan or "Nothing"), help=tip("btn_opt_log"))
        if said := st.session_state.pop(f"opt_logged_{key}", None):
            (st.success if said[0] else st.error)(said[1])


def _draw(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def _say(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.4g}"


# ---- Uncertain costs ------------------------------------------------------------
def uncertain(p: op.Problem, s: op.Solution, table: pd.DataFrame, key: str) -> None:
    """Below the best choice of projects: does it hold when the costs turn out differently?"""
    st.subheader("What if the costs are wrong?", help=tip("op_r_what"))
    a, b, c, d = st.columns(4)
    low = a.number_input("Cost can be lower by (%)", 0.0, 100.0, 10.0, 5.0, key=f"op_{key}_low", help=tip("op_r_low"))
    high = b.number_input("Cost can be higher by (%)", 0.0, 500.0, 30.0, 5.0, key=f"op_{key}_high", help=tip("op_r_high"))
    together = c.slider("How far costs move together (%)", 0, 90, 30, 10, key=f"op_{key}_together", help=tip("op_r_together")) / 100
    sure = d.slider("Stay within the money in (%) of the futures", 50, 99, 90, key=f"op_{key}_sure", help=tip("op_r_sure")) / 100
    names = [x.name for x in p.decisions]
    own = table.dropna(subset=["Project"]).assign(Project=lambda t: t.Project.astype(str).str.strip()).set_index("Project").reindex(names)
    lows, highs = (pd.to_numeric(own[c], errors="coerce") if c in own else pd.Series(np.nan, names) for c in (ri.LOW, ri.HIGH))
    try:
        now, safe, proven, often = _futures(p, s.plan, tuple(-lows.abs().fillna(low)), tuple(highs.fillna(high)), together, sure)
    except ValueError as e:
        st.info(str(e))
        return
    x, y, z = st.columns(3)
    x.metric("Chance that the best plan costs too much", f"{now.over:.0%}", help=tip("op_r_over"))
    if safe is None:
        y.metric("Safe plan", "None", help=tip("op_r_safe"))
        st.info(f"No choice of projects stays within the money in {sure:.0%} of the futures." if proven else "No safe plan was found within the time. Lower the share a little.")
    else:
        y.metric("The same for the safe plan", f"{safe.over:.0%}", f"{safe.over - now.over:+.0%}", delta_color="inverse", help=tip("op_r_safe"))
        z.metric("What the safety costs in value", f"{_say(now.value - safe.value)}", help=tip("op_r_price"))
        out, in_ = [n for n in names if now.plan[n] > safe.plan[n]], [n for n in names if now.plan[n] < safe.plan[n]]
        st.markdown(f"- The best plan goes over the money in **{now.over:.0%}** of 2,000 possible futures.\n" + ("- It is already safe enough, so nothing has to change." if not out and not in_ else f"- To be safe in {sure:.0%} of them: leave out **{', '.join(out) or 'nothing'}**" + (f" and take **{', '.join(in_)}** instead." if in_ else ".") + f" The value falls from {_say(now.value)} to {_say(safe.value)}."))
        if not proven:
            st.caption("The search stopped before it was proven that no safer plan is better.")
    always = often[often >= 0.9].index.tolist()
    order = often.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9.6, 0.4 * len(order) + 1.6))
    ax.barh(order.index, order * 100, height=0.62, color=[ft.TEAL if v >= 0.9 else "#c3c9ce" for v in order])
    for i, v in enumerate(order):
        ax.text(v * 100 + 1, i, f"{v:.0%}", va="center", fontsize=9, color=ft.INK)
    ax.set(xlim=(0, 110), xticks=[])
    ft.style_axes(ax, f"{' and '.join(always) if len(always) < 3 else ', '.join(always[:4])}{' …' if len(always) > 4 else ''} {'is' if len(always) == 1 else 'are'} right in nearly every future" if always else "No project is right in every future", "How often each project is in the best plan, if the costs had been known beforehand", grid_axis=None)
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    _draw(fig)
    with st.expander("Each limit"):
        st.dataframe(pd.concat([now.limits.assign(Plan="Best"), *([safe.limits.assign(Plan="Safe")] if safe else [])])[["Plan", *now.limits.columns]].style.format({"Chance over": "{:.0%}", **{c: _say for c in ("Available", "Estimate", "Expected", "In a bad case")}}), hide_index=True, width="stretch")
        st.caption("In a bad case: only one future in twenty is more expensive. Each cost is drawn from a triangle from low to high, with your estimate as the most likely.")


# ---- Two ways to measure risk -------------------------------------------------------
def variance(returns: pd.DataFrame, w: pd.Series, most: float, level: float) -> None:
    with st.expander("The same return with the smallest swings (variance)"):
        try:
            steady = _steady(returns, float(returns.mean() @ w) - 1e-7, most)
        except ValueError as e:
            st.info(str(e))
            return
        if steady is None:
            st.info("No portfolio reaches this return.")
            return
        st.markdown("**CVaR** looks only at the worst periods. **Variance**, the classic way, counts all swings, also the good ones. When the two give nearly the same shares, the choice of measure does not matter. When they differ, some asset has rare, large losses or gains.")
        t = pd.DataFrame({"Smallest loss in the worst periods": w, "Smallest swings": steady})
        st.dataframe((t[(t > 5e-4).any(axis=1)] * 100).round(1).rename_axis("Percent of the money"), width="stretch")
        rows = [(n, float(returns.mean() @ t[n]), float((returns @ t[n]).std()), om.risk(returns, t[n], level)[0]) for n in t]
        st.dataframe(pd.DataFrame(rows, columns=["Portfolio", "Average return (%)", "Swings (standard deviation, %)", "Average loss in the worst periods (%)"]).round(2), hide_index=True, width="stretch")


# ---- Jobs -------------------------------------------------------------------------
def jobs() -> None:
    from src.ui import optimize_page as page
    key = "p_jobs"
    page._saved(JOBS, key)
    st.caption("Which jobs to do, and on which day or by whom, when there are not enough hours for all. Each job is done in one place.")
    a, b = st.columns(2)
    every = a.checkbox("All the jobs must be done", key=f"op_{key}_all", help=tip("op_j_all"))
    seconds = b.slider("Longest search (seconds)", 5, 60, 15, 5, key=f"op_{key}_time", help=tip("op_j_time"))
    left, right = st.columns([2, 1])
    with left:
        work = page._table(key, pd.DataFrame({"Job": ["Roof", "Heating", "Doors", "Paint", "Lights", "Lift", "Windows", "Floor"], "Value": [90.0, 120, 40, 35, 50, 150, 70, 60], "Hours": [6.0, 7, 3, 4, 2, 8, 5, 5], "First": [np.nan, np.nan, 2, 3, np.nan, np.nan, np.nan, np.nan], "Last": [2.0] + [np.nan] * 7, "Must": [False, False, False, False, False, True, False, False], "Only on": [None] * 8}),
                           {"Job": page._text("Job", "Each needs its own name."), "Value": page._number("Value", "Income, or how important it is. Empty counts as 1, so that as many jobs as possible are done."), "Hours": page._number("Hours", "How long it takes, with travel.", min_value=0), "First": page._number("Earliest", "The first row in the other table it can be placed on, counted from 1. Empty means no limit.", min_value=1, step=1),
                            "Last": page._number("Latest", "The last row it can be placed on.", min_value=1, step=1), "Must": st.column_config.CheckboxColumn("Must", help="It is done even when other jobs give more."), "Only on": page._text("Only on", "The days or people that can take it, with ; between them. Empty means all.")})
    with right:
        room = page._table(f"{key}_room", pd.DataFrame({"Who or when": ["Monday", "Tuesday", "Wednesday"], "Hours": [8.0, 8.0, 8.0]}), {"Who or when": page._text("Who or when", "A day, a person or a team. In order of time if the jobs have an earliest or latest."), "Hours": page._number("Hours", "The hours there are.", min_value=0)})
    p = page._try(lambda: oa.assign(work, room, every))
    if not p:
        return
    s = _placed(p, seconds)
    st.subheader("The best plan")
    if not s.solved:
        st.warning("No plan keeps all the limits. There are too few hours for the jobs that must be done." if s.status == op.IMPOSSIBLE else "No plan was found within the time. Give the search more seconds, or make the problem smaller.")
        return
    t, load = oa.table(s, work), oa.load(s)
    done = int(t.Place.notna().sum())
    x, y, z = st.columns(3)
    x.metric("Value", f"{_say(s.total)}", help=tip("op_total"))
    y.metric("Jobs that are done", f"{done} of {len(t)}", help=tip("op_j_done"))
    z.metric("Furthest from the best possible", f"{s.gap:.1%}", help=tip("op_gap"))
    fig, ax = plt.subplots(figsize=(9.6, 0.5 * len(load) + 1.7))
    for i, place in enumerate(load.Place):
        at = 0.0
        for r in t[t.Place == place].itertuples():
            h = float(r.Hours or 0)
            ax.barh(i, h, left=at, height=0.6, color=ft.TEAL, edgecolor="white", lw=2)
            if h > 0.07 * max(load.Used + load.Free):
                ax.text(at + h / 2, i, str(r.Job)[:14], ha="center", va="center", fontsize=9, color="white")
            at += h
        ax.barh(i, load.Free[i], left=at, height=0.6, color="#e3e6e8", edgecolor="white", lw=2)
    ax.set_yticks(range(len(load)), load.Place)
    ax.invert_yaxis()
    free = load.Free.sum()
    ft.style_axes(ax, f"{done} of {len(t)} jobs fit, and {_say(free)} {'hour is' if free == 1 else 'hours are'} free", "Hours per day or person · grey: not used", grid_axis=None)
    fig.tight_layout()
    _draw(fig)
    out = t[t.Place.isna()]
    if len(out):
        st.markdown(f"**Left out:** {', '.join(out.Job.astype(str).head(20))}{' …' if len(out) > 20 else ''}. One more hour on a full day could make room for one of them; try it in the table.")
    st.dataframe(t, hide_index=True, width="stretch")
    st.download_button("Download the plan (CSV)", t.to_csv(index=False).encode("utf-8-sig"), "job_plan.csv", "text/csv", key="btn_opt_jobs", help=tip("btn_opt_jobs"))
    page._more(p, key, s, JOBS, {}, {"As it is": s}, page._typed([key, f"{key}_room"], [f"op_{key}_all", f"op_{key}_time"]))


# ---- Curves -----------------------------------------------------------------------
def curves(df) -> None:
    what = st.radio("Which question?", [VOLUME, PRICE], horizontal=True, key="op_l_curve", help=tip("op_l_curve"))
    (_volume if what == VOLUME else lambda: _price(df))()


def _volume() -> None:
    st.markdown(r"""In a linear model each unit costs the same. Often it does not: overtime, wear and discounts to sell more make the last unit dearer than the first. The profit is then a **curve**, and the best volume can lie in the middle and not in a corner.

$$\text{profit}(x) = p\,x - (F + c\,x + k\,x^2)$$

The curve is highest where it is flat, which is where its **derivative** is zero: $p - c - 2kx = 0$, so $x^* = \dfrac{p - c}{2k}$. In words: go on until one more unit costs as much as it gives.""")
    a, b, c, d = st.columns(4)
    price = a.number_input("Price per unit", 0.0, None, 60.0, key="op_l_c_price", help=tip("op_l_c_price"))
    fixed = b.number_input("Fixed cost", 0.0, None, 100.0, key="op_l_c_fixed", help=tip("op_l_c_fixed"))
    unit = c.number_input("Cost of the first unit", 0.0, None, 20.0, key="op_l_c_unit", help=tip("op_l_c_unit"))
    rising = d.number_input("How fast the cost rises", 0.001, None, 0.5, step=0.1, format="%.3f", key="op_l_c_rise", help=tip("op_l_c_rise"))
    most = a.number_input("Room for at most (optional)", 0.0, None, None, key="op_l_c_most", placeholder="No limit", help=tip("op_l_c_most"))
    r = oc.best_volume(price, fixed, unit, rising, most)
    x, top = r["volume"], r["profit"]
    end = max(2 * r["free"], x, 1.0) * 1.1
    grid = np.linspace(0, end, 300)
    fig, ax = plt.subplots(figsize=(9.6, 4))
    ax.plot(grid, [r["function"](v) for v in grid], color="#8a9299", lw=2)
    ax.plot([x], [top], "o", color=ft.TEAL, ms=11, mec="white", mew=2)
    ax.annotate(f"{_say(x)} units: {_say(top)}", (x, top), xytext=(0, 10), textcoords="offset points", ha="center", fontweight="bold", color=ft.INK)
    ax.axhline(0, color=ft.INK, lw=0.8)
    if most is not None and most < end:
        ax.axvline(most, color=ft.REFERENCE, ls="--", lw=1.2)
    ax.margins(y=0.15)
    ft.style_axes(ax, f"Make {_say(x)}. More than that costs more than it gives" if x and not r["worth"] else f"Make {_say(x)}: the limit stops you before the top" if x else "Make nothing: the first unit costs more than it gives", "Profit for each volume", xlabel="Units", grid_axis="y")
    fig.tight_layout()
    _draw(fig)
    if r["worth"] > 0:
        st.markdown(f"**One more unit of room is worth {_say(r['worth'])}.** This is the slope of the curve at the limit. It is called a **Lagrange multiplier**, and is the same idea as “worth of one more” in a linear model.")
    if x and top < 0:
        st.warning("The best volume still loses money. It loses less than making nothing, as long as the fixed cost must be paid anyway." if top > -fixed else "Making nothing is just as good.")


def _price(df) -> None:
    st.markdown(r"""A higher price gives more per unit but fewer buyers. With a straight demand line $q = a - b\,p$ the profit is $(p - c)(a - b\,p)$, and it is highest at $p^* = \tfrac{1}{2}\left(\tfrac{a}{b} + c\right)$: halfway between the cost and the price where nobody buys.""")
    from src.ui import facts
    numbers = [c for c in facts.measures(df) if df[c].nunique() >= 3] if df is not None else []
    own = len(numbers) >= 2 and st.toggle("Use columns from the open file", key="op_l_p_file", help=tip("op_l_p_file"))
    a, b, c = st.columns(3)
    if own:
        p_col = a.selectbox("Price", numbers, key="op_l_p_price", help=tip("op_l_p_price"))
        q_col = b.selectbox("Number sold", [n for n in numbers if n != p_col], key="op_l_p_sold", help=tip("op_l_p_sold"))
        t = df[[p_col, q_col]].dropna().set_axis(["Price", "Sold"], axis=1)
        t = t.sample(5000, random_state=42) if len(t) > 5000 else t
    else:
        from src.ui import optimize_page as page
        t = page._table("l_price", pd.DataFrame({"Price": [60.0, 80, 100, 120, 140, 160], "Sold": [790.0, 690, 640, 545, 490, 400]}), {"Price": page._number("Price", "A price you have tried."), "Sold": page._number("Sold", "How many were sold at that price, in periods of the same length.")})
    cost = c.number_input("Cost per unit", 0.0, None, 20.0, key="op_l_p_cost", help=tip("op_l_p_cost"))
    try:
        r = oc.best_price(t.Price, t.Sold, cost)
    except (ValueError, TypeError) as e:
        st.info(str(e))
        return
    x, y, z = st.columns(3)
    x.metric("Best price", f"{_say(r.price)}", help=tip("op_l_p_best"))
    y.metric("Most likely between", f"{_say(r.low)} and {_say(r.high)}", help=tip("op_l_p_range"))
    z.metric("Expected profit", f"{_say(r.profit)}", help=tip("op_l_p_profit"))
    grid = np.linspace(min(t.Price.min(), r.price) * 0.9, max(t.Price.max(), r.price) * 1.1, 200)
    fig, ax = plt.subplots(figsize=(9.6, 4))
    ax.axvspan(r.low, r.high, color=ft.TEAL, alpha=0.12, lw=0)
    ax.plot(grid, (grid - cost) * np.maximum(0, r.start - r.slope * grid), color="#8a9299", lw=2)
    ax.plot(t.Price, (t.Price - cost) * t.Sold, "o", color="#6b747b", ms=6, mec="white")
    ax.plot([r.price], [r.profit], "o", color=ft.TEAL, ms=11, mec="white", mew=2)
    ax.annotate(f"{_say(r.price)}", (r.price, r.profit), xytext=(0, 10), textcoords="offset points", ha="center", fontweight="bold", color=ft.INK)
    ax.margins(y=0.15)
    ft.style_axes(ax, f"The best price is about {_say(r.price)}", "Profit at each price · dots: what has been tried · shaded: where the best price most likely is", xlabel="Price", grid_axis="y")
    fig.tight_layout()
    _draw(fig)
    if r.outside:
        st.warning("The best price lies outside the prices that have been tried. The line may not hold there. Move a step in that direction and measure again.")
    st.caption(f"The price explains {r.share:.0%} of the variation in what is sold. Season, campaigns and competitors can have moved it too. An A/B test on the price tells more than old sales.")


# ---- How it works -------------------------------------------------------------------
def how() -> None:
    a, b, c = st.columns(3)
    saw = a.slider("Saw hours", 1, 10, 4, key="op_l_h_saw", help=tip("op_l_hours"))
    lathe = b.slider("Lathe hours", 2, 24, 12, key="op_l_h_lathe", help=tip("op_l_hours"))
    paint = c.slider("Paint hours", 4, 36, 18, key="op_l_h_paint", help=tip("op_l_hours"))
    p = ol.workshop(saw, lathe, paint)
    t, edge, inner = ol.corners(p), so.along_the_edge(p), so.through_the_middle(p)
    names = [d.name for d in p.decisions]
    middle = t[names].mean()
    ring = t.iloc[np.argsort(np.arctan2(t[names[1]] - middle.iloc[1], t[names[0]] - middle.iloc[0]))]
    st.markdown("#### 1 · Two ways to the same corner\n**Simplex** starts in a corner and walks along the edge to a better neighbour, until no neighbour is better. **Interior point** goes through the middle: coming close to a limit costs something, and that cost is made smaller step by step. Simplex gives exact corners and is quick to solve again after a small change. Interior point is often quicker on very large models.")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, way, title in ((axes[0], edge, f"Simplex: {len(edge) - 1} steps along the edge"), (axes[1], inner, "Interior point: through the middle")):
        ax.fill(ring[names[0]], ring[names[1]], color="#e3e6e8")
        ax.plot(way[names[0]], way[names[1]], "-o", color=ft.TEAL, lw=2, ms=6, mec="white")
        ax.plot([edge[names[0]].iloc[-1]], [edge[names[1]].iloc[-1]], "o", color=ft.NEGATIVE, ms=9, mec="white", mew=1.5)
        ft.style_axes(ax, title, "Grey: plans that are possible · red: the best", xlabel=names[0], ylabel=names[1] if ax is axes[0] else "", grid_axis=None)
    fig.tight_layout()
    _draw(fig)
    st.markdown("#### 2 · Whole numbers: split and drop\nWhen decisions must be whole, the solver first ignores that. If the answer has a part of a job in it, it splits in two: at most the number below, or at least the number above. Each branch is solved in the same way. A branch that cannot beat the best whole plan so far is dropped, and that is what saves the time. The method is called **branch and bound**.")
    tree = so.branches(ol.rounding())
    st.graphviz_chart(so.as_graph(tree), width="stretch")
    st.caption(f"{len(tree)} small problems were solved. The best is {tree[tree['What happened'].str.startswith('Whole')].Total.max():g}. “Furthest from the best possible” elsewhere on this page is the distance between the best whole plan and the best branch that is still open.")
    st.markdown("#### 3 · Which tool?")
    st.dataframe(so.TOOLS, hide_index=True, width="stretch")
    st.caption("All but Excel Solver are free. They can use the same solvers underneath, so the answer is the same; what differs is how you write the model.")
