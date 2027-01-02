"""Optimization: linear programming from the beginning, and the best plan for budgets, projects and portfolios."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

from src import demo
from src import infer
from src import optimize as op
from src import optimize_export as ox
from src import optimize_lessons as ol
from src import optimize_models as om
from src import optimize_risk as ri
from src import optimize_store as store
from src import powerbi_project as pb
from src import viz_style as ft
from src import viz_time as vt
from src.glossary import tip
from src.ui import optimize_more as more
from src.ui.cache import cache_data
from src.ui.lazy_tabs import lazy_tabs

LP, FIN, PRO, POR = "📐 Linear programming", "💰 Financial", "🛠️ Project", "📊 Portfolio"
LEARN, OWN = "Learn", "Make my own model"
SHARE, COVER, MARGIN = "Share a budget", "Cover a need at the lowest cost", "Use scarce resources for the best margin"
STAFF, TIME = "Staff each period", "Finish earlier"
PICK, SPREAD = "Choose projects", "Return against risk"
SCENARIOS = ["Scenario", "Limit", "New amount"]


# ---- Calculations that are kept ------------------------------------------------
@cache_data(show_spinner="Finding the best plan …", max_entries=12)
def _compared(p: op.Problem, scenarios: dict) -> tuple:
    return op.compare(p, scenarios)


@cache_data(show_spinner="Moving the limit step by step …", max_entries=12)
def _steps(p: op.Problem, limit: str, amounts: tuple) -> pd.DataFrame:
    return op.sweep(p, limit, amounts)


@cache_data(show_spinner="Trying how far the numbers can move …", max_entries=6)
def _ranges(p: op.Problem) -> tuple:
    s = op.solve(p)
    return op.worth_ranges(s), op.limit_ranges(s)


@cache_data(show_spinner="Making the files …", max_entries=4)
def _excel(p: op.Problem, scenarios: dict, title: str) -> bytes:
    table, found = op.compare(p, scenarios)
    return ox.excel(found["As it is"], table, title)


@cache_data(show_spinner="Making the files …", max_entries=4)
def _power_bi(p: op.Problem, scenarios: dict, title: str) -> bytes:
    return ox.power_bi(op.compare(p, scenarios)[1], title)


@cache_data(show_spinner="Finding the lowest risk for each return …", max_entries=6)
def _frontier(returns: pd.DataFrame, level: float, most: float) -> pd.DataFrame:
    return om.frontier(returns, level, most)


@cache_data(show_spinner="Finding the best portfolio …", max_entries=12)
def _portfolio(returns: pd.DataFrame, level: float, target: float, most: float):
    return om.best_spread(returns, level, target, most)


@cache_data(show_spinner="Making the files …", max_entries=4)
def _portfolio_files(returns: pd.DataFrame, weights: dict, most: float) -> tuple:
    found = om.as_allocation(returns, weights, most)
    rows = [{"Scenario": n, "Average return (%)": s.total, **s.plan.to_dict()} for n, s in found.items()]
    return ox.excel(next(iter(found.values())), pd.DataFrame(rows), "Portfolio"), ox.power_bi(found, "Portfolio")


# ---- Tables to type in ----------------------------------------------------------
def _set(key: str, df: pd.DataFrame) -> None:
    """A new number in the widget key makes the browser start again with this table."""
    st.session_state[f"opt_base_{key}"] = df.reset_index(drop=True)
    st.session_state[f"opt_round_{key}"] = st.session_state.get(f"opt_round_{key}", 0) + 1
    st.session_state.pop(f"opt_now_{key}", None)


def _table(key: str, start: pd.DataFrame, config: dict) -> pd.DataFrame:
    """A table to type in. What was typed is also there when the tab has been closed."""
    base, now = f"opt_base_{key}", f"opt_now_{key}"
    if base not in st.session_state:
        _set(key, start)
    elif f"opt_ed_{key}_{st.session_state[f'opt_round_{key}']}" not in st.session_state and now in st.session_state:
        _set(key, st.session_state[now])
    st.session_state[now] = st.data_editor(st.session_state[base], key=f"opt_ed_{key}_{st.session_state[f'opt_round_{key}']}", num_rows="dynamic", hide_index=True, width="stretch", column_config=config)
    return st.session_state[now]


def _number(label: str, help_: str, **more):
    return st.column_config.NumberColumn(label, help=help_, **more)


def _text(label: str, help_: str, **more):
    return st.column_config.TextColumn(label, help=help_, **more)


# ---- The answer -----------------------------------------------------------------
def _money(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{v:,.0f}" if abs(v) >= 1000 or float(v).is_integer() else f"{v:,.2f}"


def _draw(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def _default(s: op.Solution) -> pd.DataFrame:
    """10% more and less of the limit that matters most, as a start."""
    t = op.open_limits(s) if s.solved else pd.DataFrame()
    if t.empty:
        return pd.DataFrame({c: pd.Series(dtype=float if c == "New amount" else object) for c in SCENARIOS})
    r = t.loc[(t["Worth of one more"].fillna(0).abs() * t.Available.abs()).idxmax()]
    move = 0.1 * abs(r.Available) if not s.problem.whole else max(1.0, round(0.1 * abs(r.Available)))
    return pd.DataFrame({"Scenario": [f"More {r.Limit}", f"Less {r.Limit}"], "Limit": [r.Limit] * 2, "New amount": [r.Available + move, r.Available - move]})


def _scenarios(key: str, s: op.Solution) -> dict:
    names = [x.name for x in s.problem.limits if not x.firm]
    if not names:
        return {}
    st.markdown("**What if a limit changes?**")
    start = _default(s)
    mark, now = f"opt_start_{key}", st.session_state.get(f"opt_now_{key}_sc")
    before = st.session_state.get(mark)
    if before is not None and not before.equals(start) and (now is None or now.reset_index(drop=True).equals(before)):
        _set(f"{key}_sc", start)                       # nobody has changed it, so it follows the model
    st.session_state[mark] = start
    t = _table(f"{key}_sc", start, {"Scenario": _text("Scenario", "Give several rows the same name to change several limits at once."), "Limit": st.column_config.SelectboxColumn("Limit", options=names, help="The limit that changes."), "New amount": _number("New amount", "What the limit is in this scenario.")})
    out, skipped = {}, []
    for r in t.dropna(how="all").to_dict("records"):
        if any(pd.isna(r[c]) for c in SCENARIOS) or r["Limit"] not in names or str(r["Scenario"]).strip() == "As it is":
            skipped.append(str(r["Scenario"]))
        else:
            out.setdefault(str(r["Scenario"]).strip(), {})[r["Limit"]] = float(r["New amount"])
    if skipped:
        st.caption(f"Left out until the row is complete and the limit exists: {', '.join(skipped)}. “As it is” is taken.")
    return out


def _result(p: op.Problem, key: str, title: str, typed: dict, show=None) -> None:
    """Best plan, limits, scenarios, one limit step by step, ranges, code, saving and files. `show` draws the plan in its own way."""
    s = _compared(p, {})[1]["As it is"]
    st.subheader("The best plan")
    if not s.solved:
        st.warning(op.words(s)[0])
        for t in op.words(s)[1:]:
            st.markdown(f"- {t}")
        return
    limits = op.open_limits(s)
    a, b, c = st.columns(3)
    a.metric(p.measure, _money(s.total), help=tip("op_total"))
    b.metric("Bottlenecks", int(limits.Bottleneck.sum()), help=tip("op_bottlenecks"))
    c.metric("Furthest from the best possible", f"{s.gap:.1%}", help=tip("op_gap"))
    st.markdown("\n".join(f"- {t}" for t in op.words(s)[1:] if show is None or not t.startswith(("Do: ", "Leave out: "))))
    if show:
        show(s)
    elif (s.plan.abs() > 1e-7).any():
        done = s.plan[s.plan.abs() > 1e-7].sort_values(ascending=False).head(25)
        _draw(ft.ranked_barh(done, f"{done.index[0]} is the largest part of the plan", "The amount of each decision" + (" · the 25 largest" if len(done) == 25 else "")))
    if len(limits):
        st.markdown("**The limits**")
        st.dataframe(limits.style.format({c: "{:,.4g}" if limits[c].abs().max() < 1000 else "{:,.1f}" for c in ("Available", "Used", "Left", "Worth of one more")}, na_rep="–"), hide_index=True, width="stretch")
        st.caption("Worth of one more: how much the total changes with one more unit of the limit." + (" The plan has whole numbers, so it is found by solving again with one unit more." if p.whole else " It holds for small changes; see how far under Ranges."))
    scenarios = _scenarios(key, s)
    table, found = _compared(p, scenarios)
    if scenarios:
        st.dataframe(table.style.format({c: "{:,.4g}" if table[c].abs().max() < 1000 else "{:,.0f}" for c in table.columns if pd.api.types.is_numeric_dtype(table[c])}, na_rep="–"), hide_index=True, width="stretch")
        changes = table.set_index("Scenario").Change.iloc[1:].dropna().astype(float)
        if len(changes) and changes.abs().max() > 1e-9:
            _draw(_changes(changes, p))
    _step_by_step(p, key, limits)
    _more(p, key, s, title, scenarios, found, typed)


def _changes(changes: pd.Series, p: op.Problem):
    """More is red when the total is a cost, since overspend is always positive and red."""
    return ft.diverging_barh(changes, f"{changes.abs().idxmax()} changes the result most", f"{p.measure}: the scenario minus the model as it is", fmt="{:+,.0f}" if changes.abs().max() >= 1000 else "{:+,.2f}", positive_is_good=p.goal == op.MAX)


def _step_by_step(p: op.Problem, key: str, limits: pd.DataFrame) -> None:
    names = limits.sort_values("Bottleneck", ascending=False, kind="stable").Limit.tolist()
    if not names:
        return
    with st.expander("Move one limit step by step"):
        if not st.toggle("Show how the total follows the limit", key=f"op_{key}_steps", help=tip("op_steps")):
            return
        a, b = st.columns([2, 3])
        name = a.selectbox("Limit", names, key=f"op_{key}_move", help=tip("op_move"))
        reach = b.slider("How far", 10, 100, 50, 10, format="%d%%", key=f"op_{key}_reach", help=tip("op_reach")) / 100
        now = float(limits.set_index("Limit").Available[name])
        size = reach * (abs(now) or 10)
        amounts = np.linspace(now - size, now + size, 21)
        if p.whole and size >= 10:
            amounts = np.unique(np.round(amounts))
        t = _steps(p, name, tuple(map(float, amounts)))
        good = t.dropna()
        if good.empty:
            st.info("No plan is possible anywhere in this stretch.")
            return
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.plot(good.Amount, good.Total, "-o", color=ft.TEAL, ms=4)
        ax.axvline(now, color=ft.REFERENCE, ls="--", lw=1)
        ax.annotate("now", (now, 1), xycoords=("data", "axes fraction"), xytext=(4, -10), textcoords="offset points", color=ft.MUTED, fontsize=9)
        flat = abs(good.Total.iloc[-1] - good.Total.iloc[-2]) < 1e-9 * max(1, abs(good.Total.iloc[-1])) if len(good) > 1 else False
        ft.style_axes(ax, f"Beyond a point, more {name} changes nothing" if flat else f"How {p.measure.lower()} follows {name}", f"{p.measure} of the best plan for each amount" + (" · no plan is possible where the line is missing" if len(good) < len(t) else ""), xlabel=name, grid_axis="y")
        ax.yaxis.set_major_formatter(FuncFormatter(vt.compact))
        fig.tight_layout()
        _draw(fig)


def _more(p, key, s, title, scenarios, found, typed) -> None:
    if len(p.decisions) <= 30 and not p.whole:
        with st.expander("Ranges: how wrong can the numbers be?"):
            if st.toggle("Calculate the ranges", key=f"op_{key}_ranges", help=tip("op_ranges")):
                worth, amount = _ranges(p)
                word = lambda v: "no limit" if np.isinf(v) else f"{v:,.4g}" if abs(v) < 1000 else f"{v:,.0f}"
                st.markdown("**The plan stays the same while** the worth of one decision is between:")
                st.dataframe(worth.assign(From=worth.From.map(word), To=worth.To.map(word)), hide_index=True, width="stretch")
                if len(amount):
                    st.markdown("**One more unit is worth the same while** the limit is between:")
                    st.dataframe(amount.assign(From=amount.From.map(word), To=amount.To.map(word)), hide_index=True, width="stretch")
                st.caption("One number is moved at a time, with the others as they are.")
    if len(p.decisions) <= 60:
        with st.expander("The model as Python code"):
            st.code(op.code(p), language="python")
    with st.expander("Save and download", expanded=True):
        a, b, c = st.columns(3)
        a.download_button("Excel workbook", lambda: _excel(p, scenarios, title), f"{pb.file_name(title)}.xlsx", key=f"btn_opt_xl_{key}", on_click="ignore", help=tip("btn_opt_xl"))
        if clash := ox.clash(found):
            b.info(clash)
        else:
            b.download_button("Power BI project (zip)", lambda: _power_bi(p, scenarios, title), f"{pb.file_name(title)}_powerbi.zip", mime="application/zip", key=f"btn_opt_pbi_{key}", on_click="ignore", help=tip("btn_opt_pbi"))
        if demo.on():
            return
        name = st.text_input("Name of the model", title, key=f"op_{key}_name", help=tip("op_name"))
        everything = typed | {f"table:{key}_sc": st.session_state.get(f"opt_now_{key}_sc", pd.DataFrame(columns=SCENARIOS))}
        st.button("Save the model", key=f"btn_opt_save_{key}", on_click=_save, args=(key, name, title, p, scenarios, found, everything), help=tip("btn_opt_save"))
        if said := st.session_state.pop(f"opt_saved_{key}", None):
            (st.success if said[0] else st.error)(said[1])
    more.decision(key, title, p.measure, s)


def _save(key: str, name: str, *what) -> None:
    """Runs before the page is drawn, so the list of saved models has the new one at once."""
    try:
        store.save(name, *what)
        st.session_state[f"opt_saved_{key}"] = (True, f"{name} is saved on this machine.")
    except ValueError as e:
        st.session_state[f"opt_saved_{key}"] = (False, str(e))


def _opened(name: str) -> None:
    for k, v in store.typed(name).items():
        kind, k = k.split(":", 1)
        if kind == "table":
            _set(k, v)
        else:
            st.session_state[k] = v


def _saved(title: str, key: str) -> None:
    names = store.names(title)
    if not names:
        return
    with st.expander(f"Saved models ({len(names)})"):
        name = st.selectbox("Saved model", names, key=f"op_{key}_saved", help=tip("op_saved"))
        a, b, _ = st.columns([1, 1, 3])
        a.button("Open", key=f"btn_opt_open_{key}", on_click=_opened, args=(name,), help=tip("btn_opt_open"))
        b.button("Delete", key=f"btn_opt_delete_{key}", on_click=store.remove, args=(name,), help=tip("btn_opt_delete"))


def _typed(tables: list, values: list) -> dict:
    return {**{f"table:{k}": st.session_state[f"opt_now_{k}"] for k in tables}, **{f"value:{k}": st.session_state[k] for k in values if k in st.session_state}}


def _try(make):
    """The model, or None with the reason on the screen."""
    try:
        p = make()
        op.check(p)
        return p
    except (ValueError, TypeError) as e:
        st.info(str(e))
        return None


# ---- 1. Linear programming ------------------------------------------------------
def _area(p: op.Problem, s: op.Solution) -> None:
    """The feasible area for two decisions, with the best corner."""
    a, b = (d.name for d in p.decisions)
    far = max([1.0, *(abs(x.amount / v) for x in p.limits for v in x.terms.values() if v), *s.plan.abs()]) * 1.15
    t = ol.corners(p)
    never = len(t) < 3 or s.status == op.UNLIMITED
    if never:
        t = ol.corners(p, far)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    if len(t) > 2:
        ax.fill(t[a], t[b], color=ft.TEAL, alpha=0.15)
    ax.plot(t[a], t[b], "o", color=ft.TEAL, ms=5)
    right, top = max(t[a].max(), 1e-9) * 1.3, max(t[b].max(), 1e-9) * 1.3
    grid = np.linspace(0, right, 200)
    for x in p.limits:
        u, v = x.terms.get(a, 0.0), x.terms.get(b, 0.0)
        if v:
            y = (x.amount - u * grid) / v
            keep = (y >= 0) & (y <= top)
            if keep.any():
                ax.plot(grid[keep], y[keep], color=ft.NAVY, lw=1.3)
                ax.annotate(x.name, (grid[keep][len(grid[keep]) // 6], y[keep][len(grid[keep]) // 6]), xytext=(5, 5), textcoords="offset points", fontsize=9, color=ft.NAVY)
        elif u and 0 <= x.amount / u <= right:
            ax.axvline(x.amount / u, color=ft.NAVY, lw=1.3)
            ax.annotate(x.name, (x.amount / u, top * 0.93), xytext=(5, 0), textcoords="offset points", fontsize=9, color=ft.NAVY)
    wa, wb = (d.worth for d in p.decisions)
    for share in (0.5, 0.75, 1.0):
        if wb:
            y = (s.total * share - wa * grid) / wb
            keep = (y >= 0) & (y <= top)
            ax.plot(grid[keep], y[keep], ls="--", lw=1, color=ft.WARNING)
    x, y = s.plan[a], s.plan[b]
    ax.plot([x], [y], "o", color=ft.NEGATIVE, ms=10)
    ax.annotate(f"Best: {x:g} and {y:g}", (x, y), xytext=(10, 8), textcoords="offset points", fontweight="bold", color=ft.INK)
    ax.set(xlim=(0, right), ylim=(0, top))
    ft.style_axes(ax, f"The best plan is {x:g} {a} and {y:g} {b}", f"Coloured: plans that keep all the limits · dashed: the same {p.measure.lower()}", xlabel=a, ylabel=b, grid_axis="both")
    fig.tight_layout()
    _draw(fig)


def _learn() -> None:
    titles = [t for t, _, _ in ol.LESSONS]
    n = titles.index(st.selectbox("Lesson", titles, key="op_l_lesson", help=tip("op_l_lesson")))
    _, text, make = ol.LESSONS[n]
    st.markdown(text)
    p = make()
    if n in (0, 2):
        a, b, c = st.columns(3)
        p = ol.workshop(a.slider("Saw hours", 1, 10, 4, key="op_l_saw", help=tip("op_l_hours")), b.slider("Lathe hours", 2, 24, 12, key="op_l_lathe", help=tip("op_l_hours")), c.slider("Paint hours", 4, 36, 18, key="op_l_paint", help=tip("op_l_hours")))
    if n == 6:
        a, b = st.columns(2)
        price = a.slider("Price of one hour of overtime", 0, 400, 50, 10, key="op_l_price", help=tip("op_l_price"))
        share = b.slider("Share of the best margin to keep", 80, 100, 95, 1, format="%d%%", key="op_l_share", help=tip("op_l_share")) / 100
        p = ol.two_goals(price)
    s = _compared(p, {})[1]["As it is"]
    if n != 6:
        st.markdown("**The answer**\n" + "\n".join(f"- {t}" for t in op.words(s)))
    if n in (0, 7) and s.solved:
        _area(p, s)
    elif n == 1:
        st.dataframe(ol.corners(p), hide_index=True, width="stretch")
        st.caption("All the corners. The best plan is the one with the highest margin.")
    elif n == 2:
        st.dataframe(s.limits, hide_index=True, width="stretch")
        st.caption("Move a slider one step, and see the total change by what the table says.")
    elif n == 3:
        worth, amount = _ranges(p)
        st.dataframe(worth, hide_index=True, width="stretch")
        st.dataframe(amount, hide_index=True, width="stretch")
    elif n == 4:
        loose = op.solve(op.Problem(p.goal, tuple(op.Decision(d.name, d.worth, d.low, d.high) for d in p.decisions), p.limits, p.measure))
        rows = [("Without whole numbers", *loose.plan, loose.total, "Yes"), ("Rounded to the nearest", *loose.plan.round(), None, "No, 46 hours and only 45"), ("The best whole numbers", *s.plan, s.total, "Yes")]
        st.dataframe(pd.DataFrame(rows, columns=["Plan", *loose.plan.index, p.measure, "Possible?"]), hide_index=True, width="stretch")
    elif n == 5:
        st.dataframe(s.conflict, hide_index=True, width="stretch")
    elif n == 6:
        first, second = ol.one_at_a_time(share)
        margin = lambda plan: 300 * plan["Chairs"] + 500 * plan["Tables"]
        rows = [("Highest margin alone", *first.plan, margin(first.plan)), (f"Overtime priced at {price}", *s.plan, margin(s.plan)), (f"At least {share:.0%} of the margin", *second.plan, margin(second.plan))]
        st.dataframe(pd.DataFrame(rows, columns=["Way", "Chairs", "Tables", "Overtime", "Margin"]).round(2), hide_index=True, width="stretch")
    with st.expander("The same in Python"):
        st.code(op.code(p), language="python")


def _own(key: str, title: str, goal: str | None, measure: str, options: pd.DataFrame, limits: pd.DataFrame, df, say: str) -> None:
    """Two tables: what you can choose, and the limits with what each choice uses."""
    _saved(title, key)
    _fill(key, df)
    values = []
    if goal is None:
        a, b = st.columns(2)
        goal = a.radio("The total should be", [op.MAX, op.MIN], horizontal=True, key=f"op_{key}_goal", help=tip("op_goal"))
        measure = b.text_input("What is the total called?", "Margin", key=f"op_{key}_measure", help=tip("op_measure")).strip() or "Total"
        values = [f"op_{key}_goal", f"op_{key}_measure"]
    st.markdown("**What you can choose**")
    options = _table(f"{key}_o", options, {"Name": _text("Name", "Each choice needs its own name."), "Worth": _number(say, "What one unit adds to the total."), "Lowest": _number("Lowest", "Empty means 0."), "Highest": _number("Highest", "Empty means no limit."), "Kind": st.column_config.SelectboxColumn("Kind", options=[op.NUMBER, op.WHOLE, op.YES_NO], help="Whole number for people and machines. Yes or no for choices.")})
    names = list(dict.fromkeys(str(n).strip() for n in options.Name.dropna() if str(n).strip() and str(n).strip() not in om.LIMITS))
    now = st.session_state.get(f"opt_now_{key}_l", st.session_state.get(f"opt_base_{key}_l", limits))
    if list(now.columns) != [*om.LIMITS, *names]:
        _set(f"{key}_l", om.fit(now, names))
    st.markdown("**The limits, and how much one unit of each choice uses**")
    limits = _table(f"{key}_l", limits, {"Limit": _text("Limit", "Such as hours, money, or a need that must be covered."), "Rule": st.column_config.SelectboxColumn("Rule", options=[op.AT_MOST, op.AT_LEAST, op.EXACTLY], help="At most for what you have. At least for what you need."), "Amount": _number("Amount", "How much there is, or how much is needed.")})
    st.caption("An empty cell under a choice means that it does not use that limit. An empty amount stops the calculation.")
    p = _try(lambda: om.from_tables(goal, measure, options, limits))
    if p:
        _result(p, key, title, _typed([f"{key}_o", f"{key}_l"], values))


def _fill(key: str, df) -> None:
    if df is None:
        return
    names, nums = om.suggest(df)
    if not names or not nums:
        return
    with st.expander("Fill in from the open file"):
        a, b, c = st.columns(3)
        name = a.selectbox("One choice per", names, key=f"op_{key}_f_name", help=tip("op_f_name"))
        worth = b.selectbox("What one unit is worth", nums, key=f"op_{key}_f_worth", help=tip("op_f_worth"))
        uses = c.multiselect("What one unit uses", nums, [n for n in nums if n != worth][:2], key=f"op_{key}_f_uses", help=tip("op_f_uses"))

        def fill():
            try:
                o, l = om.options_from_file(df, name, worth, uses)
                _set(f"{key}_o", o)
                _set(f"{key}_l", l)
            except ValueError as e:
                st.session_state[f"opt_said_{key}"] = str(e)
        st.button("Fill in", key=f"btn_opt_fill_{key}", on_click=fill, help=tip("btn_opt_fill"))
        if said := st.session_state.pop(f"opt_said_{key}", None):
            st.info(said)
        st.caption("The averages per group are filled in. You must type the amount of each limit yourself, since the file cannot know it.")


def _linear(df) -> None:
    what = st.radio("What do you want to do?", [LEARN, OWN, more.CURVE, more.HOW], horizontal=True, key="op_l_what", help=tip("op_l_what"))
    if what != OWN:
        {LEARN: _learn, more.CURVE: lambda: more.curves(df), more.HOW: more.how}[what]()
        return
    p = ol.workshop()
    _own("l_own", OWN, None, "Margin", _options(p), _limits(p), df, "Worth per unit")


def _options(p: op.Problem) -> pd.DataFrame:
    return pd.DataFrame({"Name": [d.name for d in p.decisions], "Worth": [float(d.worth) for d in p.decisions], "Lowest": [d.low for d in p.decisions], "Highest": [np.nan if d.high is None else d.high for d in p.decisions], "Kind": [d.kind for d in p.decisions]})


def _limits(p: op.Problem) -> pd.DataFrame:
    return pd.DataFrame([{"Limit": x.name, "Rule": x.sense, "Amount": float(x.amount), **{d.name: float(x.terms[d.name]) if d.name in x.terms else np.nan for d in p.decisions}} for x in p.limits])


# ---- 2. Financial ----------------------------------------------------------------
def _financial(df) -> None:
    what = st.radio("What do you want to decide?", [SHARE, COVER, MARGIN], horizontal=True, key="op_f_what", help=tip("op_f_what"))
    if what == COVER:
        p = op.Problem(op.MIN, (op.Decision("Supplier A", 420, 0, 500), op.Decision("Supplier B", 390, 0, 300), op.Decision("Own production", 350, 100, 250)),
                       (op.Limit("Units needed", {"Supplier A": 1, "Supplier B": 1, "Own production": 1}, op.AT_LEAST, 800), op.Limit("Certified units", {"Supplier A": 1, "Own production": 1}, op.AT_LEAST, 450), op.Limit("Own hours", {"Own production": 2}, op.AT_MOST, 440)))
        _own("f_cover", COVER, op.MIN, "Cost", _options(p), _limits(p), df, "Cost per unit")
    elif what == MARGIN:
        p = op.Problem(op.MAX, (op.Decision("Product A", 120, 0, 80), op.Decision("Product B", 90, 0, 120), op.Decision("Product C", 150, 10, 60)),
                       (op.Limit("Machine hours", {"Product A": 2, "Product B": 1, "Product C": 3}, op.AT_MOST, 300), op.Limit("People hours", {"Product A": 1, "Product B": 1.5, "Product C": 2}, op.AT_MOST, 260)))
        _own("f_margin", MARGIN, op.MAX, "Margin", _options(p), _limits(p), df, "Margin per unit")
    else:
        _share(df)


def _share(df) -> None:
    key = "f_share"
    _saved(SHARE, key)
    if df is not None:
        names, nums = om.suggest(df)
        if names and nums:
            with st.expander("Fill in from the open file"):
                a, b, c, d = st.columns(4)
                group = a.selectbox("One unit per", names, key=f"op_{key}_f_name", help=tip("op_f_name"))
                cost = b.selectbox("What is spent", nums, key=f"op_{key}_f_cost", help=tip("op_f_cost"))
                gives = c.selectbox("What comes out of it", ["I will type it", *(n for n in nums if n != cost)], key=f"op_{key}_f_gives", help=tip("op_f_gives"))
                room = d.slider("Room to move", 5, 100, 20, 5, format="%d%%", key=f"op_{key}_f_room", help=tip("op_f_room")) / 100

                def fill():
                    try:
                        t = om.budget_from_file(df, group, cost, None if gives == "I will type it" else gives, room)
                        _set(key, t)
                        st.session_state[f"op_{key}_total"] = float(t.Now.sum())
                    except ValueError as e:
                        st.session_state[f"opt_said_{key}"] = str(e)
                st.button("Fill in", key=f"btn_opt_fill_{key}", on_click=fill, help=tip("btn_opt_fill"))
                if said := st.session_state.pop(f"opt_said_{key}", None):
                    st.info(said)
                st.caption("The return is the average so far. The next part of a budget often gives less than the average, so adjust it, or use a step.")
    a, b = st.columns(2)
    if f"op_{key}_total" not in st.session_state:
        st.session_state[f"op_{key}_total"] = 1000.0
    total = a.number_input("The whole budget", min_value=0.0, step=100.0, key=f"op_{key}_total", help=tip("op_f_total"))
    all_of_it = b.checkbox("All of it must be used", key=f"op_{key}_all", help=tip("op_f_all"))
    start = pd.DataFrame({"Unit": ["North", "South", "East", "West"], "Now": [300.0, 300, 200, 200], "Return": [1.8, 1.4, 1.1, 1.5], "Lowest": [200.0, 200, 150, 100], "Highest": [500.0, 450, 400, 350], "Step": [350, np.nan, np.nan, 250], "Return above": [1.2, np.nan, np.nan, 1.0]})
    units = _table(key, start, {"Unit": _text("Unit", "Department, project, channel or anything that gets money."), "Now": _number("Now", "What it has today. Only used to show the change."), "Return": _number("Return per 1 spent", "What you get for each 1 you spend. It can be money, or a score you have agreed on."), "Lowest": _number("Lowest", "Empty means 0."), "Highest": _number("Highest", "Empty means the whole budget."), "Step": _number("Less effect above", "Above this amount, more money helps less. Can be empty."), "Return above": _number("Return above it", "What each 1 gives above that amount. Must be lower.")})
    p = _try(lambda: om.budget(units, total, all_of_it))
    if not p:
        return

    def show(s):
        t = om.budget_plan(s, units)
        st.dataframe(t.style.format({c: "{:,.0f}" for c in ("Now", "Plan", "Change")}, na_rep="–"), hide_index=True, width="stretch")
        change = t.set_index("Unit").Change.dropna()
        if len(change) and change.abs().max() > 1e-6:
            _draw(ft.diverging_barh(change, f"{change.idxmax()} gets more" if change.max() > 1e-6 else f"{change.idxmin()} gets less", "The plan minus what each unit has now"))
    _result(p, key, SHARE, _typed([key], [f"op_{key}_total", f"op_{key}_all"]), show)


# ---- 3. Project -------------------------------------------------------------------
def _project(df) -> None:
    what = st.radio("What do you want to plan?", [STAFF, TIME, more.JOBS], horizontal=True, key="op_p_what", help=tip("op_p_what"))
    {STAFF: _staffing, TIME: _schedule, more.JOBS: more.jobs}[what]()


def _staffing() -> None:
    key = "p_staff"
    _saved(STAFF, key)
    st.caption("How many people to have in each period, and when to use overtime, hired help or a queue instead.")
    fields = [("start", "People at the start", 8.0, 1.0), ("hours", "Hours per person and period", 150.0, 5.0), ("pay", "Cost per person and period", 60000.0, 1000.0), ("hire", "Cost of hiring one", 30000.0, 1000.0), ("leave", "Cost of letting one go", 40000.0, 1000.0), ("over", "Overtime, highest share (%)", 10.0, 5.0), ("overcost", "Cost per hour of overtime", 600.0, 10.0), ("helpcost", "Cost per hour of hired help", 850.0, 10.0), ("latecost", "Cost per hour that waits a period", 100.0, 10.0), ("most", "Most people there is room for", 20.0, 1.0)]
    v, boxes = {}, st.columns(5)
    for i, (k, label, value, step) in enumerate(fields):
        v[k] = boxes[i % 5].number_input(label, min_value=0.0, value=value, step=step, key=f"op_{key}_{k}", help=tip(f"op_p_{k}"))
    a, b, c = st.columns(3)
    help_ = a.checkbox("Help can be hired", True, key=f"op_{key}_help", help=tip("op_p_help"))
    wait = b.checkbox("Work can wait", True, key=f"op_{key}_wait", help=tip("op_p_wait"))
    whole = c.checkbox("Whole people only", True, key=f"op_{key}_whole", help=tip("op_p_whole"))
    needs = _table(key, pd.DataFrame({"Period": ["January", "February", "March", "April", "May", "June"], "Hours": [1100.0, 1250, 1800, 2100, 1500, 1000]}), {"Period": _text("Period", "In order. Each needs its own name."), "Hours": _number("Hours of work", "How much work there is in the period.", min_value=0)})
    p = _try(lambda: om.staffing(needs, v["start"], v["hours"], v["pay"], v["hire"], v["leave"], v["over"] / 100, v["overcost"], v["helpcost"] if help_ else None, v["latecost"] if wait else None, v["most"], whole))
    if not p:
        return

    def show(s):
        t = om.staffing_plan(s)
        st.dataframe(t.style.format({c: "{:,.0f}" if c in ("Hire", "Let go") or whole and c == "Staff" else "{:,.1f}" for c in t.columns[1:]}), hide_index=True, width="stretch")
        need = {str(r["Period"]).strip(): float(r["Hours"]) for r in needs.dropna().to_dict("records")}
        parts = [("Own people", t.Staff * v["hours"], ft.TEAL), ("Overtime", t["Overtime hours"], ft.WARNING)] + ([("Hired help", t["Hired help hours"], ft.NAVY)] if help_ and t["Hired help hours"].sum() > 0 else [])
        fig, ax = plt.subplots(figsize=(10, 4))
        floor = np.zeros(len(t))
        for name, hours, color in parts:
            ax.bar(t.Period, hours, bottom=floor, color=color, label=name, width=0.6)
            floor += hours.to_numpy()
        ax.plot(t.Period, [need[x] for x in t.Period], "D", color=ft.INK, ms=6, label="Work to be done", ls="none")
        ax.legend(frameon=False, ncols=4, loc="upper left", bbox_to_anchor=(0, -0.1), fontsize=9)
        low, high = t.Staff.min(), t.Staff.max()
        ft.style_axes(ax, f"The staff is between {low:,.0f} and {high:,.0f}" if high > low else f"The staff stays at {high:,.0f}", "Hours per period · work above the bar waits, and a bar above the mark has room to spare", grid_axis="y")
        fig.tight_layout()
        _draw(fig)
    _result(p, key, STAFF, _typed([key], [f"op_{key}_{k}" for k in [*(f[0] for f in fields), "help", "wait", "whole"]]), show)


def _schedule() -> None:
    key = "p_time"
    _saved(TIME, key)
    st.caption("Which activities to speed up, when each saved day costs something and each day the project lasts also costs something.")
    a, b, c = st.columns(3)
    daily = a.number_input("Cost per day the project lasts", min_value=0.0, value=12000.0, step=1000.0, key=f"op_{key}_daily", help=tip("op_p_daily"))
    due = b.checkbox("There is a deadline", key=f"op_{key}_due", help=tip("op_p_due"))
    last = c.number_input("Deadline, in days", min_value=1.0, value=30.0, step=1.0, key=f"op_{key}_last", disabled=not due, help=tip("op_p_last"))
    start = pd.DataFrame({"Activity": ["Plan", "Order", "Build", "Train", "Test", "Start up"], "Days": [6.0, 8, 12, 7, 6, 3], "Shortest": [4.0, 5, 8, 5, 4, 3], "Cost per day saved": [9000.0, 15000, 11000, 6000, 8000, np.nan], "After": [None, "Plan", "Order", "Plan", "Build", "Test; Train"]})
    work = _table(key, start, {"Activity": _text("Activity", "Each needs its own name."), "Days": _number("Normal days", "How long it takes without speeding up.", min_value=0), "Shortest": _number("Shortest days", "Empty means that it cannot be made shorter.", min_value=0), "Cost per day saved": _number("Cost per day saved", "The extra cost of one day less.", min_value=0), "After": _text("After", "The activities that must be finished first, with ; between them.")})
    p = _try(lambda: om.schedule(work, daily, last if due else None))
    if not p:
        return

    def show(s):
        before, after = om.timetable(work), om.timetable(work, om.days_saved(s))
        was, now = before.End.max(), after.End.max()
        x, y, z = st.columns(3)
        x.metric("Days", f"{now:g}", f"{now - was:+g} days", delta_color="inverse", help=tip("op_p_days"))
        y.metric("Cost of saving days", _money(s.total - daily * s.plan["Project days"]), help=tip("op_p_saving"))
        z.metric("Cost without saving days", _money(was * daily), f"{s.total - was * daily:+,.0f} with the plan", delta_color="inverse", help=tip("op_p_before"))
        fig, ax = plt.subplots(figsize=(10, max(2.5, 0.42 * len(after) + 1.2)))
        ax.barh(after.Activity, after.End - after.Start, left=after.Start, color=np.where(after.Critical, ft.NEGATIVE, ft.TEAL), height=0.55)
        ax.barh(after.Activity, after.Slack, left=after.End, color=ft.REFERENCE, alpha=0.25, height=0.55)
        ax.invert_yaxis()
        ft.style_axes(ax, f"{int(after.Critical.sum())} of {len(after)} activities decide when the project ends", "Red: critical, any delay moves the end · grey: how long it can slip", xlabel="Day", grid_axis="x")
        fig.tight_layout()
        _draw(fig)
        st.dataframe(after.assign(Critical=after.Critical.map({True: "Yes", False: "No"})).round(2), hide_index=True, width="stretch")
    _result(p, key, TIME, _typed([key], [f"op_{key}_{k}" for k in ("daily", "due", "last")]), show)


# ---- 4. Portfolio -----------------------------------------------------------------
def _portfolios(df) -> None:
    if st.radio("What do you want to invest in?", [PICK, SPREAD], horizontal=True, key="op_i_what", help=tip("op_i_what")) == PICK:
        _choose()
    else:
        _spread(df)


def _choose() -> None:
    key = "i_pick"
    _saved(PICK, key)
    a, b = st.columns(2)
    first = a.number_input("Money available in year 1", min_value=0.0, value=500.0, step=10.0, key=f"op_{key}_y1", help=tip("op_i_money"))
    second = b.number_input("Money available in year 2", min_value=0.0, value=300.0, step=10.0, key=f"op_{key}_y2", help=tip("op_i_money"))
    start = pd.DataFrame({"Project": ["New system", "Training", "Solar roof", "Heat pump", "Web shop", "Warehouse"], "Value": [180.0, 60, 90, 110, 140, 200], "Cost year 1": [200.0, 40, 120, 150, 110, 260], "Cost year 2": [80.0, 20, 10, 20, 90, 120], "Must": [False] * 6, "Needs": [None, "New system", None, None, "New system", None], "Only one of": [None, None, "Energy", "Energy", None, None], ri.LOW: [np.nan] * 6, ri.HIGH: [50.0, np.nan, np.nan, np.nan, 60, np.nan]})
    with st.expander("More limits, such as people or hours"):
        extra = _table(f"{key}_more", pd.DataFrame({"Limit": pd.Series(dtype=object), "Amount": pd.Series(dtype=float)}), {"Limit": _text("Limit", "Such as Project managers. It becomes a column in the table below, where you type what each project needs."), "Amount": _number("Amount", "How much there is.", min_value=0)})
        st.caption("Each limit becomes a column in the table below.")
    extra = {str(r["Limit"]).strip(): float(r["Amount"]) for r in extra.dropna().to_dict("records") if str(r["Limit"]).strip() and str(r["Limit"]).strip() not in start}
    now = st.session_state.get(f"opt_now_{key}", st.session_state.get(f"opt_base_{key}", start))
    wanted = [*(c for c in now if c in start), *extra]
    if list(now.columns) != wanted:
        _set(key, now.reindex(columns=wanted).fillna(dict.fromkeys([c for c in extra if c not in now], 0.0)))
    t = _table(key, start, {**{c: _number(c, "How much of this limit the project needs.") for c in extra}, ri.LOW: _number(ri.LOW, "How much cheaper it can be. Empty uses the common number below."), ri.HIGH: _number(ri.HIGH, "How much more expensive it can be. Empty uses the common number below."), "Project": _text("Project", "Each needs its own name."), "Value": _number("Value", "Net present value, or a score you have agreed on. Must already have the costs taken out."), "Cost year 1": _number("Cost year 1", "0 if it costs nothing that year."), "Cost year 2": _number("Cost year 2", "0 if it costs nothing that year."), "Must": st.column_config.CheckboxColumn("Must be done", help="Such as a legal requirement."), "Needs": _text("Needs", "Another project that must be chosen too. Use ; between several."), "Only one of": _text("Only one of", "Give alternatives the same word, and at most one of them is chosen.")})
    p = _try(lambda: om.choose(t, {"Cost year 1": first, "Cost year 2": second, **{c: v for c, v in extra.items() if c in t}}))
    if not p:
        return

    def show(s):
        d = t.dropna(subset=["Project"]).assign(Chosen=lambda x: x.Project.astype(str).str.strip().map(s.plan).map({1.0: "Yes", 0.0: "No"}))
        st.dataframe(d[["Project", "Chosen", "Value", "Cost year 1", "Cost year 2", *extra]].sort_values(["Chosen", "Value"], ascending=False), hide_index=True, width="stretch")
        st.caption("The best choice is not always the projects with the highest value, or the highest value per cost, since they must fit together within the money.")
        more.uncertain(p, s, t, key)
        st.subheader("If you have more or less")
    _result(p, key, PICK, _typed([key, f"{key}_more"], [f"op_{key}_{k}" for k in ("y1", "y2", "low", "high", "together", "sure")]), show)


def _wide(df) -> tuple | None:
    """(one column per asset in time order, name of the date column), from a file with one column or one row per asset."""
    dates, (names, nums) = infer.date_columns(df), om.suggest(df)
    date = dates[0] if dates else None
    long = date is not None and df[date].duplicated().any() and bool(names)
    a, b = st.columns(2)
    by = a.selectbox("How is the file laid out?", ["One column per asset", *(f"One row per asset and date, named in {n}" for n in names)], index=1 if long else 0, key="op_i_layout", help=tip("op_i_layout")) if date else "One column per asset"
    if by != "One column per asset":
        name = names[["One column per asset", *(f"One row per asset and date, named in {n}" for n in names)].index(by) - 1]
        value = b.selectbox("Price or return", nums, key="op_i_value", help=tip("op_i_value"))
        d = df.assign(**{"\0d": infer.parse_dates(df[date])}).dropna(subset=["\0d"])
        wide = d.pivot_table(index="\0d", columns=name, values=value, aggfunc="last", observed=True).sort_index()
        options = [str(c) for c in wide.notna().sum().sort_values(ascending=False).index]
        wide.columns = [str(c) for c in wide.columns]
    else:
        wide = df.assign(**{"\0d": infer.parse_dates(df[date])}).sort_values("\0d", kind="stable") if date else df
        options = nums
    usual = options[:6] if date and len(options) > 1 else []
    chosen = st.multiselect("What you can invest in", options, usual, key=f"op_i_assets_{by}", help=tip("op_i_assets"))
    if not date:
        st.caption("No date was found in the file. The rows are then taken to be in time order.")
    if len(chosen) < 2:
        st.info("Choose at least two columns that each hold the price or the return of something you can invest in.")
        return None
    return wide[chosen].set_axis([str(c) for c in chosen], axis=1), date


def _spread(df) -> None:
    st.caption("Shares the money between assets so that the average loss in the worst periods (CVaR) is as low as possible for the return you ask for.")
    if df is None:
        st.info("This needs a file with prices or returns over time. Choose one under **Dataset** in the menu on the left, or upload one.")
        return
    got = _wide(df)
    if got is None:
        return
    wide, _ = got
    a, b, c = st.columns(3)
    prices = a.radio("The columns are", ["Prices", "Returns in percent"], index=0 if om.looks_like_prices(wide) else 1, horizontal=True, key=f"op_i_kind_{'_'.join(wide.columns)}", help=tip("op_i_kind")) == "Prices"
    level = b.select_slider("Look at the worst", [0.8, 0.9, 0.95, 0.99], 0.95, format_func=lambda v: f"{1 - v:.0%} of the periods", key="op_i_level", help=tip("op_i_level"))
    least = int(np.ceil(100 / wide.shape[1]))
    most = c.slider("Most in one asset", least, 100, 100, format="%d%%", key=f"op_i_most_{wide.shape[1]}", help=tip("op_i_most")) / 100 if least < 100 else 1.0
    try:
        returns, lost = om.returns_from(wide, prices)
        front = _frontier(returns, level, most)
    except ValueError as e:
        st.info(str(e))
        return
    if lost:
        st.caption(f"{lost} rows are left out, since a number is missing in one of the columns.")
    cases = (1 - level) * len(returns)
    if cases < 10:
        st.warning(f"The worst {1 - level:.0%} of {len(returns)} periods is only {cases:.1f} periods. The risk is very uncertain. Use more periods, or look at a larger share.")
    low, high = float(front.Return.min()), float(front.Return.max())
    target = low
    if high - low > 1e-6:
        target = low + (high - low) * st.slider("From the safest to the highest return", 0, 100, 50, 5, format="%d%%", key="op_i_target", help=tip("op_i_target")) / 100
    w = _portfolio(returns, level, target - 1e-7, most)
    if w is None:
        st.info("No portfolio reaches this return. Choose a lower one.")
        return
    equal = pd.Series(1 / len(w), w.index)
    (loss, edge), (other, _) = om.risk(returns, w, level), om.risk(returns, equal, level)
    st.subheader("The best portfolio")
    x, y, z = st.columns(3)
    x.metric("Average return per period", f"{returns.mean() @ w:.2f}%", f"{returns.mean() @ w - returns.mean().mean():+.2f} against equal parts", help=tip("op_i_return"))
    y.metric("Average loss in the worst periods", f"{loss:.2f}%", f"{loss - other:+.2f} against equal parts", delta_color="inverse", help=tip("op_i_cvar"))
    z.metric("Loss passed only in the worst periods", f"{edge:.2f}%", help=tip("op_i_var"))
    shown = (w[w > 5e-4] * 100).sort_values(ascending=False)
    _draw(ft.ranked_barh(shown, f"{shown.index[0]} gets the largest part", "Percent of the money"))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(front.Risk, front.Return, "-o", color=ft.TEAL, ms=4)
    for px, py, text, color in ((loss, float(returns.mean() @ w), "Chosen", ft.NEGATIVE), (other, float(returns.mean().mean()), "Equal parts", ft.REFERENCE)):
        ax.plot([px], [py], "o", color=color, ms=9)
        ax.annotate(text, (px, py), xytext=(8, -12), textcoords="offset points", fontsize=9.5, color=ft.INK)
    ft.style_axes(ax, "More return costs more risk", "Each point has the lowest risk for its return · percent per period", xlabel="Average loss in the worst periods (%)", ylabel="Average return (%)", grid_axis="both")
    fig.tight_layout()
    _draw(fig)
    st.caption("Calculated from what has happened. Past returns do not promise future returns. Costs, tax and currency are not included.")
    more.variance(returns, w, most, level)
    with st.expander("All the portfolios on the line"):
        st.dataframe(front.rename(columns={"Return": "Average return (%)", "Risk": "Average loss in the worst periods (%)"}).round(4), hide_index=True, width="stretch")
    weights = {"Chosen": w, "Equal parts": equal, "Safest": front[w.index].iloc[0], "Highest return": front[w.index].iloc[-1]}
    a, b, _ = st.columns(3)
    a.download_button("Excel workbook", lambda: _portfolio_files(returns, weights, most)[0], "portfolio.xlsx", key="btn_opt_xl_spread", on_click="ignore", help=tip("btn_opt_xl"))
    if clash := ox.clash(om.as_allocation(returns, weights, most)):
        b.info(clash)
    else:
        b.download_button("Power BI project (zip)", lambda: _portfolio_files(returns, weights, most)[1], "portfolio_powerbi.zip", mime="application/zip", key="btn_opt_pbi_spread", on_click="ignore", help=tip("btn_opt_pbi"))


def render(df, path: str) -> None:
    st.caption("The best plan for the numbers you give. It is support for a decision, not advice, and a person decides.")
    for k in [k for k in st.session_state if str(k).startswith(("op_l_", "op_f_", "op_p_", "op_i_")) and not str(k).endswith(("_saved", "_move"))]:
        st.session_state[k] = st.session_state[k]      # Streamlit forgets what is not drawn, such as the numbers of the other task on the tab
    tabs = lazy_tabs("op_tabs", {LP: ("op_l_",), FIN: ("op_f_",), PRO: ("op_p_",), POR: ("op_i_",)}, path)
    for tab, draw in zip(tabs, (lambda: _linear(df), lambda: _financial(df), lambda: _project(df), lambda: _portfolios(df))):
        if tab.open:
            with tab:
                draw()
