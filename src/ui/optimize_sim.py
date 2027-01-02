"""Simulation: a working day with uncertain numbers, waiting lines, the shape behind the numbers, and dice."""
import numpy as np
import pandas as pd
import streamlit as st

from src import simulate as sim
from src import viz_optimize as vo
from src.glossary import tip
from src.ui.cache import cache_data

DAY, LINE, SHAPE, DICE = "A working day", "Waiting lines", "The shape of the numbers", "Dice and chance"
RANDOM, SAME, OWN = "Varies a lot", "Always the same", "Measured times in the open file"


@cache_data(show_spinner="Simulating 10,000 days …", max_entries=12)
def _days(day: sim.Day) -> pd.DataFrame:
    return sim.simulate(day)


@cache_data(show_spinner="Following 200,000 people …", max_entries=12)
def _long(per_hour: float, minutes: float, servers: int, same: bool, own: tuple | None) -> tuple:
    """(average wait, the waits), without the first part, when the line is not yet as it usually is."""
    waited = sim.queue(per_hour, minutes, servers, 200_000, own=own, same=same).Waited.to_numpy()[3000:]
    return float(waited.mean()), waited


def _show(fig, key: str) -> None:
    st.plotly_chart(fig, theme=None, key=f"opt_fig_s_{key}", config=vo.CONFIG)


def render(df) -> None:
    what = st.radio("What do you want to simulate?", [DAY, LINE, SHAPE, DICE], horizontal=True, key="op_s_what", help=tip("op_s_what"))
    {DAY: _day, LINE: lambda: _line(df), SHAPE: lambda: _shape(df), DICE: _dice}[what]()


# ---- A working day ------------------------------------------------------------------
def _one(key: str, label: str, kind: str, low: float, likely: float, high: float) -> sim.Shape:
    with st.container(border=True):
        st.markdown(f"**{label}**")
        kind = st.selectbox("Shape", sim.SHAPES, sim.SHAPES.index(kind), key=f"op_s_{key}_kind", help=tip("op_s_shape"))
        a, b, c = st.columns(3)
        low = a.number_input("Lowest", value=low, format="%g", key=f"op_s_{key}_low", disabled=kind == sim.FIXED, help=tip("op_s_low"))
        likely = b.number_input("Average" if kind == sim.TAIL else "Likely", value=likely, format="%g", key=f"op_s_{key}_mid", disabled=kind in (sim.EVEN, sim.BELL), help=tip("op_s_mid"))
        high = c.number_input("Highest", value=high, format="%g", key=f"op_s_{key}_high", disabled=kind in (sim.FIXED, sim.TAIL), help=tip("op_s_high"))
    return sim.Shape(kind, float(low), float(likely), float(high))


def _day() -> None:
    st.caption("A café, a shop or a clinic: customers come, each spends something and costs something, and the rent is the same. What is the profit when none of it is certain?")
    left, mid, right = st.columns(3)
    with left:
        customers = _one("came", "Customers per day", sim.TRIANGLE, 80.0, 140.0, 260.0)
    with mid:
        spend = _one("spend", "What each spends", sim.BELL, 60.0, 75.0, 90.0)
    with right:
        cost = _one("cost", "What each costs", sim.EVEN, 20.0, 25.0, 30.0)
    a, b, c, d = st.columns(4)
    fixed = a.number_input("Fixed cost per day", 0.0, None, 5000.0, 100.0, format="%g", key="op_s_fixed", help=tip("op_s_fixed"))
    room = b.number_input("Most you can serve", 0.0, None, 170.0, 10.0, format="%g", key="op_s_room", placeholder="No limit", help=tip("op_s_room"))
    bad = c.slider("Bad days", 0, 100, 20, 5, format="%d%%", key="op_s_bad", help=tip("op_s_bad")) / 100
    fewer = d.slider("Fewer customers on a bad day", 0, 100, 40, 5, format="%d%%", key="op_s_fewer", help=tip("op_s_fewer")) / 100
    day = sim.Day(customers, spend, cost, fixed, room, bad, fewer)
    try:
        t = _days(day)
    except ValueError as e:
        st.info(str(e))
        return
    got, models = sim.summary(t.Profit), sim.steps(day)
    a, b, c, d = st.columns([2, 2, 3, 2])
    a.metric("Average profit per day", vo.say(round(got["mean"])), help=tip("op_s_mean"))
    b.metric("Chance of a loss", f"{got['loss']:.0%}", help=tip("op_s_loss"))
    c.metric("9 of 10 days are between", f"{vo.say(round(got['low']))} and {vo.say(round(got['high']))}", help=tip("op_s_range"))
    plain = sim.summary(_days(models["1 · Only averages"]).Profit)["mean"]
    d.metric("With only averages", vo.say(round(plain)), f"{plain - got['mean']:+,.0f} against the simulation", delta_color="off", help=tip("op_s_plain"))
    _show(vo.spread({"Profit": t.Profit}, f"You lose money on {got['loss']:.0%} of the days" if got["loss"] >= 0.005 else "You almost never lose money", "10,000 simulated days · rest on a bar to see how likely it is", "Profit per day", {"average": got["mean"]}, zero=True), "day")
    _what_if(day, got)
    left, right = st.columns(2)
    with left:
        drive = sim.drivers(day)
        if len(drive):
            swing = pd.Series((drive["Profit to"] - drive["Profit from"]).abs().to_numpy(), drive.Number)
            told = [f"From {vo.say(round(r.From, 2))}: profit {vo.say(round(r[4]))}<br>To {vo.say(round(r.To, 2))}: profit {vo.say(round(r[5]))}" for r in drive.itertuples()]
            _show(vo.bars(swing, f"{drive.Number[0]} {'moves' if drive.Number[0] != 'Customers' else 'move'} the profit most", "Difference in profit between a low day and a high day, one number at a time", told, text=[vo.say(round(v)) for v in swing]), "drivers")
    with right:
        rows = {n: sim.summary(_days(m).Profit) for n, m in models.items()}
        told = [f"Average: {vo.say(round(r['mean']))}<br>9 of 10 days: {vo.say(round(r['low']))} to {vo.say(round(r['high']))}<br>Chance of a loss: {r['loss']:.0%}" for r in rows.values()]
        _show(vo.bars(pd.Series({n: r["mean"] for n, r in rows.items()}), "Does a better model change the answer?", "Average profit as more of the uncertainty is included", told, text=[vo.say(round(r["mean"])) for r in rows.values()]), "models")
    st.caption("When there is a limit for how many you can serve, a plan for the average day is too good: the busy days cannot make up for the quiet ones.")
    with st.expander("The first 200 days"):
        st.dataframe(t.head(200).round(1), width="stretch")
    st.download_button("Download the days (CSV)", lambda: t.to_csv(index=False).encode("utf-8-sig"), "simulated_days.csv", "text/csv", key="btn_opt_days", on_click="ignore", help=tip("btn_opt_days"))


def _what_if(day: sim.Day, got: dict) -> None:
    """The same customers meet another plan, so the difference is the plan and not luck."""
    st.markdown("**What if you did something else?** The same 10,000 days are run again.", help=tip("op_s_what_if"))
    a, b, c = st.columns(3)
    more = a.number_input("Change in how many you can serve", -1000.0, None, 40.0, 10.0, format="%g", key="op_s_w_room", disabled=day.room is None, help=tip("op_s_w_room"))
    extra = b.number_input("Change in fixed cost per day", None, None, 600.0, 100.0, format="%g", key="op_s_w_fixed", help=tip("op_s_w_fixed"))
    price = c.slider("Change in what each spends", -30, 30, 0, 1, format="%+d%%", key="op_s_w_spend", help=tip("op_s_w_spend")) / 100
    s = day.spend
    other = sim.Day(day.customers, sim.Shape(s.kind, s.low * (1 + price), s.likely * (1 + price), s.high * (1 + price)), day.cost, day.fixed + extra, None if day.room is None else max(0.0, day.room + more), day.bad, day.fewer)
    try:
        now, new = _days(day).Profit, _days(other).Profit
    except ValueError as e:
        st.info(str(e))
        return
    gain = new - now
    then = sim.summary(new)
    x, y, z = st.columns(3)
    x.metric("Average profit after the change", vo.say(round(then["mean"])), f"{then['mean'] - got['mean']:+,.0f}", help=tip("op_s_w_mean"))
    y.metric("Chance of a loss", f"{then['loss']:.0%}", f"{then['loss'] - got['loss']:+.0%}", delta_color="inverse", help=tip("op_s_loss"))
    z.metric("Days that get better", f"{(gain > 1e-9).mean():.0%}", help=tip("op_s_w_better"))
    _show(vo.spread({"As now": now, "After the change": new}, "The change pays on average" if gain.mean() > 0 else "The change does not pay on average" if gain.mean() < 0 else "The change makes no difference", f"{abs(gain.mean()):,.0f} {'more' if gain.mean() >= 0 else 'less'} per day, on the same days", "Profit per day", zero=True), "what_if")


# ---- Waiting lines --------------------------------------------------------------------
def _line(df) -> None:
    st.caption("People come at random and wait until somebody is free. Small changes in how busy you are make a large change in the wait.")
    from src.ui import facts
    numbers = [c for c in facts.measures(df) if (df[c].dropna() > 0).sum() >= 20] if df is not None else []
    a, b, c = st.columns(3)
    rate = a.slider("People per hour", 1, 120, 18, key="op_s_q_rate", help=tip("op_s_q_rate"))
    kind = b.selectbox("How long each takes", [RANDOM, SAME, *([OWN] if numbers else [])], key="op_s_q_kind", help=tip("op_s_q_kind"))
    servers = c.slider("People who serve", 1, 12, 2, key="op_s_q_servers", help=tip("op_s_q_servers"))
    own = None
    if kind == OWN:
        col = a.selectbox("Column with the minutes", numbers, key="op_s_q_column", help=tip("op_s_q_column"))
        v = df[col].dropna()
        v = v[(v > 0) & np.isfinite(v)]
        own = tuple(v.sample(5000, random_state=1) if len(v) > 5000 else v)
        minutes = float(np.mean(own))
        b.caption(f"{minutes:,.3g} minutes on average, from {len(own):,} rows.")
    else:
        minutes = b.slider("Minutes for each person", 0.5, 30.0, 5.0, 0.5, key="op_s_q_minutes", help=tip("op_s_q_minutes"))
    q = sim.queue_theory(rate, minutes, servers)
    full = q["busy"] >= 1
    a, b, c, d = st.columns(4)
    a.metric("How busy they are", f"{q['busy']:.0%}", help=tip("op_s_q_busy"))
    if full:
        st.warning(f"More people come than can be served, so the line grows all day. At least {int(rate * minutes / 60) + 1} must serve.")
    else:
        wait, waited = _long(rate, minutes, servers, kind == SAME, own)
        b.metric("Average wait", f"{wait:.1f} min", help=tip("op_s_q_wait"))
        c.metric("The formula says", f"{q['wait']:.1f} min", "for times that vary a lot" if kind != RANDOM else None, delta_color="off", delta_arrow="off", help=tip("op_s_q_formula"))
        d.metric("Wait more than 10 minutes", f"{(waited > 10).mean():.0%}", help=tip("op_s_q_long"))
    hours = st.slider("Opening hours in the day", 1, 24, 8, key="op_s_q_hours", help=tip("op_s_q_hours"))
    st.session_state.setdefault("opt_day", 1)
    def another() -> None:
        st.session_state["opt_day"] += 1
    st.button("Another day", key="btn_opt_day", on_click=another, icon=":material/refresh:", help=tip("btn_opt_day"))
    day = sim.queue(rate, minutes, servers, int(rate * hours * 1.5 + 200), seed=100 + st.session_state["opt_day"], own=own, same=kind == SAME, hours=hours)
    if len(day):
        line = sim.line_length(day)
        top = int(line.Waiting.max())
        _show(vo.lines(line.Minute / 60, {"Waiting": line.Waiting}, f"At most {top} {'person waits' if top == 1 else 'people wait'} at the same time on this day", f"{len(day)} people came. The longest wait was {day.Waited.max():.0f} minutes", "Hours after opening", step=True), "line")
    left, right = st.columns(2)
    with left:
        top = 60 * servers / minutes
        rates = np.linspace(0.05, 0.97, 60) * top
        here = [(rate, q["wait"], "now", vo.NEGATIVE)] if not full and q["busy"] < 0.97 else []
        _show(vo.lines(rates, {"Wait in minutes": [sim.queue_theory(r, minutes, servers)["wait"] for r in rates]}, "The last customers cost the most", "Average wait for each number of people per hour, by the formula", "People per hour", "Minutes", marks=here), "curve")
    with right:
        st.markdown("**How many should serve?**")
        x, y = st.columns(2)
        pay = x.number_input("Pay per hour for one", 0.0, None, 250.0, 10.0, format="%g", key="op_s_q_pay", help=tip("op_s_q_pay"))
        price = y.number_input("What one hour of waiting costs", 0.0, None, 300.0, 10.0, format="%g", key="op_s_q_price", help=tip("op_s_q_price"))
        t = sim.staffing(rate, minutes, pay, price)
        best = int(t.Servers[t.Total.idxmin()])
        _show(vo.stacked([f"{c}" for c in t.Servers.head(5)], [("Pay", t.Pay.head(5), vo.TEAL), ("Cost of waiting", t["Cost of waiting"].head(5), vo.WARNING)], f"{best} is the cheapest number", "Cost per hour for each number of people who serve"), "staff")
    with st.expander("How each number of people does"):
        st.dataframe(t.style.format({"Busy": "{:.0%}", "Wait (minutes)": "{:.2f}", "Pay": "{:,.0f}", "Cost of waiting": "{:,.0f}", "Total": "{:,.0f}"}), hide_index=True, width="stretch")
        st.caption("By the Erlang C formula (M/M/c), which takes it that people come at random and that the time for each varies a lot. When everybody takes the same time, the wait is about half.")


# ---- Shapes ------------------------------------------------------------------------------
def _shape(df) -> None:
    from src.ui import facts
    numbers = facts.measures(df) if df is not None else []
    own = bool(numbers) and st.toggle("Use a column from the open file", key="op_s_f_file", help=tip("op_s_f_file"))
    table = None
    if own:
        col = st.selectbox("Column", numbers, key="op_s_f_column", help=tip("op_s_f_column"))
        v = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        v = v.sample(20_000, random_state=1) if len(v) > 20_000 else v
        try:
            table = sim.fits(v)
        except ValueError as e:
            st.info(str(e))
            return
        kind = st.selectbox("Shape", table.Shape.tolist(), key=f"op_s_f_kind_{col}", help=tip("op_s_f_kind"))
        shape = table.set_index("Shape").Model[kind]
        values, name = v.to_numpy(float), str(col)
    else:
        shape = _one("free", "A number that is not certain", sim.BELL, 10.0, 25.0, 40.0)
        try:
            shape.check()
        except ValueError as e:
            st.info(str(e))
            return
        n = st.select_slider("How many are drawn", [20, 100, 1000, 10_000], 1000, key="op_s_f_n", help=tip("op_s_f_n"))
        values, name = shape.at(np.random.default_rng(3).random(n)), "Drawn"
    low, high = float(values.min()), float(values.max())
    if low == high:
        st.info("The number is always the same, so there is nothing to draw.")
        return
    a, b = st.columns(2)
    x = a.number_input("From", value=float(f"{np.quantile(values, 0.25):.4g}"), format="%g", key=f"op_s_f_from_{name}_{shape.kind}", help=tip("op_s_f_from"))
    y = b.number_input("To", value=float(f"{np.quantile(values, 0.75):.4g}"), format="%g", key=f"op_s_f_to_{name}_{shape.kind}", help=tip("op_s_f_from"))
    d = shape.dist()
    a, b, c = st.columns(3)
    a.metric("The shape says", f"{max(0.0, d.cdf(y) - d.cdf(x)):.1%}", help=tip("op_s_f_says"))
    b.metric("The numbers say", f"{np.mean((values >= x) & (values <= y)):.1%}", help=tip("op_s_f_have"))
    c.metric("Average", vo.say(round(float(values.mean()), 3)), f"{shape.mean:,.4g} in the shape", delta_color="off", delta_arrow="off", help=tip("op_s_f_mean"))
    fig = vo.spread({name: values}, f"{table.Shape[0]} fits {name} best" if table is not None else f"{shape.kind}: {len(values):,} drawn numbers", "Bars: the numbers · line: the shape · shaded: from and to", name if own else "", bins=40)
    grid = np.linspace(low, high, 200)
    fig.add_scatter(x=grid, y=d.pdf(grid) * (high - low) / 40, mode="lines", line=dict(color=vo.INK, width=2), hovertemplate="The shape: %{y:.1%} in a bar here<extra></extra>", showlegend=False)
    if y > x:
        fig.add_vrect(x0=max(x, low), x1=min(y, high), fillcolor=vo.WARNING, opacity=0.15, line_width=0, layer="below")
    _show(fig, "shape")
    if table is not None:
        st.dataframe(table[["Shape", "Furthest"]].assign(Furthest=(table.Furthest * 100).round(1)).rename(columns={"Furthest": "Furthest from the numbers (percentage points)"}), hide_index=True, width="stretch")
        st.caption("Below about 5 is close enough for most simulations." if table.Furthest[0] < 0.05 else "None of the shapes follows the numbers closely. Draw from the numbers themselves, as Waiting lines can do.")


# ---- Dice --------------------------------------------------------------------------------
def _dice() -> None:
    a, b = st.columns(2)
    dice = a.slider("Dice", 1, 6, 2, key="op_s_d_dice", help=tip("op_s_d_dice"))
    rolls = b.select_slider("Rolls", [10, 100, 1000, 10_000, 100_000], 100, key="op_s_d_rolls", help=tip("op_s_d_rolls"))
    exact, got = sim.dice_exact(dice), sim.dice_rolls(dice, rolls)
    share = pd.Series(got).value_counts(normalize=True).reindex(exact.index, fill_value=0.0)
    _show(vo.lines(list(exact.index), {"Calculated": exact, "Simulated": share}, f"The simulation is at most {abs(share - exact).max():.1%} off", "Chance of each sum · more rolls bring the two together", "Sum", percent=True), "dice")
    run = pd.Series(got).expanding().mean().head(1000)
    _show(vo.lines(run.index + 1, {"Average so far": run, "Calculated average": np.full(len(run), dice * 3.5)}, "The average settles", "The average after each roll, for up to 1,000 rolls", "Roll"), "settle")
    st.markdown("**In how many ways?**", help=tip("op_s_d_ways"))
    a, b, c, d = st.columns(4)
    n = a.number_input("Things to choose from", 1, 50, 10, key="op_s_d_n", help=tip("op_s_d_n"))
    k = b.number_input("How many you take", 0, 50, 3, key="op_s_d_k", help=tip("op_s_d_k"))
    if k > n:
        st.info("You cannot take more than there are.")
        return
    w = sim.ways(int(n), int(k))
    c.metric("When the order counts", f"{w['order']:,}" if w["order"] < 1e12 else f"{w['order']:.3g}", help=tip("op_s_d_order"))
    d.metric("When it does not", f"{w['set']:,}", help=tip("op_s_d_set"))
