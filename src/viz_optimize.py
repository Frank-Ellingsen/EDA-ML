"""Charts for optimization and simulation that answer when the pointer rests on them (Plotly), in the colours and title style of viz_style."""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src import optimize as op
from src.viz_style import INK, MUTED, NAVY, NEGATIVE, POSITIVE, REFERENCE, TEAL, WARNING

GREY, PALE = "#c3c9ce", "#e3e6e8"
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}


def say(v) -> str:
    if v is None or pd.isna(v):
        return "–"
    if np.isinf(v):
        return "no limit"
    return f"{v:,.0f}" if abs(v) >= 1000 or float(v).is_integer() else f"{v:,.4g}"


def _short(text, n: int = 34) -> str:
    text = str(text)
    return escape(text if len(text) <= n else text[:n - 1] + "…")


def _done(fig: go.Figure, title: str, sub: str, height: int = 380, x: str = "", y: str = "", grid: str = "y", legend: bool = False, hover: str = "closest") -> go.Figure:
    fig.update_layout(title=dict(text=f"<b>{escape(title)}</b><br><span style='font-size:13px;color:{MUTED}'>{escape(sub)}</span>", x=0, xref="paper", xanchor="left", y=1, yref="container", yanchor="top", pad=dict(t=14), font=dict(size=17, color=INK)),
                      height=height + (30 if legend else 0), margin=dict(l=10, r=20, t=84, b=40), template="plotly_white", hovermode=hover, font=dict(family="sans-serif", color=INK, size=12), paper_bgcolor="white", plot_bgcolor="white",
                      showlegend=legend, legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=12)), hoverlabel=dict(bgcolor="white", bordercolor=GREY, font=dict(color=INK, size=13), align="left"), bargap=0.35)
    for name, axis, label in (("x", fig.update_xaxes, x), ("y", fig.update_yaxes, y)):
        axis(title=dict(text=escape(label), font=dict(size=12, color=MUTED)), showgrid=grid in (name, "both"), gridcolor="#e6e6e6", griddash="dash", zeroline=False, automargin=True, tickfont=dict(color=MUTED if name == "x" else INK))
    return fig


def bars(values: pd.Series, title: str, sub: str, hover: list | None = None, colors=TEAL, text: list | None = None, unit: str = "") -> go.Figure:
    """Bars that lie down, in the order they come, with the first on top."""
    names = [_short(n) for n in values.index]
    fig = go.Figure(go.Bar(y=list(range(len(values))), x=values.to_numpy(float), orientation="h", marker=dict(color=colors, cornerradius=3), text=text or [say(v) + unit for v in values], textposition="outside", cliponaxis=False,
                           customdata=hover or [f"{say(v)}{unit}" for v in values], hovertext=[f"<b>{escape(str(n))}</b>" for n in values.index], hovertemplate="%{hovertext}<br>%{customdata}<extra></extra>"))
    low, high = min(0.0, float(values.min())), max(0.0, float(values.max()))
    room = (high - low or 1) * 0.14
    _done(fig, title, sub, 34 * len(values) + 135, grid="x")
    fig.update_xaxes(range=[low - room * (low < 0), high + room])
    fig.update_yaxes(tickvals=list(range(len(values))), ticktext=names, autorange="reversed")
    return fig.add_vline(x=0, line=dict(color=INK, width=1))


def changes(values: pd.Series, title: str, sub: str, more_is_good: bool, hover: list | None = None) -> go.Figure:
    """More is red when the total is a cost, since overspend is always positive and red."""
    good, bad = (POSITIVE, NEGATIVE) if more_is_good else (NEGATIVE, POSITIVE)
    v = values.sort_values(ascending=False)
    order = [list(values.index).index(n) for n in v.index]
    signed = lambda x: ("+" if x > 0 else "") + say(x)
    return bars(v, title, sub, [hover[i] for i in order] if hover else [signed(x) for x in v], [good if x >= 0 else bad for x in v], [signed(x) for x in v])


def plan(s: op.Solution, most: int = 25) -> go.Figure:
    p = s.problem
    done = s.plan[s.plan.abs() > 1e-7].sort_values(ascending=False).head(most)
    worth = {d.name: d for d in p.decisions}
    hover = []
    for n, v in done.items():
        uses = [f"{escape(x.name)}: {say(x.terms[n] * v)}" for x in p.limits if x.terms.get(n) and not x.firm][:6]
        hover.append(f"Amount: {say(v)}<br>Worth per unit: {say(worth[n].worth)}<br>Part of the total: {say(worth[n].worth * v)}" + (f" ({worth[n].worth * v / s.total:.0%})" if s.total else "") + ("<br>Uses<br> · " + "<br> · ".join(uses) if uses else ""))
    return bars(done, f"{done.index[0]} is the largest part of the plan", "The amount of each decision · rest on a bar to see what it uses" + (f" · the {most} largest" if len(done) == most else ""), hover)


def limits(t: pd.DataFrame) -> go.Figure | None:
    """How much of each limit the plan uses. 100% is the limit."""
    t = t[t.Available.abs() > 1e-9].head(25)
    if t.empty:
        return None
    share = pd.Series((t.Used / t.Available * 100).to_numpy(), index=t.Limit)
    hover = [f"{r.Rule} {say(r.Available)}<br>Used: {say(r.Used)}<br>Left: {say(r.Left)}<br>One more is worth {say(w)}" + ("<br><b>Holds the result back</b>" if r.Bottleneck else "") for r, w in zip(t.itertuples(), t["Worth of one more"])]
    held = int(t.Bottleneck.sum())
    fig = bars(share, f"{held} of {len(t)} limits hold the result back" if held else "No limit holds the result back", "Percent of each limit that is used · green: holds the result back", hover, [TEAL if b else GREY for b in t.Bottleneck], [f"{v:,.0f}%" for v in share])
    return fig.add_vline(x=100, line=dict(color=REFERENCE, width=1.2, dash="dash"))


def _breaks(p: op.Problem, x: float, y: float) -> list:
    a, b = (d.name for d in p.decisions)
    out = []
    for k in p.limits:
        used = k.terms.get(a, 0.0) * x + k.terms.get(b, 0.0) * y
        room = 1e-6 * max(1, abs(k.amount))
        if k.sense != op.AT_LEAST and used > k.amount + room or k.sense != op.AT_MOST and used < k.amount - room:
            out.append(f"{k.name} ({say(used)}, {k.sense} {say(k.amount)})")
    for d, v in zip(p.decisions, (x, y)):
        if v < d.low - 1e-9 or d.high is not None and v > d.high + 1e-9:
            out.append(f"{d.name} must be from {say(d.low)}" + (f" to {say(d.high)}" if d.high is not None else ""))
    return out


def breaks(p: op.Problem, x: float, y: float) -> list:
    """The limits that a plan for two decisions does not keep."""
    return _breaks(p, x, y)


def area(p: op.Problem, corners: pd.DataFrame, best: pd.Series | None, mine: tuple | None = None, endless: bool = False) -> go.Figure:
    """The plans that are possible with two decisions. Resting anywhere tells what that plan gives and which limit it breaks."""
    a, b = (d.name for d in p.decisions)
    wa, wb = (d.worth for d in p.decisions)
    points = [v for x in p.limits for v in ([abs(x.amount / x.terms[a])] if x.terms.get(a) else [0]) + [0]]
    tall = [abs(x.amount / x.terms[b]) for x in p.limits if x.terms.get(b)]
    if len(corners):
        right, top = max(corners[a].max(), 1e-9) * 1.3, max(corners[b].max(), 1e-9) * 1.3
    else:
        right, top = max([*points, 1e-9]) * 1.15 or 1, max([*tall, 1e-9]) * 1.15 or 1
    if corners.shape[0] and right < 1e-6:
        right = max([*points, 1.0])
    if corners.shape[0] and top < 1e-6:
        top = max([*tall, 1.0])
    if mine:
        right, top = max(right, mine[0] * 1.1), max(top, mine[1] * 1.1)
    fig = go.Figure()
    if len(corners) > 2:
        fig.add_trace(go.Scatter(x=[*corners[a], corners[a].iloc[0]], y=[*corners[b], corners[b].iloc[0]], fill="toself", fillcolor="rgba(0,128,128,0.15)", mode="lines", line=dict(width=0), hoverinfo="skip", name="Possible plans", showlegend=True))
    gx, gy = np.meshgrid(np.linspace(0, right, 41), np.linspace(0, top, 31))
    told = []
    for x, y in zip(gx.ravel(), gy.ravel()):
        off = _breaks(p, x, y)
        told.append(f"<b>{escape(a)} {say(round(x, 2))} · {escape(b)} {say(round(y, 2))}</b><br>{escape(p.measure)}: {say(round(wa * x + wb * y, 2))}<br>" + ("Breaks " + "<br>and ".join(escape(t) for t in off[:3]) if off else "Keeps all the limits"))
    fig.add_trace(go.Scatter(x=gx.ravel(), y=gy.ravel(), mode="markers", marker=dict(size=14, opacity=0), customdata=told, hovertemplate="%{customdata}<extra></extra>", showlegend=False))
    grid = np.linspace(0, right, 60)
    for x in p.limits:
        u, v = x.terms.get(a, 0.0), x.terms.get(b, 0.0)
        if not u and not v:
            continue
        xs, ys = (grid, (x.amount - u * grid) / v) if v else (np.full(60, x.amount / u), np.linspace(0, top, 60))
        keep = (ys >= -1e-9) & (ys <= top * 1.001) & (xs >= 0) & (xs <= right * 1.001)
        if keep.any():
            xs, ys = xs[keep], ys[keep]
            formula = " + ".join(f"{say(w)} × {escape(n)}" for n, w in ((a, u), (b, v)) if w).replace("+ -", "− ")
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=NAVY, width=2), hovertemplate=f"<b>{escape(x.name)}</b><br>{formula} {x.sense} {say(x.amount)}<extra></extra>", showlegend=False))
            i = len(xs) // 6
            fig.add_annotation(x=xs[i], y=ys[i], text=_short(x.name, 22), showarrow=False, xanchor="left", yanchor="bottom", xshift=5, yshift=2, font=dict(size=11, color=NAVY), bgcolor="rgba(255,255,255,0.7)")
    if best is not None:
        total = wa * best[a] + wb * best[b]
        for i, share in enumerate((0.5, 0.75, 1.0)):
            if wb:
                ys = (total * share - wa * grid) / wb
                keep = (ys >= 0) & (ys <= top)
                xs, ys = grid[keep], ys[keep]
            elif wa:
                xs, ys = np.full(2, total * share / wa), np.array([0, top])
            else:
                continue
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=WARNING, width=1.5, dash="dash"), name=f"Same {p.measure.lower()}", legendgroup="same", showlegend=i == 0, hovertemplate=f"Every plan on this line gives {say(round(total * share, 2))}<extra></extra>"))
    if len(corners):
        tell = [f"<b>Corner</b><br>{escape(a)} {say(r[a])} · {escape(b)} {say(r[b])}<br>{escape(p.measure)}: {say(round(r[p.measure], 4))}" for r in corners.to_dict("records")]
        fig.add_trace(go.Scatter(x=corners[a], y=corners[b], mode="markers", marker=dict(color=TEAL, size=10, line=dict(color="white", width=2)), customdata=tell, hovertemplate="%{customdata}<extra></extra>", name="Corners", showlegend=True))
    if best is not None:
        fig.add_trace(go.Scatter(x=[best[a]], y=[best[b]], mode="markers+text", text=["Best"], textposition="top right", textfont=dict(color=INK, size=13), marker=dict(color=NEGATIVE, size=15, line=dict(color="white", width=2)), name="Best plan",
                                 hovertemplate=f"<b>Best plan</b><br>{escape(a)} {say(best[a])} · {escape(b)} {say(best[b])}<br>{escape(p.measure)}: {say(wa * best[a] + wb * best[b])}<extra></extra>"))
    if mine:
        off = _breaks(p, *mine)
        fig.add_trace(go.Scatter(x=[mine[0]], y=[mine[1]], mode="markers", marker=dict(color=WARNING, symbol="diamond", size=14, line=dict(color=INK, width=1.5)), name="Your plan",
                                 hovertemplate=f"<b>Your plan</b><br>{escape(p.measure)}: {say(wa * mine[0] + wb * mine[1])}<br>{escape('Breaks ' + off[0]) if off else 'Keeps all the limits'}<extra></extra>"))
    title = f"The best plan is {say(best[a])} {a} and {say(best[b])} {b}" if best is not None else "The area never ends in the direction that pays" if endless else "No plan keeps all the limits"
    _done(fig, title, "Rest the pointer anywhere to see what that plan gives", 470, a, b, "both", legend=True)
    fig.update_xaxes(range=[-right * 0.01, right])
    fig.update_yaxes(range=[-top * 0.01, top])
    return fig


def sweep(t: pd.DataFrame, limit: str, measure: str, now: float) -> go.Figure:
    good = t.dropna()
    slope = np.r_[np.nan, np.diff(good.Total) / np.diff(good.Amount)] if len(good) > 1 else [np.nan]
    told = [f"{escape(limit)}: {say(round(a, 4))} ({a - now:+,.4g} from now)<br>{escape(measure)}: {say(round(v, 4))}" + (f"<br>Each one more gave {say(round(d, 4))} here" if not np.isnan(d) else "") for a, v, d in zip(good.Amount, good.Total, slope)]
    fig = go.Figure(go.Scatter(x=good.Amount, y=good.Total, mode="lines+markers", line=dict(color=TEAL, width=2), marker=dict(size=8, line=dict(color="white", width=1.5)), customdata=told, hovertemplate="%{customdata}<extra></extra>"))
    flat = len(good) > 1 and abs(good.Total.iloc[-1] - good.Total.iloc[-2]) < 1e-9 * max(1, abs(good.Total.iloc[-1]))
    _done(fig, f"Beyond a point, more {limit} changes nothing" if flat else f"How {measure.lower()} follows {limit}", f"{measure} of the best plan for each amount" + (" · no plan is possible where the line is missing" if len(good) < len(t) else ""), 340, limit)
    return fig.add_vline(x=now, line=dict(color=REFERENCE, dash="dash", width=1.2), annotation_text="now", annotation_font_color=MUTED)


def room(t: pd.DataFrame, name: str, now: str, title: str, sub: str) -> go.Figure:
    """How far each number can move, in percent of what it is now. Arrows: further than the chart shows."""
    t = t[t[now].abs() > 1e-9].head(25).reset_index(drop=True)
    fig, most = go.Figure(), 100.0
    for i, r in t.iterrows():
        base = r[now]
        ends = sorted(((r.From - base) / abs(base) * 100, (r.To - base) / abs(base) * 100))
        a, b = max(ends[0], -most), min(ends[1], most)
        tell = f"<b>{escape(str(r[name]))}</b><br>Now: {say(base)}<br>From {say(r.From)} to {say(r.To)}"
        xs = np.linspace(a, b, 25)
        fig.add_trace(go.Scatter(x=xs, y=[i] * 25, mode="lines", line=dict(color=TEAL, width=9), hovertemplate=tell + "<extra></extra>"))
        for end, edge, mark in ((ends[0], -most, "triangle-left"), (ends[1], most, "triangle-right")):
            if abs(end) > most and np.sign(end) == np.sign(edge):
                fig.add_trace(go.Scatter(x=[edge], y=[i], mode="markers", marker=dict(symbol=mark, color=TEAL, size=15), hovertemplate=tell + "<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0], y=[i], mode="markers", marker=dict(color="white", size=9, line=dict(color=INK, width=2)), hovertemplate=tell + "<extra></extra>"))
    _done(fig, title, sub, 34 * len(t) + 140, "Percent from the number now", grid="x")
    fig.update_yaxes(tickvals=list(range(len(t))), ticktext=[_short(n) for n in t[name]], autorange="reversed")
    return fig.update_xaxes(range=[-110, 110], ticksuffix="%")


def tornado(t: pd.DataFrame, share: float, measure: str, low: str = "Lower", high: str = "Higher", what: str = "Number") -> go.Figure:
    """The change in the total when each number is lower and higher. Empty: no plan is possible."""
    fig = go.Figure()
    for column, color, label in ((low, GREY, f"{share:.0%} lower"), (high, TEAL, f"{share:.0%} higher")):
        tell = [f"<b>{escape(str(r[what]))}</b><br>Now {say(r['Now'])}. {label}: " + ("no plan is possible" if pd.isna(r[column]) else f"{r[column]:+,.4g}") for r in t.to_dict("records")]
        fig.add_trace(go.Bar(y=list(range(len(t))), x=t[column], orientation="h", name=label, marker=dict(color=color, cornerradius=3), customdata=tell, hovertemplate="%{customdata}<extra></extra>"))
    first = t[what].iloc[0]
    _done(fig, f"{first} matters most", f"Change in {measure.lower()} when one number is {share:.0%} lower or higher", 40 * len(t) + 140, grid="x", legend=True)
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(tickvals=list(range(len(t))), ticktext=[_short(n) for n in t[what]], autorange="reversed")
    return fig.add_vline(x=0, line=dict(color=INK, width=1))


def spread(groups: dict, title: str, sub: str, x: str = "", mark: dict | None = None, zero: bool = False, bins: int = 50) -> go.Figure:
    """How often each outcome comes, for one or two plans. `mark` puts lines at named values."""
    values = [np.asarray(v, float) for v in groups.values()]
    low, high = min(v.min() for v in values), max(v.max() for v in values)
    edges = np.linspace(low, high if high > low else low + 1, bins + 1)
    fig = go.Figure()
    for (name, v), color in zip(groups.items(), ([TEAL] if len(groups) == 1 else [GREY, TEAL, NAVY])):
        v = np.asarray(v, float)
        n = np.histogram(v, edges)[0] / len(v)
        below = np.searchsorted(np.sort(v), edges[1:], side="right") / len(v)
        tell = [f"<b>{escape(name)}</b><br>{say(round(a, 2))} to {say(round(b, 2))}: {c:.1%}<br>At or below {say(round(b, 2))}: {d:.0%}" for a, b, c, d in zip(edges[:-1], edges[1:], n, below)]
        fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=n, width=np.diff(edges) * 0.95, name=name, marker=dict(color=color, line=dict(width=0)), opacity=0.9 if len(groups) == 1 else 0.6, customdata=tell, hovertemplate="%{customdata}<extra></extra>"))
    _done(fig, title, sub, 360, x, legend=len(groups) > 1)
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(tickformat=".0%")
    if zero and low < 0 < high:
        fig.add_vline(x=0, line=dict(color=NEGATIVE, width=1.5), annotation_text="zero", annotation_font_color=NEGATIVE)
    for i, (name, v) in enumerate((mark or {}).items()):
        fig.add_vline(x=v, line=dict(color=INK, width=1.2, dash="dash"), annotation_text=escape(name), annotation_font_color=INK, annotation_yshift=-16 * i)
    return fig


def lines(x, series: dict, title: str, sub: str, xlabel: str = "", ylabel: str = "", step: bool = False, marks: list | None = None, percent: bool = False, height: int = 360) -> go.Figure:
    """Lines with one box for all of them where the pointer is. `marks` is (x, y, text, colour)."""
    fig = go.Figure()
    for (name, y), (color, dash) in zip(series.items(), ((TEAL, "solid"), (GREY, "solid"), (NAVY, "dash"), (WARNING, "dot"))):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, line=dict(color=color, width=2, dash=dash, shape="hv" if step else "linear"), hovertemplate=f"{escape(name)}: %{{y:{'.1%' if percent else ',.4~g'}}}<extra></extra>"))
    for px, py, text, color in marks or []:
        fig.add_trace(go.Scatter(x=[px], y=[py], mode="markers+text", text=[escape(text)], textposition="top center", marker=dict(color=color, size=13, line=dict(color="white", width=2)), hovertemplate=f"{escape(text)}<extra></extra>", showlegend=False))
    return _done(fig, title, sub, height, xlabel, ylabel, legend=len(series) > 1, hover="x unified" if not marks else "closest")


def stacked(x: list, parts: list, title: str, sub: str, dots: tuple | None = None, unit: str = "") -> go.Figure:
    """Bars on top of each other. `parts` is (name, values, colour) and `dots` is (name, values)."""
    fig = go.Figure([go.Bar(x=x, y=v, name=n, marker=dict(color=c, line=dict(color="white", width=2)), hovertemplate=f"{escape(n)}: %{{y:,.4~g}}{unit}<extra></extra>") for n, v, c in parts])
    if dots:
        fig.add_trace(go.Scatter(x=x, y=dots[1], mode="markers", name=dots[0], marker=dict(symbol="diamond", color=INK, size=10, line=dict(color="white", width=1.5)), hovertemplate=f"{escape(dots[0])}: %{{y:,.4~g}}{unit}<extra></extra>"))
    _done(fig, title, sub, 380, legend=True, hover="x unified")
    fig.update_layout(barmode="stack")
    return fig


def gantt(t: pd.DataFrame, title: str, sub: str) -> go.Figure:
    """Activity, Start, End, Slack and Critical as bars on a line of time."""
    y = list(range(len(t)))
    tell = [f"<b>{escape(str(r.Activity))}</b><br>Day {say(r.Start)} to {say(r.End)} ({say(r.End - r.Start)} days)<br>" + ("Critical: any delay moves the end" if r.Critical else f"Can slip {say(r.Slack)} days") for r in t.itertuples()]
    fig = go.Figure([go.Bar(y=y, x=t.End - t.Start, base=t.Start, orientation="h", marker=dict(color=np.where(t.Critical, NEGATIVE, TEAL).tolist(), cornerradius=3), customdata=tell, hovertemplate="%{customdata}<extra></extra>"),
                     go.Bar(y=y, x=t.Slack, base=t.End, orientation="h", marker=dict(color=PALE), customdata=tell, hovertemplate="%{customdata}<extra></extra>")])
    _done(fig, title, sub, 36 * len(t) + 140, "Day", grid="x")
    fig.update_layout(barmode="overlay")
    return fig.update_yaxes(tickvals=y, ticktext=[_short(n) for n in t.Activity], autorange="reversed")


def places(rows: list, names: list, title: str, sub: str) -> go.Figure:
    """Jobs side by side in each day or person. `rows` is (place number, from, hours, label, hover, free)."""
    fig = go.Figure()
    for free in (False, True):
        part = [r for r in rows if r[5] == free and r[2] > 0]
        fig.add_trace(go.Bar(y=[r[0] for r in part], x=[r[2] for r in part], base=[r[1] for r in part], orientation="h", marker=dict(color=PALE if free else TEAL, line=dict(color="white", width=2)), text=[_short(r[3], 14) for r in part], textposition="inside", insidetextanchor="middle", textfont=dict(color=MUTED if free else "white"), customdata=[r[4] for r in part], hovertemplate="%{customdata}<extra></extra>"))
    _done(fig, title, sub, 44 * len(names) + 130, "Hours", grid="x")
    fig.update_layout(barmode="overlay")
    return fig.update_yaxes(tickvals=list(range(len(names))), ticktext=[_short(n) for n in names], autorange="reversed")


def frontier(front: pd.DataFrame, marks: list) -> go.Figure:
    """Return against risk. Each point tells what is in the portfolio. `marks` is (risk, return, text, colour)."""
    assets = [c for c in front.columns if c not in ("Return", "Risk")]
    tell = [f"Return {r['Return']:.3g}% · loss {r['Risk']:.3g}%<br>" + "<br>".join(f"{escape(str(n))}: {v:.0%}" for n, v in sorted(((a, r[a]) for a in assets), key=lambda z: -z[1])[:8] if v > 5e-4) for r in front.to_dict("records")]
    fig = go.Figure(go.Scatter(x=front.Risk, y=front.Return, mode="lines+markers", line=dict(color=TEAL, width=2), marker=dict(size=9, line=dict(color="white", width=1.5)), customdata=tell, hovertemplate="%{customdata}<extra></extra>"))
    for x, y, text, color in marks:
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[text], textposition="bottom right", marker=dict(color=color, size=14, line=dict(color="white", width=2)), hovertemplate=f"<b>{escape(text)}</b><br>Return {y:.3g}% · loss {x:.3g}%<extra></extra>"))
    return _done(fig, "More return costs more risk", "Each point has the lowest risk for its return · rest on a point to see the shares", 400, "Average loss in the worst periods (%)", "Average return (%)", "both")


def path(ring: pd.DataFrame, way: pd.DataFrame, measure: str, title: str) -> go.Figure:
    """The steps of a solver through the plans that are possible, numbered."""
    a, b = way.columns[:2]
    tell = [f"<b>{'Start' if not i else f'Step {i}'}</b><br>{escape(a)} {say(round(r[a], 2))} · {escape(b)} {say(round(r[b], 2))}<br>{escape(measure)}: {say(round(r[measure], 1))}" for i, r in enumerate(way.to_dict("records"))]
    fig = go.Figure([go.Scatter(x=[*ring[a], ring[a].iloc[0]], y=[*ring[b], ring[b].iloc[0]], fill="toself", fillcolor=PALE, line=dict(width=0), mode="lines", hoverinfo="skip"),
                     go.Scatter(x=way[a], y=way[b], mode="lines+markers", line=dict(color=TEAL, width=2), marker=dict(size=[10] * (len(way) - 1) + [15], color=[TEAL] * (len(way) - 1) + [NEGATIVE], line=dict(color="white", width=2)), customdata=tell, hovertemplate="%{customdata}<extra></extra>")])
    return _done(fig, title, "Grey: plans that are possible · red: the best", 390, a, b, "")
