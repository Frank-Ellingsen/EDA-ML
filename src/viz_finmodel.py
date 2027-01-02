"""Charts for the financial model that answer when the pointer rests on them."""
from __future__ import annotations

from html import escape
from textwrap import wrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.viz_optimize import GREY, PALE, _done, say
from src.viz_style import INK, NAVY, NEGATIVE, REFERENCE, TEAL, WARNING


def _faded(color: str, share: float = 0.35) -> str:
    """The colour mixed with white, so that text on it stays dark and clear."""
    return "rgb(" + ",".join(str(round(255 - (255 - int(color[i:i + 2], 16)) * share)) for i in (1, 3, 5)) + ")"


def cash(x, y: pd.Series, title: str, sub: str) -> go.Figure:
    """Cash month by month. Below zero is red."""
    fig = go.Figure([go.Bar(x=x, y=y, marker=dict(color=np.where(y < 0, NEGATIVE, TEAL).tolist()), hovertemplate="%{x|%b %Y}<br>Cash at the end of the month: %{y:,.0f}<extra></extra>")])
    _done(fig, title, sub, 340)
    low = int(np.argmin(y.to_numpy()))
    fig.add_annotation(x=x.iloc[low], y=float(y.iloc[low]), text=f"Lowest: {say(round(float(y.iloc[low])))}", showarrow=True, arrowcolor=REFERENCE, ax=40, ay=-40 if y.iloc[low] >= 0 else 30, font=dict(color=INK))
    fig.update_layout(bargap=0.15)
    return fig.add_hline(y=0, line=dict(color=INK, width=1))


def steps(names: list, values: list, totals: set, title: str, sub: str, told: list | None = None) -> go.Figure:
    """From one number to another. `totals` are the positions that show where you have come to."""
    fig = go.Figure(go.Waterfall(x=["<br>".join(escape(part) for part in wrap(n, 13)) for n in names], y=values, measure=["absolute" if not i else "total" if i in totals else "relative" for i in range(len(names))], text=[say(round(v)) if i in totals else f"{v:+,.0f}" for i, v in enumerate(values)], textposition="outside", cliponaxis=False,
                                 connector=dict(line=dict(color=PALE, width=1)), increasing=dict(marker=dict(color=TEAL)), decreasing=dict(marker=dict(color=GREY)), totals=dict(marker=dict(color=NAVY)),
                                 customdata=told or [f"{v:+,.0f}" for v in values], hovertemplate="<b>%{x}</b><br>%{customdata}<extra></extra>"))
    _done(fig, title, sub, 380)
    fig.update_xaxes(tickangle=0)
    return fig.add_hline(y=0, line=dict(color=INK, width=1))


def columns(x: list, series: dict, title: str, sub: str, line: tuple | None = None, percent: bool = False) -> go.Figure:
    """Columns side by side, with one line on top if it is in the same unit."""
    tail = ":.1%" if percent else ":,.0f"
    fig = go.Figure([go.Bar(x=x, y=v, name=n, marker=dict(color=c, cornerradius=3), hovertemplate=f"{escape(n)}: %{{y{tail}}}<extra></extra>") for (n, v), c in zip(series.items(), (TEAL, GREY, NAVY, WARNING))])
    if line:
        fig.add_trace(go.Scatter(x=x, y=line[1], name=line[0], mode="lines+markers", line=dict(color=INK if len(series) > 2 else NAVY, width=2), marker=dict(size=8, line=dict(color="white", width=1.5)), hovertemplate=f"{escape(line[0])}: %{{y{tail}}}<extra></extra>"))
    _done(fig, title, sub, 350, legend=len(series) + bool(line) > 1, hover="x unified")
    if percent:
        fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(type="category")
    return fig.add_hline(y=0, line=dict(color=INK, width=1))


def sheet(now: dict, assets: tuple, funding: tuple, title: str, changed: dict) -> go.Figure:
    """A balance sheet as two columns that are always as high."""
    colors = (TEAL, NAVY, WARNING, REFERENCE)
    fig = go.Figure()
    for side, names in (("What you own", assets), ("Who paid for it", funding)):
        for n, c in zip(names, colors):
            v = now[n]
            if abs(v) > 1e-9:
                strong = not changed or bool(changed.get(n))
                tell = f"<b>{escape(n)}</b><br>{say(v)}" + (f"<br>This step: {changed[n]:+,.0f}" if changed.get(n) else "")
                fig.add_trace(go.Bar(x=[side], y=[v], marker=dict(color=c if strong else _faded(c), line=dict(color="white", width=2)), text=f"{escape(n)}: {say(v)}", textposition="inside", insidetextanchor="middle", textfont=dict(color="white" if strong and c != WARNING else INK), customdata=[tell], hovertemplate="%{customdata}<extra></extra>"))
    _done(fig, title, "Strong colour: changed in this step · the two columns are always as high", 400)
    fig.update_layout(barmode="relative", bargap=0.15)
    return fig.add_hline(y=0, line=dict(color=INK, width=1))
