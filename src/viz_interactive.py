"""
Interactive time charts (Plotly) in the colours and title style of viz_style.
Every builder returns a Figure. Missing periods are breaks in the line.
"""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.viz_style import INK, MUTED, NAVY, NEGATIVE, REFERENCE, TEAL, WARNING

OTHER = "#cfcfcf"
TOP = [(TEAL, "solid"), (NAVY, "dash"), (WARNING, "solid")]      # teal and navy are too close to tell apart by colour alone
MAX_LINES = 30
MAX_PANELS = 12
MAX_SHADED = 40
WEBGL_FROM = 5_000     # points per line; more than this is slow to draw as SVG
_HOVER_DATE = {"Day": "%a %d %b %Y", "Week": "Week of %d %b %Y", "Month": "%b %Y", "Quarter": "Q%q %Y", "Year": "%Y"}


def _short(text, n: int = 40) -> str:
    text = str(text)
    return escape(text if len(text) <= n else text[:n - 1] + "…")


def _line(s: pd.Series, name, color, width=2.0, unit="", **extra) -> go.Scatter:
    """Line with a dot only where a point has no neighbour, since a line cannot show it."""
    have = s.notna().to_numpy()
    lone = have & ~np.r_[False, have[:-1]] & ~np.r_[have[1:], False]
    label = _short(name)
    kind = go.Scattergl if len(s) > WEBGL_FROM else go.Scatter
    dots = dict(mode="lines+markers", marker=dict(color=color, size=np.where(lone, 7, 0).tolist(), line=dict(width=0)))
    return kind(x=s.index, y=s.to_numpy(float), name=label, line=dict(color=color, width=width),
                      **(dots if lone.any() else dict(mode="lines")),
                      hovertemplate=f"{label}: %{{y:,.2~f}}{unit}<extra></extra>", **extra)


def _layout(fig: go.Figure, title: str, subtitle: str, freq: str, height: int, unit: str = "", hover="x unified"):
    fig.update_layout(
        title=dict(text=f"<b>{escape(title)}</b><br><span style='font-size:13px;color:{MUTED}'>{escape(subtitle)}</span>",
                   x=0, xref="paper", xanchor="left", y=1, yref="container", yanchor="top", pad=dict(t=14),
                   font=dict(size=17, color=INK)),
        height=height, margin=dict(l=10, r=10, t=84, b=30), template="plotly_white", hovermode=hover,
        font=dict(family="sans-serif", color=INK, size=12), paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(font=dict(size=11), itemclick="toggle", itemdoubleclick="toggleothers"))
    fig.update_xaxes(showgrid=False, showline=True, linecolor="#b0b0b0", ticks="outside", tickcolor="#b0b0b0",
                     hoverformat=_HOVER_DATE.get(freq, "%a %d %b %Y %H:%M"), tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#e6e6e6", griddash="dash", zeroline=False, automargin=True, ticksuffix=unit,
                     tickfont=dict(color=MUTED))
    return fig


def _shade_gaps(fig, s: pd.Series, row: int):
    """Light band over each run of missing periods."""
    missing = s.isna().to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    runs = list(zip(edges[::2], edges[1::2]))
    if len(s) < 2 or len(runs) > MAX_SHADED:
        return
    half = pd.Series(s.index).diff().median() / 2
    for a, b in runs:
        fig.add_vrect(x0=s.index[a] - half, x1=s.index[b - 1] + half, fillcolor=OTHER, opacity=0.35, line_width=0,
                      layer="below", row=row, col=1)


def profile_figure(data: dict, trend: dict, unusual: dict, title: str, subtitle: str, freq: str,
                   smooth_label: str | None = None) -> go.Figure:
    """One panel per column with its own scale: values, trend, unusual points and shaded gaps.
    With `smooth_label`, `trend` is a rolling mean and is the main line; the values lie behind it in grey."""
    n = len(data)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.22 / n if n > 1 else 0,
                        subplot_titles=[f"<b>{_short(c, 70)}</b>" for c in data] if n > 1 else None)
    for i, (name, s) in enumerate(data.items(), start=1):
        first = dict(showlegend=i == 1)
        if smooth_label:
            fig.add_trace(_line(s, freq, OTHER, 1, legendgroup="v", **first), row=i, col=1)
            t = _line(trend[name], smooth_label, TEAL, 2.4, legendgroup="t", **first)
        else:
            fig.add_trace(_line(s, "Value", TEAL, legendgroup="v", **first), row=i, col=1)
            t = _line(trend[name], "Local trend", REFERENCE, 1.3, legendgroup="t", **first)
            t.line.dash = "dash"
        fig.add_trace(t, row=i, col=1)
        odd = s[unusual[name]]
        fig.add_trace(go.Scatter(x=odd.index, y=odd, name="Unusual point", mode="markers", legendgroup="u",
                                 marker=dict(color=NEGATIVE, size=9, symbol="diamond", line=dict(color="white", width=1)),
                                 hovertemplate="Unusual point<extra></extra>",
                                 showlegend=i == 1 and any(u.any() for u in unusual.values())), row=i, col=1)
        _shade_gaps(fig, s, i)
    fig.update_annotations(font=dict(size=12, color=INK), x=0, xanchor="left")
    _layout(fig, title, subtitle, freq, 380 if n == 1 else 130 + 210 * n)
    fig.update_xaxes(range=_span(next(iter(data.values())).index))
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom",
                                  yref="paper"), margin_t=100)
    return fig


def _span(index) -> list:
    """The whole axis with a little air, also where the data starts or stops early."""
    pad = max((index[-1] - index[0]) * 0.02, pd.Timedelta(hours=12))
    return [index[0] - pad, index[-1] + pad]


def _reference(fig, unit_view: str):
    level = {"Index (start = 100)": 100, "% change": 0}.get(unit_view)
    if level is not None:
        fig.add_hline(y=level, line=dict(color=REFERENCE, width=1, dash="dot"))


def trend_figure(wide: pd.DataFrame, smooth: pd.DataFrame | None, title: str, subtitle: str, freq: str,
                 view: str = "Values") -> go.Figure:
    """One line per column, already ordered by size: the first three in colour, the rest grey.
    With `smooth`, one series shows both the values and the average; several series show the average only."""
    unit = "%" if view == "% change" else ""
    fig = go.Figure()
    if wide.shape[1] == 1:
        name = wide.columns[0]
        if smooth is not None:
            fig.add_trace(_line(wide[name], "Value", REFERENCE, 1.2, unit))
            fig.add_trace(_line(smooth[name], "Rolling average", TEAL, 2.4, unit))
        else:
            fig.add_trace(_line(wide[name], name, TEAL, 2.2, unit))
            fig.update_layout(showlegend=False)
    else:
        shown = (wide if smooth is None else smooth).iloc[:, :MAX_LINES]
        traces = []
        for i, c in enumerate(shown):
            color, dash = TOP[i] if i < len(TOP) else (OTHER, "solid")
            t = _line(shown[c], c, color, 2.4 if i < len(TOP) else 1.3, unit, legendrank=i + 1)
            t.line.dash = dash
            traces.append(t)
        fig.add_traces(traces[::-1])        # coloured lines on top
    _reference(fig, view)
    many = wide.shape[1] > 6
    _layout(fig, title, subtitle, freq, 460, unit, "closest" if many else "x unified")
    if many:
        for t in fig.data:
            t.hovertemplate = "%{x}<br>" + t.hovertemplate
    fig.update_xaxes(range=_span(wide.index))
    return fig


def panels_figure(wide: pd.DataFrame, smooth: pd.DataFrame | None, title: str, subtitle: str, freq: str,
                  view: str = "Values") -> go.Figure:
    """Small multiples on a shared scale."""
    unit = "%" if view == "% change" else ""
    shown = wide.iloc[:, :MAX_PANELS]
    cols = min(3, shown.shape[1])
    rows = -(-shown.shape[1] // cols)
    fig = make_subplots(rows=rows, cols=cols, shared_xaxes="all", shared_yaxes="all", horizontal_spacing=0.03,
                        vertical_spacing=0.28 / rows if rows > 1 else 0,
                        subplot_titles=[f"<b>{_short(c, 32)}</b>" for c in shown])
    for i, c in enumerate(shown):
        at = dict(row=i // cols + 1, col=i % cols + 1)
        if smooth is not None:
            fig.add_trace(_line(shown[c], "Value", OTHER, 1.2, unit), **at)
            fig.add_trace(_line(smooth[c], "Rolling average", TEAL, 2.2, unit), **at)
        else:
            fig.add_trace(_line(shown[c], c, TEAL, 2, unit), **at)
    fig.update_annotations(font=dict(size=12, color=INK))
    _reference(fig, view)
    _layout(fig, title, subtitle, freq, 130 + 190 * rows, unit)
    fig.update_xaxes(range=_span(wide.index), nticks=4)
    # Plotly does not scale linked y-axes itself when the x-range is fixed, so the shared scale is set here
    seen = shown.stack().tolist() + ([] if smooth is None else smooth[shown.columns].stack().tolist())
    seen += {"Index (start = 100)": [100], "% change": [0]}.get(view, [])
    low, high = min(seen), max(seen)
    pad = (high - low) * 0.06 or abs(high) * 0.1 or 1
    fig.update_yaxes(range=[low - pad, high + pad])
    fig.update_layout(showlegend=False, margin_t=104)
    return fig


def tuning_curve(s: dict) -> go.Figure:
    """The setting that matters most in a grid search: result on new rows and on the training rows."""
    t, name, low = s["curve"]["table"], s["curve"]["setting"], s["lower_is_better"]
    fig = go.Figure()
    for column, label, (color, dash) in (("Tested", "New rows (cross-validation)", TOP[0]), ("Trained", "Rows it was trained on", TOP[1])):
        fig.add_scatter(x=t.Value, y=t[column], name=label, mode="lines+markers", line=dict(color=color, dash=dash, width=2), marker=dict(size=8), hovertemplate=f"{_short(name)} = %{{x}}: %{{y:,.4~g}}<extra>{label}</extra>")
    best = t.Value[t.Tested.idxmin() if low else t.Tested.idxmax()]
    _layout(fig, f"{name} matters most: best at {best}", f"{s['measure']}, {'lower' if low else 'higher'} is better · a wide gap between the lines means overfitting", "", 380, hover="closest")
    fig.update_layout(legend=dict(orientation="h", y=-0.2, x=0))
    fig.update_xaxes(type="category", title=dict(text=_short(name), font=dict(size=12, color=MUTED)))
    fig.update_yaxes(tickformat="~s" if t.Tested.abs().max() >= 1000 else ",~g")
    return fig
