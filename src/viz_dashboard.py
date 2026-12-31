"""The charts on the dashboard: Plotly, one colour for size, two for direction, and a title that says what the chart shows."""
from __future__ import annotations

from html import escape

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import to_hex

from src import dashboard as db
from src.viz_interactive import _layout, _short
from src.viz_style import INK, MUTED, NEGATIVE, REFERENCE, TEAL

PALE = "#c9d6d6"            # bars that are not chosen
HEIGHT, MOST_DOTS = 360, 3000
CLICK = " · click a bar to filter"          # true in the app, not in the downloaded file
COOLWARM = [[x, to_hex(matplotlib.colormaps["coolwarm"](x))] for x in np.linspace(0, 1, 11)]
TEALS = [[0, "#f2f7f7"], [1, TEAL]]


def _tick(v, share: bool = False, digits: str = "") -> str:
    """Number format for an axis or a hover text: 12k for large values, 0.5 for small ones (the short form would say 500m)."""
    big = np.nanmax(np.abs(np.asarray(v, float)), initial=0) >= 1000
    return (".1%" if digits else ".0%") if share else f",{digits}~{'s' if big else 'g'}"


def _done(fig, title: str, subtitle: str, hover="closest"):
    """The title is kept beside the figure, as text that can wrap in a narrow column."""
    _layout(fig, "", "", "", HEIGHT, hover=hover)
    fig.update_layout(title=None, meta={"title": title, "subtitle": subtitle})
    fig.update_layout(showlegend=len(fig.data) > 1 and any(t.showlegend is not False for t in fig.data), bargap=0.25, margin=dict(l=10, r=16, t=30, b=30), dragmode=False,
                      legend=dict(orientation="h", y=1.0, x=1, xanchor="right", yanchor="bottom"))
    return fig


def trend(s: pd.Series, part: list, name: str, share: bool):
    x, whole = s.index.to_timestamp(), s.where(~s.index.isin(part))
    fmt = _tick(s, share, ".4")
    label = [db.name_of(p) + (" (not a whole period)" if p in part else "") for p in s.index]
    fig = go.Figure()
    fig.add_scatter(x=x, y=whole, mode="lines+markers" if len(s) <= 40 else "lines", line=dict(color=TEAL, width=2), marker=dict(size=6), customdata=label, hovertemplate=f"%{{customdata}}: %{{y:{fmt}}}<extra></extra>", showlegend=False)
    if part:
        at = s.index.isin(part)
        fig.add_scatter(x=x[at], y=s[at], mode="markers", marker=dict(size=9, color="white", line=dict(color=TEAL, width=2)), customdata=[l for l, p in zip(label, at) if p], hovertemplate=f"%{{customdata}}: %{{y:{fmt}}}<extra></extra>", showlegend=False)
    v = whole.dropna()
    title = f"{name} per period"
    if len(v) > 1:
        top = v.idxmax()
        title = f"{name} was highest in {db.name_of(top)}"
    _done(fig, title, f"{db.name_of(s.index[0])} to {db.name_of(s.index[-1])}" + (" · hollow = not a whole period" if part else ""))
    fig.update_yaxes(tickformat=_tick(s, share), rangemode="tozero" if (s.dropna() >= 0).all() and not share else "normal")
    return fig, title


def groups(t: pd.DataFrame, name: str, by: str, chosen: list, share: bool, adds: bool):
    """Horizontal bars. The bars can be clicked; the chosen ones keep their colour."""
    t = t.iloc[::-1]
    colour = [TEAL if not chosen or g in chosen else PALE for g in t.Group]
    colour = [REFERENCE if g == db.OTHER and not chosen else c for g, c in zip(t.Group, colour)]
    fig = go.Figure(go.Bar(x=t.Value, y=[_short(g, 28) for g in t.Group], orientation="h", width=_thin(len(t)), marker=dict(color=colour, cornerradius=4), text=[db.show(v, share) for v in t.Value], textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=11),
                           customdata=np.column_stack([t.Group, t.Rows]), hovertemplate="%{customdata[0]}: %{text}<br>%{customdata[1]:,} rows<extra></extra>", showlegend=False))
    real = t[t.Group != db.OTHER]
    top = real.loc[real.Value.idxmax()]
    total = t.Value.sum()
    title = f"{top.Group} has the most: {top.Value / total:.0%} of {name}" if adds and total > 0 and (t.Value >= 0).all() else f"{top.Group} is highest in {name}"
    _done(fig, title, f"Per {by}" + (f" · the {t.attrs['left_out']} lowest groups are not shown" if t.attrs.get("left_out") else "") + CLICK)
    fig.update_xaxes(tickformat=_tick(t.Value, share), showgrid=False, range=_room(t.Value))
    fig.update_yaxes(griddash="solid", gridcolor="rgba(0,0,0,0)", type="category")
    return fig, title


def _thin(n: int) -> float:
    """The width of a bar, so that one or two bars do not fill the chart."""
    return min(0.75, 0.14 * n)


def _room(v: pd.Series) -> list:
    """Space for the numbers outside the bars. The bars always start at zero."""
    low, high = min(0, v.min()), max(0, v.max())
    pad = 0.16 * ((high - low) or 1)
    return [low - pad if low < 0 else 0, high + pad]


def spread(t: pd.DataFrame, name: str, middle: float, share: bool):
    few = (t.From == t.To).all()
    f = (lambda v: f"{v:.1%}") if share else (lambda v: db.show(v))
    x = [db.text(v) for v in t.From] if few else (t.From + t.To) / 2
    fig = go.Figure(go.Bar(x=x, y=t.Rows, width=None if few else (t.To - t.From) * 0.94, marker=dict(color=TEAL), customdata=[f(a) if few else f"{f(a)} to {f(b)}" for a, b in zip(t.From, t.To)], hovertemplate="%{customdata}: %{y:,} rows<extra></extra>", showlegend=False))
    title = f"Half of the rows have {name} below {f(middle)}"
    if not few:
        fig.add_vline(x=middle, line=dict(color=INK, width=1.2, dash="dash"), annotation_text="median", annotation_font=dict(size=11, color=MUTED))
    beyond = t.attrs.get("beyond", 0)
    _done(fig, title, f"Rows per value{' interval' if not few else ''}" + (f" · {beyond:,} extreme rows are in the outer bars" if beyond else ""))
    fig.update_xaxes(tickformat=_tick(t.To, share)) if not few else fig.update_xaxes(type="category")
    fig.update_yaxes(tickformat=_tick(t.Rows))
    return fig, title


def boxes(d: pd.DataFrame, c, by, share: bool):
    key = d[by].map(db.text).astype(str)
    d = pd.DataFrame({"g": key, "v": d[c].astype(float)}).dropna()
    if d.empty:
        raise db.Nothing("No rows are left.")
    names = d.g.value_counts().index[:db.MOST_BARS]
    q = d[d.g.isin(names)].groupby("g").v.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack().sort_values(0.5)
    fig = go.Figure(go.Box(y=[_short(g, 28) for g in q.index], q1=q[0.25], median=q[0.5], q3=q[0.75], lowerfence=q[0.05], upperfence=q[0.95], orientation="h", line=dict(color=TEAL, width=1.6), fillcolor="rgba(0,128,128,0.18)", showlegend=False))
    title = f"{q.index[-1]} has the highest typical {c}"
    _done(fig, title, f"Per {by} · line = median, box = middle half, ends = 5% and 95%")
    fig.update_xaxes(tickformat=_tick(q, share))
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", type="category")
    return fig, title


def relation(d: pd.DataFrame, x, y):
    p = d[[x, y]].astype(float).dropna()
    if len(p) < 3:
        raise db.Nothing("Too few rows with both measures.")
    r = p[x].corr(p[y], method="spearman")
    some = p.sample(MOST_DOTS, random_state=0) if len(p) > MOST_DOTS else p
    fig = go.Figure(go.Scattergl(x=some[x], y=some[y], mode="markers", marker=dict(color=TEAL, size=8 if len(some) < 300 else 5, opacity=0.75 if len(some) < 300 else 0.35), hovertemplate=f"{_short(x)}: %{{x:,.4~g}}<br>{_short(y)}: %{{y:,.4~g}}<extra></extra>", showlegend=False))
    word = "no clear relationship" if not abs(r) >= 0.2 else ("a strong" if abs(r) >= 0.7 else "a moderate" if abs(r) >= 0.4 else "a weak") + (" positive" if r > 0 else " negative") + " relationship"
    title = f"{x} and {y}: {word}"
    _done(fig, title, f"Spearman {r:+.2f}" + (f" · {MOST_DOTS:,} of {len(p):,} rows are drawn" if len(p) > MOST_DOTS else f" · {len(p):,} rows"))
    # a logarithmic axis when the values stretch over several sizes
    for axis, c in ((fig.update_xaxes, x), (fig.update_yaxes, y)):
        far = p[c].min() > 0 and p[c].quantile(0.99) / p[c].quantile(0.01) > 100
        axis(type="log" if far else "linear", tickformat=_tick(p[c]), title=dict(text=_short(c) + (" (log)" if far else ""), font=dict(size=12, color=MUTED)))
    return fig, title


def correlation(m: pd.DataFrame):
    """coolwarm from -1 to 1, the same as in the rest of the app."""
    off = m.where(np.tril(np.ones(m.shape, bool), -1))
    names = [_short(c, 18) for c in m.columns]
    say = off.map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    fig = go.Figure(go.Heatmap(z=off.iloc[1:, :-1], x=names[:-1], y=names[1:], text=say.iloc[1:, :-1], texttemplate="%{text}", zmin=-1, zmax=1, colorscale=COOLWARM, xgap=2, ygap=2, hoverongaps=False, hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
                               colorbar=dict(thickness=10, tickvals=[-1, 0, 1], outlinewidth=0)))
    s = off.stack()
    title = "No correlations to show"
    if len(s):
        a, b = s.abs().idxmax()
        title = f"Strongest: {a} and {b} ({s[(a, b)]:+.2f})"
    _done(fig, title, "Pearson correlation · blue = negative, red = positive")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", type="category")
    fig.update_xaxes(type="category")
    return fig, title


def grid(t: pd.DataFrame, name: str, by: str, other: str, share: bool):
    say = t.map(lambda v: "" if pd.isna(v) else db.show(v, share))
    both = t.min().min() < 0 < t.max().max()
    edge = float(np.nanmax(np.abs(t.to_numpy(float))))
    fig = go.Figure(go.Heatmap(z=t, x=[_short(c, 16) for c in t.columns], y=[_short(i, 22) for i in t.index], text=say, texttemplate="%{text}" if t.size <= 80 else None, colorscale=COOLWARM if both else TEALS, zmin=-edge if both else None, zmax=edge if both else None,
                               xgap=2, ygap=2, hoverongaps=False, hovertemplate="%{y}, %{x}: %{text}<extra></extra>", colorbar=dict(thickness=10, outlinewidth=0, tickformat=_tick(t, share))))
    a, b = t.stack().idxmax()
    title = f"Highest: {a} and {b}, {db.show(t.loc[a, b], share)}"
    _done(fig, title, f"{name} per {by} and {other}")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", type="category")
    fig.update_xaxes(type="category")
    return fig, title


def budget(actual: pd.Series, plan: pd.Series, names: tuple):
    x = plan.index.to_timestamp()
    label = [db.name_of(p) for p in plan.index]
    actual = actual.reindex(plan.index)
    fmt = _tick(plan, digits=".4")
    fig = go.Figure()
    fig.add_bar(x=x, y=actual, name=_short(names[0]), marker=dict(color=TEAL, cornerradius=4), customdata=label, hovertemplate=f"%{{customdata}}: %{{y:{fmt}}}")
    fig.add_scatter(x=x, y=plan, name=_short(names[1]), mode="lines+markers", line=dict(color=INK, width=2, dash="dot"), marker=dict(size=7, color=INK), customdata=label, hovertemplate=f"%{{customdata}}: %{{y:{fmt}}}")
    both = actual.notna() & plan.notna()
    diff, base = float((actual - plan)[both].sum()), float(plan[both].sum())
    title = f"{names[0]} is {abs(diff / base):.1%} {'above' if diff > 0 else 'below'} budget" if base else f"{names[0]} against {names[1]}"
    _done(fig, title, "Per period, where both are known" if not both.all() else "Per period", hover="x unified")
    fig.update_yaxes(tickformat=_tick(plan))
    return fig, title


def variance(t: pd.DataFrame, by: str, chosen: list):
    """Actual − budget: overspend is positive and to the right."""
    t = t.iloc[::-1]
    colour = [PALE if chosen and g not in chosen else NEGATIVE if v > 0 else TEAL for g, v in zip(t.Group, t.Variance)]
    fig = go.Figure(go.Bar(x=t.Variance, y=[_short(g, 28) for g in t.Group], orientation="h", width=_thin(len(t)), marker=dict(color=colour, cornerradius=4), text=[db.show(v, sign=True) for v in t.Variance], textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=11),
                           customdata=np.column_stack([t.Group, [db.show(v) for v in t.Actual], [db.show(v) for v in t.Budget]]), hovertemplate="%{customdata[0]}: %{text}<br>actual %{customdata[1]}, budget %{customdata[2]}<extra></extra>", showlegend=False))
    big = t.loc[t.Variance.abs().idxmax()]
    title = f"Largest variance: {big.Group}, {db.show(big.Variance, sign=True)}"
    _done(fig, title, f"Actual − budget per {by} · plus = overspend{CLICK}")
    fig.update_xaxes(tickformat=_tick(t.Variance), range=_room(t.Variance))
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", type="category")
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    return fig, title


# ---- As a file --------------------------------------------------------------
_CSS = f"""body{{font-family:sans-serif;color:{INK};margin:24px auto;max-width:1240px;padding:0 16px}}.t{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}}
.t div{{border:1px solid #ddd;border-radius:6px;padding:12px}}.t span{{color:{MUTED};font-size:12px;display:block}}.t b{{font-size:24px;display:block;margin:4px 0}}.c>div{{min-width:0}}.c{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(480px,100%),1fr));gap:18px}}p{{color:{MUTED};margin:4px 0}}h3{{margin:12px 0 0;font-size:16px}}"""


def to_html(name: str, chosen: str, figures: list, figs: list) -> str:
    """One file that works without a network. It holds the numbers in the charts, not the rows of the table, except for the dots under “Two measures”."""
    tiles = "".join(f"<div><span>{escape(f['label'])}</span><b>{escape(f['value'])}</b><span>{escape(f['note'])}</span></div>" for f in figures)
    charts = "".join(f"<div><h3>{escape(fig.layout.meta['title'])}</h3><p>{escape(fig.layout.meta['subtitle'].removesuffix(CLICK))}</p>{go.Figure(fig).update_layout(meta=None).to_html(full_html=False, include_plotlyjs=i == 0, config={'displaylogo': False, 'responsive': True})}</div>" for i, fig in enumerate(figs))
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(name)}</title><style>{_CSS}</style></head><body><h1>{escape(name)}</h1><p>{escape(chosen)}</p><div class="t">{tiles}</div><div class="c">{charts}</div></body></html>'
