"""A cloud of rows in three dimensions that can be turned with the mouse."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.cluster_choice import NORMAL, UNUSUAL, colours
from src.cluster_names import NOISE
from src.viz_interactive import _short
from src.viz_style import INK, MUTED, NEGATIVE, TEAL

MOST = 4000


def cloud(points: pd.DataFrame, labels: pd.Series, title: str, subtitle: str, logs=()) -> go.Figure:
    """`points` has three columns. `logs`: the columns that are drawn on a logarithmic axis."""
    labels = labels.astype(str)
    if len(points) > MOST:           # the odd ones are few, so they are all kept
        odd = labels.isin([NOISE, UNUSUAL])
        rest = points[~odd]
        points = pd.concat([points[odd].head(MOST // 2), rest.sample(min(len(rest), MOST - min(int(odd.sum()), MOST // 2)), random_state=42)])
        labels = labels.loc[points.index]
    x, y, z = points.columns
    order = [n for n in labels.value_counts().index if n not in (NOISE, UNUSUAL)]
    look = dict(zip(order, [TEAL] if order == [NORMAL] else colours(len(order))))
    fig = go.Figure()
    for name in [*order, *(n for n in (NOISE, UNUSUAL) if (labels == n).any())]:
        p, odd = points[labels == name], name in (NOISE, UNUSUAL)
        fig.add_scatter3d(x=p[x], y=p[y], z=p[z], mode="markers", name=_short(name), text=[str(i) for i in p.index],
                          marker=dict(size=4 if odd else 3, color=NEGATIVE if odd else look[name], opacity=0.95 if odd else 0.3 if order == [NORMAL] else 0.65, symbol="x" if odd else "circle"),
                          hovertemplate=f"<b>{_short(name)}</b><br>Row %{{text}}<br>{_short(x, 24)}: %{{x:,.4~g}}<br>{_short(y, 24)}: %{{y:,.4~g}}<br>{_short(z, 24)}: %{{z:,.4~g}}<extra></extra>")
    axis = lambda c: dict(title=dict(text=_short(c, 24) + (" (log)" if c in logs else "")), type="log" if c in logs else "linear", backgroundcolor="#fafafa", gridcolor="#dddddd", color=MUTED)
    fig.update_layout(title=dict(text=f"<b>{_short(title, 90)}</b><br><span style='font-size:13px;color:{MUTED}'>{_short(subtitle, 140)}</span>", x=0, font=dict(size=17, color=INK)),
                      scene=dict(xaxis=axis(x), yaxis=axis(y), zaxis=axis(z), aspectmode="cube"), height=620, margin=dict(l=0, r=0, t=70, b=0), paper_bgcolor="white",
                      font=dict(family="sans-serif", color=INK, size=12), legend=dict(itemsizing="constant", y=0.95))
    return fig
