"""
Charts that carry one message. The title says the finding, one colour marks the point and the rest is grey, and labels stand at
the marks. `explain=False` gives the same data with everything shown, for finding out instead of telling.
"""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

from src import decide as de
from src import viz_style as ft
from src.interpret import num as _n

POINT, REST, OVER = ft.TEAL, "#c3c9ce", ft.NEGATIVE
MOST = 12


def _start(height: float = 4.2):
    fig, ax = plt.subplots(figsize=(9.6, height))
    return fig, ax


def _end(fig, ax, title: str, subtitle: str, grid: str | None):
    ft.style_axes(ax, grid_axis=grid)
    lines = textwrap.wrap(title, 88)
    h = fig.get_figheight()
    fig.suptitle("\n".join(lines), x=0.01, y=1 - 0.12 / h, ha="left", va="top", fontweight="bold", fontsize=13, color=ft.INK)
    fig.text(0.01, 1 - (0.2 + 0.24 * len(lines)) / h, subtitle, ha="left", va="top", fontsize=9.5, color=ft.MUTED)
    fig._suptitle.set_in_layout(False)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.5 + 0.24 * len(lines)) / h))
    fig._suptitle.set_in_layout(True)
    return fig


def _amounts(axis) -> None:
    axis.set_major_formatter(FuncFormatter(lambda v, _: _n(v) if abs(v) > 1e-12 else "0"))
    axis.set_major_locator(MaxNLocator(6))


def _short(name, most: int = 34) -> str:
    return textwrap.shorten(str(name), most, placeholder=" …") if " " in str(name) else str(name)[:most]


def _bars(names, values, marked, title, subtitle, explain, colour=POINT, line=None, line_says="", sign=False, labels=None):
    """Horizontal bars in the order given, the first at the top."""
    fig, ax = _start(ft._bar_height(len(names), 0.34, 3.0) + 0.3)
    y = np.arange(len(names))[::-1]
    ax.barh(y, values, height=0.62, color=[colour if m or not explain else REST for m in marked])
    ax.set_yticks(y, [_short(n) for n in names])
    for lab, m in zip(ax.get_yticklabels(), marked):
        lab.set_color(ft.INK if m or not explain else ft.MUTED)
        lab.set_fontweight("bold" if m and explain else "normal")
    span = max(max(values), 0) - min(min(values), 0) or 1
    texts = labels or [f"{de._sign(v)}" if sign and abs(v) < 1000 else f"{v:+,.0f}" if sign else _n(v) for v in values]
    for at, v, m, t in zip(y, values, marked, texts):
        if m or not explain or len(names) <= 8:
            ax.text(v + (0.01 if v >= 0 else -0.01) * span, at, t, va="center", ha="left" if v >= 0 else "right", fontsize=9, color=ft.INK if m else ft.MUTED, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.axvline(0, color=ft.INK, lw=0.8)
    if line is not None:
        ax.axvline(line, color=ft.REFERENCE, lw=1.2, ls="--")
        ax.annotate(line_says, (line, 1), xycoords=("data", "axes fraction"), xytext=(4, 2), textcoords="offset points", fontsize=8.5, color=ft.MUTED, va="bottom")
    ax.margins(x=0.12)
    if explain:
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    else:
        _amounts(ax.xaxis)
    return _end(fig, ax, title, subtitle, None if explain else "x")


def _outcome(s, explain):
    d = s.data
    fig, ax = _start()
    c, n = np.append(0, d["curve"]), d["n"]
    x = np.arange(len(c))
    ax.plot(x, c, color=REST if explain else ft.NAVY, lw=2)
    ax.plot([0, len(c) - 1], [0, d["everyone"]], color=ft.REFERENCE, lw=1, ls="--")
    half = len(c) // 2
    ax.annotate("picked at random", (half, d["everyone"] * half / (len(c) - 1)), xytext=(0, -6), textcoords="offset points", fontsize=9, color=ft.MUTED, va="top", ha="left")
    if n:
        ax.plot(x[:n + 1], c[:n + 1], color=POINT, lw=3)
        ax.plot([n], [c[n]], "o", color=POINT, ms=9, mec="white", mew=2)
        right = n > 0.7 * len(c)
        ax.annotate(f"Stop here: {n:,} rows, {_n(c[n])}", (n, c[n]), xytext=(-8 if right else 8, 8), textcoords="offset points", fontsize=10, fontweight="bold", color=ft.INK, ha="right" if right else "left")
    if not explain:
        best = int(np.argmax(c))
        ax.axvline(best, color=ft.WARNING, lw=1)
        ax.annotate(f"highest in hindsight: {best:,}", (best, 0.02), xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=ft.MUTED)
    ax.axhline(0, color=ft.INK, lw=0.8)
    ax.margins(y=0.16)
    _amounts(ax.yaxis)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Rows acted on, highest chance first")
    return _end(fig, ax, s.point, "Net gain so far: what the hits are worth, minus the cost of each contact", "y")


def _number(s, explain):
    steps = s.data["steps"][:MOST]
    if not steps:
        return None
    fig, ax = _start(ft._bar_height(len(steps), 0.5, 3.0) + 0.3)
    for i, t in enumerate(steps):
        y, c = len(steps) - 1 - i, POINT if i == 0 or not explain else REST
        ax.plot([t["low"], t["high"]], [y, y], color=c, lw=3, solid_capstyle="round")
        ax.plot([t["gain"]], [y], "o", color=c, ms=10, mec="white", mew=2)
        ax.annotate(f"{de._sign(t['gain'])}" + ("" if explain else f"  ({de._sign(t['low'])} to {de._sign(t['high'])})"), (t["gain"], y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5, color=ft.INK if c == POINT else ft.MUTED)
    ax.set_yticks(range(len(steps))[::-1], [textwrap.fill(t["name"], 38) for t in steps])
    ax.axvline(0, color=ft.INK, lw=0.8)
    ax.set_ylim(-0.6, len(steps) - 0.3)
    ax.margins(x=0.08)
    _amounts(ax.xaxis)
    return _end(fig, ax, s.point, f"Expected change in {s.measure} on average. The line is the likely range, with the other columns held still", "x" if not explain else None)


def _groups(s, explain):
    t, up = s.data["table"], s.data["higher_is_better"]
    t = t.sort_values("mean", ascending=up)             # the worst first: that is the message
    if len(t) > MOST:                                        # the clear ones, and both ends
        keep = t.index[t.clear][:MOST - 4].union(t.index[:2]).union(t.index[-2:], sort=False)
        t = t[t.index.isin(keep)]
    marked = t.clear.tolist()
    labels = [f"{_n(r['mean'])}" + ("" if explain else f" ± {_n(r.margin)}, {int(r['size']):,} rows") for _, r in t.iterrows()]
    return _bars(list(t.index), t["mean"].tolist(), marked, s.point, f"Average {s.measure} per {s.data['group']}" + (f", {len(t)} of {len(s.data['table'])} groups" if len(t) < len(s.data["table"]) else ""), explain,
                 line=s.data["middle"], line_says=f"the middle group: {_n(s.data['middle'])}", labels=labels)


def _themes(s, explain):
    t = s.data["table"]
    t = t.sort_values("Pull")
    marked = [i == 0 and v < 0 for i, v in enumerate(t.Pull)]
    return _bars(t.Theme.tolist(), t.Pull.tolist(), marked, s.point, f"How far each theme moves the average {s.measure}, compared with the other texts", explain, colour=OVER if explain else ft.NAVY, sign=True)


def _budget(s, explain):
    f = s.data["forecast"]
    if f is None:
        return reasons(s, explain)
    p, total = f["path"], f["total"]
    over = float(total.variance_year)
    colour = OVER if over > 0 else POINT
    fig, ax = _start()
    x = p.period
    k = int(p.actual.notna().sum())
    ax.plot(x, p.budget, color=ft.REFERENCE, lw=1.4, ls="--")
    ax.plot(x, p.actual, color=ft.INK if explain else ft.NAVY, lw=2.4)
    join = p.forecast.copy()
    join.iloc[k - 1] = p.actual.iloc[k - 1]
    ax.plot(x, join, color=colour, lw=2.4, ls=(0, (4, 1.5)))
    low, high = p.lower.copy(), p.upper.copy()
    low.iloc[k - 1] = high.iloc[k - 1] = p.actual.iloc[k - 1]
    if np.isfinite(high.iloc[-1]):
        ax.fill_between(x, low, high, color=colour, alpha=0.13, lw=0)
    end, plan = float(p.forecast.iloc[-1]), float(p.budget.iloc[-1])
    lo, hi = ax.get_ylim()
    apart = max(abs(end - plan), 0.07 * (hi - lo)) / 2
    mid, up = (end + plan) / 2, 1 if end >= plan else -1
    for v, text, strong in ((mid + up * apart, f"Forecast {_n(end)}", True), (mid - up * apart, f"Budget {_n(plan)}", False)):
        ax.annotate(text, (x.iloc[-1], v), xytext=(8, 0), textcoords="offset points", va="center", fontsize=10, fontweight="bold" if strong else "normal", color=ft.INK if strong else ft.MUTED, annotation_clip=False)
    ax.annotate("last month with actual", (x.iloc[k - 1], p.actual.iloc[k - 1]), xytext=(-6, 10), textcoords="offset points", ha="right", fontsize=9, color=ft.MUTED)
    ax.plot([x.iloc[k - 1]], [p.actual.iloc[k - 1]], "o", color=ft.INK, ms=6, mec="white", mew=1.5)
    _amounts(ax.yaxis)
    ax.set_ylim(bottom=min(0, lo))
    import matplotlib.dates as md
    ax.xaxis.set_major_locator(md.MonthLocator(interval=max(1, len(x) // 12)))
    ax.xaxis.set_major_formatter(md.DateFormatter("%b"))
    return _end(fig, ax, s.point, "Spent so far this year and the forecast, added up month by month. Shaded: the likely range", "y")


def _series(s, explain):
    d = s.data
    past, f, goal = d["past"], d["forecast"], d["goal"]
    shown = past.iloc[-max(4 * len(f), 24):] if explain else past
    fig, ax = _start()
    ax.plot(shown.index, shown, color="#8a9299" if explain else ft.NAVY, lw=2)
    x = [past.index[-1], *f.index]
    ax.plot(x, [past.iloc[-1], *f.value], color=POINT, lw=2.6)
    ax.fill_between(x, [past.iloc[-1], *f.low], [past.iloc[-1], *f.high], color=POINT, alpha=0.13, lw=0)
    ax.annotate(_n(f.value.iloc[-1]), (f.index[-1], f.value.iloc[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=10, fontweight="bold", color=ft.INK, annotation_clip=False)
    if goal is not None:
        ax.axhline(goal, color=ft.REFERENCE, lw=1.3, ls="--")
        ax.annotate(f"Goal {_n(goal)}", (shown.index[0], goal), xytext=(0, 4), textcoords="offset points", fontsize=9.5, color=ft.MUTED, va="bottom")
        if d["passed"] is not None:
            v = f.value[d["passed"]]
            ax.plot([d["passed"]], [v], "o", color=POINT, ms=10, mec="white", mew=2)
            ax.annotate("goal passed", (d["passed"], v), xytext=(-8, 9), textcoords="offset points", ha="right", fontsize=10, fontweight="bold", color=ft.INK)
    _amounts(ax.yaxis)
    return _end(fig, ax, s.point, f"{s.measure} per period, and the forecast. Shaded: the likely range", "y")


def draw(story: de.Story, explain: bool = True):
    """What happened, in one chart. None when there is nothing to draw."""
    return {de.OUTCOME: _outcome, de.NUMBER: _number, de.GROUPS: _groups, de.THEMES: _themes, de.BUDGET: _budget, de.SERIES: _series}[story.kind](story, explain)


def reasons(story: de.Story, explain: bool = True):
    """Who stands behind it. Only for the budget, where the first chart shows the whole."""
    if story.kind != de.BUDGET:
        return None
    v = story.data["variance"]
    v = v.reindex(v.abs().sort_values(ascending=False).index[:MOST]).sort_values(ascending=False)
    total = float(story.data["variance"].sum())
    lead = v.index[0] if total > 0 else v.index[-1]
    fig = _bars(list(v.index), v.tolist(), [i == lead for i in v.index], f"{lead} stands out with {v[lead]:+,.0f} against budget",
                "Variance at the end of the year (actual and forecast minus budget). Overspend is positive", explain, colour=OVER if v[lead] > 0 else POINT, sign=True)
    if not explain:
        for bar, x in zip(fig.axes[0].patches, v):
            bar.set_color(OVER if x > 0 else POINT)
    return fig
