"""
Chart Finder: a catalogue of charts by purpose, each drawn on the user's own data.

Every chart lists the column roles it needs. `fits` says whether the dataset has them; `Chart.draw(df, c)` returns a
Matplotlib or Plotly figure, or raises ValueError with a message for the user. `c` holds the chosen column per role,
plus `how` (sum, mean, count, last) and `freq` for charts over time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter, ScalarFormatter

from src import infer
from src import time_profile as tp
from src import viz_style as ft
from src import viz_time as vt
from src.viz_style import INK, MUTED, NAVY, REFERENCE, TEAL, WARNING

GREY = "#cfcfcf"
MAX_POINTS = 400
PURPOSES = {
    "Deviation": "How far are values from a reference, such as zero, the average or a budget?",
    "Correlation": "Do two or more measures move together? That does not mean one causes the other.",
    "Ranking": "Who is first and last? The order matters more than the exact amount.",
    "Distribution": "Which values occur, how often, and how spread out are they?",
    "Change over time": "How does something develop, and is there a pattern that repeats?",
    "Magnitude": "How big are things compared with each other?",
    "Part-to-whole": "What does a total consist of?",
    "Flow": "How do amounts or records move from one state to another?",
}
ROLES = {"date": "a date column", "cat": "a column with 2–50 categories", "cat2": "a second column with 2–50 categories",
         "pair": "a column with exactly two values", "num": "a numeric column", "num2": "two numeric columns",
         "num3": "three numeric columns"}


@dataclass(frozen=True)
class Chart:
    name: str
    purpose: str
    needs: tuple
    use: str
    avoid: str
    draw: Callable
    time_no: str = ""           # number in "60 Ways to Visualize Time"
    combine: bool = False       # rows are combined, so sum, mean or count must be chosen


# ---- Columns ----------------------------------------------------------------
def column_roles(df: pd.DataFrame) -> dict:
    """Which columns can play which role. Identifiers and years come last among the numbers."""
    dates = infer.date_columns(df)
    unique = {c: df[c].nunique() for c in df.columns}
    nums = [c for c in infer.measures(df) if unique[c] > 2 and c not in dates]
    number = {c: pd.api.types.is_numeric_dtype(df[c]) for c in df.columns}
    lines = infer.line_columns(df, dates[0]) if dates else []
    # What is followed over time comes first, then text, then numbers with few values; two values say the least
    cats = sorted((c for c in df.columns if c not in dates and 2 <= unique[c] <= (12 if number[c] else 50)),
                  key=lambda c: (c not in lines, number[c], unique[c] == 2))
    return {"date": dates, "cat": cats, "cat2": cats, "pair": [c for c in cats if unique[c] == 2],
            "num": nums, "num2": nums, "num3": nums}


def missing_roles(chart: Chart, roles: dict) -> list:
    """What the dataset lacks for this chart, in plain words. Empty when the chart fits."""
    need = {"cat2": ("cat", 2), "num2": ("num", 2), "num3": ("num", 3)}
    out = []
    for r in chart.needs:
        base, n = need.get(r, (r, 1))
        if len(roles[base]) < n:
            out.append(ROLES[r])
    if "pair" in chart.needs and "cat" in chart.needs and roles["pair"] and not set(roles["cat"]) - {roles["pair"][0]}:
        out.append("another category column")
    return out


# ---- Data -------------------------------------------------------------------
def _by_group(df, cat, num, how, n=15) -> pd.Series:
    """One value per category, the n largest."""
    g = df.groupby(df[cat].astype(str).where(df[cat].notna()), observed=True)[num]
    s = (g.sum(min_count=1) if how in ("sum", "last") else g.agg(how)).dropna()
    if s.empty:
        raise ValueError(f"'{num}' has no values per '{cat}'.")
    return s.sort_values(ascending=False).head(n)


def _series(df, c, limit: int | None = None) -> pd.Series:
    s = _wide(df, c, None).iloc[:, 0]
    if s.notna().sum() < 2:
        raise ValueError("Fewer than two periods have data. Choose a shorter period.")
    return s.iloc[-limit:] if limit else s


def _wide(df, c, groups) -> pd.DataFrame:
    lines = [x for x in infer.line_columns(df, c.date) if x not in (groups or [])] if c.how == "last" else []
    return tp.by_size(tp.aggregate(df, c.date, c.num, c.freq, c.how, groups or [], lines), c.how)


def _label(index, freq) -> list:
    f = {"Month": "%b %y", "Year": "%Y"}.get(freq, "%d %b %y")
    return [f"Q{d.quarter} {d:%y}" if freq == "Quarter" else d.strftime(f) for d in index]


def _title(name, how) -> str:
    return f"{ {'sum': 'Sum', 'mean': 'Mean', 'count': 'Number', 'last': 'Last value'}[how]} of {name}"


def _axes(w=10, h=4.3):
    return plt.subplots(figsize=(w, h))


def _done(fig, ax, title, sub, money="y", **kw):
    ft.style_axes(ax, title, sub, **{"xlabel": "", "ylabel": "", "grid_axis": "y", **kw})
    if money:
        getattr(ax, f"{money}axis").set_major_formatter(FuncFormatter(vt.compact))
    return ft._finish(fig)


def _above_below(values) -> list:
    """Neutral colours: above and below a reference is not the same as good and bad."""
    return [NAVY if v >= 0 else WARNING for v in values]


def _sample(d: pd.DataFrame, n: int) -> pd.DataFrame:
    return d.sample(n, random_state=0) if len(d) > n else d


def _groups(df, cat, num, n=8) -> list:
    """[(name, values)] for the n most frequent categories, highest median first."""
    d = df[[cat, num]].dropna()
    keep = d[cat].value_counts().index[:n]
    out = [(str(k), d.loc[d[cat] == k, num]) for k in keep]
    if not out:
        raise ValueError(f"'{num}' has no values per '{cat}'.")
    return sorted(out, key=lambda g: g[1].median(), reverse=True)


# ---- Deviation --------------------------------------------------------------
def diverging_bar(df, c):
    mean = df[c.num].mean()
    s = (df.groupby(df[c.cat].astype(str), observed=True)[c.num].mean() - mean).dropna()
    s = s.reindex(s.abs().sort_values(ascending=False).index[:20]).sort_values()
    fig, ax = _axes(9, ft._bar_height(len(s)))
    ax.barh(s.index, s, color=_above_below(s), height=0.65)
    ax.axvline(0, color=INK, lw=0.9)
    return _done(fig, ax, f"{s.abs().idxmax()} is furthest from the average {c.num}",
                 f"Mean per {c.cat} minus the overall mean ({vt.compact(mean)})", "x", grid_axis="x")


def target_bar(df, c):
    """Actual minus target per group. Above is positive, and red when the target is a budget."""
    how = "sum" if c.how == "last" else c.how
    d = df.dropna(subset=[c.num, c.num2])
    d = d.groupby(d[c.cat].astype(str), observed=True)[[c.num, c.num2]].agg(how)
    gap = (d[c.num] - d[c.num2]).dropna()
    if gap.empty:
        raise ValueError("No group has both values.")
    gap = gap.reindex(gap.abs().sort_values(ascending=False).index[:15]).sort_values()
    budget = getattr(c, "versus_budget", False)
    fig, ax = _axes(9, ft._bar_height(len(gap)))
    ax.barh(gap.index, gap, color=[(ft.NEGATIVE if v > 0 else ft.POSITIVE) for v in gap] if budget else _above_below(gap), height=0.65)
    ax.axvline(0, color=INK, lw=0.9)
    over = int((gap > 0).sum())
    title = f"{gap.idxmax()} is furthest above {c.num2}" if over else f"No group is above {c.num2}"
    return _done(fig, ax, title, f"{c.num} minus {c.num2} per {c.cat} · {how} · {over} of {len(gap)} are above" + (" · red = above budget" if budget else ""), "x", grid_axis="x")


def _levels(s: pd.Series) -> list:
    """The steps of a scale in order: numbers by size, categories in their own order, text from A to Z."""
    v = s.dropna()
    out = [x for x in v.cat.categories if (v == x).any()] if isinstance(v.dtype, pd.CategoricalDtype) else sorted(v.unique(), key=lambda x: (isinstance(x, str), x))
    if not 3 <= len(out) <= 7:
        raise ValueError(f"'{s.name}' needs 3 to 7 steps, such as negative, neutral and positive.")
    return out


def diverging_stacked(df, c):
    d = df[[c.cat, c.cat2]].dropna()
    steps = _levels(d[c.cat2])
    size = d[c.cat].astype(str).value_counts()
    top = (size[size >= 5] if (size >= 5).any() else size).index[:15]           # a group of one row is always 100 %
    share = pd.crosstab(d[c.cat].astype(str), d[c.cat2].astype(object), normalize="index").reindex(index=top, columns=steps).fillna(0)
    low, mid = len(steps) // 2, len(steps) % 2
    left = share.iloc[:, :low].sum(axis=1) + (share.iloc[:, low] / 2 if mid else 0)
    share, left = share.loc[(share.iloc[:, low + mid:].sum(axis=1) - share.iloc[:, :low].sum(axis=1)).sort_values().index], left
    at = -left[share.index]
    fade = lambda color, n: [plt.matplotlib.colors.to_rgba(color, a) for a in np.linspace(1, 0.45, n)]
    colors = fade(WARNING, low) + [GREY] * mid + fade(NAVY, low)[::-1]
    fig, ax = _axes(9, ft._bar_height(len(share)) + 0.5)
    for step, color in zip(steps, colors):
        ax.barh(share.index, share[step], left=at, color=color, height=0.7, label=str(step))
        at = at + share[step]
    ax.axvline(0, color=INK, lw=0.9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0%}"))
    ax.legend(ncols=len(steps), loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=9)
    return _done(fig, ax, f"{share.index[-1]} leans most towards {steps[-1]}", f"Share of {c.cat2} per {c.cat}, {steps[0]} to the left and {steps[-1]} to the right", None, grid_axis="x")


def _mirror(ax, labels, left, right, names):
    ax.barh(labels, -np.asarray(left, float), color=TEAL, height=0.75)
    ax.barh(labels, right, color=WARNING, height=0.75)
    ax.axvline(0, color=INK, lw=0.9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0%}"))
    top = max(np.max(left), np.max(right)) * 1.1 or 1
    ax.set_xlim(-top, top)
    for x, n, color in ((0.02, names[0], TEAL), (0.98, names[1], WARNING)):
        ax.annotate(f"■ {n}", (x, 1.0), xycoords="axes fraction", ha="left" if x < 0.5 else "right", va="bottom",
                    fontsize=10, color=color, fontweight="bold")


def _two(df, pair, num=None) -> list:
    values = sorted(df[pair].dropna().unique(), key=str)
    if len(values) != 2:
        raise ValueError(f"'{pair}' must have exactly two values.")
    if num is not None and df.dropna(subset=[num])[pair].nunique() < 2:
        raise ValueError(f"'{num}' has values for only one of the two sides of '{pair}'.")
    return values


def butterfly(df, c):
    a, b = _two(df, c.pair)
    d = df[[c.cat, c.pair]].dropna()
    share = pd.crosstab(d[c.cat].astype(str), d[c.pair], normalize="columns")
    share = share.loc[d[c.cat].astype(str).value_counts().index[:15]].iloc[::-1]
    fig, ax = _axes(9, ft._bar_height(len(share)) + 0.3)
    _mirror(ax, share.index, share[a], share[b], (f"{c.pair} = {a}", f"{c.pair} = {b}"))
    gap = (share[b] - share[a]).abs().idxmax()
    return _done(fig, ax, f"The two sides differ most for {gap}\n", None, None, grid_axis="x",
                 xlabel=f"Share of rows within each side, per {c.cat}")


def surplus_deficit(df, c):
    a = _series(df, c)
    other = type(c)(**{**vars(c), "num": c.num2})
    b = _series(df, other).reindex(a.index)
    budget = getattr(c, "versus_budget", False)
    n = int((a > b).sum())
    fig = ft.surplus_deficit_lines(a.index, a, b, str(c.num)[:22], str(c.num2)[:22],
                                    f"{c.num} is above {c.num2} in {n} of {int((a.notna() & b.notna()).sum())} periods",
                                    f"{_title('both', c.how)} per {c.freq.lower()} · red = {'above budget' if budget else 'below'}",
                                    positive_is_good=not budget)
    return fig


def tidy(fig):
    """Large numbers as 1,2 mill. instead of 1.2 with a loose 1e6 at the end of the axis."""
    if isinstance(fig, plt.Figure):
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                if type(axis.get_major_formatter()) is ScalarFormatter and max(map(abs, axis.get_view_interval())) >= 1e5:
                    axis.set_major_formatter(FuncFormatter(vt.compact))
    return fig


def one_date(df: pd.DataFrame, date, num) -> tuple[pd.DataFrame, pd.Timestamp]:
    """The rows of the last date with an amount. Running totals must not be added up across dates."""
    t = infer.parse_dates(df[date])
    last = t[df[num].notna()].max()
    return df[t == last], last


def drop_incomplete(df: pd.DataFrame, date, freq: str) -> tuple[pd.DataFrame, list]:
    """Without a first or last period that the data only partly covers. Returns the names of what was left out."""
    t = infer.parse_dates(df[date])
    first, last = tp.incomplete_ends(t, freq)
    period = t.dt.to_period(tp.FREQUENCIES[freq][0])
    if period.nunique() - first - last < 3:
        return df, []
    cut = [p for p, out in ((period.min(), first), (period.max(), last)) if out]
    return df[~period.isin(cut)], [str(p) for p in cut]


def variance_to_average(df, c):
    s = _series(df, c, 60)
    d = s - s.mean()
    fig, ax = _axes()
    ax.bar(range(len(d)), d, color=_above_below(d.fillna(0)), width=0.75)
    ax.axhline(0, color=INK, lw=0.9)
    _ticks(ax, s.index, c.freq)
    return _done(fig, ax, f"{int((d > 0).sum())} of {d.notna().sum()} periods are above the average",
                 f"{_title(c.num, c.how)} per {c.freq.lower()}, minus the average {vt.compact(s.mean())}")


def _ticks(ax, index, freq, most=12):
    step = max(1, -(-len(index) // most))
    ax.set_xticks(range(0, len(index), step), _label(index[::step], freq))
    if len(index) > 8:
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")


# ---- Correlation ------------------------------------------------------------
def scatter(df, c):
    return ft.scatter_relationship(df, c.num, c.num2)


def bubble(df, c):
    d = _sample(df[[c.num, c.num2, c.num3]].dropna(), MAX_POINTS)
    size = d[c.num3].abs()
    fig, ax = _axes(9, 5)
    ax.scatter(d[c.num], d[c.num2], s=12 + 380 * size / (size.max() or 1), color=TEAL, alpha=0.4, edgecolor="white")
    note = f" · random sample of {len(d)} rows" if len(d) < df[[c.num, c.num2, c.num3]].dropna().shape[0] else ""
    _done(fig, ax, f"{c.num2} against {c.num}", f"Bubble area = {c.num3}{note}", xlabel=c.num, ylabel=c.num2)
    ax.xaxis.set_major_formatter(FuncFormatter(vt.compact))
    return fig


def xy_heatmap(df, c):
    d = df[[c.cat, c.cat2, c.num]].dropna()
    t = d.pivot_table(index=c.cat, columns=c.cat2, values=c.num, aggfunc="sum" if c.how == "last" else c.how, observed=True)
    t = t.loc[d[c.cat].value_counts().index[:15].intersection(t.index), d[c.cat2].value_counts().index[:12].intersection(t.columns)]
    fig, ax = _axes(10, max(3.2, 0.42 * len(t) + 1.6))
    im = ax.pcolormesh(np.ma.masked_invalid(t.to_numpy(float)), cmap=ft.SEQUENTIAL_CMAP, edgecolors="white", linewidth=1.5)
    middle = np.nanmean([np.nanmin(t.to_numpy()), np.nanmax(t.to_numpy())])
    for (i, j), v in np.ndenumerate(t.to_numpy(float)):
        if np.isfinite(v):
            ax.text(j + 0.5, i + 0.5, vt.compact(v), ha="center", va="center", fontsize=8,
                    color="white" if v > middle else INK)
    ax.set_xticks(np.arange(t.shape[1]) + 0.5, [str(x)[:14] for x in t.columns], rotation=35 if t.shape[1] > 5 else 0,
                  ha="right" if t.shape[1] > 5 else "center")
    ax.set_yticks(np.arange(t.shape[0]) + 0.5, [str(x)[:22] for x in t.index])
    ax.invert_yaxis()
    fig.colorbar(im, ax=ax, format=FuncFormatter(vt.compact), pad=0.01).outline.set_visible(False)
    top = t.stack().idxmax()
    return _done(fig, ax, f"Highest: {top[0]} × {top[1]}", f"{_title(c.num, c.how)} per {c.cat} and {c.cat2} · empty = no rows",
                 None, grid_axis=None)


def connected_scatter(df, c):
    a = _series(df, c, 40)
    b = _series(df, type(c)(**{**vars(c), "num": c.num2, "how": infer.measure_kind(df, c.date, c.num2).how})).reindex(a.index)
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(d) < 3:
        raise ValueError("Needs at least three periods with both values.")
    fig, ax = _axes(8, 5.2)
    ax.plot(d.a, d.b, color=GREY, lw=1.3)
    ax.scatter(d.a, d.b, c=np.arange(len(d)), cmap=ft.SEQUENTIAL_CMAP, edgecolor=TEAL, s=45, zorder=3)
    names = _label(d.index, c.freq)
    for i in (0, len(d) - 1):
        ax.annotate(names[i], (d.a.iloc[i], d.b.iloc[i]), xytext=(8, 6), textcoords="offset points", fontsize=9, fontweight="bold")
    _done(fig, ax, f"{c.num} and {c.num2} from {names[0]} to {names[-1]}", f"One dot per {c.freq.lower()}, darker = later",
          xlabel=c.num, ylabel=c.num2)
    ax.xaxis.set_major_formatter(FuncFormatter(vt.compact))
    return fig


def correlation_matrix(df, c):
    return ft.correlation_heatmap(df[column_roles(df)["num"][:12]].corr())


# ---- Ranking ----------------------------------------------------------------
def ordered_bar(df, c, lollipop=False):
    s = _by_group(df, c.cat, c.num, c.how)
    return ft.ranked_barh(s, f"{s.index[0]} is highest", f"{_title(c.num, c.how)} per {c.cat} · top {len(s)}",
                          fmt="{:,.0f}" if s.abs().max() >= 100 else "{:,.2f}", lollipop=lollipop)


def lollipop(df, c):
    return ordered_bar(df, c, True)


def dot_strip(df, c):
    g = _groups(df, c.cat, c.num, 12)
    fig, ax = _axes(9, ft._bar_height(len(g)))
    for i, (_, v) in enumerate(g):
        v = v.sample(MAX_POINTS, random_state=0) if len(v) > MAX_POINTS else v
        ax.scatter(v, np.full(len(v), i), color=TEAL, alpha=0.3, s=22, linewidth=0)
        ax.scatter(v.median(), i, color=WARNING, s=60, zorder=3, edgecolor="white")
    ax.set_yticks(range(len(g)), [n[:26] for n, _ in g])
    ax.invert_yaxis()
    return _done(fig, ax, f"{g[0][0]} has the highest median {c.num}", f"One dot per row (at most {MAX_POINTS} per group), orange = median",
                 "x", grid_axis="x")


def _ends(df, c, n):
    w = _wide(df, c, [c.cat]).iloc[:, :n].dropna(how="all")
    if len(w) < 2:
        raise ValueError("Needs at least two periods with data.")
    return w


def slope(df, c):
    w = _ends(df, c, 12)
    a, b = w.iloc[0], w.iloc[-1]
    both = (a.notna() & b.notna())
    if both.sum() < 2:
        raise ValueError("Fewer than two groups have data in both the first and the last period. Choose a longer period.")
    names = _label(w.index[[0, -1]], c.freq)
    top = (b - a)[both].abs().idxmax()
    return vt.slope_graph(a[both], b[both], names[0], names[1], f"{top} changed most from {names[0]} to {names[1]}",
                          f"{_title(c.num, c.how)} per {c.cat} · red = up, green = down")


def bump(df, c):
    w = _ends(df, c, 10).iloc[-12:].dropna(axis=1)
    if w.shape[1] < 2:
        raise ValueError("Fewer than two groups have data in every period. Choose a longer period.")
    fig = vt.bump_chart(w.T, f"{w.iloc[-1].idxmax()} is first in {_label(w.index[-1:], c.freq)[0]}",
                        f"Rank by {_title(c.num, c.how).lower()} per {c.freq.lower()} · groups with data in every period")
    _ticks(fig.axes[0], w.index, c.freq)
    fig.axes[0].set_ylabel("Rank")
    return ft._finish(fig)


# ---- Distribution -----------------------------------------------------------
def histogram(df, c):
    return ft.distribution_plot(df[c.num], "Histogram", xlabel=c.num)


def ecdf(df, c):
    return ft.distribution_plot(df[c.num], "Cumulative (ECDF)", xlabel=c.num)


def box(df, c):
    return ft.grouped_distribution(df, c.cat, c.num, "Box Plot")


def violin(df, c):
    return ft.grouped_distribution(df, c.cat, c.num, "Violin Plot")


def pyramid(df, c):
    a, b = _two(df, c.pair, c.num)
    d = df[[c.num, c.pair]].dropna()
    edges = np.unique(np.histogram_bin_edges(d[c.num].clip(*d[c.num].quantile([0.005, 0.995])), 14))
    share = [np.histogram(d.loc[d[c.pair] == v, c.num], edges)[0] / max(1, (d[c.pair] == v).sum()) for v in (a, b)]
    fig, ax = _axes(9, 5)
    labels = [f"{vt.compact(x)} – {vt.compact(y)}" for x, y in zip(edges[:-1], edges[1:])]
    _mirror(ax, range(len(labels)), share[0], share[1], (f"{c.pair} = {a}", f"{c.pair} = {b}"))
    ax.set_yticks(range(len(labels)), labels)
    med = [d.loc[d[c.pair] == v, c.num].median() for v in (a, b)]
    return _done(fig, ax, f"Median {c.num}: {vt.compact(med[0])} against {vt.compact(med[1])}\n", None, None, grid_axis="x",
                 xlabel="Share of rows within each side")


def frequency_polygons(df, c):
    g = _groups(df, c.cat, c.num, 3)
    every = pd.concat([v for _, v in g])
    edges = np.histogram_bin_edges(every.clip(*every.quantile([0.005, 0.995])), 20)
    fig, ax = _axes()
    for (name, v), (color, dash) in zip(g, ((TEAL, "-"), (NAVY, "--"), (WARNING, "-"))):
        ax.plot((edges[:-1] + edges[1:]) / 2, np.histogram(v, edges)[0] / len(v), color=color, linestyle=dash, lw=2, label=name)
    ax.legend(fontsize=9)
    _done(fig, ax, f"{c.num} for the {len(g)} largest groups in {c.cat}", "Share of rows within each group", None, xlabel=c.num)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_formatter(FuncFormatter(vt.compact))
    return fig


def barcode(df, c):
    g = _groups(df, c.cat, c.num, 10)
    fig, ax = _axes(9, ft._bar_height(len(g)))
    for i, (_, v) in enumerate(g):
        v = v.sample(MAX_POINTS, random_state=0) if len(v) > MAX_POINTS else v
        ax.vlines(v, i - 0.36, i + 0.36, color=TEAL, alpha=0.35, lw=1)
        ax.vlines(v.median(), i - 0.42, i + 0.42, color=WARNING, lw=3)
    ax.set_yticks(range(len(g)), [n[:26] for n, _ in g])
    ax.invert_yaxis()
    return _done(fig, ax, f"{g[0][0]} has the highest median {c.num}", f"One line per row (at most {MAX_POINTS} per group), orange = median",
                 "x", grid_axis="x")


def beeswarm(df, c):
    import seaborn as sns
    g = _groups(df, c.cat, c.num, 5)
    d = pd.concat([pd.DataFrame({"g": n, "v": v.sample(min(len(v), 120), random_state=0)}) for n, v in g])
    fig, ax = _axes(9, 5)
    sns.swarmplot(data=d, x="g", y="v", order=[n for n, _ in g], color=TEAL, size=3.6, ax=ax, warn_thresh=1)
    return _done(fig, ax, f"{g[0][0]} has the highest median {c.num}", "One dot per row, at most 120 per group")


# ---- Change over time -------------------------------------------------------
def _time(df, c, title, sub, paint):
    s = _series(df, c)
    fig, ax = _axes(11)
    paint(ax, s)
    return _done(fig, ax, title(s) if callable(title) else title, f"{_title(c.num, c.how)} per {c.freq.lower()}{sub}")


def line(df, c):
    return _time(df, c, lambda s: tp.movement(s, c.num, tp.incomplete_ends(tp.parse_dates(df[c.date]), c.freq)), "",
                 lambda ax, s: ax.plot(s.index, s, color=TEAL, lw=2))


def stepped(df, c):
    return _time(df, c, lambda s: f"{c.num} changes in steps", "",
                 lambda ax, s: ax.step(s.index, s, where="post", color=TEAL, lw=2))


def moving_average(df, c):
    def paint(ax, s):
        w = max(2, min(12, len(s) // 5))
        ax.plot(s.index, s, color=GREY, lw=1.2, label="Value")
        ax.plot(s.index, tp.rolling_mean(s.to_frame(), w).iloc[:, 0], color=TEAL, lw=2.4, label=f"Average of the last {w}")
        ax.legend(fontsize=9)
    return _time(df, c, lambda s: tp.movement(s, c.num), "", paint)


def area(df, c):
    def paint(ax, s):
        ax.fill_between(s.index, 0, s, color=TEAL, alpha=0.25)
        ax.plot(s.index, s, color=TEAL, lw=1.8)
    return _time(df, c, lambda s: f"{c.num} peaks in {_label([s.idxmax()], c.freq)[0]}", " · from zero", paint)


def share_area(df, c):
    w = _wide(df, c, [c.cat])
    if (w < 0).any().any():
        raise ValueError("Shares need values of zero or more; this column has negative values.")
    top = w.iloc[:, :3].copy()
    if w.shape[1] > 3:
        top["Other"] = w.iloc[:, 3:].sum(axis=1, min_count=1)
    total = top.sum(axis=1, min_count=1)
    share = top.fillna(0).div(total.where(total > 0), axis=0).dropna()
    if len(share) < 2:
        raise ValueError("Needs at least two periods with data.")
    fig, ax = _axes(11)
    ax.stackplot(share.index, share.T, labels=[str(x) for x in share], colors=[TEAL, NAVY, WARNING, GREY], alpha=0.85)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, -0.24), fontsize=9)
    ax.set_ylim(0, 1)
    move = share.iloc[-1] - share.iloc[0]
    _done(fig, ax, f"{move.abs().idxmax()} changed its share most ({move[move.abs().idxmax()] * 100:+.0f} points)",
          f"Share of {_title(c.num, c.how).lower()} per {c.freq.lower()} · periods without data are left out", None)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    return fig


def running_total(df, c):
    if c.how == "last":
        raise ValueError("These amounts are already accumulated. Use a line instead.")
    def paint(ax, s):
        t = s.cumsum()
        ax.fill_between(t.index, 0, t.ffill(), color=TEAL, alpha=0.2)
        ax.plot(t.index, t.ffill(), color=TEAL, lw=2)
    return _time(df, c, lambda s: f"{vt.compact(s.sum())} in total", " · accumulated", paint)


def difference(df, c):
    s = _series(df, c, 60)
    d = s.diff()
    fig, ax = _axes(11)
    ax.bar(range(len(d)), d, color=_above_below(d.fillna(0)), width=0.75)
    ax.axhline(0, color=INK, lw=0.9)
    _ticks(ax, s.index, c.freq)
    if d.notna().sum() == 0:
        raise ValueError("No two neighbouring periods have data.")
    return _done(fig, ax, f"Largest change: {_label([d.abs().idxmax()], c.freq)[0]} ({vt.signed(d[d.abs().idxmax()])})",
                 f"{_title(c.num, c.how)} per {c.freq.lower()}, change from the period before")


def versus_first(df, c):
    s = _series(df, c)
    first = s.dropna().iloc[0]
    if first <= 0:
        raise ValueError("The first period is zero or negative, so a percentage change has no meaning.")
    p = s / first - 1
    fig, ax = _axes(11)
    ax.plot(p.index, p, color=TEAL, lw=2)
    ax.axhline(0, color=REFERENCE, lw=1, linestyle="--")
    _done(fig, ax, f"{p.dropna().iloc[-1]:+.0%} since {_label([s.first_valid_index()], c.freq)[0]}",
          f"{_title(c.num, c.how)} per {c.freq.lower()}, change from the first period", None)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    return fig


def time_columns(df, c):
    s = _series(df, c, 36)
    fig, ax = _axes(11)
    ax.bar(range(len(s)), s, color=TEAL, width=0.72)
    ax.axhline(0, color=INK, lw=0.8)
    _ticks(ax, s.index, c.freq)
    return _done(fig, ax, f"{c.num} is highest in {_label([s.idxmax()], c.freq)[0]}",
                 f"{_title(c.num, c.how)} per {c.freq.lower()} · at most the last 36 periods")


def _at(df, c, freq):
    return _series(df, type(c)(**{**vars(c), "freq": freq}))


def cycle(df, c):
    step = tp.detect_granularity(tp.parse_dates(df[c.date]))
    if tp.DAYS[step] > 30:
        raise ValueError("Needs data per month or more often.")
    s = _at(df, c, "Month" if tp.DAYS[step] > 1 else "Day")
    name = "month" if tp.DAYS[step] > 1 else "weekday"
    if len(s) < (14 if name == "weekday" else 13):
        raise ValueError("Needs at least two weeks of daily data, or more than one year of monthly data.")
    return vt.cycle_plot(s, f"{c.num} by {name}", f"One panel per {name}, in date order · black line = mean")


def calendar(df, c):
    if tp.DAYS[tp.detect_granularity(tp.parse_dates(df[c.date]))] > 1:
        raise ValueError("Needs data per day or more often.")
    s = _at(df, c, "Day").iloc[-371:]
    return vt.calendar_heatmap(s, f"{c.num} is highest on {s.idxmax():%d %b %Y}",
                               f"{_title(c.num, c.how)} per day · at most the last 12 months · white = no data")


def sparklines(df, c):
    w = _ends(df, c, 10)
    fig, axes = plt.subplots(w.shape[1], 1, figsize=(9, 0.55 * w.shape[1] + 1), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], w):
        s = w[name]
        ax.plot(w.index, s, color=TEAL, lw=1.6, marker="o", ms=2)
        last = s.dropna()
        ax.scatter(last.index[-1], last.iloc[-1], color=WARNING, s=22, zorder=3)
        ax.annotate(str(name)[:24], (0, 0.5), xycoords="axes fraction", xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9)
        ax.annotate(vt.compact(last.iloc[-1]), (1, 0.5), xycoords="axes fraction", xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=MUTED)
        ax.axis("off")
        ax.margins(y=0.2)
    return ft._finish_titled(fig, f"{c.num} per {c.cat}", f"Each line has its own scale · number = last {c.freq.lower()} with data")


# ---- Magnitude --------------------------------------------------------------
def column(df, c):
    s = _by_group(df, c.cat, c.num, c.how, 12)
    fig = ft.column_chart(s, f"{s.index[0]} is largest", f"{_title(c.num, c.how)} per {c.cat} · at most 12",
                          fmt="{:,.0f}" if s.abs().max() >= 100 else "{:,.2f}")
    if len(s) > 6:
        plt.setp(fig.axes[0].get_xticklabels(), rotation=35, ha="right")
    return ft._finish(fig)


def paired_bar(df, c):
    how = "sum" if c.how == "last" else c.how
    d = df.groupby(df[c.cat].astype(str), observed=True)[[c.num, c.num2]].agg(how).nlargest(10, c.num).rename_axis(c.cat).reset_index()
    return ft.grouped_bars(d, c.cat, [c.num, c.num2], f"{c.num} and {c.num2} per {c.cat}",
                           f"{_title('each', c.how)} · the 10 largest", fmt="{:,.0f}" if d[c.num].abs().max() >= 100 else "{:,.2f}")


def bullet(df, c):
    how = "sum" if c.how == "last" else c.how
    d = df.groupby(df[c.cat].astype(str), observed=True)[[c.num, c.num2]].agg(how).dropna().nlargest(12, c.num2).iloc[::-1]
    if d.empty:
        raise ValueError("No group has both values.")
    fig, ax = _axes(9, ft._bar_height(len(d), 0.45))
    ax.barh(d.index, d[c.num2], color=GREY, height=0.72)
    ax.barh(d.index, d[c.num], color=TEAL, height=0.32)
    ax.vlines(d[c.num2], np.arange(len(d)) - 0.36, np.arange(len(d)) + 0.36, color=INK, lw=2.5)
    return _done(fig, ax, f"{int((d[c.num] > d[c.num2]).sum())} of {len(d)} are above {c.num2}",
                 f"Bar = {c.num}, black line = {c.num2} · {how} per {c.cat}", "x", grid_axis="x")


def columns_and_line(df, c):
    """Two panels with one time axis. Two scales in one panel would suggest links that are not there."""
    a = _series(df, c, 40)
    b = _series(df, type(c)(**{**vars(c), "num": c.num2, "how": "mean" if c.how == "sum" and df[c.num2].abs().max() <= 1 else c.how})).reindex(a.index)
    fig, (top, low) = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(a))
    top.bar(x, a, color=TEAL, width=0.7)
    low.plot(x, b, color=NAVY, lw=2, marker="o", ms=3)
    _ticks(low, a.index, c.freq)
    ft.style_axes(top, f"{c.num} and {c.num2} per {c.freq.lower()}", f"Columns: {_title(c.num, c.how).lower()} · line below: {c.num2}", xlabel="", ylabel="", grid_axis="y")
    low.grid(axis="y", color="#e5e5e5", lw=0.7)
    low.spines[["top", "right"]].set_visible(False)
    for ax in (top, low):
        ax.yaxis.set_major_formatter(FuncFormatter(vt.compact))
    return ft._finish(fig)


# ---- Part-to-whole and flow -------------------------------------------------
def share_bar(df, c):
    return ft.stacked_share_barh(df, c.cat, c.cat2, f"Share of {c.cat2} within each {c.cat}\n")


def marimekko(df, c):
    d = df[[c.cat, c.cat2]].dropna().astype(str)
    if d.empty:
        raise ValueError("No rows have both categories.")
    for col, n in ((c.cat, 8), (c.cat2, 5)):
        top = d[col].value_counts().index[:n]
        d[col] = d[col].where(d[col].isin(top), "Other")
    n = pd.crosstab(d[c.cat], d[c.cat2])
    n = n.loc[n.sum(axis=1).sort_values(ascending=False).index, n.sum().sort_values(ascending=False).index]
    width, share = n.sum(axis=1) / n.to_numpy().sum(), n.div(n.sum(axis=1), axis=0)
    left = width.cumsum() - width
    fig, ax = _axes(10, 5)
    base = np.zeros(len(n))
    for part, color in zip(share, [TEAL, NAVY, WARNING, "#7fb8b8", MUTED, GREY]):
        ax.bar(left, share[part], width, bottom=base, align="edge", color=color, edgecolor="white", linewidth=1.5, label=part)
        for x, w, y, h in zip(left, width, base, share[part]):
            if h > 0.07 and w > 0.06:
                ax.annotate(f"{h:.0%}", (x + w / 2, y + h / 2), ha="center", va="center", fontsize=9, color="white" if color in (TEAL, NAVY, MUTED) else INK)
        base = base + share[part].to_numpy()
    ax.set_xticks(left + width / 2, [f"{k}\n{w:.0%}" for k, w in width.items()], fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=9)
    return _done(fig, ax, f"{width.index[0]} is the largest group, with {width.iloc[0]:.0%} of the rows", f"Width = share of rows per {c.cat}, height = share of {c.cat2}", None)


def _plotly(fig, title, sub, height=460):
    fig.update_layout(title=dict(text=f"<b>{title}</b><br><span style='font-size:13px;color:{MUTED}'>{sub}</span>",
                                 font=dict(size=17, color=INK)), height=height, margin=dict(l=10, r=10, t=80, b=15),
                      font=dict(family="sans-serif", size=12, color=INK), paper_bgcolor="white")
    return fig


def treemap(df, c):
    import plotly.graph_objects as go
    s = _by_group(df, c.cat, c.num, "sum" if c.how == "last" else c.how, 25)
    s = s[s > 0]
    if s.empty:
        raise ValueError("Areas need values above zero.")
    fig = go.Figure(go.Treemap(labels=s.index.tolist(), parents=[""] * len(s), values=s.tolist(), textinfo="label+percent root",
                               marker=dict(colors=[TEAL] + ["#7fb8b8"] * (len(s) - 1), line=dict(color="white", width=2))))
    return _plotly(fig, f"{s.index[0]} is {s.iloc[0] / s.sum():.0%} of the total shown", f"{_title(c.num, c.how)} per {c.cat} · at most 25")


def waterfall(df, c):
    how = "sum" if c.how == "last" else c.how
    s = df.groupby(df[c.cat].astype(str), observed=True)[c.num].agg(how).dropna()
    s = s.reindex(s.abs().sort_values(ascending=False).index)
    if len(s) > 9:
        s = pd.concat([s.iloc[:8], pd.Series({"Other": s.iloc[8:].sum()})])
    if how == "mean":
        raise ValueError("Averages cannot be added up to a total. Choose sum or number.")
    return ft.waterfall_chart(s, f"{s.index[0]} contributes most", f"{_title(c.num, c.how)} per {c.cat}, adding up to the total",
                              fmt="{:+,.0f}" if s.abs().max() >= 100 else "{:+,.2f}")


def sankey(df, c):
    import plotly.graph_objects as go
    d = df[[c.cat, c.cat2]].dropna().astype(str)
    for col in (c.cat, c.cat2):
        top = d[col].value_counts().index[:7]
        d[col] = d[col].where(d[col].isin(top), "Other")
    n = d.value_counts().reset_index(name="n")
    left, right = n[c.cat].unique().tolist(), n[c.cat2].unique().tolist()
    fig = go.Figure(go.Sankey(
        node=dict(label=left + right, color=[TEAL] * len(left) + [NAVY] * len(right), pad=14, thickness=16),
        link=dict(source=[left.index(x) for x in n[c.cat]], target=[len(left) + right.index(x) for x in n[c.cat2]],
                  value=n.n.tolist(), color="rgba(0,128,128,0.22)")))
    big = n.iloc[0]
    return _plotly(fig, f"Largest flow: {big[c.cat]} → {big[c.cat2]} ({big.n:,} rows)", f"Rows from {c.cat} to {c.cat2}", 500)


# ---- Catalogue --------------------------------------------------------------
C, T = "cat", ("date", "num")
CHARTS = [
    Chart("Diverging bar", "Deviation", (C, "num"), "Shows who is above and below the average.", "When the average itself is of no interest.", diverging_bar),
    Chart("Bar against a target", "Deviation", (C, "num", "num2"), "Shows who is above and below a target or budget, and by how much.", "When the second measure is not a target for the first.", target_bar, combine=True),
    Chart("Diverging stacked bar", "Deviation", (C, "cat2"), "For answers on a scale, such as negative, neutral and positive.", "When the steps have no order.", diverging_stacked),
    Chart("Butterfly", "Deviation", (C, "pair"), "Compares the profile of two groups side by side.", "With more than two groups.", butterfly, "42"),
    Chart("Surplus / deficit line", "Deviation", ("date", "num", "num2"), "Shows when one measure is above the other, e.g. actual against budget.", "When the two have different units.", surplus_deficit, combine=True),
    Chart("Variance to average", "Deviation", T, "Shows which periods stand out from the normal level.", "When there is a clear trend: then early and late periods always stand out.", variance_to_average, "36", True),
    Chart("Scatterplot", "Correlation", ("num", "num2"), "The first choice for two measures. Turns into a density grid for many rows.", "When one of them has only a few distinct values.", scatter),
    Chart("Bubble", "Correlation", ("num", "num2", "num3"), "Adds a third measure as size.", "When the third measure must be read precisely.", bubble),
    Chart("XY heatmap", "Correlation", (C, "cat2", "num"), "Shows a pattern across two categories.", "When small differences matter.", xy_heatmap, combine=True),
    Chart("Connected scatterplot", "Correlation", ("date", "num", "num2"), "Shows how the relation between two measures moves over time.", "With many periods or a tangled path.", connected_scatter, "56", True),
    Chart("Correlation matrix", "Correlation", ("num", "num2"), "A quick overview of all numeric columns.", "As proof: it only sees straight-line relations.", correlation_matrix),
    Chart("Ordered bar", "Ranking", (C, "num"), "The safest choice for a ranking, also with long names.", "When the categories have a natural order, such as age groups.", ordered_bar, combine=True),
    Chart("Lollipop", "Ranking", (C, "num"), "Like bars, but lighter when many are almost equal.", "When values lie close together: the dots hide small differences.", lollipop, "31", True),
    Chart("Dot strip", "Ranking", (C, "num"), "Shows every row, so one extreme value cannot hide in an average.", "When many rows have the same value.", dot_strip),
    Chart("Slope", "Ranking", ("date", C, "num"), "Start against end for several groups.", "When what happened in between matters.", slope, "40", True),
    Chart("Bump", "Ranking", ("date", C, "num"), "Shows who overtakes whom.", "When the distance between the places matters.", bump, "52", True),
    Chart("Histogram", "Distribution", ("num",), "Shows the shape: skewed, two peaks, outliers.", "For very few rows.", histogram),
    Chart("Boxplot", "Distribution", (C, "num"), "Compares median and spread between groups.", "When a group has two peaks: the box hides them.", box),
    Chart("Violin", "Distribution", (C, "num"), "Like a boxplot, but shows the shape too.", "For small groups, where the shape is guesswork.", violin),
    Chart("Population pyramid", "Distribution", ("num", "pair"), "Two distributions back to back.", "With more than two groups.", pyramid),
    Chart("Cumulative curve", "Distribution", ("num",), "Answers 'what share is below X?'.", "For readers who are not used to it.", ecdf),
    Chart("Frequency polygons", "Distribution", (C, "num"), "Compares the shape of up to three groups in one chart.", "With more than three or four groups.", frequency_polygons),
    Chart("Barcode", "Distribution", (C, "num"), "Shows gaps and clusters for each group.", "When many rows have the same value.", barcode, "45"),
    Chart("Beeswarm", "Distribution", (C, "num"), "Shows individual rows without overlap.", "For large datasets.", beeswarm),
    Chart("Line", "Change over time", T, "The first choice for development over time.", "When the periods are not in order.", line, "02", True),
    Chart("Moving average", "Change over time", T, "Shows the trend behind noisy data.", "When the exact turning point matters: the average lags behind.", moving_average, "18", True),
    Chart("Columns over time", "Change over time", T, "Good for amounts per period, with few periods.", "With many periods or several series.", time_columns, "30", True),
    Chart("Stepped line", "Change over time", T, "For values that hold until they change, such as prices and rates.", "For values that move gradually.", stepped, "07", True),
    Chart("Area", "Change over time", T, "Emphasises volume over time.", "When the differences are small compared with the total.", area, "12", True),
    Chart("Share of total area", "Change over time", ("date", C, "num"), "Shows how the mix changes.", "When the total also matters: it is not visible here.", share_area, "17", True),
    Chart("Running total", "Change over time", T, "Shows how a total builds up, e.g. through the year.", "For averages, rates and amounts that are already accumulated.", running_total, "23", True),
    Chart("Difference from previous", "Change over time", T, "Shows the change instead of the level.", "With strong season: compare with the same period last year.", difference, "19", True),
    Chart("% change from first", "Change over time", T, "Shows growth since the start.", "When the first period was unusual.", versus_first, "22", True),
    Chart("Cycle plot", "Change over time", T, "Shows patterns per weekday or month.", "For less than two weeks, or less than two years of months.", cycle, "38", True),
    Chart("Columns and line", "Change over time", ("date", "num", "num2"), "An amount and a rate for the same periods, in two panels.", "When the two are not about the same thing.", columns_and_line, combine=True),
    Chart("Calendar heatmap", "Change over time", T, "Shows daily patterns, holidays and missing days.", "When exact values matter.", calendar, "39", True),
    Chart("Sparklines", "Change over time", ("date", C, "num"), "Many small trends at a glance.", "When the groups' size should be compared: each has its own scale.", sparklines, "46", True),
    Chart("Column", "Magnitude", (C, "num"), "Compares sizes for a few categories.", "With long names: use bars.", column, combine=True),
    Chart("Paired bar", "Magnitude", (C, "num", "num2"), "Two measures with the same unit per category.", "When the units differ.", paired_bar, combine=True),
    Chart("Bullet", "Magnitude", (C, "num", "num2"), "A result against its target, per category.", "When the second column is not a target or reference.", bullet, combine=True),
    Chart("100 % stacked bar", "Part-to-whole", (C, "cat2"), "Compares the mix between groups.", "With many parts: only the outer ones are easy to compare.", share_bar, "28"),
    Chart("Marimekko", "Part-to-whole", (C, "cat2"), "Shows the mix and how large each group is at the same time.", "With many groups or parts.", marimekko),
    Chart("Treemap", "Part-to-whole", (C, "num"), "Shows many parts of one total in little space.", "When small differences matter: bars are more precise.", treemap, combine=True),
    Chart("Waterfall", "Part-to-whole", (C, "num"), "Shows how positive and negative parts add up to a total.", "For averages, which cannot be added.", waterfall, "59", True),
    Chart("Sankey", "Flow", (C, "cat2"), "Shows how rows split from one category to another.", "With many categories: the bands become a tangle.", sankey),
]
