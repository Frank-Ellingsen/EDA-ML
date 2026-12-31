"""
FT-style visual vocabulary & chart helpers.

Implements ft_viz_guide.md:
  1. Chart selection framework (CHART_CATALOG / recommend_charts)
  2. Professional standards: zero baselines, a 3–4 colour semantic palette,
     bold left-aligned takeaway titles with a grey subtitle, subtle dashed
     gridlines on the value axis only, no top/right spines, direct labels.
  3. Reusable Matplotlib/Seaborn builders that return a Figure.

Every builder returns a ``matplotlib.figure.Figure`` so it can be passed to
``st.pyplot`` or embedded in a PDF.
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from pandas.plotting import register_matplotlib_converters

register_matplotlib_converters()     # dates on the axes look the same whichever libraries are loaded

# =============================================================================
# 1. Semantic palette (guide §2.2)
# =============================================================================
NAVY = "#1f77b4"        # primary data
TEAL = "#008080"        # primary data (alternative / highlight)
POSITIVE = "#5cb85c"    # positive / pass
NEGATIVE = "#d9534f"    # negative / alert / outlier
WARNING = "#f0ad4e"     # warning / neutral
REFERENCE = "#7f7f7f"   # reference / ideal line (dashed)
INK = "#222222"         # title text
MUTED = "#5f6368"       # subtitle / annotation text

# At most 4 categorical colours per chart.
CATEGORICAL = [TEAL, NAVY, WARNING, REFERENCE]

# Diverging map for signed values (e.g. correlations): red ← white → navy.
DIVERGING_CMAP = LinearSegmentedColormap.from_list("ft_diverging", [NEGATIVE, "#f7f7f7", NAVY])
# Sequential map for magnitudes (e.g. confusion matrix counts).
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("ft_sequential", ["#f2f7f7", TEAL])

MAX_CATEGORIES = 4


def categorical_palette(n: int) -> list:
    """Return n colours; beyond 4 categories falls back to a muted ramp so the
    chart still renders, but callers should prefer to collapse into 'Other'."""
    if n <= MAX_CATEGORIES:
        return CATEGORICAL[:n]
    return sns.color_palette("blend:#008080,#1f77b4,#7f7f7f", n)


# =============================================================================
# 2. Theme & axis styling (guide §2.3)
# =============================================================================
def apply_ft_theme() -> None:
    """Apply the global theme once at app start-up."""
    sns.set_theme(style="whitegrid", font="sans-serif")
    matplotlib.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b0b0b0",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.labelsize": 10.5,
        "axes.labelcolor": "#333333",
        "axes.prop_cycle": matplotlib.cycler(color=CATEGORICAL),
        "grid.linestyle": "--",
        "grid.alpha": 0.3,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.bbox": "tight",
    })


def style_axes(ax, title: str | None = None, subtitle: str | None = None,
               xlabel: str | None = None, ylabel: str | None = None,
               grid_axis: str | None = "y", source: str | None = None):
    """Apply FT hierarchy to one Axes.

    title     – bold, left-aligned, ideally states the takeaway.
    subtitle  – grey line under the title: metric, units, period.
    grid_axis – 'x', 'y', 'both' or None. Only the value axis gets a grid.
    source    – small footnote under the plot.
    """
    sns.despine(ax=ax, top=True, right=True)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    if title:
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold",
                     color=INK, pad=24 if subtitle else 10)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 7), textcoords="offset points",
                    ha="left", va="bottom", fontsize=9.5, color=MUTED)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if source:
        ax.annotate(f"Source: {source}", xy=(0, 0), xycoords="figure fraction",
                    xytext=(6, 4), textcoords="offset points",
                    fontsize=8, color=MUTED, ha="left", va="bottom")
    return ax


def _fmt(value, fmt: str) -> str:
    try:
        return fmt.format(value)
    except (ValueError, TypeError):
        return str(value)


def annotate_bars(ax, fmt: str = "{:,.2f}", orient: str = "h", fontsize: int = 9,
                  color: str = INK, inside_threshold: float | None = None):
    """Direct-label every bar (guide: direct labelling over legends)."""
    for p in ax.patches:
        if orient == "h":
            val = p.get_width()
            if not np.isfinite(val):
                continue
            ha = "left" if val >= 0 else "right"
            off = 4 if val >= 0 else -4
            ax.annotate(_fmt(val, fmt), (val, p.get_y() + p.get_height() / 2),
                        xytext=(off, 0), textcoords="offset points",
                        ha=ha, va="center", fontsize=fontsize, color=color)
        else:
            val = p.get_height()
            if not np.isfinite(val):
                continue
            va = "bottom" if val >= 0 else "top"
            off = 3 if val >= 0 else -3
            ax.annotate(_fmt(val, fmt), (p.get_x() + p.get_width() / 2, val),
                        xytext=(0, off), textcoords="offset points",
                        ha="center", va=va, fontsize=fontsize, color=color)
    return ax


def ensure_zero_baseline(ax, axis: str = "x", pad: float = 0.12):
    """Bars measuring magnitude must start at 0 (guide §2.1). Also pads the
    far end so direct labels fit."""
    get_lim, set_lim = (ax.get_xlim, ax.set_xlim) if axis == "x" else (ax.get_ylim, ax.set_ylim)
    lo, hi = get_lim()
    lo, hi = min(lo, 0), max(hi, 0)
    span = (hi - lo) or 1.0
    new_lo = lo - span * pad if lo < 0 else 0
    new_hi = hi + span * pad if hi > 0 else 0
    set_lim(new_lo, new_hi)
    return ax


def reference_line(ax, value: float, axis: str = "x", label: str | None = None,
                   color: str = REFERENCE):
    """Dashed grey reference / benchmark line with optional direct label."""
    if axis == "x":
        ax.axvline(value, color=color, linestyle="--", linewidth=1)
        if label:
            ax.annotate(label, xy=(value, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, -2), textcoords="offset points",
                        fontsize=8.5, color=color, va="top", ha="left")
    else:
        ax.axhline(value, color=color, linestyle="--", linewidth=1)
        if label:
            ax.annotate(label, xy=(1, value), xycoords=("axes fraction", "data"),
                        xytext=(-2, 3), textcoords="offset points",
                        fontsize=8.5, color=color, va="bottom", ha="right")
    return ax


def direct_label_lines(ax, fmt: str | None = None, fontsize: int = 9):
    """Label each line at its last point instead of using a legend."""
    for line in ax.get_lines():
        label = line.get_label()
        if not label or label.startswith("_"):
            continue
        x, y = line.get_xdata(), line.get_ydata()
        if len(x) == 0:
            continue
        txt = label if fmt is None else f"{label} {_fmt(y[-1], fmt)}"
        ax.annotate(txt, (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points",
                    color=line.get_color(), fontsize=fontsize, va="center",
                    fontweight="bold")
    leg = ax.get_legend()
    if leg:
        leg.remove()
    return ax


def _figure_title(fig, title: str, subtitle: str | None = None):
    """Figure-level bold left title + grey subtitle, spaced in inches so it
    never collides regardless of figure height. Returns top rect fraction."""
    h = fig.get_figheight()
    title_y = 1 - 0.12 / h
    fig.suptitle(title, x=0.01, y=title_y, ha="left", va="top",
                 fontweight="bold", fontsize=13, color=INK)
    used = 0.42
    if subtitle:
        fig.text(0.01, 1 - 0.45 / h, subtitle, ha="left", va="top", fontsize=9.5, color=MUTED)
        used = 0.72
    return 1 - used / h


def _finish_titled(fig, title: str, subtitle: str | None = None, left: float = 0, right: float = 1, **pads):
    """Figure title plus layout. The title is left out while spacing is computed,
    since its room is already reserved, but it counts when the figure is saved."""
    top = _figure_title(fig, title, subtitle)
    fig._suptitle.set_in_layout(False)
    fig.tight_layout(rect=(left, 0, right, top), **pads)
    fig._suptitle.set_in_layout(True)
    return fig


def _finish(fig):
    fig.tight_layout()
    return fig


def _bar_height(n: int, per: float = 0.38, minimum: float = 3.0) -> float:
    return max(minimum, n * per + 1.4)


# =============================================================================
# 3. Chart builders by analytical objective (guide §1)
# =============================================================================

# ---- C. Ranking -------------------------------------------------------------
def ranked_barh(values: pd.Series, title: str, subtitle: str | None = None,
                xlabel: str | None = None, fmt: str = "{:,.2f}", top_n: int | None = 15,
                color: str = TEAL, highlight: str | None = None, lollipop: bool = False,
                figsize_w: float = 8):
    """Ordered horizontal bar (or lollipop) chart, largest on top, zero baseline."""
    s = pd.Series(values).dropna().sort_values(ascending=False)
    if top_n:
        s = s.head(top_n)
    s = s.iloc[::-1]  # largest at the top
    labels = [str(i) for i in s.index]
    if highlight is None:
        colors = [color] * len(s)
    else:  # emphasise one bar, mute the rest (no red: red means "negative")
        colors = [NAVY if str(i) == str(highlight) else "#9fc9c9" for i in s.index]

    fig, ax = plt.subplots(figsize=(figsize_w, _bar_height(len(s))))
    if lollipop:
        ax.hlines(labels, 0, s.values, color=colors, linewidth=2)
        ax.scatter(s.values, labels, color=colors, s=55, zorder=3)
        for y, v in zip(labels, s.values):
            ax.annotate(_fmt(v, fmt), (v, y), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
    else:
        ax.barh(labels, s.values, color=colors, height=0.65)
        annotate_bars(ax, fmt=fmt, orient="h")
    ensure_zero_baseline(ax, "x")
    style_axes(ax, title, subtitle, xlabel=xlabel or "", ylabel="", grid_axis="x")
    return _finish(fig)


# ---- A. Deviation -----------------------------------------------------------
def diverging_barh(values: pd.Series, title: str, subtitle: str | None = None,
                   xlabel: str | None = None, fmt: str = "{:+,.2f}", top_n: int | None = 20,
                   sort: bool = True, thresholds: tuple | None = None,
                   positive_is_good: bool = True, figsize_w: float = 8):
    """Diverging bar chart around zero. Positive = green, negative = red.

    thresholds=(warn, alert) colours |value| > warn orange and > alert red,
    otherwise green – used for skewness/kurtosis style severity charts.
    """
    s = pd.Series(values).dropna()
    if top_n and len(s) > top_n:
        s = s.reindex(s.abs().sort_values(ascending=False).index[:top_n])
    if sort:
        s = s.sort_values()
    labels = [str(i) for i in s.index]

    if thresholds:
        warn, alert = thresholds
        colors = [NEGATIVE if abs(v) > alert else WARNING if abs(v) > warn else POSITIVE for v in s.values]
    else:
        good, bad = (POSITIVE, NEGATIVE) if positive_is_good else (NEGATIVE, POSITIVE)
        colors = [good if v >= 0 else bad for v in s.values]

    fig, ax = plt.subplots(figsize=(figsize_w, _bar_height(len(s))))
    ax.barh(labels, s.values, color=colors, height=0.65)
    ax.axvline(0, color=INK, linewidth=0.9)
    annotate_bars(ax, fmt=fmt, orient="h", fontsize=8.5)
    ensure_zero_baseline(ax, "x", pad=0.18)
    style_axes(ax, title, subtitle, xlabel=xlabel or "", ylabel="", grid_axis="x")
    return _finish(fig)


def severity_barh_pair(left: pd.Series, right: pd.Series, left_title: str, right_title: str,
                       left_thr: tuple, right_thr: tuple, suptitle: str, subtitle: str | None = None):
    """Two side-by-side deviation charts sharing the category axis
    (used for skewness + kurtosis)."""
    n = len(left)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, _bar_height(n)), sharey=True)
    for ax, s, thr, t in ((a1, left, left_thr, left_title), (a2, right, right_thr, right_title)):
        warn, alert = thr
        vals = s.values
        cols = [NEGATIVE if abs(v) > alert else WARNING if abs(v) > warn else POSITIVE for v in vals]
        ax.barh([str(i) for i in s.index], vals, color=cols, height=0.65)
        ax.axvline(0, color=INK, linewidth=0.9)
        annotate_bars(ax, fmt="{:+.2f}", orient="h", fontsize=8.5)
        ensure_zero_baseline(ax, "x", pad=0.2)
        style_axes(ax, t, None, xlabel="", ylabel="", grid_axis="x")
        ax.title.set_fontsize(11)
    return _finish_titled(fig, suptitle, subtitle)


def surplus_deficit_lines(x, a: pd.Series, b: pd.Series, label_a: str, label_b: str,
                          title: str, subtitle: str | None = None, ylabel: str = "",
                          positive_is_good: bool = True):
    """Two-point band: green where a ≥ b, red where a < b.
    Use positive_is_good=False for actual vs budget, where a > b is overspend."""
    above, below = (POSITIVE, NEGATIVE) if positive_is_good else (NEGATIVE, POSITIVE)
    fig, ax = plt.subplots(figsize=(10, 4))
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ax.plot(x, a, color=NAVY, lw=2, label=label_a)
    ax.plot(x, b, color=REFERENCE, lw=1.6, linestyle="--", label=label_b)
    ax.fill_between(x, a, b, where=a >= b, color=above, alpha=0.25, interpolate=True)
    ax.fill_between(x, a, b, where=a < b, color=below, alpha=0.25, interpolate=True)
    style_axes(ax, title, subtitle, ylabel=ylabel, xlabel="", grid_axis="y")
    direct_label_lines(ax)
    return _finish(fig)


# ---- D. Distribution --------------------------------------------------------
def distribution_plot(series: pd.Series, kind: str = "Histogram", title: str | None = None,
                      subtitle: str | None = None, xlabel: str | None = None,
                      color: str = TEAL, show_kde: bool = True):
    """kind ∈ {Histogram, Box Plot, Violin Plot, Cumulative (ECDF)}."""
    s = pd.Series(series).dropna()
    name = xlabel or (s.name if s.name is not None else "value")
    fig, ax = plt.subplots(figsize=(9, 4))
    k = kind.lower()

    if k.startswith("hist"):
        sns.histplot(s, kde=show_kde and s.nunique() > 1, ax=ax, color=color,
                     edgecolor="white", alpha=0.85)
        if ax.lines:
            ax.lines[0].set_color(INK)
            ax.lines[0].set_linewidth(1.4)
        med = s.median()
        reference_line(ax, med, "x", f"Median {med:,.2f}")
        style_axes(ax, title or f"Distribution of {name}", subtitle,
                   xlabel=str(name), ylabel="Count", grid_axis="y")
    elif k.startswith("box"):
        sns.boxplot(x=s, ax=ax, color=color, width=0.45,
                    flierprops=dict(marker="o", markerfacecolor=NEGATIVE,
                                    markeredgecolor=NEGATIVE, markersize=4, alpha=0.6),
                    medianprops=dict(color=INK, linewidth=2))
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        style_axes(ax, title or f"{name}: {n_out:,} outliers beyond 1.5×IQR", subtitle,
                   xlabel=str(name), ylabel="", grid_axis="x")
    elif k.startswith("violin"):
        sns.violinplot(x=s, ax=ax, color=color, inner="quartile", cut=0)
        style_axes(ax, title or f"Distribution shape of {name}", subtitle,
                   xlabel=str(name), ylabel="", grid_axis="x")
    else:  # ECDF
        sns.ecdfplot(s, ax=ax, color=color, linewidth=2)
        for q, lab in ((0.5, "P50"), (0.9, "P90")):
            v = s.quantile(q)
            ax.plot([v], [q], "o", color=NAVY, ms=5)
            ax.annotate(f"{lab}: {v:,.2f}", (v, q), xytext=(6, -10), textcoords="offset points",
                        fontsize=9, color=NAVY)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        style_axes(ax, title or f"Cumulative distribution of {name}", subtitle,
                   xlabel=str(name), ylabel="Share of records ≤ value", grid_axis="y")
    return _finish(fig)


def grouped_distribution(df: pd.DataFrame, cat: str, num: str, kind: str = "Box Plot",
                         title: str | None = None, subtitle: str | None = None, max_groups: int = 12):
    """Box / violin by category, ordered by median (ranking + distribution)."""
    d = df[[cat, num]].dropna().copy()
    d[cat] = d[cat].astype(str)
    order = d.groupby(cat, observed=True)[num].median().sort_values(ascending=False).index.tolist()
    if len(order) > max_groups:
        keep = d[cat].value_counts().index[:max_groups]
        d = d[d[cat].isin(keep)]
        order = [o for o in order if o in set(keep)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    if kind.lower().startswith("violin"):
        sns.violinplot(data=d, x=cat, y=num, order=order, ax=ax, color=TEAL, inner="quartile", cut=0)
    else:
        sns.boxplot(data=d, x=cat, y=num, order=order, ax=ax, color=TEAL, width=0.55,
                    flierprops=dict(marker="o", markerfacecolor=NEGATIVE, markeredgecolor=NEGATIVE,
                                    markersize=3, alpha=0.5),
                    medianprops=dict(color=INK, linewidth=2))
    if len(order) > 5 or max(len(o) for o in order) > 8:
        ax.tick_params(axis="x", rotation=40)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
    style_axes(ax, title or f"{num} by {cat}, ordered by median",
               subtitle or (f"Top {max_groups} most frequent groups" if d[cat].nunique() >= max_groups else None),
               xlabel="", ylabel=num, grid_axis="y")
    return _finish(fig)


# ---- B. Correlation ---------------------------------------------------------
def correlation_heatmap(corr: pd.DataFrame, title: str | None = None, subtitle: str | None = None):
    """Lower-triangle heatmap in coolwarm, fixed at [-1, 1], so that a colour means the same in every file."""
    n = len(corr)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    size = max(5, min(14, 0.6 * n + 3))
    fig, ax = plt.subplots(figsize=(size + 1, size * 0.8))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", vmin=-1, vmax=1,
                annot=n <= 15, fmt=".2f", annot_kws={"size": 8},
                linewidths=0.6, linecolor="white", square=True,
                cbar_kws={"shrink": 0.7, "label": "Pearson r"}, ax=ax)
    ax.grid(False)
    # strongest off-diagonal pair for the takeaway title
    if title is None:
        c = corr.where(~np.eye(n, dtype=bool)).abs().stack()
        if len(c):
            (a, b) = c.idxmax()
            title = f"Strongest relationship: {a} × {b} (r = {corr.loc[a, b]:+.2f})"
        else:
            title = "Correlation matrix"
    style_axes(ax, title, subtitle or "Pearson correlation, lower triangle; blue = negative, red = positive",
               xlabel="", ylabel="", grid_axis=None)
    sns.despine(ax=ax, left=True, bottom=True)
    return _finish(fig)


def scatter_relationship(df: pd.DataFrame, x: str, y: str, hue: str | None = None,
                         title: str | None = None, subtitle: str | None = None,
                         trend: bool = True, max_points: int = 5000, palette: dict | None = None):
    """Scatter with optional OLS trend line; switches to hexbin density when
    overplotting would hide structure (XY heatmap)."""
    cols = [x, y] + ([hue] if hue else [])
    d = df[cols].dropna()
    r = d[x].corr(d[y]) if len(d) > 2 else np.nan
    fig, ax = plt.subplots(figsize=(9, 5))

    if hue is None and len(d) > max_points:
        hb = ax.hexbin(d[x], d[y], gridsize=45, cmap=SEQUENTIAL_CMAP, mincnt=1, bins="log")
        fig.colorbar(hb, ax=ax, label="Records per cell (log scale)")
        sub_extra = f"{len(d):,} points binned into a density grid"
    else:
        if len(d) > max_points:
            d = d.sample(max_points, random_state=42)
        if hue:
            d = d.copy()
            d[hue] = d[hue].astype(str)
            n_h = d[hue].nunique()
            if n_h > MAX_CATEGORIES:
                top = d[hue].value_counts().index[:MAX_CATEGORIES - 1]
                d[hue] = d[hue].where(d[hue].isin(top), "Other")
                n_h = d[hue].nunique()
            pal = palette if palette is not None else categorical_palette(n_h)
            sns.scatterplot(data=d, x=x, y=y, hue=hue, palette=pal,
                            alpha=0.65, s=22, edgecolor="none", ax=ax)
            ax.legend(title=hue, loc="best", fontsize=8.5)
        else:
            ax.scatter(d[x], d[y], color=NAVY, alpha=0.45, s=18, edgecolors="none")
        sub_extra = f"n = {len(d):,}"

    if trend and len(d) > 2 and d[x].nunique() > 1:
        m, b = np.polyfit(d[x].astype(float), d[y].astype(float), 1)
        xs = np.linspace(d[x].min(), d[x].max(), 50)
        ax.plot(xs, m * xs + b, color=REFERENCE, linestyle="--", lw=1.4)

    strength = "no clear" if not np.isfinite(r) or abs(r) < 0.1 else "weak" if abs(r) < 0.3 else "moderate" if abs(r) < 0.6 else "strong"
    direction = "" if not np.isfinite(r) or abs(r) < 0.1 else (" positive" if r > 0 else " negative")
    style_axes(ax, title or f"{y} vs {x}: {strength}{direction} relationship",
               subtitle or f"Pearson r = {r:+.2f} · {sub_extra} · dashed line = linear trend",
               xlabel=x, ylabel=y, grid_axis="both")
    return _finish(fig)


def actual_vs_predicted(y_true, y_pred, title: str | None = None, subtitle: str | None = None):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.scatter(y_true, y_pred, color=NAVY, alpha=0.55, s=22, edgecolors="none")
    lo, hi = np.nanmin([y_true.min(), y_pred.min()]), np.nanmax([y_true.max(), y_pred.max()])
    ax.plot([lo, hi], [lo, hi], color=REFERENCE, linestyle="--", lw=1.2)
    ax.annotate("Perfect fit (y = x)", (hi, hi), xytext=(-4, -12), textcoords="offset points",
                ha="right", fontsize=8.5, color=REFERENCE)
    style_axes(ax, title or "Actual vs. predicted", subtitle, xlabel="Actual", ylabel="Predicted", grid_axis="both")
    return _finish(fig)


def residual_plot(y_pred, residuals, title: str | None = None, subtitle: str | None = None):
    y_pred, residuals = np.asarray(y_pred, float), np.asarray(residuals, float)
    sd = np.nanstd(residuals) or 1.0
    big = np.abs(residuals) > 2 * sd
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.scatter(y_pred[~big], residuals[~big], color=NAVY, alpha=0.5, s=20, edgecolors="none")
    ax.scatter(y_pred[big], residuals[big], color=NEGATIVE, alpha=0.75, s=24, edgecolors="none")
    ax.axhline(0, color=INK, linewidth=0.9)
    for k in (-2, 2):
        ax.axhline(k * sd, color=REFERENCE, linestyle="--", lw=1)
    style_axes(ax, title or f"Residuals: {int(big.sum()):,} points beyond ±2σ",
               subtitle or "Red = |residual| > 2 standard deviations; dashed = ±2σ",
               xlabel="Predicted", ylabel="Residual (actual − predicted)", grid_axis="y")
    return _finish(fig)


# ---- E. Change over time ----------------------------------------------------
def time_series_line(x, series: dict, title: str, subtitle: str | None = None,
                     ylabel: str = "", band: tuple | None = None, split_at=None,
                     colors: list | None = None):
    """Line chart with direct labels. series = {label: values}.
    band = (lower, upper, label) shaded confidence interval.
    split_at = x-value where forecast begins (dashed divider)."""
    fig, ax = plt.subplots(figsize=(11, 4.3))
    palette = colors or [NAVY, TEAL, WARNING, REFERENCE]
    for i, (lab, vals) in enumerate(series.items()):
        xs = vals.index if isinstance(vals, pd.Series) and x is None else x
        ls = "--" if "forecast" in lab.lower() or "predict" in lab.lower() else "-"
        ax.plot(xs, np.asarray(vals), color=palette[i % len(palette)], lw=2 if i == 0 else 1.8,
                linestyle=ls, label=lab)
    if band is not None:
        lo, hi, blab = band
        bx = lo.index if isinstance(lo, pd.Series) else x
        ax.fill_between(bx, np.asarray(lo, float), np.asarray(hi, float), color=TEAL, alpha=0.15, label=blab)
    if split_at is not None:
        ax.axvline(split_at, color=REFERENCE, linestyle=":", lw=1.2)
        ax.annotate("Forecast →", xy=(split_at, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -4), textcoords="offset points", fontsize=8.5, color=MUTED, va="top")
    style_axes(ax, title, subtitle, xlabel="", ylabel=ylabel, grid_axis="y")
    if len(series) <= 4:
        direct_label_lines(ax)
        if band is not None:
            ax.legend(handles=[h for h, l in zip(*ax.get_legend_handles_labels()) if l == band[2]],
                      loc="upper left", fontsize=8.5)
    else:
        ax.legend(loc="upper left", fontsize=8.5)
    ax.margins(x=0.08)
    return _finish(fig)


def autocorrelation_bars(values, conf: float, title: str, subtitle: str | None = None, ax=None):
    """ACF/PACF as lollipop bars; significant lags highlighted in teal,
    insignificant in grey, confidence band shaded."""
    vals = np.asarray(values, float)
    lags = np.arange(len(vals))
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 3.5))
    sig = np.abs(vals) > conf
    sig[0] = False
    cols = np.where(sig, TEAL, REFERENCE)
    ax.vlines(lags, 0, vals, colors=cols, lw=2)
    ax.scatter(lags, vals, color=cols, s=18, zorder=3)
    ax.axhspan(-conf, conf, color=REFERENCE, alpha=0.12)
    ax.axhline(0, color=INK, lw=0.8)
    style_axes(ax, title, subtitle, xlabel="Lag", ylabel="", grid_axis="y")
    if own:
        return _finish(fig)
    return ax


def forecast_plot(history, fitted, forecast, lower, upper, title: str,
                  subtitle: str | None = None, ylabel: str = "", hist_x=None, future_x=None):
    """History (navy) + in-sample fit (grey dashed) + forecast (teal) with a
    shaded 95% interval and a dotted divider where the forecast begins."""
    history = np.asarray(history, float)
    n = len(history)
    hist_x = np.arange(n) if hist_x is None else hist_x
    future_x = np.arange(n, n + len(forecast)) if future_x is None else future_x
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(hist_x, history, color=NAVY, lw=1.6, label="Actual")
    if fitted is not None:
        ax.plot(hist_x, np.asarray(fitted, float), color=REFERENCE, lw=1.2, linestyle="--", label="In-sample fit")
    ax.fill_between(future_x, np.asarray(lower, float), np.asarray(upper, float), color=TEAL, alpha=0.18)
    ax.plot(future_x, np.asarray(forecast, float), color=TEAL, lw=2.2, marker="o", ms=3.5, label="Forecast")
    ax.axvline(hist_x[-1], color=REFERENCE, linestyle=":", lw=1.2)
    ax.annotate("Forecast →", xy=(hist_x[-1], 1), xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", fontsize=8.5, color=MUTED, va="top")
    ax.annotate("95% interval", (future_x[-1], np.asarray(upper, float)[-1]), xytext=(4, 0),
                textcoords="offset points", fontsize=8.5, color=TEAL, va="center")
    style_axes(ax, title, subtitle, xlabel="Period", ylabel=ylabel, grid_axis="y")
    direct_label_lines(ax)
    ax.margins(x=0.08)
    return _finish(fig)


def decomposition_plot(decomp, title: str, subtitle: str | None = None):
    """Trend / seasonal / residual small multiples sharing the time axis."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True)
    parts = [("Trend", decomp.trend, NAVY), ("Seasonal", decomp.seasonal, TEAL),
             ("Residual", decomp.resid, REFERENCE)]
    for ax, (name, comp, col) in zip(axes, parts):
        comp = pd.Series(comp)
        if name == "Residual":
            ax.scatter(comp.index, comp.values, s=6, color=col, alpha=0.7)
            sd = np.nanstd(comp.values)
            big = comp[np.abs(comp - np.nanmean(comp.values)) > 2 * sd]
            ax.scatter(big.index, big.values, s=12, color=NEGATIVE)
        else:
            ax.plot(comp.index, comp.values, color=col, lw=1.6)
        style_axes(ax, None, None, xlabel="", ylabel="", grid_axis="y")
        ax.annotate(name, xy=(0, 1), xycoords="axes fraction", xytext=(2, -2),
                    textcoords="offset points", fontsize=10, fontweight="bold",
                    color=col if name != "Residual" else INK, va="top")
    return _finish_titled(fig, title, subtitle)


# ---- F. Magnitude & comparison ---------------------------------------------
def column_chart(values: pd.Series, title: str, subtitle: str | None = None,
                 ylabel: str = "", fmt: str = "{:,.0f}", colors=None, reference: pd.Series | None = None,
                 reference_label: str = "Expected"):
    """Vertical column chart with zero baseline; optional reference markers
    (e.g. Benford expected vs observed)."""
    s = pd.Series(values)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = [str(i) for i in s.index]
    ax.bar(x, s.values, color=colors or TEAL, width=0.65, label="Observed")
    if reference is not None:
        ref = pd.Series(reference).reindex(s.index)
        ax.plot(x, ref.values, color=INK, marker="_", markersize=26, mew=2.2, linestyle="none",
                label=reference_label)
        ax.legend(loc="upper right", fontsize=9)
    else:
        annotate_bars(ax, fmt=fmt, orient="v", fontsize=8.5)
    ensure_zero_baseline(ax, "y", pad=0.1)
    style_axes(ax, title, subtitle, xlabel="", ylabel=ylabel, grid_axis="y")
    return _finish(fig)


def grouped_bars(df: pd.DataFrame, category: str, metrics: list, title: str,
                 subtitle: str | None = None, fmt: str = "{:.3f}"):
    """Paired / grouped horizontal bars (≤4 metrics)."""
    metrics = metrics[:MAX_CATEGORIES]
    long = df.melt(id_vars=category, value_vars=metrics, var_name="Metric", value_name="Value")
    fig, ax = plt.subplots(figsize=(9, _bar_height(len(df) * len(metrics), per=0.22)))
    sns.barplot(data=long, y=category, x="Value", hue="Metric",
                palette=categorical_palette(len(metrics)), ax=ax)
    annotate_bars(ax, fmt=fmt, orient="h", fontsize=7.5)
    ensure_zero_baseline(ax, "x")
    ax.legend(loc="lower right", fontsize=8.5, title="")
    style_axes(ax, title, subtitle, xlabel="", ylabel="", grid_axis="x")
    return _finish(fig)


def confusion_matrix_plot(cm, labels=None, title: str | None = None, subtitle: str | None = None):
    cm = np.asarray(cm)
    total = cm.sum() or 1
    annot = np.array([[f"{v:,}\n{v / total:.1%}" for v in row] for row in cm])
    n = len(cm)
    if n > 8:       # numbers in small cells cannot be read
        annot = False
    fig, ax = plt.subplots(figsize=(max(5, min(12, 0.32 * n)), max(4.2, min(11, 0.29 * n))))
    sns.heatmap(cm, annot=annot, fmt="", cmap=SEQUENTIAL_CMAP, cbar=False,
                linewidths=1.5, linecolor="white", ax=ax,
                xticklabels=labels if labels is not None else "auto",
                yticklabels=labels if labels is not None else "auto",
                annot_kws={"fontsize": 10})
    correct = np.trace(cm) / total
    style_axes(ax, title or f"{correct:.1%} of test cases classified correctly",
               subtitle or "Rows = actual class, columns = predicted class",
               xlabel="Predicted", ylabel="Actual", grid_axis=None)
    sns.despine(ax=ax, left=True, bottom=True)
    return _finish(fig)


# ---- G. Part-to-whole -------------------------------------------------------
def waterfall_chart(steps: pd.Series, title: str, subtitle: str | None = None,
                    total_label: str = "Net total", fmt: str = "{:+,.0f}",
                    positive_is_good: bool = True):
    """Sequential positive/negative contributions ending in a net total bar."""
    s = pd.Series(steps).dropna()
    cum = s.cumsum()
    starts = cum - s
    fig, ax = plt.subplots(figsize=(10, 4.5))
    labels = [str(i) for i in s.index] + [total_label]
    good, bad = (POSITIVE, NEGATIVE) if positive_is_good else (NEGATIVE, POSITIVE)
    cols = [good if v >= 0 else bad for v in s.values] + [NAVY]
    bottoms = list(starts.values) + [0]
    heights = list(s.values) + [cum.iloc[-1] if len(cum) else 0]
    ax.bar(labels, heights, bottom=bottoms, color=cols, width=0.6)
    for i in range(len(s)):
        ax.plot([i - 0.3, i + 1.3], [cum.iloc[i]] * 2, color=REFERENCE, lw=0.8, linestyle=":")
    for i, (b, h) in enumerate(zip(bottoms, heights)):
        top = b + h if h >= 0 else b
        ax.annotate(_fmt(h, fmt if i < len(s) else fmt.replace("+", "")), (i, top),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    if len(labels) > 8:
        ax.tick_params(axis="x", rotation=40)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
    style_axes(ax, title, subtitle, xlabel="", ylabel="", grid_axis="y")
    return _finish(fig)


def stacked_share_barh(df: pd.DataFrame, category: str, part: str, title: str,
                       subtitle: str | None = None, normalize: bool = True, max_cats: int = 12):
    """100% stacked bar (part-to-whole) of `part` within each `category`.
    Collapses `part` to ≤4 levels (3 largest + Other)."""
    d = df[[category, part]].dropna().astype(str)
    top_parts = d[part].value_counts().index[:MAX_CATEGORIES - 1]
    if d[part].nunique() > MAX_CATEGORIES:
        d[part] = d[part].where(d[part].isin(top_parts), "Other")
    top_cats = d[category].value_counts().index[:max_cats]
    d = d[d[category].isin(top_cats)]
    ct = pd.crosstab(d[category], d[part], normalize="index" if normalize else False)
    ct = ct.loc[ct.sum(axis=1).sort_values().index] if not normalize else ct.sort_values(ct.columns[0])
    fig, ax = plt.subplots(figsize=(9, _bar_height(len(ct))))
    left = np.zeros(len(ct))
    for col, color in zip(ct.columns, categorical_palette(len(ct.columns))):
        ax.barh(ct.index.astype(str), ct[col].values, left=left, color=color, label=str(col), height=0.65)
        for i, v in enumerate(ct[col].values):
            if normalize and v >= 0.08:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
        left += ct[col].values
    if normalize:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlim(0, 1)
    ax.legend(ncol=min(4, len(ct.columns)), loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, title="")
    style_axes(ax, title, subtitle, xlabel="", ylabel="", grid_axis="x")
    ax.title.set_position((0, 1.08))
    return _finish(fig)


# ---- Model diagnostics (correlation / deviation family) --------------------
def roc_curve_plot(fpr, tpr, auc: float | None, title: str | None = None, subtitle: str | None = None):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot(fpr, tpr, color=TEAL, lw=2.2)
    ax.fill_between(fpr, tpr, color=TEAL, alpha=0.08)
    ax.plot([0, 1], [0, 1], color=REFERENCE, linestyle="--", lw=1)
    ax.annotate("Random guess", (0.62, 0.55), color=REFERENCE, fontsize=8.5, rotation=0)
    if auc is not None:
        ax.annotate(f"AUC {auc:.3f}", (0.55, 0.15), color=TEAL, fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style_axes(ax, title or "ROC curve", subtitle or "True-positive vs false-positive rate across thresholds",
               xlabel="False positive rate (1 − specificity)", ylabel="True positive rate (recall)", grid_axis="both")
    return _finish(fig)


def pr_curve_plot(recall, precision, ap: float | None, baseline: float | None = None,
                  title: str | None = None):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot(recall, precision, color=NAVY, lw=2.2)
    if baseline is not None:
        reference_line(ax, baseline, "y", f"No-skill baseline {baseline:.2f}")
    if ap is not None:
        ax.annotate(f"AP {ap:.3f}", (0.05, 0.1), color=NAVY, fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style_axes(ax, title or "Precision–recall curve", "Precision vs recall across thresholds",
               xlabel="Recall", ylabel="Precision", grid_axis="both")
    return _finish(fig)


# =============================================================================
# 4. Chart selection framework (guide §1)
# =============================================================================
CHART_CATALOG = {
    "Deviation": {
        "when": "Emphasise positive/negative variation from a baseline, benchmark or zero.",
        "charts": ["Diverging bar", "Spine chart", "Surplus/deficit band"],
        "builders": ["diverging_barh", "surplus_deficit_lines", "viz_time.connected_dots"],
        "in_app": "Variance analysis (budget vs actual), skewness/kurtosis, regression coefficients",
    },
    "Correlation": {
        "when": "Show relationships between two or more continuous variables.",
        "charts": ["Scatter plot", "Connected scatter", "Bubble chart", "XY heatmap / hexbin"],
        "builders": ["scatter_relationship", "correlation_heatmap", "actual_vs_predicted"],
        "in_app": "Correlation matrix, scatter plot, actual vs predicted",
    },
    "Ranking": {
        "when": "Order items by magnitude to highlight top/bottom performers.",
        "charts": ["Ordered horizontal bar", "Lollipop", "Slope graph", "Bump chart"],
        "builders": ["ranked_barh"],
        "in_app": "Category frequencies, group aggregations, feature importance, AutoML leaderboard",
    },
    "Distribution": {
        "when": "Show shape, spread, centre and skew of numeric data.",
        "charts": ["Histogram", "Box plot", "Violin plot", "Cumulative (ECDF)"],
        "builders": ["distribution_plot", "grouped_distribution"],
        "in_app": "Univariate profiling, grouped box/violin, predicted probability distribution",
    },
    "Change over time": {
        "when": "Show trends, cycles and temporal progression.",
        "charts": ["Line", "Cumulative line", "Fan chart", "Bar-in-bar", "Cycle plot", "Calendar heatmap",
                   "Slope", "Bump", "Sparklines", "Small multiples", "ACF/PACF bars"],
        "builders": ["time_series_line", "autocorrelation_bars", "viz_time.cumulative_vs_budget",
                     "viz_time.forecast_fan", "viz_time.bar_in_bar", "viz_time.variance_columns",
                     "viz_time.cycle_plot", "viz_time.calendar_heatmap", "viz_time.slope_graph",
                     "viz_time.bump_chart", "viz_time.sparkline_table", "viz_time.small_multiples"],
        "in_app": "Time Profile (Data quality), Line Trend Chart (Explore data), time series profile, SARIMAX forecasts, budget & year-end forecast, drift over time",
    },
    "Magnitude": {
        "when": "Compare discrete quantities across categories.",
        "charts": ["Column / bar", "Paired / grouped bar", "Radar"],
        "builders": ["column_chart", "grouped_bars"],
        "in_app": "Benford first-digit test, PCA explained variance, model comparison",
    },
    "Part-to-whole": {
        "when": "Show how components contribute to a total.",
        "charts": ["Stacked bar", "Waterfall", "Treemap"],
        "builders": ["stacked_share_barh", "waterfall_chart"],
        "in_app": "Variance waterfall, category share by group",
    },
    "Spatial & flow": {
        "when": "Show movement, processes or geography.",
        "charts": ["Sankey", "Choropleth map"],
        "builders": [],
        "in_app": "Not used (no geographic or flow data in the suite)",
    },
}


def recommend_charts(x_kind: str | None, y_kind: str | None = None, temporal: bool = False) -> list:
    """Very small rule set mapping column kinds → analytical objective.
    kinds: 'numeric', 'categorical', None."""
    if temporal:
        return ["Change over time"]
    if x_kind == "numeric" and y_kind == "numeric":
        return ["Correlation"]
    if {x_kind, y_kind} == {"numeric", "categorical"}:
        return ["Distribution", "Ranking", "Magnitude"]
    if x_kind == "categorical" and y_kind == "categorical":
        return ["Part-to-whole"]
    if x_kind == "numeric":
        return ["Distribution"]
    if x_kind == "categorical":
        return ["Ranking", "Part-to-whole"]
    return list(CHART_CATALOG)


def close_all():
    """Free figure memory after rendering in long Streamlit sessions."""
    plt.close("all")
