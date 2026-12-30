"""
Time charts for financial control. Same palette and axis rules as viz_style.
Variance = actual - budget: red = overspend, green = underspend.
Every builder returns a Figure.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src import infer
from src.viz_style import (DIVERGING_CMAP, INK, MUTED, NAVY, NEGATIVE, POSITIVE, REFERENCE, SEQUENTIAL_CMAP, TEAL,
                           WARNING, _bar_height, _finish, _finish_titled, direct_label_lines, ensure_zero_baseline,
                           style_axes)

GREY = "#cfcfcf"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def compact(v, _=None) -> str:
    """12,345,678 -> 12.3M"""
    if not np.isfinite(v):
        return ""
    for size, unit in ((1e6, "M"), (1e3, "k")):
        if abs(v) >= size:
            return f"{v / size:.1f}".removesuffix(".0") + unit
    return f"{v:.2f}".rstrip("0").rstrip(".") or "0"


def signed(v) -> str:
    return ("+" if v > 0 else "") + compact(v)


def when(t, freq: str = "M") -> str:
    """Date as text, as exact as the frequency: hour, day or month."""
    return f"{t:{'%d %b %Y %H:00' if infer.time_unit(freq) == 'H' else '%d %b %Y' if freq[0] in 'DW' else '%b %Y'}}"


def _dates(ax, first, last):
    """Day and month for short spans, month and year for long ones."""
    short = (last - first).days < 100
    if short:
        ax.xaxis.set_major_locator(plt.MaxNLocator(8))
    ax.xaxis.set_major_formatter(DateFormatter("%d %b %H:00" if (last - first).days < 4 else "%d %b" if short else "%b %Y"))


def _variance_colors(v):
    return np.where(np.asarray(v, float) > 0, NEGATIVE, POSITIVE)


def _months(ax, periods):
    ax.set_xticks(range(len(periods)), [MONTHS[p.month - 1] for p in periods])


def _money(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(FuncFormatter(compact))


def _spread(values, gap: float) -> np.ndarray:
    """Moves labels apart where they would overlap; the others stay at their dot."""
    v = np.asarray(values, float)
    order = np.argsort(v, kind="stable")
    out = v[order].copy()
    for _ in range(200):
        short = gap - np.diff(out)
        if (short <= gap * 0.01).all():
            break
        push = np.clip(short, 0, None) / 2
        out[:-1] -= push
        out[1:] += push
    result = np.empty_like(out)
    result[order] = out
    return result


def cumulative_vs_budget(periods, budget, actual, title, subtitle=None):
    """Running total (Time-Visuals 23-24): actual as area and line, budget as dashed reference."""
    x, a = np.arange(len(periods)), np.asarray(actual, float)
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.fill_between(x, 0, a, color=NAVY, alpha=0.15)
    ax.plot(x, np.asarray(budget, float), color=REFERENCE, ls="--", lw=1.6, label="Budget")
    k = np.isfinite(a)
    ax.plot(x[k], a[k], color=NAVY, lw=2.4)
    style_axes(ax, title, subtitle, ylabel="Accumulated", grid_axis="y")
    direct_label_lines(ax)
    ax.annotate(f"Actual {compact(a[k][-1])}", (x[k][-1], a[k][-1]), xytext=(-6, 10), textcoords="offset points",
                color=NAVY, fontsize=9, fontweight="bold", ha="right")
    _months(ax, periods)
    _money(ax)
    ax.set_ylim(0)
    ax.margins(x=0.08)
    return _finish(fig)


def forecast_fan(path: pd.DataFrame, title, subtitle=None):
    """Fan chart (FT: change over time). path = forecast_year(...)['path']."""
    x = np.arange(len(path))
    k = int(path.actual.notna().sum()) - 1
    fig, ax = plt.subplots(figsize=(11, 4.5))
    mid = path.forecast.to_numpy(float).copy()
    mid[k] = path.actual.iloc[k]            # connect the forecast to the last actual
    for share, alpha in ((1.0, 0.14), (0.5, 0.20)):
        half = np.nan_to_num((path.upper - path.forecast).to_numpy(float)) * share
        ax.fill_between(x[k:], (mid - half)[k:], (mid + half)[k:], color=TEAL, alpha=alpha, lw=0)
    ax.plot(x, path.budget, color=REFERENCE, ls="--", lw=1.5)
    ax.plot(x[:k + 1], path.actual[:k + 1], color=NAVY, lw=2.4)
    ax.plot(x[k:], mid[k:], color=TEAL, lw=2.4)
    ax.axvline(k, color=REFERENCE, ls=":", lw=1.2)
    style_axes(ax, title, subtitle, ylabel="Accumulated", grid_axis="y")
    ends = np.array([path.budget.iloc[-1], mid[-1]], float)
    at = _spread(ends, 0.06 * np.nanmax(ends))
    for y, text, color in ((at[0], f"Budget {compact(ends[0])}", MUTED), (at[1], f"Forecast {compact(ends[1])}", TEAL)):
        ax.annotate(text, (x[-1], y), xytext=(6, 0), textcoords="offset points", color=color, va="center",
                    fontsize=9, fontweight="bold")
    ax.annotate("Actual", (x[k // 2], path.actual.iloc[k // 2]), xytext=(-8, 10), textcoords="offset points",
                color=NAVY, fontsize=9, fontweight="bold", ha="right")
    _months(ax, path.period)
    _money(ax)
    ax.set_ylim(0)
    ax.set_xlim(-0.3, len(x) + 0.7)
    return _finish(fig)


def bar_in_bar(periods, budget, actual, title, subtitle=None):
    """Bar-in-bar (32): wide grey = budget, narrow = actual, red when above budget."""
    x, b, a = np.arange(len(periods)), np.asarray(budget, float), np.asarray(actual, float)
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.bar(x, b, width=0.78, color=GREY)
    ax.bar(x, np.nan_to_num(a), width=0.34, color=np.where(a > b, NEGATIVE, NAVY))
    style_axes(ax, title, subtitle, grid_axis="y")
    _months(ax, periods)
    _money(ax)
    ensure_zero_baseline(ax, "y")
    return _finish(fig)


def variance_columns(periods, variance, title, subtitle=None):
    """Variance per month (19, 36) around zero."""
    v = np.asarray(variance, float)
    x = np.arange(len(v))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(x, v, width=0.65, color=_variance_colors(v))
    ax.axhline(0, color=INK, lw=0.9)
    for i, y in enumerate(v):
        ax.annotate(signed(y), (i, y), xytext=(0, 4 if y >= 0 else -4), textcoords="offset points", ha="center",
                    va="bottom" if y >= 0 else "top", fontsize=9, color=INK)
    style_axes(ax, title, subtitle, grid_axis="y")
    _months(ax, periods)
    _money(ax)
    ensure_zero_baseline(ax, "y")
    return _finish(fig)


def cycle_plot(series: pd.Series, title, subtitle=None):
    """Cycle plot (38): one panel per weekday (daily data) or month, black line = the panel's mean."""
    s = series.dropna()
    daily = s.index.to_series().diff().median() < pd.Timedelta(days=5)
    key, names = (s.index.dayofweek, WEEKDAYS) if daily else (s.index.month - 1, MONTHS)
    groups = [(names[k], g) for k, g in s.groupby(key, observed=True)]
    fig, axes = plt.subplots(1, len(groups), figsize=(11, 4), sharey=True, squeeze=False)
    for i, (ax, (name, g)) in enumerate(zip(axes[0], groups)):
        ax.plot(range(len(g)), g.to_numpy(), color=NAVY, lw=1.4, marker="o" if len(g) < 3 else None, ms=4)
        ax.axhline(g.mean(), color=INK, lw=1.6)
        style_axes(ax, None, None, grid_axis="y")
        ax.set_xticks([])
        ax.set_xlabel(name)
        _money(ax)
        if i:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
    return _finish_titled(fig, title, subtitle, w_pad=0.3)


def calendar_heatmap(series: pd.Series, title, subtitle=None):
    """Calendar heatmap (39): week by weekday. Red-blue when values have both signs, otherwise one colour."""
    s = series.dropna()
    s = s.groupby(s.index.normalize(), observed=True).sum()
    first = s.index[0] - pd.Timedelta(days=int(s.index[0].dayofweek))
    week = (s.index - first).days // 7
    grid = np.full((7, week.max() + 1), np.nan)
    grid[s.index.dayofweek, week] = s.to_numpy()
    both = s.min() < 0 < s.max()
    limit = np.nanquantile(np.abs(s), 0.98) or 1.0      # one extreme day should not wash out the rest
    fig, ax = plt.subplots(figsize=(11, 2.9))
    im = ax.pcolormesh(grid, cmap=DIVERGING_CMAP.reversed() if both else SEQUENTIAL_CMAP, edgecolors="white",
                       linewidth=1.5, vmin=-limit if both else min(0, s.min()), vmax=limit)
    ax.invert_yaxis()
    style_axes(ax, title, subtitle, grid_axis=None)
    ax.set_yticks(np.arange(7) + 0.5, WEEKDAYS)
    starts = pd.date_range(s.index[0], s.index[-1], freq="MS").union([s.index[0]])
    ax.set_xticks([(d - first).days // 7 + 0.5 for d in starts], [MONTHS[d.month - 1] for d in starts])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.colorbar(im, ax=ax, format=FuncFormatter(compact), pad=0.01, extend="both" if both else "max").outline.set_visible(False)
    return _finish(fig)


def slope_graph(start: pd.Series, end: pd.Series, start_label, end_label, title, subtitle=None, highlight: int = 3):
    """Slope graph (40-41): the largest changes in colour (red up, green down), the rest grey."""
    d = pd.DataFrame({"a": start, "b": end}).dropna()
    change = d.b - d.a
    top = set(change.abs().nlargest(highlight).index)
    fig, ax = plt.subplots(figsize=(8, max(4.5, 0.32 * len(d) + 1.5)))
    gap = 0.045 * ((d.to_numpy().max() - d.to_numpy().min()) or 1)
    left, right = _spread(d.a, gap), _spread(d.b, gap)
    for i, (name, r) in enumerate(d.iterrows()):
        on = name in top and change[name] != 0
        color = _variance_colors([change[name]])[0] if on else GREY
        ax.plot([0, 1], [r.a, r.b], color=color, lw=2.4 if on else 1.4, marker="o", ms=5, zorder=3 if on else 2)
        kw = dict(textcoords="offset points", va="center", fontsize=8.5, color=INK if on else MUTED,
                  fontweight="bold" if on else "normal")
        ax.annotate(f"{name}  {compact(r.a)}", (0, left[i]), xytext=(-9, 0), ha="right", **kw)
        ax.annotate(f"{compact(r.b)}  {name}" + (f" ({signed(change[name])})" if on else ""), (1, right[i]),
                    xytext=(9, 0), ha="left", **kw)
    style_axes(ax, title, subtitle, grid_axis=None)
    ax.set_xlim(-0.55, 1.65)
    at = np.concatenate([left, right, d.to_numpy().ravel()])
    ax.set_ylim(at.min() - gap, at.max() + gap)
    ax.set_xticks([0, 1], [start_label, end_label])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    return _finish(fig)


def bump_chart(values: pd.DataFrame, title, subtitle=None, highlight: int = 3):
    """Bump chart (52): rank per period, 1 = highest value. values: rows = units, columns = periods."""
    rank = values.rank(ascending=False, method="first")
    top = rank.iloc[:, -1].nsmallest(highlight).index
    colors = dict(zip(top, (NAVY, TEAL, WARNING)))
    x = np.arange(rank.shape[1])
    fig, ax = plt.subplots(figsize=(11, _bar_height(len(rank), 0.36, 3.6)))
    for name, r in rank.iterrows():
        on = name in colors
        ax.plot(x, r, color=colors.get(name, GREY), lw=2.8 if on else 1.6, marker="o", ms=6 if on else 4,
                zorder=3 if on else 2)
        ax.annotate(str(name), (x[-1], r.iloc[-1]), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK if on else MUTED, fontweight="bold" if on else "normal")
    ax.invert_yaxis()
    style_axes(ax, title, subtitle, ylabel="Rank", grid_axis=None)
    ax.set_yticks(range(1, len(rank) + 1))
    _months(ax, values.columns)
    ax.margins(x=0.08)
    return _finish(fig)


def connected_dots(budget: pd.Series, actual: pd.Series, title, subtitle=None):
    """Connected dot plot (49): grey = budget, coloured = actual. Sorted by variance."""
    d = pd.DataFrame({"b": budget, "a": actual}).dropna()
    d["v"] = d.a - d.b
    d = d.sort_values("v")
    y, c = np.arange(len(d)), _variance_colors(d.v)
    fig, ax = plt.subplots(figsize=(9, _bar_height(len(d))))
    ax.hlines(y, d.b, d.a, color=c, lw=2, alpha=0.6)
    ax.scatter(d.b, y, color="#9a9a9a", s=55, zorder=3)
    ax.scatter(d.a, y, color=c, s=55, zorder=3)
    for i, r in enumerate(d.itertuples()):
        ax.annotate(signed(r.v), (max(r.a, r.b), i), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    style_axes(ax, title, subtitle, grid_axis="x")
    ax.set_yticks(y, [str(i) for i in d.index])
    _money(ax, "x")
    ax.margins(x=0.12)
    return _finish(fig)


def sparkline_table(actual: pd.DataFrame, budget: pd.DataFrame, title, subtitle=None):
    """Sparklines and sparkbars (46-47): trend, variance per month and total per unit. Rows = units."""
    var = actual - budget
    total = var.sum(axis=1).sort_values(ascending=False)
    n = len(total)
    fig, axes = plt.subplots(n, 2, figsize=(10, 0.48 * n + 1.5), squeeze=False)
    limit = np.nanmax(np.abs(var.to_numpy())) or 1
    for (a1, a2), (name, tot) in zip(axes, total.items()):
        y = actual.loc[name].to_numpy(float)
        a1.plot(y, color=NAVY, lw=1.6)
        a1.plot(len(y) - 1, y[-1], "o", color=NAVY, ms=4)
        a1.margins(y=0.25)
        v = var.loc[name].to_numpy(float)
        a2.bar(range(len(v)), v, color=_variance_colors(v), width=0.7)
        a2.axhline(0, color=REFERENCE, lw=0.6)
        a2.set_ylim(-limit, limit)              # common scale, so units can be compared
        for ax in (a1, a2):
            ax.axis("off")
        a1.text(-0.03, 0.5, str(name), transform=a1.transAxes, ha="right", va="center", fontsize=9.5, color=INK)
        a2.text(1.03, 0.5, signed(tot), transform=a2.transAxes, ha="left", va="center", fontsize=9.5,
                fontweight="bold", color=_variance_colors([tot])[0])
    for ax, text in zip(axes[0], ("Actual per month", "Variance per month and in total")):
        ax.text(0, 1.15, text, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
    return _finish_titled(fig, title, subtitle, left=0.02, right=0.98, h_pad=0.2)


def small_multiples(actual: pd.DataFrame, budget: pd.DataFrame, title, subtitle=None, cols: int = 4):
    """Same chart per unit: actual against dashed budget. Common scale, so size is comparable. Rows = units."""
    n = len(actual)
    cols = min(cols, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(11, 1.75 * rows + 0.9), sharex=True, sharey=True, squeeze=False)
    x = np.arange(actual.shape[1])
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.set_visible(False)
            continue
        a, b = actual.iloc[i].to_numpy(float), budget.iloc[i].to_numpy(float)
        ax.fill_between(x, a, b, where=a > b, color=NEGATIVE, alpha=0.25, interpolate=True, lw=0)
        ax.fill_between(x, a, b, where=a <= b, color=POSITIVE, alpha=0.25, interpolate=True, lw=0)
        ax.plot(x, b, color=REFERENCE, ls="--", lw=1.1)
        ax.plot(x, a, color=NAVY, lw=1.8)
        style_axes(ax, None, None, grid_axis="y")
        ax.set_title(str(actual.index[i]), loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=3)
        ax.tick_params(labelsize=8, labelbottom=i + cols >= n)
        ax.set_xticks(x[::2], [MONTHS[p.month - 1] for p in actual.columns[::2]])
        _money(ax)
    if min(np.nanmin(actual.to_numpy()), np.nanmin(budget.to_numpy())) >= 0:
        axes[0, 0].set_ylim(0)
    return _finish_titled(fig, title, subtitle)


def metric_over_runs(runs: pd.DataFrame, columns: list, title, subtitle=None, limits=()):
    """Monitoring: metric per run in order, with limits as [(value, label)]."""
    x = np.arange(len(runs))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for c, color in zip(columns, (NAVY, TEAL, WARNING, REFERENCE)):
        ax.plot(x, runs[c].astype(float), color=color, lw=2, marker="o", label=c)
    for (value, label), color in zip(limits, (WARNING, NEGATIVE)):
        ax.axhline(value, color=color, ls="--", lw=1)
        ax.annotate(label, (0, value), xycoords=("axes fraction", "data"), xytext=(3, 3), textcoords="offset points",
                    fontsize=8.5, color=MUTED)
    style_axes(ax, title, subtitle, grid_axis="y")
    direct_label_lines(ax)
    step = max(1, len(x) // 10)
    ax.set_xticks(x[::step], [str(s)[:10] for s in runs.started_at[::step]])
    ax.margins(x=0.12)
    return _finish(fig)


def backtest_chart(series: pd.Series, rows: pd.DataFrame, title, subtitle=None, ylabel=""):
    """Actuals, and the forecast made from each earlier date. The dot is where the training data stopped."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    start = rows.trained_to.min()
    before = max(12, int(series.index.isin(rows.period).sum()))
    shown = series.iloc[max(0, series.index.get_loc(start) - before):]
    ax.plot(shown.index, shown, color=NAVY, lw=1.8, label="Actual")
    filled = series.ffill()
    for i, (origin, f) in enumerate(rows.groupby("trained_to", observed=True)):
        x, v = [origin, *f.period], [filled[origin], *f.forecast]
        ax.fill_between(f.period, f.lower_ci, f.upper_ci, color=TEAL, alpha=0.10, lw=0)
        ax.plot(x, v, color=TEAL, lw=1.8, marker="o", ms=2.5, label="Forecast" if i == 0 else None)
        ax.plot(origin, filled[origin], "o", color=NAVY, ms=5, zorder=4)
    # Wide intervals must not squeeze the lines flat
    values = pd.concat([shown, rows.forecast]).dropna()
    pad = 0.35 * ((values.max() - values.min()) or 1)
    ax.set_ylim(values.min() - pad, values.max() + pad)
    style_axes(ax, title, subtitle, ylabel=ylabel, grid_axis="y")
    _dates(ax, shown.index[0], shown.index[-1])
    ax.legend(loc="upper left", fontsize=8.5)
    _money(ax)
    return _finish(fig)


def forecast_parts(parts: pd.DataFrame, start, names: dict, share: bool, title):
    """What a Prophet forecast is made of: one panel for the trend, each season and holidays."""
    cols = [c for c in names if c in parts]
    fig, axes = plt.subplots(1, len(cols), figsize=(11, 3.2), squeeze=False)
    for ax, c in zip(axes[0], cols):
        v = parts[c]
        if c == "weekly":
            v = v[v.index > v.index[-1] - pd.Timedelta(days=7)]
            v = v.groupby(v.index.dayofweek, observed=True).mean()
            ax.bar(range(len(v)), v, color=TEAL, width=0.6)
            ax.set_xticks(range(len(v)), [WEEKDAYS[i] for i in v.index])
        elif c == "daily":
            v = v[v.index > v.index[-1] - pd.Timedelta(days=1)]
            ax.bar(v.index.hour, v, color=TEAL, width=0.7)
            ax.set_xticks(range(0, 24, 6))
        else:
            if c != "trend":
                v = v[v.index > v.index[-1] - pd.Timedelta(days=366)]
            ax.plot(v.index, v, color=TEAL, lw=2)
            if c == "trend":
                ax.axvline(start, color=REFERENCE, ls=":", lw=1.2)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.xaxis.set_major_formatter(DateFormatter("%Y" if (v.index[-1] - v.index[0]).days > 1500 else "%m.%y"))
        if c != "trend":
            ax.axhline(0, color=INK, lw=0.8)
        style_axes(ax, names[c], "Dashed = last period with data" if c == "trend" else
                   "Added or deducted" + (" as a share of the trend" if share else ""), xlabel="", ylabel="", grid_axis="y")
        if c != "trend" and share:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            _money(ax)
    return _finish(fig)


def season_levels(seasons: dict, names: dict, share: bool):
    """Each hour, weekday or month against the average of its season, one panel per season."""
    text = {"weekday": lambda v: WEEKDAYS[v], "month": lambda v: MONTHS[v - 1], "quarter": lambda v: f"K{v}", "hour": str}
    fig, axes = plt.subplots(1, len(seasons), figsize=(11, 3.2), squeeze=False)
    for ax, (s, v) in zip(axes[0], seasons.items()):
        ax.bar(range(len(v)), v, color=TEAL, width=0.65)
        every = 3 if s == "hour" else 1
        ax.set_xticks(range(0, len(v), every), [text[s](i) for i in v.index[::every]])
        ax.axhline(0, color=INK, lw=0.8)
        style_axes(ax, names[s], f"Highest: {text[s](v.idxmax())} · lowest: {text[s](v.idxmin())}", xlabel="", ylabel="", grid_axis="y")
        if share:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            _money(ax)
    return _finish(fig)


MODEL_COLORS = [TEAL, NAVY, WARNING]


def holdout_chart(series: pd.Series, tests: dict, order: list, title, subtitle=None, ylabel=""):
    """Actual values and what each model forecast for the last periods without having seen them."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    one = next(iter(tests.values()))
    shown = series.iloc[-4 * len(one) - 8:]
    ax.plot(shown.index, shown, color=INK, lw=2, label="Actual")
    ax.plot(one.index, one.naive, color=REFERENCE, lw=1.4, ls="--", label="Naive forecast")
    for model, t in tests.items():
        ax.plot(t.index, t.forecast, color=MODEL_COLORS[order.index(model)], lw=2, marker="o" if len(t) < 40 else None, ms=3,
                label=model)
    if len(one) < len(series):
        ax.axvline(series.index[len(series) - len(one) - 1], color=REFERENCE, ls=":", lw=1.2)
    style_axes(ax, title, subtitle, ylabel=ylabel, grid_axis="y")
    _dates(ax, shown.index[0], shown.index[-1])
    ax.legend(loc="upper left", fontsize=8.5)
    _money(ax)
    return _finish(fig)


def error_by_step(steps: pd.DataFrame, title, subtitle=None):
    """Average error by number of periods ahead, against the naive forecast."""
    fig, ax = plt.subplots(figsize=(11, 3.2))
    one = "o" if len(steps) < 25 else None
    ax.plot(steps.ahead, steps.naive_mae, color=REFERENCE, lw=1.8, ls="--", marker=one, ms=4, label="Naive forecast")
    ax.plot(steps.ahead, steps.mae, color=TEAL, lw=2.2, marker=one, ms=4, label="The model")
    ax.set_ylim(bottom=0)
    ax.xaxis.get_major_locator().set_params(integer=True)
    style_axes(ax, title, subtitle, xlabel="Periods ahead", ylabel="", grid_axis="y")
    ax.legend(loc="best", fontsize=8.5)
    _money(ax)
    return _finish(fig)


def dated_forecast(series: pd.Series, table: pd.DataFrame, title, subtitle=None, ylabel=""):
    """Forecast on a real date axis. A long history is cut so the forecast stays visible."""
    shown = max(60, 30 * len(table))
    if len(series) > shown:
        subtitle = f"{subtitle or ''} · showing the last {shown} of {len(series)} periods".lstrip(" ·")
        series = series.iloc[-shown:]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(series.index, series, color=NAVY, lw=1.8, label="Actual")
    ax.fill_between(table.index, table.lower_ci, table.upper_ci, color=TEAL, alpha=0.18)
    ax.plot(table.index, table.forecast, color=TEAL, lw=2.2, marker="o", ms=3.5, label="Forecast")
    ax.axvline(series.index[-1], color=REFERENCE, ls=":", lw=1.2)
    style_axes(ax, title, subtitle, ylabel=ylabel, grid_axis="y")
    ax.margins(x=0.08)
    if (table.index[-1] - series.index[0]).days < 100:
        _dates(ax, series.index[0], table.index[-1])
    elif (table.index[-1] - series.index[0]).days < 800:
        ax.xaxis.set_major_locator(MonthLocator(interval=1 + (table.index[-1] - series.index[0]).days // 370))
        ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))
    else:
        ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))
    direct_label_lines(ax)
    _money(ax)
    return _finish(fig)
