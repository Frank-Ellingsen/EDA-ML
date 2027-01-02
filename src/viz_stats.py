"""Charts for the statistics section."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy import stats

from src import viz_style as ft
from src.stats_tests import Test, power_curve, show_p


def _view(v: np.ndarray) -> tuple:
    """Limits that leave out the most extreme half per cent when it would flatten the rest."""
    low, high = np.quantile(v, [0.005, 0.995])
    wide = (np.ptp(v) > 3 * (high - low)) and high > low
    return (low, high) if wide else (v.min(), v.max())


def spread_chart(s: pd.Series, d: dict, bins: int):
    """Histogram with mean and median above a box plot on the same axis."""
    v = s.dropna().to_numpy(float)
    low, high = _view(v)
    fig, (top, box) = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, height_ratios=[5, 1])
    top.hist(v, bins=bins, range=(low, high), color=ft.TEAL, alpha=0.75, edgecolor="white", linewidth=1)
    for name, x, color in (("Mean", d["mean"], ft.NEGATIVE), ("Median", d["median"], ft.INK)):
        top.axvline(x, color=color, lw=1.8, ls="--" if name == "Median" else "-")
    right = "Mean" if d["mean"] >= d["median"] else "Median"
    for name, x, color in (("Mean", d["mean"], ft.NEGATIVE), ("Median", d["median"], ft.INK)):
        top.annotate(f"{name} {x:,.4g}", (x, 1), xycoords=("data", "axes fraction"), xytext=(5 if name == right else -5, -4), textcoords="offset points",
                     ha="left" if name == right else "right", va="top", color=color, fontsize=9)
    lean = "skewed to the right" if d["skew"] > 0.5 else "skewed to the left" if d["skew"] < -0.5 else "roughly symmetric"
    hidden = int(((v < low) | (v > high)).sum())
    ft.style_axes(top, f"{s.name} is {lean}", f"Skewness {d['skew']:+.2f}" + (f" · {hidden:,} extreme rows are outside the picture" if hidden else ""), ylabel="Rows")
    box.boxplot(v, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=len(v) < 5000, boxprops={"facecolor": ft.TEAL, "alpha": 0.4},
                medianprops={"color": ft.INK, "lw": 1.8}, flierprops={"marker": ".", "alpha": 0.4})
    box.set_yticks([])
    if hidden:
        box.set_xlim(low, high)
    ft.style_axes(box, xlabel=str(s.name), grid_axis="x")
    fig.tight_layout()
    return fig


def normal_chart(s: pd.Series, fit: dict, low=None, high=None):
    """The data against the normal curve, with the asked interval shaded under the curve."""
    v = s.dropna().to_numpy(float)
    a, b = _view(v)
    a, b = min(a, fit["mean"] - 3.3 * fit["sd"]), max(b, fit["mean"] + 3.3 * fit["sd"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    inside = v[(v >= a) & (v <= b)]
    bins = min(60, max(8, int(np.sqrt(len(v)))))
    ax.hist(inside, bins=bins, range=(a, b), weights=np.full(len(inside), bins / (b - a) / len(v)), color=ft.REFERENCE, alpha=0.35, edgecolor="white", label="Your data")
    x = np.linspace(a, b, 500)
    y = stats.norm.pdf(x, fit["mean"], fit["sd"])
    ax.plot(x, y, color=ft.TEAL, lw=2.2, label="Normal distribution")
    if low is not None or high is not None:
        on = (x >= (a if low is None else low)) & (x <= (b if high is None else high))
        ax.fill_between(x, y, where=on, color=ft.TEAL, alpha=0.3, lw=0)
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper right")
    ft.style_axes(ax, f"{s.name} follows {'the normal curve well' if fit['fits'] else 'not the normal curve'}",
                  f"The curve is off by up to {100 * fit['gap']:.0f} percentage points when you read off a probability", xlabel=str(s.name), grid_axis=None)
    fig.tight_layout()
    return fig


def means_chart(s: pd.Series, means: np.ndarray, size: int):
    """Left: the rows. Right: the mean of many samples, with the curve the central limit theorem promises."""
    v = s.dropna().to_numpy(float)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))
    left.hist(v, bins=40, range=_view(v), color=ft.REFERENCE, alpha=0.55, edgecolor="white")
    ft.style_axes(left, "Single rows", f"Standard deviation {v.std(ddof=1):,.4g}", xlabel=str(s.name), ylabel="Rows")
    se = v.std() / np.sqrt(size)
    right.hist(means, bins=40, density=True, color=ft.TEAL, alpha=0.55, edgecolor="white")
    x = np.linspace(means.min(), means.max(), 300)
    right.plot(x, stats.norm.pdf(x, v.mean(), se), color=ft.INK, lw=1.8)
    right.set_yticks([])
    ft.style_axes(right, f"The mean of {size} rows", f"Standard error {means.std():,.4g} · the line is the theory ({se:,.4g})", xlabel=f"Mean of {s.name}", grid_axis=None)
    fig.tight_layout()
    return fig


def test_chart(t: Test):
    """Where the result lands among the results chance alone would give."""
    edge = float(t.dist.ppf(1 - t.alpha / (2 if t.tail == "two" else 1)))
    far = max(4.0, edge + 1, min(abs(t.stat) * 1.15, 12))
    x = np.linspace(-far, far, 800)
    y = t.dist.pdf(x)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(x, y, color=ft.INK, lw=1.6)
    for on in ([x >= edge] if t.tail in ("two", "greater") else []) + ([x <= -edge] if t.tail in ("two", "less") else []):
        ax.fill_between(x, y, where=on, color=ft.NEGATIVE, alpha=0.35, lw=0)
    at = float(np.clip(t.stat, -far * 0.97, far * 0.97))
    color = ft.NEGATIVE if t.found else ft.TEAL
    ax.plot([at, at], [0, y.max() * 0.72], color=color, lw=2.4)
    ax.annotate(f"Your result: {t.name} = {t.stat:.2f}" + (" (outside the picture)" if abs(t.stat) > far else ""), (at, y.max() * 0.74), ha="right" if at > far / 2 else "left" if at < -far / 2 else "center",
                va="bottom", color=color, fontsize=10, fontweight="bold", bbox={"facecolor": "white", "alpha": 0.85, "lw": 0, "pad": 2})
    ax.set_yticks([])
    ax.set_ylim(0, y.max() * 1.08)
    ft.style_axes(ax, "Chance rarely gives this" if t.found else "Chance often gives this",
                  f"The curve shows the results when the null hypothesis is true · red area = {t.alpha:.0%} of them", xlabel=f"{t.name}-value", grid_axis=None)
    fig.tight_layout()
    return fig


def interval_chart(rows: pd.DataFrame, title: str, level: float, xlabel: str = "", null: float | None = None, share: bool = False, null_name: str = "The null hypothesis"):
    """One point with its confidence interval per row (columns Gruppe, Snitt, Fra, Til)."""
    fig, ax = plt.subplots(figsize=(8, max(1.9, 1.3 + 0.38 * len(rows))))
    y = np.arange(len(rows))[::-1]
    if null is not None:
        ax.axvline(null, color=ft.REFERENCE, ls="--", lw=1.2)
        ax.annotate(null_name, (null, 1), xycoords=("data", "axes fraction"), xytext=(3, 0), textcoords="offset points", fontsize=8.5, color=ft.REFERENCE, va="top")
    ends = rows[["From", "To", "Mean"]].replace([np.inf, -np.inf], np.nan)
    room = (np.nanmax(ends.to_numpy()) - np.nanmin(ends.to_numpy())) * 0.6 or 1
    low, high = rows.From.fillna(rows.Mean).clip(lower=rows.Mean.min() - room), rows.To.fillna(rows.Mean).clip(upper=rows.Mean.max() + room)
    ax.hlines(y, low, high, color=ft.TEAL, lw=3, alpha=0.5)
    ax.scatter(rows.Mean, y, color=ft.TEAL, s=55, zorder=3)
    for at, value in zip(y, rows.Mean):
        ax.annotate(f"{value:.1%}" if share else f"{value:,.4g}", (value, at), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=ft.INK)
    ax.set_yticks(y, [str(g)[:40] for g in rows.Group])
    ax.set_ylim(-0.6, len(rows) - 0.2)
    if share:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=None))
    ft.style_axes(ax, title, f"Dot = measured · line = {level:.0%} confidence interval", xlabel=xlabel, grid_axis="x")
    fig.tight_layout()
    return fig


def association_chart(r: dict, rows: str, cols: str):
    """Which combinations occur more or less often than chance gives."""
    more = r["more"]
    top = lambda m, axis: m.abs().max(axis=axis).nlargest(12).index
    more = more.loc[[i for i in more.index if i in top(more, 1)], [c for c in more.columns if c in top(more, 0)]]
    fig, ax = plt.subplots(figsize=(max(5.5, 1.05 * more.shape[1] + 2.5), max(2.8, 0.45 * more.shape[0] + 1.8)))
    lim = max(5.0, min(12.0, float(np.nanmax(np.abs(more.to_numpy())))))
    ax.imshow(more, cmap=ft.DIVERGING_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(more.shape[0]):
        for j in range(more.shape[1]):
            z = more.iat[i, j]
            ax.text(j, i, f"{z:+.1f}", ha="center", va="center", fontsize=9, color="white" if abs(z) > lim * 0.7 else ft.INK, fontweight="bold" if abs(z) > 3 else "normal")
    ax.set_xticks(range(more.shape[1]), [str(c)[:16] for c in more.columns], rotation=30 if more.shape[1] > 5 else 0, ha="right" if more.shape[1] > 5 else "center")
    ax.set_yticks(range(more.shape[0]), [str(c)[:28] for c in more.index])
    ft.style_axes(ax, "Which combinations stand out?", "Blue = more rows than by chance, red = fewer · bold above 3 = clear", xlabel=cols, ylabel=rows, grid_axis=None)
    fig.tight_layout()
    return fig


def power_chart(difference: float, sd: float, need: int, level: float, power: float, groups: int, have: int | None = None):
    most = max(need * 2, 10, min((have or 0) * 1.1, need * 6))
    x = np.unique(np.linspace(3, most, 60).astype(int))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(x, power_curve(difference, sd, x, level, groups), color=ft.TEAL, lw=2.2)
    ax.axhline(power, color=ft.REFERENCE, ls="--", lw=1.2)
    ax.scatter([need], [power], color=ft.TEAL, s=60, zorder=3)
    ax.annotate(f"{need:,} rows", (need, power), xytext=(8, -14), textcoords="offset points", fontsize=10, fontweight="bold", color=ft.INK)
    if have and have <= most:
        ax.axvline(have, color=ft.NAVY, lw=1.4)
        ax.annotate(f"You have {have:,}", (have, 0.02), xytext=(4, 0), textcoords="offset points", fontsize=9, color=ft.NAVY)
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ft.style_axes(ax, "More rows give a better chance of finding the difference", "The chance of a finding when the difference really is this large",
                  xlabel="Rows" + (" per group" if groups == 2 else ""), grid_axis="y")
    fig.tight_layout()
    return fig


def line_chart(r: dict, x):
    """Scatter with the fitted line, the interval for the mean and the interval for single rows."""
    v, y = r["X"].iloc[:, 0].to_numpy(), r["y"].to_numpy()
    show = np.random.default_rng(0).choice(len(v), min(len(v), 3000), replace=False)
    grid = np.linspace(v.min(), v.max(), 100)
    out = r["fit"].get_prediction(np.column_stack([np.ones(100), grid])).summary_frame(alpha=1 - r["level"])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(v[show], y[show], s=16, color=ft.REFERENCE, alpha=max(0.15, min(0.6, 300 / len(show))), edgecolors="none")
    ax.fill_between(grid, out.obs_ci_lower, out.obs_ci_upper, color=ft.TEAL, label=f"{r['level']:.0%} of single rows", alpha=0.12, lw=0)
    ax.fill_between(grid, out.mean_ci_lower, out.mean_ci_upper, color=ft.TEAL, label="Uncertainty of the line", alpha=0.4, lw=0)
    ax.plot(grid, out["mean"], color=ft.TEAL, lw=2.2)
    ax.legend(frameon=False, loc="best", fontsize=9)
    b = r["fit"].params.iloc[1]
    ft.style_axes(ax, f"One more {x} goes with {b:+,.4g} {r['target']}", f"r = {r['r']:+.2f} · R² = {r['r2']:.2f} · p {show_p(r['p']) if r['p'] < 0.001 else '= ' + show_p(r['p'])}"
                  + (f" · showing {len(show):,} of {len(v):,} rows" if len(show) < len(v) else ""), xlabel=str(x), ylabel=str(r["target"]), grid_axis="both")
    fig.tight_layout()
    return fig
