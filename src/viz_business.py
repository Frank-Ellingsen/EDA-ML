"""Charts for the business analysis. Same palette and axis rules as viz_style. Every builder returns a Figure."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src import viz_style as ft
from src.viz_style import INK, NAVY, NEGATIVE, POSITIVE, REFERENCE, SEQUENTIAL_CMAP, TEAL, WARNING, _bar_height, _finish, style_axes
from src.viz_time import MONTHS, compact, signed

_CLASS = {"A": TEAL, "B": NAVY, "C": "#b8bcc0"}


def _short(text, most: int = 28) -> str:
    text = str(text)
    return text if len(text) <= most else text[:most - 1] + "…"


def whole(n) -> str:
    return f"{n:,.0f}".replace(",", " ")


def _bars(names, values, colors, texts, title, subtitle=None):
    """Horizontal bars with a text at each end, the first on top."""
    fig, ax = plt.subplots(figsize=(9, _bar_height(len(values))))
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, color=colors, height=0.65)
    ax.set_yticks(y, [_short(n) for n in names])
    for i, v, t in zip(y, values, texts):
        ax.annotate(t, (v, i), xytext=(5 if v >= 0 else -5, 0), textcoords="offset points", ha="left" if v >= 0 else "right", va="center", fontsize=9, color=INK)
    ax.margins(x=0.22)
    if min(values) >= 0:
        ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(FuncFormatter(compact))
    style_axes(ax, title, subtitle, xlabel="", ylabel="", grid_axis="x")
    return _finish(fig)


def trend(periods: pd.DataFrame, incomplete: list, at, name: str, column: str = "Sum"):
    """The key figure over time, with last year behind it when there is one. Incomplete periods are hollow dots."""
    s = periods[column]
    x = s.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(11, 4.3))
    line = s.where(~s.index.isin(incomplete))
    ax.plot(x, line, color=NAVY, lw=2, marker="o" if len(s) <= 40 else None, ms=4)
    season = {"M": 12, "Q": 4, "W": 52}.get(s.index.freqstr[0])
    if season and len(s) > season:
        before = s.shift(season)
        ax.plot(x, before, color=REFERENCE, lw=1.2, ls="--")
        ax.annotate("året før", (x[-1], before.iloc[-1]), xytext=(6, 0), textcoords="offset points", color=REFERENCE, fontsize=9, va="center")
    if incomplete:
        ax.plot(s.index[s.index.isin(incomplete)].to_timestamp(), s[incomplete], "o", mfc="white", mec=NAVY, ms=7)
    if at in s.index:
        ax.plot([at.to_timestamp()], [s[at]], "o", color=NAVY, ms=8)
        ax.annotate(compact(s[at]), (at.to_timestamp(), s[at]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10, color=NAVY, fontweight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(compact))
    if s.min() >= 0:
        ax.set_ylim(0, s.max() * 1.15 or 1)
    ax.margins(x=0.06)
    style_axes(ax, f"{name} over tid", "Hul prikk: perioden er ikke komplett" if incomplete else None, xlabel="", ylabel="", grid_axis="y")
    return _finish(fig)


def bridge(t: pd.DataFrame, start: float, title: str, before: str, now: str, high_is_good: bool = True, most: int = 7):
    """From one period to the next, one step per group. Small groups are added together."""
    s = t.Endring
    if len(s) > most:
        s = pd.concat([s.iloc[:most], pd.Series({"Øvrige": s.iloc[most:].sum()})])
    s = pd.concat([s[s >= 0].sort_values(ascending=False), s[s < 0].sort_values()])
    ends = start + s.cumsum()
    good, bad = (POSITIVE, NEGATIVE) if high_is_good else (NEGATIVE, POSITIVE)
    names = [before, *s.index, now]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(names))
    ax.bar(x[[0, -1]], [start, ends.iloc[-1]], color=NAVY, width=0.62)
    ax.bar(x[1:-1], s.abs(), bottom=np.minimum(ends - s, ends), color=[good if v >= 0 else bad for v in s], width=0.62)
    tops = [start, *np.maximum(ends - s, ends), ends.iloc[-1]]
    low, high = min([start, *ends]), max([start, *ends])
    cut = low > 0 and high - low < 0.35 * low          # the steps would be invisible on an axis from zero
    total = lambda v: f"{v / 1e6:.2f} mill.".replace(".", ",", 1) if cut and abs(v) >= 1e6 else compact(v)
    for i, (top, text) in enumerate(zip(tops, [total(start), *map(signed, s), total(ends.iloc[-1])])):
        ax.annotate(text, (i, max(top, 0)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, color=INK)
    for i, v in enumerate([start, *ends]):
        ax.plot([i + 0.31, i + 0.69], [v, v], color=REFERENCE, lw=0.8)
    if cut:
        ax.tick_params(axis="y", labelleft=False)       # the bars carry the numbers
        ax.set_ylim(low - 0.6 * (high - low), high + 0.25 * (high - low))
    ax.set_xticks(x, [_short(n, 18) for n in names], rotation=30 if len(names) > 5 else 0, ha="right" if len(names) > 5 else "center")
    ax.yaxis.set_major_formatter(FuncFormatter(compact))
    style_axes(ax, title, "Aksen starter ikke på null, for at stegene skal synes" if cut else None, xlabel="", ylabel="", grid_axis="y")
    return _finish(fig)


def steps(s: pd.Series, title: str, high_is_good: bool = True, subtitle=None):
    good, bad = (POSITIVE, NEGATIVE) if high_is_good else (NEGATIVE, POSITIVE)
    s = pd.concat([s, pd.Series({"Samlet endring": s.sum()})])
    colors = [good if v >= 0 else bad for v in s.iloc[:-1]] + [NAVY]
    return _bars(s.index, s.to_numpy(), colors, [signed(v) for v in s], title, subtitle)


def pareto(t: pd.DataFrame, column: str, most: int = 15):
    """The largest groups with their class and running share, so no second axis is needed."""
    x = t.head(most)
    texts = [f"{compact(v)}   {share:.0%}" for v, share in zip(x.Sum, x["Løpende andel"])]
    counts = t.Klasse.value_counts()
    return _bars(x.index, x.Sum.to_numpy(), [_CLASS[k] for k in x.Klasse], texts, f"De største i {column}",
                 "Beløp og løpende andel. " + ", ".join(f"{k}: {counts.get(k, 0)}" for k in "ABC") + " grupper")


def segments(r: pd.DataFrame):
    g = r.groupby("Segment").Sum.agg(["size", "sum"]).sort_values("sum", ascending=False)
    colors = [WARNING if k == "I ferd med å forsvinne" else TEAL for k in g.index]
    return _bars(g.index, g["sum"].to_numpy(), colors, [f"{compact(v)}   {whole(n)} kunder" for v, n in zip(g["sum"].map(float), g["size"])], "Beløp per kundesegment")


def cohort_map(share: pd.DataFrame, size: pd.Series, most: int = 18):
    """Darker: more of the group came back. The first column is always 100 % and is left out."""
    x = share.iloc[-most:, 1:most + 1]
    fig, ax = plt.subplots(figsize=(11, max(3, 0.34 * len(x) + 1.6)))
    v = x.to_numpy(float)
    top = np.nanmax(v) if np.isfinite(v).any() else 1
    ax.imshow(np.ma.masked_invalid(v), cmap=SEQUENTIAL_CMAP, aspect="auto", vmin=0, vmax=top or 1)
    for i, j in zip(*np.nonzero(np.isfinite(v))):
        ax.text(j, i, f"{v[i, j]:.0%}", ha="center", va="center", fontsize=8, color="white" if v[i, j] > 0.6 * top else INK)
    ax.set_yticks(range(len(x)), [f"{p}  ({whole(size[p])})" for p in x.index])
    ax.set_xticks(range(x.shape[1]), x.columns)
    style_axes(ax, "Hvor mange kommer tilbake?", "Rad: perioden kunden kjøpte første gang (antall). Kolonne: perioder etterpå", xlabel="", ylabel="", grid_axis=None)
    return _finish(fig)


def funnel(t: pd.DataFrame):
    texts = [whole(n) + ("" if pd.isna(p) else f"   {p:.0%} av forrige") for n, p in zip(t.Antall, t["Av forrige steg"])]
    return _bars(t.Steg, t.Antall.to_numpy(float), TEAL, texts, "Hvor mange når hvert steg?")
