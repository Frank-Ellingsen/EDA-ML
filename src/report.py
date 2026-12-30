"""
A short report from the business analysis: headline, key figures, findings with a chart each, data notes and actions.
Every sentence is made from calculated numbers. Exports one HTML file without links to the outside, and PowerPoint.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from datetime import date
from html import escape

import pandas as pd

from src import business as b
from src import viz_business as viz
from src import viz_style as ft
from src.viz_time import compact, signed

GOOD, BAD, PLAIN = "good", "bad", "plain"


@dataclass
class Finding:
    key: str
    title: str          # the takeaway, not the topic
    text: str
    image: bytes | None = None


@dataclass
class Report:
    title: str
    headline: str
    purpose: str = ""
    audience: str = ""
    figures: list = field(default_factory=list)     # (label, value, comparison, tone)
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    actions: pd.DataFrame | None = None             # Actions, Responsible (role), Deadline
    made: date = field(default_factory=date.today)


def png(fig) -> bytes:
    out = io.BytesIO()
    fig.savefig(out, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    ft.close_all()
    return out.getvalue()


def name_of(p: pd.Period) -> str:
    kind = p.freqstr[0]
    if kind == "M":
        return f"{viz.MONTHS[p.month - 1]} {p.year}"
    return f"Q{p.quarter} {p.year}" if kind == "Q" else str(p.year) if kind in "AY" else f"week {p.start_time.isocalendar().week} {p.start_time.isocalendar().year}" if kind == "W" else f"{p.start_time:%d %b %Y}"


def percent(share) -> str:
    return "" if share is None else f"{share:+.1%}"


def tone(diff, high_is_good: bool) -> str:
    return PLAIN if not diff else GOOD if (diff > 0) == high_is_good else BAD


def headline(name: str, s: b.Status) -> str:
    """One sentence: how much, against the period before and last year."""
    parts = []
    for other, what in ((s.before, f"vs {name_of(s.period - 1)}"), (s.last_year, "vs the same period last year")):
        diff, share = b.change(s.now.Sum, None if other is None else other.Sum)
        if diff is not None:
            parts.append(f"{percent(share) or signed(diff)} {what}")
    return f"{name} was {compact(s.now.Sum)} in {name_of(s.period)}" + (f", {' and '.join(parts)}." if parts else ".")


def key_figures(name: str, s: b.Status, high_is_good: bool, budget: float | None = None) -> list:
    out = []
    def add(label, value, before, good=True):
        diff, share = b.change(value, before)
        out.append((label, compact(value), "" if diff is None else f"{percent(share) or signed(diff)} vs the period before", tone(diff, high_is_good) if good else PLAIN))
    was = lambda c: None if s.before is None or c not in s.before else s.before[c]
    add(name, s.now.Sum, was("Sum"))
    if budget is not None:
        diff = s.now.Sum - budget
        out.append(("Variance vs budget", signed(diff), f"budget {compact(budget)}", tone(diff, high_is_good)))
    diff, share = b.change(s.ytd, s.ytd_last_year)
    out.append(("Year to date", compact(s.ytd), "" if diff is None else f"{percent(share) or signed(diff)} vs last year", tone(diff, high_is_good)))
    for c in ("Customers", "Purchases", "Per purchase", "Count"):
        if c in s.now:
            add({"Per purchase": "Amount per purchase", "Count": "Units"}.get(c, c), s.now[c], was(c), False)
    return out[:6]


def findings(df, d, roles, name, periods, incomplete, s: b.Status, dims, high_is_good=True) -> list:
    """The findings the data supports. Those without a basis are left out, not filled with something weaker."""
    out = [Finding("trend", headline(name, s).rstrip("."), _trend_text(periods, incomplete, s), png(viz.trend(periods, incomplete, s.period, name)))]
    if s.before is not None:
        a, z = s.period - 1, s.period
        diff = s.now.Sum - s.before.Sum
        best = b.best_explanation(df, d, dims, a, z)
        if best and diff:
            c, v, row = best[0]
            table = b.contributions(d, df[c], a, z)
            up = row.Change > 0
            out.append(Finding("group", f"{v} ({c}) {'rose' if up else 'fell' if row.Change < 0 else 'did not change'} {'' if not row.Change else 'by ' + compact(abs(row.Change))} and stands out most".replace("  ", " "),
                               f"The total change was {signed(diff)}. {v} went from {compact(row['Before'])} to {compact(row['Now'])}. If the group had followed the rest, it would have changed by {signed(row.Change - row['Beyond the average'])}.",
                               png(viz.bridge(table, s.before.Sum, f"What changed per {c}?", name_of(a), name_of(z), high_is_good))))
        tree = b.driver_tree(d, a, z)
        if tree is not None and diff and tree.Driver[0] != "Rows":
            top = tree.loc[tree.Contribution.abs().idxmax()]
            out.append(Finding("driver", f"{top.Driver} explains most of the change: {signed(top.Contribution)}",
                               " ".join(f"{r.Driver}: {compact(r['Before'])} → {compact(r['Now'])} ({percent(r['Change %'])}), contribution {signed(r.Contribution)}." for _, r in tree.iterrows()),
                               png(viz.steps(tree.set_index("Driver").Contribution, "The change split by driver", high_is_good))))
    if roles.product or dims:
        c = roles.product or max(dims, key=lambda x: df[x].nunique())
        t = b.abc(d, df[c])
        if len(t) >= 5:
            n = (t.Class == "A").sum()
            out.append(Finding("abc", f"{n} of {len(t)} in {c} make up {t.Share[t.Class == 'A'].sum():.0%} of the amount",
                               f"The largest is {t.index[0]} with {f'{t.Share.iloc[0]:.1%}'}. " + ("The amount is spread over many, so no single group decides." if n > 0.5 * len(t) else "Follow these most closely."),
                               png(viz.pareto(t, c, 10))))
    if "customer" in d and "order" in d and d.customer.nunique() >= 20:
        r = b.rfm(d)
        g = r.groupby("Segment", observed=True).Sum.agg(["size", "sum"])
        lost = g.loc["Slipping away"] if "Slipping away" in g.index else None
        out.append(Finding("customers", f"{b.repeat_rate(d):.0%} of the customers have bought more than once",
                           (f"{viz.whole(lost['size'])} customers who used to buy often have not been back for a while. They have bought for {compact(lost['sum'])} in total." if lost is not None else "No large customer groups are slipping away."),
                           png(viz.segments(r))))
    return out


def _trend_text(periods, incomplete, s) -> str:
    whole = periods.drop(index=incomplete).Sum.dropna()
    text = f"Highest was {name_of(whole.idxmax())} ({compact(whole.max())}), lowest {name_of(whole.idxmin())} ({compact(whole.min())})." if len(whole) > 2 else ""
    return text + (f" {', '.join(name_of(p) for p in incomplete)} is not complete and is left out of the comparison." if incomplete else "")


# ---------------------------------------------------------------- export

_CSS = """body{font:16px/1.5 'Segoe UI',system-ui,sans-serif;color:#222;background:#f4f5f6;margin:0}main{max-width:960px;margin:auto;background:#fff;padding:40px 48px}
h1{font-size:28px;line-height:1.25;margin:0 0 8px}h2{font-size:20px;margin:0 0 6px}.meta{color:#5f6368;font-size:14px}.lead{font-size:18px;border-left:4px solid #008080;padding-left:14px;margin:24px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:24px 0}.kpi{border:1px solid #ddd;border-radius:6px;padding:12px 14px}.kpi b{display:block;font-size:26px}
.kpi span{color:#5f6368;font-size:13px}.good{color:#2e7d32!important}.bad{color:#b3261e!important}section{margin:36px 0;break-inside:avoid}img{max-width:100%}table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:8px;border-bottom:1px solid #ddd}@media(max-width:600px){main{padding:20px}}@media print{body{background:#fff}main{padding:0}}"""


def _actions(r: Report) -> pd.DataFrame:
    if r.actions is None or r.actions.empty:
        return pd.DataFrame()
    t = r.actions.copy()
    for c in t:
        t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:%d %b %Y}" if hasattr(v, "strftime") else str(v))
    return t[t.iloc[:, 0].str.strip() != ""]


def _meta(r: Report) -> str:
    return " · ".join(x for x in (f"To: {r.audience}" if r.audience else "", f"{r.made:%d %b %Y}") if x)


def to_html(r: Report) -> str:
    e = lambda x: escape(str(x))
    kpis = "".join(f'<div class="kpi"><span>{e(l)}</span><b>{e(v)}</b><span class="{t}">{e(c)}</span></div>' for l, v, c, t in r.figures)
    parts = "".join(f"<section><h2>{e(f.title)}</h2><p>{e(f.text)}</p>" + (f'<img alt="{e(f.title)}" src="data:image/png;base64,{base64.b64encode(f.image).decode()}">' if f.image else "") + "</section>" for f in r.findings)
    t = _actions(r)
    actions = "" if t.empty else "<section><h2>Actions</h2><table><tr>" + "".join(f"<th>{e(c)}</th>" for c in t) + "</tr>" + "".join("<tr>" + "".join(f"<td>{e(v)}</td>" for v in row) + "</tr>" for row in t.to_numpy()) + "</table></section>"
    notes = "<section><h2>About the numbers</h2><ul>" + "".join(f"<li>{e(n)}</li>" for n in r.notes) + "</ul></section>" if r.notes else ""
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(r.title)}</title><style>{_CSS}</style></head><body><main>'
            f'<h1>{e(r.title)}</h1><div class="meta">{e(_meta(r))}</div>' + (f"<p>{e(r.purpose)}</p>" if r.purpose else "") + f'<p class="lead">{e(r.headline)}</p><div class="kpis">{kpis}</div>{parts}{actions}{notes}</main></body></html>')


def to_pptx(r: Report) -> bytes:
    """One slide for the summary, one per finding, one for actions, one about the numbers."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR
    from pptx.util import Emu, Inches, Pt
    ink, grey, teal = RGBColor(0x22, 0x22, 0x22), RGBColor(0x5F, 0x63, 0x68), RGBColor(0, 0x80, 0x80)
    colors = {GOOD: RGBColor(0x2E, 0x7D, 0x32), BAD: RGBColor(0xB3, 0x26, 0x1E), PLAIN: grey}
    p = Presentation()
    p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)
    left, wide = Inches(0.7), Inches(11.93)

    def write(frame, text, size, color=ink, bold=False, first=True):
        par = frame.paragraphs[0] if first else frame.add_paragraph()
        run = par.add_run()
        run.text, run.font.size, run.font.bold, run.font.color.rgb, run.font.name = text, Pt(size), bold, color, "Segoe UI"
        return par

    def box(slide, x, y, w, h, *lines, anchor=None):
        frame = slide.shapes.add_textbox(x, y, w, h).text_frame
        frame.word_wrap = True
        if anchor:
            frame.vertical_anchor = anchor
        for i, line in enumerate(lines):
            write(frame, *line, first=i == 0)

    def page(title):        # a real title placeholder, so outline view and screen readers find it
        slide = p.slides.add_slide(p.slide_layouts[5])
        t = slide.shapes.title
        t.left, t.top, t.width, t.height = left, Inches(0.4), wide, Inches(1.1)
        t.text_frame.word_wrap, t.text_frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        write(t.text_frame, title, 26 if len(title) < 90 else 22, bold=True).alignment = 1
        return slide

    s = page(r.title)
    box(s, left, Inches(1.45), wide, Inches(0.8), (_meta(r), 14, grey), *([(r.purpose, 14, ink)] if r.purpose else []))
    box(s, left, Inches(2.4), wide, Inches(1.1), (r.headline, 22, teal, True), anchor=MSO_ANCHOR.MIDDLE)
    for i, (label, value, compare, t) in enumerate(r.figures[:6]):
        box(s, left + Inches(4.0) * (i % 3), Inches(3.8) + Inches(1.65) * (i // 3), Inches(3.8), Inches(1.5), (label, 14, grey), (value, 30, ink, True), (compare, 13, colors[t]))
    for f in r.findings:
        s = page(f.title)
        box(s, left, Inches(1.5), wide, Inches(0.95), (f.text, 16, ink))
        if f.image:
            pic = s.shapes.add_picture(io.BytesIO(f.image), left, Inches(2.5))
            scale = min(wide / pic.width, Inches(4.7) / pic.height)
            pic.width, pic.height = Emu(int(pic.width * scale)), Emu(int(pic.height * scale))
            pic.left = Emu(int((p.slide_width - pic.width) / 2))
            pic._element.nvPicPr.cNvPr.set("descr", f"{f.title}. {f.text}")
    t = _actions(r)
    if not t.empty:
        for start in range(0, len(t), 9):
            part = t.iloc[start:start + 9]
            s = page("Actions" if not start else "Actions (cont.)")
            grid = s.shapes.add_table(len(part) + 1, t.shape[1], left, Inches(1.7), wide, Inches(0.5) * (len(part) + 1)).table
            for j, c in enumerate(t):
                for i, v in enumerate([c, *part[c]]):
                    write(grid.cell(i, j).text_frame, str(v), 14, RGBColor(255, 255, 255) if not i else ink, not i)
                grid.cell(0, j).fill.solid()
                grid.cell(0, j).fill.fore_color.rgb = teal
    if r.notes:
        s = page("About the numbers")
        box(s, left, Inches(1.7), wide, Inches(5), *[(f"• {n}", 16, ink) for n in r.notes[:12]])
    out = io.BytesIO()
    p.save(out)
    return out.getvalue()
