"""A/B testing: plan a test, check that it can be trusted, read the result, follow it over time and split it in segments."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import ab_test as ab
from src import infer
from src import stats_tests as t
from src import viz_stats as viz
from src import viz_style as ft
from src.glossary import tip
from src.ui.cache import cache_data
from src.ui.interpret_box import explain
from src.ui.lazy_tabs import lazy_tabs

PLAN, RESULT, TIME, PARTS, TYPED = "1 · Plan the test", "2 · Result", "3 · Over time", "4 · Segments", "5 · Type the numbers"
LOOK = {ab.WIN: st.success, ab.SMALL: st.info, ab.LOSS: st.warning, ab.SAME: st.info, ab.OPEN: st.info, ab.BROKEN: st.warning}


def _show(fig) -> None:
    st.pyplot(fig)
    ft.close_all()


def _level(box, key: str) -> float:
    return box.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key=key, help=tip("stat_t_level"))


@cache_data(show_spinner="Reading the test …", max_entries=4)
def _table(df, group, unit, metrics: tuple, extra: tuple):
    made = [ab.Metric(*m) for m in metrics]
    return (ab.per_row(df, group, made, list(extra)), 0) if unit is None else ab.per_unit(df, group, unit, made, list(extra))


def _setup(df) -> dict | None:
    """The choices that all the tabs about this file share."""
    groups = ab.group_columns(df)
    if not groups:
        return None
    with st.expander("🧪 The test in this file", expanded=True):
        a, b, c = st.columns(3)
        group = a.selectbox("Who saw what?", groups, key="ab_group", help=tip("ab_group"))
        names = sorted(df[group].dropna().unique(), key=str)
        guess, known = ab.likely_control(names)
        control = b.selectbox("Control group", names, index=names.index(guess), key=f"ab_control_{group}", help=tip("ab_control"))
        if not known:
            st.caption("The names do not say which version is in use today. Check the control group: with the wrong one, better and worse change places.")
        able = ab.metric_columns(df, group)
        if not able:
            st.info("The file has no column to measure: it needs one with two values, or a number.")
            return None
        able = sorted(able, key=lambda x: ab.yes_no(df[x]) is None)
        main = c.selectbox("What decides?", able, key=f"ab_main_{group}", help=tip("ab_main"))
        kind, hit, under = ab.YES_NO if ab.yes_no(df[main]) is not None else ab.AMOUNT, ab.yes_no(df[main]), None
        if kind == ab.YES_NO:
            values = sorted(df[main].dropna().unique(), key=str)
            hit = a.selectbox("Counts as yes", values, index=values.index(hit), key=f"ab_hit_{main}", help=tip("stat_share_hit"))
        else:
            under = a.selectbox("Divide by (optional)", [None, *[x for x in able if x != main and ab.yes_no(df[x]) is None]], format_func=lambda x: "Nothing" if x is None else str(x), key=f"ab_under_{main}", help=tip("ab_under"))
            kind = ab.RATIO if under is not None else kind
        repeated = [x for x in df.columns if x not in (group, main) and not pd.api.types.is_float_dtype(df[x]) and 20 <= df[x].nunique() < 0.95 * df[x].notna().sum()]
        unit = b.selectbox("One person has several rows? Choose the ID", [None, *repeated], format_func=lambda x: "One row per person" if x is None else str(x), key=f"ab_unit_{group}", help=tip("ab_unit"))
        others = c.multiselect("Also follow", [x for x in able if x not in (main, under)], key=f"ab_others_{main}", max_selections=8, help=tip("ab_others"))
        lower = a.multiselect("Lower is better for", [main, *others], key=f"ab_lower_{main}", help=tip("ab_lower"))
        matters = b.number_input("Smallest change that matters (%)", 0.1, 500.0, 5.0, step=0.5, key="ab_matters", help=tip("ab_matters")) / 100
        level = _level(c, "ab_level")
        with st.popover("More options"):
            share = st.slider("Planned share in the control group (%)", 5, 95, round(100 / len(names)), key=f"ab_share_{group}", help=tip("ab_share")) / 100
            earlier = [x for x in df.columns if x not in (group, main, under, *others) and pd.api.types.is_numeric_dtype(df[x]) and df[x].nunique() > 2]
            before = st.selectbox("A number from before the test (optional)", [None, *earlier], format_func=lambda x: "None" if x is None else str(x), key=f"ab_before_{main}", help=tip("ab_before"))
            cap = 0.99 if st.checkbox("Cut off the 1% largest amounts", key="ab_cap", help=tip("ab_cap")) else None
    metrics = [(str(main) if under is None else f"{main} / {under}", kind, main, hit, under, ab.DOWN if main in lower else ab.UP)]
    metrics += [(str(x), ab.YES_NO if ab.yes_no(df[x]) is not None else ab.AMOUNT, x, ab.yes_no(df[x]), None, ab.DOWN if x in lower else ab.UP) for x in others]
    dates = infer.date_columns(df)
    used = {group, unit, main, under, *others}
    parts = [x for x in df.columns if x not in used and x not in dates and (2 <= df[x].nunique() <= 12 or pd.api.types.is_numeric_dtype(df[x]) and df[x].nunique() > 12 and not infer.is_identifier(df[x], df))]
    parts = sorted(parts, key=lambda x: pd.api.types.is_numeric_dtype(df[x]))[:15]  # numbers last: they are more often a result of the test
    extra = tuple(dict.fromkeys([*parts, *dates, *([before] if before is not None else [])]))
    d, mixed = _table(df, group, unit, tuple(metrics), extra)
    if (d._group == control).sum() < 10 or d._group.nunique() < 2:
        st.info("Needs at least 10 people in the control group and in one variant.")
        return None
    return {"d": d, "mixed": mixed, "unit": unit, "control": control, "metrics": [ab.Metric(*m) for m in metrics], "matters": matters, "level": level, "share": share, "before": before, "cap": cap, "parts": parts,
            "dates": dates, "variants": sorted((g for g in d._group.unique() if g != control), key=str), "basis": str((group, control, metrics, unit, matters, level, share, before, cap))}


def _split(s: dict) -> tuple:
    size = s["d"]._group.value_counts()
    planned = {g: s["share"] if g == s["control"] else (1 - s["share"]) / len(s["variants"]) for g in size.index}
    status, _, text = ab.split_check({g: int(size[g]) for g in [s["control"], *s["variants"]]}, planned)
    return ("The groups have the planned sizes", status, text)


def _checks(s: dict, found: list, similar: pd.DataFrame) -> list:
    out = [_split(s)]
    if s["unit"] is not None:
        out.append(("Nobody saw more than one version", ab.WATCH if s["mixed"] else ab.OK, f"{s['mixed']:,} people were in more than one group and are left out." if s["mixed"] else "Everyone was in one group only."))
    bad = similar[similar.Status != ab.OK] if len(similar) else similar
    if len(similar):
        out.append(("The groups were alike from the start", ab.WATCH if len(bad) else ab.OK, f"They differ in {', '.join(bad.Column.unique()[:4])}. If these were known before the test, the groups were hardly made at random." if len(bad)
                    else f"No clear difference in the {similar.Column.nunique()} columns checked."))
    out += [(f"{e.metric.name}, {c[0][0].lower()}{c[0][1:]}", c[1], c[2]) for e in found if e.metric is found[0].metric for c in e.checks if not c[0].startswith("Independent")]
    return out


def _cards(e: ab.Effect) -> None:
    a, b, c, d, f = st.columns(5)
    a.metric(e.control[:24], ab.show(e.mean0, e.share), help=f"{e.n0:,} in the control group.")
    b.metric(e.variant[:24], ab.show(e.mean1, e.share), f"{e.rel:+.1%}" if e.rel is not None else None, delta_color="normal" if e.metric.better == ab.UP else "inverse", help=f"{e.n1:,} in this group. The change is relative to the control.")
    c.metric("p-value", t.show_p(e.p_adj), help=tip("p-value") + " Adjusted when several variants are compared.")
    d.metric("Chance of being better", f"{e.better:.1%}" if 0.001 < e.better < 0.999 else "> 99.9%" if e.better > 0.5 else "< 0.1%", help=tip("ab_chance"))
    f.metric("Risk if you choose it", ab.show(e.risk, e.share), help=tip("ab_risk"))
    rel = f", or {e.rel_low:+.1%} to {e.rel_high:+.1%} relative to the control" if e.rel_low is not None else ""
    st.caption(f"The true change is between {ab.show(e.low, e.share, True)} and {ab.show(e.high, e.share, True)}{rel} ({e.level:.0%} confidence). "
               f"A test of this size shows changes from about {ab.show(e.visible, e.share, True).lstrip('+')} in 8 of 10 cases." + (f" The earlier measurement removed {e.saved:.0%} of the noise." if e.saved is not None else ""))


def _result(s: dict) -> None:
    before = {0: s["before"]} if s["before"] is not None else None
    found = ab.effects(s["d"], s["metrics"], s["control"], s["level"], before, s["cap"])
    steady = st.multiselect("Compare the groups on what was known before the test", s["parts"], default=[x for x in s["parts"] if not pd.api.types.is_numeric_dtype(s["d"][x])][:6], key="ab_r_balance", help=tip("ab_balance"))
    similar = ab.balance(s["d"], steady, s["control"])
    checks = _checks(s, found, similar)
    trusted = all(c[1] != ab.BAD for c in checks)
    first = [e for e in found if e.metric is found[0].metric]
    for e in first:
        word, why = ab.verdict(e, s["matters"], trusted)
        LOOK[word](f"**{e.variant} against {e.control}: {word}.** {why}")
        _cards(e)
    poor = [c for c in checks if c[1] != ab.OK]
    with st.expander("✅ The test can be trusted" if not poor else f"⚠️ {len(poor)} of {len(checks)} checks to look at", expanded=bool(poor)):
        st.dataframe(pd.DataFrame(checks, columns=["Check", "Status", "Meaning"]), hide_index=True, width="stretch", column_config={"Meaning": st.column_config.TextColumn(width="large")})
        if len(similar):
            st.dataframe(similar, hide_index=True, width="stretch", column_config={"Difference (SD)": st.column_config.NumberColumn(format="%+.2f"), "p": st.column_config.NumberColumn(format="%.3f")})
    main = found[0].metric
    _show(viz.interval_chart(pd.DataFrame([{"Group": e.variant, "Mean": e.diff, "From": e.low, "To": e.high} for e in first]), f"Change in {main.name} against {first[0].control}", s["level"], f"Change in {main.name}", 0.0, main.kind == ab.YES_NO, "No change"))
    if len(found) > len(first):
        st.markdown("#### The other measures", help=tip("ab_others"))
        rows = [{"Measure": e.metric.name, "Variant": e.variant, "Control": ab.show(e.mean0, e.share), "Value": ab.show(e.mean1, e.share), "Change": ab.show(e.diff, e.share, True), "Relative": f"{e.rel:+.1%}" if e.rel is not None else "–", "p": t.show_p(e.p_adj),
                 "Result": "Can be chance" if not e.found else "Better" if (e.diff > 0) == (e.metric.better == ab.UP) else "⚠️ Worse"} for e in found[len(first):]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if harm := [r for r in rows if r["Result"].startswith("⚠️")]:
            st.warning(f"{', '.join(sorted({r['Measure'] for r in harm}))} got worse. Weigh this against the gain before you choose the variant.")
    st.caption("The change is caused by the variant only when chance decided who got which version. If people chose themselves, or the groups come from different places or periods, it is just a difference.")
    explain("ab", *ab.facts(found, s["matters"], checks))


def _time(s: dict) -> None:
    if not s["dates"]:
        st.info("Needs a column with dates.")
        return
    a, b = st.columns(2)
    day = a.selectbox("Date", s["dates"], key="ab_t_date", help=tip("ab_date"))
    variant = b.selectbox("Variant", s["variants"], key="ab_t_variant", help=tip("ab_variant"))
    m = s["metrics"][0]
    when = infer.parse_dates(s["d"][day]) if not pd.api.types.is_datetime64_any_dtype(s["d"][day]) else s["d"][day]
    looks = ab.over_time(s["d"], 0, m, when, variant, s["control"], s["matters"], s["level"])
    stop, days = ab.early_stop(looks), len(looks)
    k = 100 if m.kind == ab.YES_NO else 1
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.fill_between(looks.Day, k * looks["Safe low"], k * looks["Safe high"], color=ft.TEAL, alpha=0.13, label="Holds with daily looks")
    ax.fill_between(looks.Day, k * looks.Low, k * looks.High, color=ft.TEAL, alpha=0.3, label="Holds for one look at the end")
    ax.plot(looks.Day, k * looks.Change, color=ft.TEAL, lw=2)
    ax.axhline(0, color=ft.INK, lw=1, ls="--")
    reach = np.nanmax(np.abs(k * looks[["Low", "High"]].iloc[max(1, days // 5):].to_numpy()))
    if np.isfinite(reach) and reach > 0:
        ax.set_ylim(-1.8 * reach, 1.8 * reach)
    ax.legend(fontsize=8.5)
    ft.style_axes(ax, f"The change so far, day by day: {variant} against {s['control']}", f"{m.name}, all people up to and including each day", ylabel="Change" + (" (percentage points)" if k == 100 else ""), grid_axis="y")
    fig.autofmt_xdate()
    _show(fig)
    turns = f" and changed its mind {stop['flips']} times" if stop["flips"] > 1 else ""
    if stop["safe"] is not None:
        st.success(f"The change was certain from {stop['safe']:%d %b %Y}, also when you had looked every day. You could have stopped then.")
    elif stop["plain"] is not None:
        st.warning(f"The ordinary interval left out 0 on {stop['plain']:%d %b %Y}{turns}, but the one that allows daily looks never did. Stopping early on this would have been a gamble.")
    else:
        st.info("Neither interval left out 0 on any day.")
    st.caption(f"With {days} looks, an ordinary test shows a finding in {ab.looks_risk(days, s['level']):.0%} of the tests where nothing is there, not {1 - s['level']:.0%}. Decide the size before you start, or use the wide band.")
    slope, p = ab.fades(looks)
    if p < 0.05:
        shrinks = slope * looks.Change.iloc[-1] < 0
        st.warning(f"The daily change {'shrinks' if shrinks else 'grows'} over the period (p {t.show_p(p)}). " + ("It may be the news that works, and the effect can disappear." if shrinks else "People may need time to get used to it, so the final effect can be larger."))
    if days < 14:
        st.caption(f"The test covers {days} days. Two whole weeks or more even out the difference between weekdays and weekends.")


def _segments(s: dict) -> None:
    if not s["parts"]:
        st.info("Needs another column to split by, such as region, device or age.")
        return
    a, b = st.columns(2)
    by = a.selectbox("Split by", s["parts"], key="ab_s_by", help=tip("ab_by"))
    variant = b.selectbox("Variant", s["variants"], key="ab_s_variant", help=tip("ab_variant"))
    m = s["metrics"][0]
    parts, p = ab.segments(s["d"], 0, m, by, variant, s["control"], s["level"])
    if p < 0.05:
        st.warning(f"**The change is not the same in every segment** (p {t.show_p(p)}). Look at who gains and who loses before you give everyone the same version.")
    else:
        st.info(f"**No sign that the change depends on {by}** (p {t.show_p(p)}). Differences between the segments below can be chance, so use the result for everyone.")
    yes = m.kind == ab.YES_NO
    _show(viz.interval_chart(parts.rename(columns={"Segment": "Group", "Change": "Mean"})[["Group", "Mean", "From", "To"]], f"Change in {m.name} per {by}", s["level"], f"Change in {m.name}", 0.0, yes, "No change"))
    shown = parts.assign(**{c: parts[c].map(lambda v: ab.show(v, yes)) for c in ("Control", "Variant")}, **{c: parts[c].map(lambda v: ab.show(v, yes, True)) for c in ("Change", "From", "To")}, p=parts.p.map(t.show_p))
    st.dataframe(shown, hide_index=True, width="stretch")
    st.caption("The p-values are adjusted for the number of segments. A segment found by searching is an idea for the next test, not a result.")


def _plan(s: dict | None) -> None:
    m = s["metrics"][0] if s else None
    a, b, c = st.columns(3)
    kind = a.radio("What do you measure?", ["A share, such as how many buy", "An amount, such as sales per person"], index=1 if m and m.kind != ab.YES_NO else 0, key="ab_p_kind", help=tip("ab_p_kind"))
    share = kind.startswith("A share")
    base, sd = (0.1, None) if share else (100.0, 50.0)
    if m and share == (m.kind == ab.YES_NO):
        v = s["d"]["m0"][s["d"]._group == s["control"]].dropna()
        base, sd = float(v.mean()), None if share else float(v.std())
        st.caption(f"Filled in from {m.name} in the control group.")
    if share:
        base = b.number_input("Share today (%)", 0.01, 99.0, float(np.clip(round(100 * base, 2), 0.01, 99.0)), key="ab_p_share", help=tip("ab_p_base")) / 100
    else:
        base = b.number_input("Average today", value=float(f"{base:.4g}"), format="%.6g", key="ab_p_mean", help=tip("ab_p_base"))
        sd = c.number_input("Standard deviation", min_value=0.0, value=float(f"{sd:.4g}"), format="%.6g", key="ab_p_sd", help=tip("Standard deviation"))
    change = b.number_input("Smallest change that matters (%)", 0.1, 500.0, 10.0, step=0.5, key="ab_p_change", help=tip("ab_matters")) / 100
    variants = a.slider("Variants besides the control", 1, 5, 1, key="ab_p_variants", help=tip("ab_p_variants"))
    level = _level(b, "ab_p_level")
    power = c.slider("Statistical power (%)", 50, 99, 80, key="ab_p_power", help=tip("Statistical power")) / 100
    per_day = c.number_input("New people per day", 1, 10_000_000, 500, key="ab_p_day", help=tip("ab_p_day"))
    n = ab.rows_needed(base, change * abs(base), sd, level, power, variants)
    days = ab.days_needed(n["total"], per_day)
    x, y, z = st.columns(3)
    x.metric("People per group", f"{n['control']:,}", help=f"If the change is {change:.1%}, the test finds it in {power:.0%} of cases.")
    y.metric("People in all", f"{n['total']:,}", help="The control and all the variants.")
    z.metric("Days", f"{days:,}", help="Rounded up to whole weeks, so that every weekday counts equally.")
    if days > 60:
        st.warning("That is a long test. Look for a larger change, measure something that happens more often, or use a number from before the test to remove noise.")
    span = np.unique(np.linspace(1, max(14, 2 * days), 80).round())
    each = span * per_day / (variants + 1)
    keep = each >= 20
    if keep.sum() > 3:
        seen = 100 * ab.visible_change(base, each[keep], each[keep], sd, level, power, variants) / max(abs(base), 1e-12)
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.plot(span[keep], seen, color=ft.TEAL, lw=2)
        ax.axhline(100 * change, color=ft.INK, lw=1, ls="--")
        ax.axvline(days, color=ft.INK, lw=1, ls="--")
        ax.set_ylim(0, min(seen.max(), 500 * change) * 1.05)
        ft.style_axes(ax, "A longer test shows smaller changes", f"The smallest change that is found in {power:.0%} of cases · dashed: your plan", xlabel="Days", ylabel="Change (%)", grid_axis="both")
        fig.tight_layout()
        _show(fig)
    st.caption("Before you start: write down what decides, the size and the length. Let chance decide who gets which version, and give the same person the same version every time.")


def _typed() -> None:
    a, b = st.columns(2)
    n0 = a.number_input("People in the control group", 10, 1_000_000_000, 5000, key="ab_n_n0", help=tip("ab_n_people"))
    k0 = a.number_input("Said yes in the control group", 0, 1_000_000_000, 500, key="ab_n_k0", help=tip("ab_n_yes"))
    n1 = b.number_input("People in the variant", 10, 1_000_000_000, 5000, key="ab_n_n1", help=tip("ab_n_people"))
    k1 = b.number_input("Said yes in the variant", 0, 1_000_000_000, 560, key="ab_n_k1", help=tip("ab_n_yes"))
    matters = a.number_input("Smallest change that matters (%)", 0.1, 500.0, 5.0, step=0.5, key="ab_n_matters", help=tip("ab_matters")) / 100
    level = _level(b, "ab_n_level")
    even = a.checkbox("The groups should be equally large", True, key="ab_n_even", help=tip("ab_n_even"))
    e = ab.typed("Share that said yes", (k0, n0), (k1, n1), level=level)
    checks = [("The groups have the planned sizes", *ab.split_check({"Control": n0, "Variant": n1})[::2])] if even else []
    word, why = ab.verdict(e, matters, all(c[1] != ab.BAD for c in checks))
    LOOK[word](f"**{word}.** {why}")
    if word == ab.BROKEN:
        st.caption(checks[0][2])
    _cards(e)
    _show(viz.interval_chart(e_rows(e), "Change against the control", level, "Change", 0.0, True, "No change"))


def e_rows(e: ab.Effect) -> pd.DataFrame:
    return pd.DataFrame([{"Group": e.variant, "Mean": e.diff, "From": e.low, "To": e.high}])


def render(df, dataset: str) -> None:
    above = st.container()
    tabs = lazy_tabs("ab_tab", {PLAN: ("ab_p_",), RESULT: ("ab_r_",), TIME: ("ab_t_",), PARTS: ("ab_s_",), TYPED: ("ab_n_",)}, dataset)
    with above:
        s = None if tabs[4].open else _setup(df)
    for tab, draw in zip(tabs, (_plan, _result, _time, _segments, lambda _: _typed())):
        if tab.open:
            with tab:
                if s is None and draw in (_result, _time, _segments):
                    st.info("This needs a column that says which version each person got, with 2 to 6 values and at least 10 rows of each. You can plan a test, or type the numbers yourself, without one.")
                    continue
                try:
                    draw(s)
                except ValueError as e:
                    st.info(str(e))
