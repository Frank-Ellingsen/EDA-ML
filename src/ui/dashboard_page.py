"""Dashboard: key figures and charts that build themselves from the open file, with filters that apply to everything."""
import os
import re

import pandas as pd
import streamlit as st

from src import business as biz
from src import dashboard as db
from src import viz_dashboard as viz
from src.glossary import tip
from src.registry import ROOT
from src.ui import facts
from src.ui.cache import cache_data
from src.ui.interpret_box import explain

PLOT = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}
NEEDS_BY, NEEDS_HOW = {db.GROUPS, db.BOX, db.GRID, db.VARIANCE}, {db.TREND, db.GROUPS, db.GRID}
CLICKED = {db.GROUPS, db.VARIANCE}


@cache_data(show_spinner="Reading the dates …", max_entries=4)
def _dated(df):
    return db.dated(df)


@cache_data(show_spinner="Reading the table for the dashboard …", max_entries=4)
def _read(df, pair):
    r = db.roles(df, pair)
    return r, *db.ready(df, r)


def _home() -> str:
    return os.environ.get("EDA_ML_HOME") or str(ROOT / "mlops")


def _state(df, table, r, how) -> dict:
    """The layout and the filters for this table. A saved layout for the same columns is used."""
    kept = st.session_state.setdefault("dash", {})
    if table not in kept or kept[table]["columns"] != list(df.columns):
        saved = db.load(_home(), db.signature(df), r, how)
        kept[table] = {"columns": list(df.columns), "filters": {}, "turn": 0, "next": 0, "saved": saved is not None, "period": None,
                       **(saved or {"cards": db.suggest(r, how), "figures": db.first_figures(r, how), "filter_by": r["groups"][:3]})}
        for c in kept[table]["cards"]:
            _number(kept[table], c)
    return kept[table]


def _number(s: dict, card: dict) -> dict:
    card["id"] = s["next"] = s["next"] + 1
    return card


# ---- Clicks, before the page is drawn ---------------------------------------
def _set(target: dict, name, key: str) -> None:
    target[name] = st.session_state[key]


def _click(s: dict, key: str, by) -> None:
    """A click on a bar filters the whole page. A click on the same bar takes the filter away."""
    points = (st.session_state.get(key) or {}).get("selection", {}).get("points", [])
    names = [p["customdata"][0] for p in points if p.get("customdata")]
    names = [n for n in names if n != db.OTHER]
    if not names:
        return
    s["filters"][by] = [] if s["filters"].get(by) == names else names
    if by not in s["filter_by"]:
        s["filter_by"].append(by)
    s["turn"] += 1               # new keys: the controls show the new filter, and the chart forgets the click


def _clear(s: dict) -> None:
    s["filters"], s["period"] = {}, None
    s["turn"] += 1


def _add(s: dict, r, how, key: str) -> None:
    s["cards"].append(_number(s, db.card(st.session_state[key], r, how)))


def _remove(s: dict, card: dict) -> None:
    s["cards"].remove(card)


def _move(s: dict, card: dict, step: int) -> None:
    i = s["cards"].index(card)
    j = min(max(i + step, 0), len(s["cards"]) - 1)
    s["cards"][i], s["cards"][j] = s["cards"][j], s["cards"][i]


def _save(s: dict, sign: str) -> None:
    db.save(_home(), sign, {"cards": [{k: v for k, v in c.items() if k != "id"} for c in s["cards"]], "figures": s["figures"], "filter_by": s["filter_by"]})
    s["saved"] = True


def _start_over(table, sign: str) -> None:
    db.forget(_home(), sign)
    st.session_state["dash"].pop(table, None)


def plain(text: str) -> str:
    """Names of columns can hold signs that mean something in Markdown."""
    return re.sub(r"([\\`*_\[\]$~:#<>|])", r"\\\1", text)


# ---- The page ---------------------------------------------------------------
def render(df, table, name: str) -> None:
    if df.empty:
        st.info("The table has no rows.")
        return
    df = _dated(df)
    if (pair := facts.budget_columns(df)) is not None:
        df = facts.leave_out_unreported(df, pair["date"], "dash_unreported")
    r, d, how, notes = _read(df, pair)
    if not r["measures"]:
        st.info("The dashboard needs a column with numbers that measure something, such as an amount or a temperature.")
        return
    s, sign = _state(df, table, r, how), db.signature(df)
    now, chosen = _filters(d, r, s)
    for n in notes:
        st.caption(f"ℹ️ {n}")
    if now.empty:
        st.warning("No rows pass the filters. Take one away.")
        return
    freq = biz.frequency(d._t.dropna()) if r["date"] is not None and d._t.notna().any() else None
    figures = _figures(now, r, how, s, freq)
    figs, titles = [], []
    for i in range(0, len(s["cards"]), 2):
        for place, card in zip(st.columns(2), s["cards"][i:i + 2]):
            with place.container(border=True):
                if made := _card(d, now, r, how, s, card, freq):
                    figs.append(made[0])
                    titles.append(made[1])
    _tools(df, r, how, s, table, sign, name, chosen, figures, figs)
    explain("dash", db.facts(figures, titles, chosen), True)


def _filters(d, r, s) -> tuple:
    """One row above everything it applies to."""
    turn, shown = s["turn"], [c for c in s["filter_by"] if c in r["groups"]]
    n = max(2, min(4, len(shown) + (r["date"] is not None)))
    places = st.columns([1.5, *[1] * (n - 1)] if r["date"] is not None else n)
    i = 0
    if r["date"] is not None and d._t.notna().any():
        low, high = d._t.min().date(), d._t.max().date()
        key = f"dash_period_{turn}"
        got = places[0].date_input("Period", s["period"] or (low, high), min_value=low, max_value=high, key=key, help=tip("dash_period"))
        s["period"] = tuple(got) if isinstance(got, (tuple, list)) and len(got) == 2 else s["period"]
        i = 1
    for c in shown:
        names = d[c].map(db.text).astype(str).value_counts().index.tolist()
        key = f"dash_f_{turn}_{c}"
        s["filters"][c] = places[i % len(places)].multiselect(str(c), names, default=[x for x in s["filters"].get(c, []) if x in names], key=key, placeholder="All", help=tip("dash_filter"))
        i += 1
    now = db.narrow(d, s["filters"], s["period"])
    used = [f"{c}: {', '.join(v)}" for c, v in s["filters"].items() if v and c in shown]
    if s["period"] and r["date"] is not None and s["period"] != (d._t.min().date(), d._t.max().date()):
        used.insert(0, f"{s['period'][0]:%d %b %Y} to {s['period'][1]:%d %b %Y}")
    text = f"{len(now):,} of {len(d):,} rows" + (f" · {' · '.join(used)}" if used else "")
    a, b = st.columns([5, 1], vertical_alignment="center")
    a.caption(text)
    if used:
        b.button("Clear filters", key="btn_dash_clear", on_click=_clear, args=(s,), width="stretch", help=tip("btn_dash_clear"))
    return now, text


def _figures(now, r, how, s, freq) -> list:
    out = [db.figure(now, r, how, f, freq) for f in s["figures"]]
    for i in range(0, len(out), 5):
        for place, f in zip(st.columns(min(5, max(3, len(out)))), out[i:i + 5]):
            with place.container(border=True, height="stretch"):
                plain = f["of"] and not f["note"]            # a sum or an average: the column says more than the word "Sum"
                st.metric(f["of"] if plain else f["kind"], f["value"], help=tip("dash_figure"))
                if about := f["kind"] if plain else " · ".join(x for x in (f["of"], f["note"]) if x):
                    st.caption(about)
    return out


def _made(d, now, r, how, s, card, freq) -> tuple:
    """(figure, its title, the table behind it)"""
    kind, c, by, way = card["kind"], card["measure"], card["by"], card["how"]
    share = db.is_share(d[c]) and way not in (db.SUM, db.COUNT)
    name = f"{'' if way == db.SUM else 'number of ' if way == db.COUNT else way.lower() + ' '}{c}"
    if kind in CLICKED:        # its own filter only marks the bars, so that another one can be clicked
        now = db.narrow(d, s["filters"], s["period"], leave_out=by)
    if kind == db.TREND:
        t, part = db.over_time(now, c, way, freq)
        return *viz.trend(t, part, name[0].upper() + name[1:], share), t.rename(name).rename_axis("Period").reset_index().astype({"Period": str})
    if kind == db.GROUPS:
        t = db.by_group(now, c, by, way)
        return *viz.groups(t, name, str(by), s["filters"].get(by, []), share, way in (db.SUM, db.COUNT)), t
    if kind == db.SPREAD:
        t = db.bins(now, c)
        return *viz.spread(t, str(c), float(now[c].median()), db.is_share(d[c]) and d[c].nunique() > 2), t
    if kind == db.BOX:
        return *viz.boxes(now, c, by, db.is_share(d[c])), now.groupby(now[by].map(db.text).astype(str))[c].describe().reset_index()
    if kind == db.RELATION:
        other = card["other"] if card["other"] in r["measures"] and card["other"] != c else next(m for m in r["measures"] if m != c)
        return *viz.relation(now, other, c), now[[other, c]].describe().reset_index()
    if kind == db.CORRELATION:
        t = db.correlations(now, r["measures"])
        return *viz.correlation(t), t.rename_axis("Measure").reset_index()
    if kind == db.GRID:
        other = card["other"] if card["other"] in r["groups"] and card["other"] != by else next(g for g in r["groups"] if g != by)
        t = db.grid(now, c, by, other, way)
        return *viz.grid(t, name, str(by), str(other), share), t.rename_axis(str(by)).reset_index()
    if kind == db.BUDGET:
        a, b = r["budget"]["actual"], r["budget"]["budget"]
        real, plan = (db.over_time(now, x, db.SUM, freq)[0] for x in (a, b))
        return *viz.budget(real, plan, (str(a), str(b))), pd.DataFrame({"Period": plan.index.astype(str), str(b): plan.to_numpy(), str(a): real.reindex(plan.index).to_numpy()})
    t = db.variance(now, r, by)
    return *viz.variance(t, str(by), s["filters"].get(by, [])), t


def _card(d, now, r, how, s, card, freq):
    n, kind = card["id"], card["kind"]
    a, b = st.columns([5, 1])
    with b.popover("", icon=":material/tune:", help=tip("dash_change")):
        _settings(r, s, card)
    try:
        fig, title, t = _made(d, now, r, how, s, card, freq)
    except db.Nothing as e:
        a.markdown(f"**{kind}**", help=tip(f"dash_{kind}"))
        st.info(str(e))
        return None
    a.markdown(f"**{plain(title)}**", help=tip(f"dash_{kind}"))
    a.caption(plain(fig.layout.meta["subtitle"]))
    if kind in CLICKED:
        key = f"dash_plot_{n}_{s['turn']}"
        st.plotly_chart(fig, theme=None, key=key, config=PLOT, on_select=lambda: _click(s, key, card["by"]), selection_mode="points")
    else:
        st.plotly_chart(fig, theme=None, key=f"dash_plot_{n}", config=PLOT)
    with st.expander("The numbers"):
        st.dataframe(t, hide_index=True, width="stretch")
    return fig, title


def _settings(r, s, card) -> None:
    n = card["id"]

    def choose(label, name, options, help_):
        key = f"dash_c_{name}_{n}"
        at = options.index(card[name]) if card[name] in options else 0
        st.selectbox(label, options, index=at, key=key, on_change=_set, args=(card, name, key), help=tip(help_))
        card[name] = options[at] if card[name] not in options else card[name]
    choose("Chart", "kind", db.possible(r), "dash_kind")
    kind = card["kind"]
    if kind not in (db.CORRELATION, db.BUDGET, db.VARIANCE):
        choose("Measure", "measure", r["measures"], "dash_measure")
    if kind in NEEDS_HOW:
        choose("Combined as", "how", db.WAYS, "dash_how")
    if kind in NEEDS_BY:
        choose("Per", "by", r["groups"], "dash_by")
    if kind == db.GRID:
        choose("And per", "other", [g for g in r["groups"] if g != card["by"]], "dash_other")
    if kind == db.RELATION:
        choose("Against", "other", [m for m in r["measures"] if m != card["measure"]], "dash_other")
    a, b, c = st.columns(3)
    a.button("", icon=":material/arrow_upward:", key=f"btn_dash_up_{n}", on_click=_move, args=(s, card, -1), help=tip("btn_dash_up"))
    b.button("", icon=":material/arrow_downward:", key=f"btn_dash_down_{n}", on_click=_move, args=(s, card, 1), help=tip("btn_dash_down"))
    c.button("", icon=":material/delete:", key=f"btn_dash_remove_{n}", on_click=_remove, args=(s, card), help=tip("btn_dash_remove"))


def _tools(df, r, how, s, table, sign, name, chosen, figures, figs) -> None:
    with st.expander("Change the dashboard", icon=":material/dashboard_customize:"):
        a, b = st.columns(2)
        can = db.figure_names(r, how)
        label = lambda f: "Rows" if f[0] == db.COUNT else "Variance against budget" if f[0] == "Variance" else f"{ {'Unusual': 'Unusual rows in', 'Change': 'Change in'}.get(f[0], f[0] + ' of') } {f[1]}"
        a.multiselect("Key figures", can, default=[f for f in s["figures"] if f in can], format_func=label, key="dash_figures", on_change=_set, args=(s, "figures", "dash_figures"), help=tip("dash_figures"))
        key = f"dash_filter_by_{s['turn']}"
        b.multiselect("Filters", r["groups"], default=[c for c in s["filter_by"] if c in r["groups"]], format_func=str, key=key, on_change=_set, args=(s, "filter_by", key), help=tip("dash_filter_by"))
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        a.selectbox("Add a chart", db.possible(r), key="dash_new", help=tip("dash_kind"))
        full = len(s["cards"]) >= db.MOST_CARDS
        b.button("Add", icon=":material/add:", key="btn_dash_add", on_click=_add, args=(s, r, how, "dash_new"), disabled=full, width="stretch", help=tip("btn_dash_add"))
        if full:
            st.caption(f"The dashboard holds {db.MOST_CARDS} charts. Remove one to add another.")
    a, b, c = st.columns(3)
    a.button("Save the layout", icon=":material/save:", key="btn_dash_save", on_click=_save, args=(s, sign), width="stretch", help=tip("btn_dash_save"))
    b.button("Start over", icon=":material/restart_alt:", key="btn_dash_reset", on_click=_start_over, args=(table, sign), width="stretch", help=tip("btn_dash_reset"))
    c.download_button("Download as HTML", lambda: viz.to_html(f"Dashboard: {name}", chosen, figures, figs).encode("utf-8"), file_name=f"dashboard_{os.path.splitext(name)[0]}.html", mime="text/html", key="btn_dl_dash", on_click="ignore", width="stretch", help=tip("btn_dl_dash"))
    if s["saved"]:
        st.caption("A layout is saved for files with these columns.")
