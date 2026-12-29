"""PART XI: how did it go, what moved it, what matters most, who buys, what goes together."""
from types import SimpleNamespace

import pandas as pd
import streamlit as st

from src import business as b
from src import report as rp
from src import time_profile as tp
from src import viz_business as viz
from src import viz_style as ft
from src.glossary import tip
from src.ui import facts
from src.ui.lazy_tabs import lazy_tabs
from src.viz_time import compact, signed

FREQ = {"Uke": "Week", "Måned": "Month", "Kvartal": "Quarter", "År": "Year"}
_cache = st.cache_data(show_spinner=False, max_entries=12)


@st.cache_data(show_spinner="Finner hva kolonnene betyr …", max_entries=12)
def _roles(df):
    o = b.options(df)
    return o, b.suggest_roles(df, o)


@st.cache_data(show_spinner="Regner …", max_entries=6)
def _prepared(df, roles):
    note = b.to_flow(df, roles.date, roles.amount)[1] if roles.date and roles.amount else ""
    return b.prepare(df, roles), note


@_cache
def _budget(df, date, budget):
    return pd.DataFrame({"t": facts.parsed(df[date]), "v": b.to_flow(df, date, budget)[0]}).dropna()


_explain, _contributions, _abc = _cache(b.best_explanation), _cache(b.contributions), _cache(b.abc)
_rfm, _cohorts, _pairs = _cache(b.rfm), _cache(b.cohorts), _cache(b.pairs)


def show(fig):
    st.pyplot(fig)
    ft.close_all()


def setup(df, dataset: str):
    """Roles, period and calculated key figures, shared by the analysis and the report. None when there is nothing to analyse."""
    o, found = _roles(df)
    if st.session_state.get("biz_dataset") != dataset:          # the columns are new, so old choices are dropped
        for k in [k for k in st.session_state if str(k).startswith("biz_") and k != "biz_tab"]:
            del st.session_state[k]
        st.session_state["biz_dataset"] = dataset
    with st.expander("Hva kolonnene betyr" + ("" if found.date else " – fant ingen dato"), expanded=False):
        st.caption("Foreslått ut fra verdiene. Rett det som er feil, så regnes alt på nytt.")
        cols = st.columns(6)

        def pick(i, label, role, options, none):
            options = [None, *dict.fromkeys(x for x in options)]
            default = getattr(found, role)
            return cols[i].selectbox(label, options, index=options.index(default) if default in options else 0, format_func=lambda c: none if c is None else str(c), key=f"biz_{role}", help=tip(f"biz_{role}"))
        roles = b.Roles(pick(0, "Dato", "date", o["date"], "Ingen"), pick(1, "Beløp", "amount", o["number"], "Tell rader"), pick(2, "Antall enheter", "quantity", o["number"], "Ingen"),
                        pick(3, "Kunde", "customer", o["name"], "Ingen"), pick(4, "Kjøp eller ordre", "order", o["name"], "Én per kunde og dag"), pick(5, "Produkt", "product", o["name"], "Ingen"))
        c1, c2 = st.columns([1, 2])
        high = c1.toggle("Høyere beløp er bra", value=not b.is_cost(roles.amount), key="biz_high", help=tip("biz_high"))
        name = c2.text_input("Hva beløpet heter i tekst og figurer", str(roles.amount or "Antall rader"), key=f"biz_name_{roles.amount}", help="Brukes i overskrifter og rapporten.")
    if roles.date:
        df = facts.leave_out_unreported(df, roles.date, "biz_unreported")
    d, note = _prepared(df, roles)
    if note:
        st.info(note)
    x = SimpleNamespace(df=df, d=d, roles=roles, name=name, high=high, note=note, dims=b.dimensions(df, roles), status=None, periods=None, incomplete=[], freq=None, budget=None, budget_name=None)
    if d.empty:
        st.warning("Ingen rader har både dato og beløp.")
        return None
    if roles.date:
        c1, c2 = st.columns(2)
        names, best = list(FREQ), b.frequency(d.t)
        label = c1.selectbox("Periode", names, index=list(FREQ.values()).index(best) if best in FREQ.values() else 0, key="biz_freq", help=tip("biz_freq"))
        x.freq = FREQ[label]
        x.periods, x.incomplete = b.by_period(d, x.freq)
        whole = [p for p in x.periods.index[::-1] if p not in x.incomplete and pd.notna(x.periods.Sum[p])]
        if whole:
            at = c2.selectbox("Se på", whole, format_func=rp.name_of, key=f"biz_at_{x.freq}", help=tip("biz_at"))
            x.status = b.status(x.periods, x.incomplete, at)
            found_budget = facts.budget_columns(df)
            if found_budget and found_budget["actual"] == roles.amount and found_budget["date"] == roles.date:
                v = _budget(df, roles.date, found_budget["budget"])
                x.budget, x.budget_name = float(v.v[b.slice_period(v, at)].sum()), found_budget["budget"]
        else:
            st.info("Dataene dekker ingen hel periode av denne lengden. Velg en kortere periode.")
    return x


def cards(figures: list, high: bool):
    for col, (label, value, compare, tone) in zip(st.columns(len(figures)), figures):
        col.metric(label, value, compare or None, delta_color="off" if tone == rp.PLAIN else "normal" if (tone == rp.GOOD) == compare.startswith("+") else "inverse", delta_arrow="off", help=tip(f"kpi_{label}") if f"kpi_{label}" in _KPI else tip("kpi_beløp"))


_KPI = {"kpi_Avvik mot budsjett", "kpi_Hittil i år", "kpi_Kunder", "kpi_Kjøp", "kpi_Beløp per kjøp", "kpi_Antall enheter"}


def render(df, dataset: str):
    st.header("Forretningsanalyse")
    x = setup(df, dataset)
    if x is None:
        return
    tabs = lazy_tabs("biz_tab", {"1️⃣ Status": ("bz1_",), "2️⃣ Hva flyttet tallet": ("bz2_",), "3️⃣ Hva betyr mest": ("bz3_",), "4️⃣ Kunder": ("bz4_",),
                                 "5️⃣ Kjøpes sammen": ("bz5_",), "6️⃣ Trakt": ("bz6_",)}, dataset)
    for tab, draw in zip(tabs, (_status, _moved, _matters, _customers, _together, _funnel)):
        if tab.open:
            with tab:
                draw(x)


def _status(x):
    if x.status is None:
        st.info("Velg en datokolonne med minst én hel periode for å se utviklingen.")
        return
    st.subheader(rp.headline(x.name, x.status), help="Laget av tallene under. Endres når du velger en annen periode.")
    cards(rp.key_figures(x.name, x.status, x.high, x.budget), x.high)
    if x.budget is not None:
        st.caption(f"Budsjett er kolonnen {x.budget_name}. Avvik = faktisk − budsjett, så et positivt avvik betyr mer enn budsjettert.")
    options = [c for c in x.periods if x.periods[c].notna().any()]
    c = st.selectbox("Vis utviklingen for", options, format_func=lambda c: x.name if c == "Sum" else c, key="bz1_column", help="Alle nøkkeltallene kan følges over tid.")
    show(viz.trend(x.periods, x.incomplete, x.status.period, x.name if c == "Sum" else c, c))
    with st.expander("Tallene bak"):
        st.dataframe(x.periods.rename(columns={"Sum": x.name}).rename(index=rp.name_of).iloc[::-1], width="stretch")


def _moved(x):
    if x.status is None or (x.status.before is None and x.status.last_year is None):
        st.info("Trenger minst to hele perioder å sammenligne.")
        return
    s = x.status
    kinds = ([f"Perioden før"] if s.before is not None else []) + (["Samme periode i fjor"] if s.last_year is not None else [])
    against = st.radio("Sammenlign med", kinds, horizontal=True, key="bz2_against", help=tip("bz2_against"))
    a = s.period - 1 if against == kinds[0] and s.before is not None else pd.Period(s.period.start_time - pd.DateOffset(years=1) + pd.Timedelta(days=3 if x.freq == "Week" else 0), freq=s.period.freq)
    diff = x.periods.Sum[s.period] - x.periods.Sum[a]
    st.markdown(f"**{x.name} endret seg med {signed(diff)}** fra {rp.name_of(a)} til {rp.name_of(s.period)}.")
    if x.dims:
        best = _explain(x.df, x.d, x.dims, a, s.period)
        if best:
            st.caption("Skiller seg mest fra resten: " + "; ".join(f"**{v}** ({c}) {signed(r.Endring)}" for c, v, r in best[:4]) + ". Tallene overlapper, siden samme rad er med i flere kolonner.")
        order = [c for c, *_ in best] + [c for c in x.dims if c not in [b_[0] for b_ in best]]
        c = st.selectbox("Del endringen på", order, key="bz2_dim", help=tip("bz2_dim"))
        t = _contributions(x.d, x.df[c], a, s.period)
        show(viz.bridge(t, x.periods.Sum[a], f"Endring per {c}", rp.name_of(a), rp.name_of(s.period), x.high))
        with st.expander("Tallene bak"):
            st.dataframe(t, width="stretch", column_config={"Utover snittet": st.column_config.NumberColumn(help="Endring ut over det gruppen ville hatt om den fulgte resten.")})
    c1, c2 = st.columns(2)
    tree = b.driver_tree(x.d, a, s.period)
    with c1:
        st.markdown("**Drivere**", help=tip("Drivertre"))
        if tree is None:
            st.caption("Kan ikke deles på drivere: en av dem er null, negativ eller mangler verdier.")
        else:
            show(viz.steps(tree.set_index("Driver").Bidrag, " × ".join(tree.Driver), x.high))
            st.dataframe(tree, hide_index=True, width="stretch", column_config={"Endring %": st.column_config.NumberColumn(format="percent")})
    with c2:
        st.markdown("**Pris, volum og miks**", help=tip("Pris, volum og miks"))
        pvm = b.price_volume_mix(x.d, a, s.period)
        if pvm is None:
            st.caption("Krever beløp, antall enheter og produkt. Velg dem under «Hva kolonnene betyr».")
        else:
            show(viz.steps(pvm, "Pris, volum og miks", x.high))
            st.caption("Volum: flere eller færre enheter. Miks: mer av det dyre eller det billige. Pris: beløp per enhet for samme produkt.")


def _matters(x):
    options = ([x.roles.product] if x.roles.product else []) + ([x.roles.customer] if x.roles.customer else []) + [c for c in x.dims if c not in (x.roles.product, x.roles.customer)][::-1]
    if not options:
        st.info("Fant ingen kolonne som deler beløpet i grupper.")
        return
    c = st.selectbox("Rangér", options, key="bz3_by", help=tip("bz3_by"))
    t = _abc(x.d, x.df[c])
    if t.empty:
        st.info("Ingen grupper har et positivt beløp.")
        return
    top = t[t.Klasse == "A"]
    st.markdown(f"**{len(top)} av {len(t)} står for {top.Andel.sum():.0%} av beløpet.**")
    show(viz.pareto(t, c))
    lost = x.d.amount.sum() - t.Sum.sum()
    st.caption("Hele perioden i filen." + (f" Grupper med negativ sum ({compact(lost)}) er holdt utenfor." if lost < -0.5 else ""))
    with st.expander("Alle grupper"):
        st.dataframe(t, width="stretch", column_config={k: st.column_config.NumberColumn(format="percent") for k in ("Andel", "Løpende andel")})


def _customers(x):
    if not x.roles.customer or not x.roles.date:
        st.info("Velg dato og en kolonne som identifiserer kunden under «Hva kolonnene betyr».")
        return
    r = _rfm(x.d)
    if len(r) < 5:
        st.info("For få kunder til å dele inn i segmenter.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Kunder", f"{len(r):,}".replace(",", " "), help="Kunder med minst ett kjøp i filen.")
    c2.metric("Gjenkjøpsrate", f"{b.repeat_rate(x.d):.1%}", help=tip("Gjenkjøpsrate"))
    c3.metric("Median beløp per kunde", compact(r.Sum.median()), help="Halvparten av kundene har kjøpt for mindre enn dette.")
    show(viz.segments(r))
    with st.expander("Hva segmentene betyr, og hvem som er i dem"):
        st.markdown("\n".join(f"- **{k}:** {v}" for k, v in b.SEGMENTS.items()))
        st.caption("Poengene 1–5 er femdeler av kundene: R = nylig, F = ofte, M = mye.")
        seg = st.selectbox("Segment", sorted(r.Segment.unique(), key=list(b.SEGMENTS).index), key="bz4_segment", help="Vis kundene i segmentet, størst beløp først.")
        rows = r[r.Segment == seg]
        st.dataframe(rows.head(1000), width="stretch")
        st.download_button("Last ned segmentet", rows.to_csv(sep=";", decimal=",").encode("utf-8-sig"), f"{seg}.csv", key="btn_biz_segment")
    label = st.radio("Startgrupper per", ["Måned", "Kvartal"], horizontal=True, key="bz4_cohort", help=tip("Kohort"))
    share, size = _cohorts(x.d, FREQ[label])
    if share.shape[1] < 2:
        st.caption("For kort periode til å se hvem som kommer tilbake.")
    else:
        show(viz.cohort_map(share, size))
        st.caption("De første gruppene inneholder også kunder som handlet før filen starter.")


def _together(x):
    if "order" not in x.d or not x.roles.product:
        st.info("Trenger et produkt og enten ordrenummer eller kunde. Velg dem under «Hva kolonnene betyr».")
        return
    n = int(x.d.dropna(subset=["order"]).order.nunique())
    least = st.slider("Minste antall kjøp sammen", 2, 200, max(5, min(200, n // 1000)), key="bz5_least", help=tip("bz5_least"))
    t = _pairs(x.d, least)
    if t.empty:
        st.info("Ingen par er kjøpt sammen så ofte. Senk grensen, eller velg en grovere produktkolonne.")
        return
    top = t.iloc[0]
    if top.Lift > 1.1:
        st.markdown(f"**{top['Kjøper']}** og **{top['Kjøper også']}** kjøpes sammen {top.Lift:.1f} ganger så ofte som tilfeldig.".replace(".", ",", 1))
    else:
        st.markdown("**Ingen par kjøpes tydelig oftere sammen enn tilfeldig.**")
    pct = st.column_config.NumberColumn
    st.dataframe(t.head(500), hide_index=True, width="stretch", column_config={"Andel av alle kjøp": pct(format="percent", help=tip("Støtte")), "Andel som tar begge": pct(format="percent", help=tip("Konfidens")), "Lift": pct(format="%.2f", help=tip("Lift"))})
    if not x.roles.order:
        st.caption("Uten ordrenummer regnes alt en kunde kjøper samme dag som ett kjøp.")


def _funnel(x):
    names = [c for c in x.df.columns if x.df[c].nunique() >= 2]
    steps = [c for c in names if 2 <= x.df[c].nunique() <= 60 and not pd.api.types.is_float_dtype(x.df[c])]
    cases = [c for c in names if x.df[c].nunique() > 60 and not pd.api.types.is_float_dtype(x.df[c]) and not pd.api.types.is_datetime64_any_dtype(x.df[c]) and x.df[c].nunique() < len(x.df)]
    if not steps or not cases:
        st.info("Trenger en kolonne med steg (side, status, fase) og en ID som går igjen på flere rader (økt, sak, kunde).")
        return
    # The step column is the one that takes several values within the same case
    c1, c2 = st.columns(2)
    case = c1.selectbox("Sak eller økt", cases, index=0, key="bz6_case", help=tip("bz6_case"))
    varies = lambda c: (x.df.iloc[:20_000].groupby(case)[c].nunique() > 1).mean()
    step = c2.selectbox("Steg", sorted(steps, key=varies, reverse=True), key="bz6_step", help=tip("bz6_step"))
    order = x.df.sort_values(x.roles.date, kind="stable") if x.roles.date else x.df
    chosen = st.multiselect("Rekkefølge", list(x.df[step].dropna().unique()), default=b.suggest_steps(order[case], order[step]), key=f"bz6_order_{case}_{step}", help=tip("bz6_order"))
    if len(chosen) < 2:
        st.info("Velg minst to steg.")
        return
    t = b.funnel(x.df[case], x.df[step], chosen)
    worst = t.iloc[1:]["Av forrige steg"].idxmin() if t["Av forrige steg"].notna().any() else None
    if worst is not None:
        st.markdown(f"**Størst frafall er mellom {t.Steg[worst - 1]} og {t.Steg[worst]}: {1 - t['Av forrige steg'][worst]:.0%} faller fra.**")
    show(viz.funnel(t))
    st.caption("Et steg teller bare de som også har vært innom alle stegene før.")
