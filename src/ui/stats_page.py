"""PART IX: from describing a column to testing a question and fitting a line."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

from src import infer, model_checks
from src import stats_tests as t
from src import viz_stats as viz
from src import viz_style as ft
from src.glossary import tip
from src.ui import facts
from src.ui.lazy_tabs import lazy_tabs

ONE, PAIR, TWO, MANY, SHARE, SHARES, LINK = (
    "Er snittet ulikt et bestemt tall?", "Er to målinger på samme rad ulike?", "Har to grupper ulikt snitt?", "Har flere grupper ulikt snitt?",
    "Er en andel ulik et bestemt tall?", "Har to grupper ulik andel?", "Henger to kategorier sammen?")
METHOD = {ONE: "t-test, ett utvalg", PAIR: "Paret t-test", TWO: "Welchs t-test", MANY: "Welchs variansanalyse (ANOVA)", SHARE: "z-test for andel",
          SHARES: "z-test for to andeler", LINK: "Kjikvadrattest"}
FEW = 30


def _num(v, share=False, sign=False) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:{'+' if sign else ''}.1%}" if share else f"{v:{'+' if sign else ''},.4g}" if abs(v) < 1e4 else f"{v:{'+' if sign else ''},.0f}"


def _span(low, high, share=False) -> str:
    if not np.isfinite(low):
        return f"under {_num(high, share)}"
    if not np.isfinite(high):
        return f"over {_num(low, share)}"
    return f"{_num(low, share)} til {_num(high, share)}"


def _numbers(df) -> list:
    return [c for c in facts.measures(df) if df[c].nunique() > 1]


def _groups(df) -> list:
    """Columns that split the rows in a few groups, the fewest groups first."""
    return sorted((c for c in df.columns if 2 <= df[c].nunique() <= FEW and df[c].nunique() < len(df) / 2), key=lambda c: df[c].nunique())


def _show(fig):
    st.pyplot(fig)
    ft.close_all()


def _checks(rows: list):
    bad = [r for r in rows if r[1] != t.OK]
    with st.expander("✅ Forutsetningene ser greie ut" if not bad else f"⚠️ {len(bad)} av {len(rows)} forutsetninger bør ses på", expanded=bool(bad)):
        st.dataframe(pd.DataFrame(rows, columns=["Forutsetning", "Status", "Betyr"]), hide_index=True, width="stretch")


# ---------------------------------------------------------------- describe

def _describe(df, nums, cats):
    options = nums + [c for c in df.columns if c not in nums and 1 < df[c].nunique() <= 1000]
    if not options:
        st.info("Alle kolonnene har samme verdi i hver rad, eller bare ulike tekster. Det er ikke noe å beskrive.")
        return
    col = st.selectbox("Kolonne", options, key="stat_d_col", help=tip("stat_d_col"))
    if col not in nums:
        table = t.frequency(df[col])
        a, b, c = st.columns(3)
        a.metric("Ulike verdier", f"{len(table):,}", help=tip("Unike verdier"))
        b.metric("Vanligste verdi (typetall)", str(table.Verdi[0])[:30], help=tip("Typetall"))
        c.metric("Andel av radene", f"{table.Andel[0]:.1%}", help="Hvor stor del av radene som har den vanligste verdien.")
        left, right = st.columns([2, 3])
        left.dataframe(table.style.format({"Antall": "{:,}", "Andel": "{:.1%}", "Kumulativ": "{:.1%}"}), hide_index=True, width="stretch")
        with right:
            _show(ft.ranked_barh(table.set_index("Verdi").Antall, title=f"{table.Verdi[0]} er vanligst", subtitle="Rader per verdi", fmt="{:,.0f}"))
        return
    s = df[col]
    d = t.describe(s)
    st.markdown("**Midten**", help="Tre mål på hva som er en typisk verdi.")
    a, b, c, e = st.columns(4)
    a.metric("Snitt", _num(d["mean"]), help=tip("Snitt"))
    b.metric("Median", _num(d["median"]), help=tip("Median"))
    c.metric("Typetall", _num(d["mode"]) + (f" (+{d['modes'] - 1})" if d["mode"] is not None and d["modes"] > 1 else ""), help=tip("Typetall"))
    e.metric("Skjevhet", f"{d['skew']:+.2f}", help=tip("Skjevhet"))
    st.markdown("**Spredningen**", help="Hvor ulike verdiene er.")
    a, b, c, e, f = st.columns(5)
    a.metric("Standardavvik", _num(d["sd"]), help=tip("Standardavvik"))
    b.metric("Varians", _num(d["var"]), help=tip("Varians"))
    c.metric("Kvartilbredde", _num(d["iqr"]), help=tip("Kvartilbredde"))
    e.metric("Variasjonsbredde", _num(d["range"]), help=tip("Variasjonsbredde"))
    f.metric("Variasjonskoeffisient", f"{d['cv']:.0%}" if d["cv"] is not None else "–", help=tip("Variasjonskoeffisient"))
    if d["sd"] and abs(d["mean"] - d["median"]) > 0.2 * d["sd"]:
        st.info(f"Snittet ({_num(d['mean'])}) og medianen ({_num(d['median'])}) er ulike fordi tallene er skjeve. Medianen beskriver en typisk rad best.")
    st.caption(f"{d['n']:,} rader med verdi, {d['missing']:,} uten. {d['outliers']:,} uteliggere etter boksplottregelen.")
    bins = st.slider("Antall intervaller", 5, 60, int(np.clip(np.sqrt(d["n"]), 8, 30)), key="stat_d_bins", help=tip("stat_d_bins"))
    left, right = st.columns([3, 2])
    with left:
        _show(viz.spread_chart(s, d, bins))
    right.dataframe(t.frequency(s, bins).style.format({"Antall": "{:,}", "Andel": "{:.1%}", "Kumulativ": "{:.1%}"}), hide_index=True, width="stretch", height=380)
    groups = [None, *[c for c in cats if c != col]]
    by = st.selectbox("Sammenlign grupper", groups, format_func=lambda c: "Ingen" if c is None else str(c), key="stat_d_by", help=tip("stat_d_by"))
    if by:
        g = df[[by, col]].dropna().groupby(by, observed=True)[col]
        table = pd.DataFrame({"Rader": g.size(), "Snitt": g.mean(), "Median": g.median(), "Standardavvik": g.std(), "Min": g.min(), "Maks": g.max()})
        left, right = st.columns([3, 2])
        with left:
            _show(ft.grouped_distribution(df, by, col))
        right.dataframe(table.sort_values("Median", ascending=False).style.format({c: "{:,.4g}" for c in table} | {"Rader": "{:,}"}), width="stretch")


# ---------------------------------------------------------------- probability

def _probability(df, nums):
    col = st.selectbox("Kolonne", nums, key="stat_n_col", help=tip("stat_n_col"))
    s, fit = df[col], t.normal_fit(df[col])
    if fit["fits"]:
        st.success(f"Normalkurven passer: den bommer med høyst {100 * fit['gap']:.0f} prosentpoeng når du leser av en sannsynlighet.")
    else:
        st.warning(f"Normalkurven passer dårlig: den kan bomme med {100 * fit['gap']:.0f} prosentpoeng. Bruk andelen talt opp i dataene.")
    st.markdown("**Hvor sannsynlig er en verdi i et intervall?**", help=tip("Normalfordeling"))
    a, b, c, d = st.columns(4)
    low = a.number_input("Fra", value=None, key=f"stat_n_low_{col}", placeholder="ingen nedre grense", help="La feltet stå tomt for alt under øvre grense.")
    high = b.number_input("Til", value=float(f"{fit['mean'] + fit['sd']:.4g}"), key=f"stat_n_high_{col}", help="La feltet stå tomt for alt over nedre grense.")
    if low is not None and high is not None and low > high:
        st.warning("Fra må være mindre enn Til.")
        return
    curve, seen = t.share_between(s, low, high)
    c.metric("Etter normalkurven", f"{curve:.1%}", help=tip("Normalfordeling"))
    d.metric("Talt i dataene", f"{seen:.1%}", help="Andelen av radene som faktisk ligger i intervallet.")
    _show(viz.normal_chart(s, fit, low, high))
    left, right = st.columns(2)
    with left:
        st.markdown("**68–95–99,7-regelen**", help=tip("68-95-99,7-regelen"))
        st.dataframe(fit["rule"].style.format({"Fra": "{:,.4g}", "Til": "{:,.4g}", "Normalfordeling": "{:.1%}", "Dine data": "{:.1%}"}), hide_index=True, width="stretch")
    with right:
        st.markdown("**Fra andel til verdi, og fra verdi til z**", help=tip("z-verdi"))
        x, y = st.columns(2)
        share = x.slider("Andel av radene under (%)", 1, 99, 95, key="stat_n_share", help=tip("stat_n_share")) / 100
        x.metric("Grense etter kurven", _num(fit["mean"] + norm.ppf(share) * fit["sd"]), help="Verdien normalkurven sier at så mange rader ligger under.")
        x.metric("Grense i dataene", _num(float(s.quantile(share))), help="Verdien så mange av dine rader faktisk ligger under.")
        value = y.number_input("Verdi", value=float(f"{s.max():.6g}"), key=f"stat_n_value_{col}", help="Se hvor uvanlig én verdi er.")
        y.metric("z-verdi", f"{(value - fit['mean']) / fit['sd']:+.2f}", help=tip("z-verdi"))
        y.metric("Andel rader over", f"{(s.dropna() > value).mean():.2%}", help="Talt i dataene.")


# ---------------------------------------------------------------- central limit theorem

def _samples(df, nums):
    st.caption("Appen trekker 2 000 tilfeldige utvalg fra kolonnen og regner ut snittet av hvert. Dra i antallet og se hva som skjer med spredningen.")
    a, b = st.columns(2)
    col = a.selectbox("Kolonne", nums, key="stat_c_col", help=tip("stat_c_col"))
    size = b.select_slider("Rader i hvert utvalg", [2, 5, 10, 20, 30, 50, 100, 200, 500, 1000], 30, key="stat_c_size", help=tip("stat_c_size"))
    s = df[col]
    means = t.sample_means(s, size)
    _show(viz.means_chart(s, means, size))
    a, b, c = st.columns(3)
    se = float(s.std(ddof=0) / np.sqrt(size))
    a.metric("Standardfeil", _num(se), help=tip("Standardfeil"))
    b.metric("Skjevhet i radene", f"{s.skew():+.2f}", help=tip("Skjevhet"))
    c.metric("Skjevhet i snittene", f"{pd.Series(means).skew():+.2f}", help="Nær 0 betyr at snittene er symmetriske, selv om radene ikke er det.")
    if abs(pd.Series(means).skew()) > 0.3:
        st.warning("Snittene er fortsatt skjeve. Så skjeve tall trenger større utvalg før t-tester og konfidensintervaller holder det de lover.")
    else:
        st.success("Snittene er omtrent normalfordelt, så konfidensintervaller og t-tester fungerer med så mange rader.")
    st.caption("Fire ganger så mange rader halverer standardfeilen.")


# ---------------------------------------------------------------- tests

def _share_column(df, box, key):
    """A column and the value that counts as a hit."""
    options = [c for c in facts.class_targets(df) if df[c].nunique() <= FEW] or _groups(df)
    if not options:
        return None, None
    col = box[0].selectbox("Kolonne med svaret", options, key=f"stat_{key}_col", help=tip("stat_share_col"))
    values = list(df[col].dropna().value_counts().index)
    # A 0/1 column asks about 1; otherwise about the rarer of two values, which is usually the event
    start = values.index(max(values)) if set(values) <= {0, 1} else (1 if len(values) == 2 else 0)
    return col, box[1].selectbox("Som teller som treff", values, index=start, key=f"stat_{key}_hit_{col}", help=tip("stat_share_hit"))


def _two_groups(df, box, key, options):
    by = box[0].selectbox("Grupper etter", options, key=f"stat_{key}_by", help=tip("stat_t_by"))
    names = list(df[by].dropna().value_counts().index)
    a = box[1].selectbox("Gruppe A", names, key=f"stat_{key}_a_{by}", help=tip("stat_t_a"))
    b = box[2].selectbox("Gruppe B", [n for n in names if n != a], key=f"stat_{key}_b_{by}", help=tip("stat_t_b"))
    return by, a, b


def _tests(df, nums, cats):
    a, b, c = st.columns([3, 2, 2])
    ask = a.selectbox("Hva vil du vite?", list(METHOD), index=2 if nums and cats else 0, key="stat_t_ask", help=tip("stat_t_ask"))
    level = b.select_slider("Konfidensnivå", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key="stat_t_level", help=tip("stat_t_level"))
    tail = "two"
    if ask not in (MANY, LINK):
        tail = t.TAILS[c.selectbox("Alternativ hypotese", list(t.TAILS), key="stat_t_tail", help=tip("stat_t_tail"))]
    st.caption(f"Metode: **{METHOD[ask]}**. Velg spørsmål, retning og nivå før du ser på svaret. Prøver du mange kolonner til noe slår ut, "
               f"vil rundt {1 - level:.0%} av testene gi funn som bare er tilfeldige.")
    if ask in (ONE, PAIR, TWO, MANY) and not nums or ask in (TWO, MANY, SHARES) and not cats:
        st.info("Datasettet mangler kolonnene dette spørsmålet trenger.")
        return
    try:
        if ask == MANY:
            _many(df, nums, cats, level)
        elif ask == LINK:
            _link(df, cats, level)
        else:
            result = _ask(df, nums, cats, ask, tail, level)
            if result:
                _answer(*result)
    except ValueError as e:
        st.info(str(e))


def _ask(df, nums, cats, ask, tail, level):
    """Reads the choices and returns (test, null hypothesis in words, axis label)."""
    if ask == ONE:
        a, b = st.columns(2)
        col = a.selectbox("Kolonne", nums, key="stat_t_num", help=tip("Numerisk"))
        null = b.number_input("Sammenlign med", value=float(f"{df[col].median():.3g}"), key=f"stat_t_null_{col}", help=tip("stat_t_null"))
        return t.mean_test(df[col], null, tail, level, f"Snitt av {col}"), f"Snittet av {col} er {_num(null)}", col
    if ask == PAIR:
        if len(nums) < 2:
            raise ValueError("Trenger to kolonner med tall.")
        found = facts.budget_columns(df)
        first, second = (found["actual"], found["budget"]) if found else t.similar_pair(df, nums)
        a, b = st.columns(2)
        x = a.selectbox("Måling A", nums, index=nums.index(first) if first in nums else 0, key="stat_t_pa", help=tip("stat_t_pa"))
        rest = [c for c in nums if c != x]
        y = b.selectbox("Måling B", rest, index=rest.index(second) if second in rest else 0, key=f"stat_t_pb_{x}", help=tip("stat_t_pb"))
        st.caption(f"Forskjellen er {x} − {y}. Positivt tall betyr at {x} er høyest. Kolonnene må måle det samme i samme enhet.")
        return t.paired_test(df[x], df[y], 0.0, tail, level), f"{x} og {y} er like i snitt", f"{x} − {y}"
    if ask == TWO:
        box = st.columns(4)
        col = box[0].selectbox("Kolonne", nums, key="stat_t_num2", help=tip("Numerisk"))
        by, a, b = _two_groups(df, box[1:], "t2", [c for c in cats if c != col])
        return t.two_means(df[col][df[by] == a], df[col][df[by] == b], (str(a), str(b)), 0.0, tail, level), f"{col} har samme snitt i {a} og {b}", col
    if ask == SHARE:
        box = st.columns(3)
        col, hit = _share_column(df, box, "s1")
        if col is None:
            raise ValueError("Trenger en kolonne med få ulike verdier.")
        null = box[2].number_input("Sammenlign med (%)", 0.1, 99.9, 50.0, key="stat_s1_null", help=tip("stat_t_null")) / 100
        v = df[col].dropna()
        return t.share_test(int((v == hit).sum()), len(v), null, tail, level), f"Andelen {col} = {hit} er {null:.1%}", f"Andel {hit}"
    box = st.columns(5)
    col, hit = _share_column(df, box, "s2")
    options = [c for c in cats if c != col]
    if col is None or not options:
        raise ValueError("Trenger to kolonner med få ulike verdier.")
    by, a, b = _two_groups(df, box[2:], "s2", options)
    d = df[[col, by]].dropna()
    va, vb = d[col][d[by] == a], d[col][d[by] == b]
    return (t.two_shares(int((va == hit).sum()), len(va), int((vb == hit).sum()), len(vb), (str(a), str(b)), tail, level),
            f"Andelen {col} = {hit} er lik i {a} og {b}", f"Andel {hit}")


def _verdict(found: bool, p: float, level: float, null: str):
    sure = f"p {t.show_p(p) if p < 0.001 else '= ' + t.show_p(p)}"
    if found:
        st.success(f"**Nullhypotesen forkastes.** «{null}» passer dårlig med dataene ({sure}, grensen er {1 - level:.2g}).")
    else:
        st.info(f"**Nullhypotesen beholdes.** Dataene gir ikke grunnlag for å avvise «{null}» ({sure}, grensen er {1 - level:.2g}). Det beviser ikke at den stemmer.")


def _answer(r: t.Test, null: str, label: str):
    _verdict(r.found, r.p, r.level, null)
    a, b, c, d = st.columns([3, 4, 2, 3])
    a.metric(r.what if len(r.what) < 28 else "Forskjell", _num(r.estimate, r.share, r.null == 0), help=f"{r.what}, regnet av {r.n}.")
    b.metric(f"{r.level:.0%} konfidensintervall", _span(r.low, r.high, r.share), help=tip("Konfidensintervall"))
    c.metric("p-verdi", t.show_p(r.p), help=tip("p-verdi"))
    d.metric(f"Effektstørrelse ({r.effect[2]})", f"{abs(r.effect[1]):.2f}", help=f"{r.effect[0]}. {tip('Effektstørrelse')}")
    if r.found and r.effect[2] == "ubetydelig":
        st.warning("Forskjellen er sikker, men svært liten. Med mange rader slår testen ut på nesten alt, så vurder om størrelsen betyr noe i praksis.")
    left, right = st.columns(2)
    with left:
        row = pd.DataFrame([{"Gruppe": r.what, "Snitt": r.estimate, "Fra": r.low, "Til": r.high}])
        _show(viz.interval_chart(row, "Nullhypotesen ligger utenfor intervallet" if r.found else "Nullhypotesen ligger i intervallet", r.level, label, r.null, r.share))
        if r.groups is not None:
            _show(viz.interval_chart(r.groups, "Hver gruppe for seg", r.level, label, share=r.share))
    with right:
        _show(viz.test_chart(r))
    with st.expander("Slik er det regnet"):
        f = lambda v: _num(v, r.share)
        st.markdown(f"- **Nullhypotese:** {null}\n- **Standardfeil:** {f(r.se)}\n- **Testverdi:** {r.name} = ({f(r.estimate)} − {f(r.null)}) / {f(r.se)} = {r.stat:.3f}\n"
                    f"- **Signifikansnivå:** {r.alpha:.2g}. Så ofte får du funn når nullhypotesen egentlig stemmer (type I-feil).")
    _checks(r.checks)
    st.caption("Intervallet og testen gjelder når radene er et tilfeldig utvalg av noe større. Har du alle radene, for eksempel hele regnskapet, er forskjellen et faktum.")


def _many(df, nums, cats, level):
    a, b = st.columns(2)
    col = a.selectbox("Kolonne", nums, key="stat_t_num3", help=tip("Numerisk"))
    options = sorted((c for c in cats if c != col), key=lambda c: df[c].nunique() < 3)
    if not options:
        raise ValueError("Trenger en kolonne som deler radene i grupper.")
    by = b.selectbox("Grupper etter", options, key="stat_t3_by", help=tip("stat_t_by"))
    r = t.many_means(df, by, col, level)
    _verdict(r["found"], r["p"], level, f"{col} har samme snitt i alle grupper av {by}")
    a, b, c, d = st.columns(4)
    a.metric("Grupper", len(r["groups"]), help="Grupper med minst 3 rader og ulike verdier." + (f" {r['left_out']} er utelatt." if r["left_out"] else ""))
    b.metric("F-verdi", f"{r['stat']:.2f}", help=tip("F-verdi"))
    c.metric("p-verdi", t.show_p(r["p"]), help=tip("p-verdi"))
    d.metric(f"Forklart av gruppen ({r['word']})", f"{r['eta']:.1%}", help=tip("Eta²"))
    _show(viz.interval_chart(r["groups"], f"{r['groups'].Gruppe[0]} har høyest snitt", level, col))
    st.markdown("**Hvilke grupper skiller seg?**", help=tip("Holm-justering"))
    st.dataframe(r["pairs"].style.format({"Forskjell": "{:+,.4g}", "p": "{:.4f}", "p justert": "{:.4f}"}), hide_index=True, width="stretch")
    if not r["found"] and r["pairs"]["Skiller seg"].any():
        st.caption("Enkeltpar kan slå ut selv om den samlede testen ikke gjør det. Stol mest på den samlede.")
    _checks(r["checks"])


def _link(df, cats, level):
    if len(cats) < 2:
        raise ValueError("Trenger to kolonner med få ulike verdier.")
    a, b = st.columns(2)
    x = a.selectbox("Kategori 1", cats, key="stat_l_a", help=tip("Kategorisk"))
    y = b.selectbox("Kategori 2", [c for c in cats if c != x], key=f"stat_l_b_{x}", help=tip("Kategorisk"))
    r = t.association(df[x], df[y], level)
    _verdict(r["found"], r["p"], level, f"{x} og {y} har ingenting med hverandre å gjøre")
    a, b, c = st.columns(3)
    a.metric("Kjikvadrat", f"{r['stat']:,.1f}", help=tip("Kjikvadrat"))
    b.metric("p-verdi", t.show_p(r["p"]), help=tip("p-verdi"))
    c.metric(f"Cramérs V ({r['word']})", f"{r['v']:.2f}", help=tip("Cramérs V"))
    left, right = st.columns([3, 2])
    with left:
        _show(viz.association_chart(r, str(x), str(y)))
    with right:
        st.markdown("**Rader per kombinasjon**", help="Talt i dataene.")
        st.dataframe(r["seen"], width="stretch")
        st.markdown("**Ventet uten sammenheng**", help="Antall rader hvis de to kolonnene ikke hadde noe med hverandre å gjøre.")
        st.dataframe(r["expected"].style.format("{:,.1f}"), width="stretch")
    _checks(r["checks"])


# ---------------------------------------------------------------- how many rows

def _plan(df, nums):
    goal = st.radio("Hva skal utvalget brukes til?", ["Anslå et snitt", "Anslå en andel", "Finne en forskjell mellom to grupper", "Finne en endring på samme rader"], horizontal=True,
                    key="stat_p_goal", help=tip("stat_p_goal"))
    a, b, c = st.columns(3)
    level = a.select_slider("Konfidensnivå", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key="stat_p_level", help=tip("stat_t_level"))
    if goal == "Anslå en andel":
        share = b.slider("Forventet andel (%)", 1, 99, 50, key="stat_p_share", help=tip("stat_p_share")) / 100
        margin = c.number_input("Tillatt feilmargin (prosentpoeng)", 0.1, 50.0, 5.0, key="stat_p_margin_s", help=tip("Feilmargin")) / 100
        size = a.number_input("Rader i hele populasjonen (valgfritt)", 1, value=None, key="stat_p_all_s", help=tip("stat_p_all"))
        n = t.rows_for_margin(margin, level, share=share, population=size)
        st.metric("Rader du trenger", f"{n:,}", help=f"Gir et {level:.0%} konfidensintervall på omtrent ± {margin:.1%}.")
        return
    if not nums:
        st.info("Datasettet har ingen tallkolonner å hente spredningen fra.")
        return
    col = b.selectbox("Hent spredningen fra", nums, key="stat_p_col", help=tip("stat_p_col"))
    d = t.describe(df[col])
    sd = c.number_input("Standardavvik", min_value=0.0, value=float(f"{d['sd']:.4g}"), format="%.6g", key=f"stat_p_sd_{col}", help=tip("Standardavvik"))
    if goal == "Anslå et snitt":
        margin = b.number_input("Tillatt feilmargin", min_value=0.0, value=float(f"{d['sd'] / 10:.2g}"), format="%.6g", key=f"stat_p_margin_{col}", help=tip("Feilmargin"))
        size = a.number_input("Rader i hele populasjonen (valgfritt)", 1, value=None, key="stat_p_all", help=tip("stat_p_all"))
        try:
            n = t.rows_for_margin(margin, level, sd=sd, population=size)
        except ValueError as e:
            st.info(str(e))
            return
        st.metric("Rader du trenger", f"{n:,}", help=f"Gir et {level:.0%} konfidensintervall på omtrent ± {_num(margin)}.")
        return
    groups = 2 if goal.startswith("Finne en forskjell") else 1
    gap = b.number_input("Minste forskjell som betyr noe", min_value=0.0, value=float(f"{d['sd'] / 2:.2g}"), format="%.6g", key=f"stat_p_gap_{col}", help=tip("stat_p_gap"))
    power = a.slider("Teststyrke (%)", 50, 99, 80, key="stat_p_power", help=tip("Teststyrke")) / 100
    if groups == 1:
        st.caption("Bruk standardavviket til endringen per rad, ikke til kolonnen.")
    try:
        n = t.rows_for_difference(gap, sd, level, power, groups)
    except ValueError as e:
        st.info(str(e))
        return
    st.metric("Rader du trenger" + (" i hver gruppe" if groups == 2 else ""), f"{n:,}",
              help=f"Er forskjellen {_num(gap)}, finner testen den i {power:.0%} av tilfellene.")
    if n <= 100_000:
        _show(viz.power_chart(gap, sd, n, level, power, groups))
    st.caption(f"To måter å ta feil på: funn uten at det er noe der (type I, {1 - level:.0%}), og å overse en forskjell som finnes (type II, {1 - power:.0%}).")


# ---------------------------------------------------------------- regression

def _regression(df, nums, cats):
    if len(nums) < 1 or len(df.columns) < 2:
        st.info("Trenger minst én tallkolonne og én kolonne til.")
        return
    a, b, c = st.columns([2, 3, 1])
    real = [c for c in df.columns if c in nums and df[c].nunique() > FEW and not infer.is_identifier(df[c], df)] or nums
    y = a.selectbox("Mål (y)", nums, index=nums.index(real[-1]), key="stat_r_y", help=tip("Målkolonne"))
    options = [c for c in nums if c != y] + [c for c in cats if c not in nums and c != y]
    strong = df[[c for c in nums if c != y]].corrwith(df[y]).abs().dropna() if len(nums) > 1 else pd.Series(dtype=float)
    strong = strong[strong < 0.9999]
    first = [strong.idxmax()] if len(strong) else options[:1]
    xs = b.multiselect("Forklaringsvariabler (x)", options, default=first, key=f"stat_r_x_{y}", help=tip("stat_r_x"))
    level = c.select_slider("Konfidensnivå", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key="stat_r_level", help=tip("stat_t_level"))
    if not xs:
        st.info("Velg minst én forklaringsvariabel." if options else "Datasettet har bare én tallkolonne og ingen kategorier. Bruk Part V for verdier over tid.")
        return
    try:
        r = t.regression(df, y, xs, level)
    except ValueError as e:
        st.info(str(e))
        return
    if r["p"] < 1 - level:
        st.success(f"Modellen forklarer {r['r2']:.0%} av variasjonen i {y} og er bedre enn å bruke snittet (p {t.show_p(r['p']) if r['p'] < 0.001 else '= ' + t.show_p(r['p'])}).")
    else:
        st.info(f"Modellen er ikke påviselig bedre enn å bruke snittet av {y} (p = {t.show_p(r['p'])}).")
    st.code(t.equation(r), language=None)
    m = st.columns(5)
    m[0].metric("R²", f"{r['r2']:.3f}", help=tip("R²"))
    if r["r"] is not None:
        m[1].metric("Korrelasjon (r)", f"{r['r']:+.3f}", help=tip("Korrelasjon"))
    else:
        m[1].metric("Justert R²", f"{r['r2_adj']:.3f}", help=tip("Justert R²"))
    m[2].metric("R² på nye rader", f"{r['r2_new']:.3f}", help=tip("R² på nye rader"))
    m[3].metric("Typisk feil", _num(r["error"]), help=tip("Regresjonens standardfeil"))
    m[4].metric("F-verdi", f"{r['f']:,.1f}", help=tip("F-verdi"))
    left, right = st.columns(2)
    with left:
        _show(viz.line_chart(r, r["X"].columns[0]) if r["r"] is not None else ft.actual_vs_predicted(r["y"], r["fit"].fittedvalues))
    with right:
        _show(ft.residual_plot(r["fit"].fittedvalues, r["fit"].resid))
    st.markdown("**Koeffisientene**", help="Hvor mye y endrer seg når x øker med én og de andre holdes like.")
    st.dataframe(r["table"].style.format({c: "{:,.4g}" for c in ("Koeffisient", "Fra", "Til", "Standardfeil")} | {"p": t.show_p}), hide_index=True, width="stretch")
    notes = [f"{r['n']:,} rader brukt" + (f", {r['left_out']:,} utelatt fordi noe mangler." if r["left_out"] else ".")]
    notes += [f"{x} måles mot «{v}»." for x, v in r["base"].items()]
    if r["dropped"]:
        notes.append(f"Fjernet fordi de kan regnes ut fra de andre: {', '.join(r['dropped'])}.")
    if r["robust"]:
        notes.append("Feilen vokser med nivået, så intervaller og p-verdier er regnet med robuste standardfeil (HC3).")
    st.caption(" ".join(notes) + " Sammenheng er ikke det samme som årsak.")

    st.markdown("**Regn ut en prognose**", help="Setter dine verdier inn i ligningen.")
    box = st.columns(min(4, len(xs)))
    values = {}
    for i, x in enumerate(xs):
        spot = box[i % len(box)]
        if x in r["base"]:
            values[x] = spot.selectbox(x, sorted(df[x].dropna().astype(str).unique()), key=f"stat_r_v_{x}", help="Velg gruppen raden tilhører.")
        else:
            values[x] = spot.number_input(x, value=float(f"{df[x].median():.6g}"), format="%.6g", key=f"stat_r_v_{x}", help="Starter på medianen.")
    p = t.predict(r, values)
    a, b, c = st.columns(3)
    a.metric(f"Prognose for {y}", _num(p["value"]), help="Snittet modellen venter for slike rader.")
    b.metric("Usikkerhet i snittet", _span(*p["mean"]), help=tip("Konfidensintervall"))
    c.metric("Intervall for én rad", _span(*p["row"]), help=tip("Prediksjonsintervall"))
    if p["outside"]:
        st.warning(f"{', '.join(p['outside'])} ligger utenfor det modellen har sett. Ingen vet om linjen fortsetter dit.")
    with st.expander("Kan du stole på modellen?"):
        checks = model_checks.regression_checks(r["X"], r["y"], r["fit"].fittedvalues, r["r2_new"], [x for x in xs if x not in r["base"]])
        left, right = st.columns([3, 2])
        left.dataframe(checks["table"], hide_index=True, width="stretch")
        if checks["fig"] is not None:
            with right:
                _show(checks["fig"])


def render(df, dataset: str):
    st.subheader("Statistikk", help="Fra å beskrive en kolonne til å teste et spørsmål og regne ut en linje.")
    nums, cats = _numbers(df), _groups(df)
    steps = {"1 · Beskriv": ("stat_d_",), "2 · Sannsynlighet": ("stat_n_",), "3 · Utvalg og snitt": ("stat_c_",),
             "4 · Intervall og test": ("stat_t", "stat_s", "stat_l_"), "5 · Hvor mange rader?": ("stat_p_",), "6 · Regresjon": ("stat_r_",)}
    describe, probability, samples, tests, plan, regression = lazy_tabs("part9_tab", steps, dataset)
    need_numbers = "Datasettet har ingen tallkolonner med ulike verdier."
    if describe.open:
        with describe:
            _describe(df, nums, cats)
    for tab, draw in ((probability, _probability), (samples, _samples)):
        if tab.open:
            with tab:
                draw(df, nums) if nums else st.info(need_numbers)
    if tests.open:
        with tests:
            _tests(df, nums, cats)
    if plan.open:
        with plan:
            _plan(df, nums)
    if regression.open:
        with regression:
            _regression(df, nums, cats)
