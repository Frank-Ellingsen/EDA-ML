"""Decide: from the open file to a recommended action, and a log of what was decided."""
from datetime import date, timedelta

import pandas as pd
import psutil
import streamlit as st

from src import assistant as ai
from src import demo
from src import decide as de
from src import decide_store as store
from src import infer, interpret, scan, story_charts
from src import viz_style as ft
from src.glossary import tip
from src.interpret import num as _n
from src.ui import facts
from src.ui.assistant_page import pick_model
from src.ui.cache import cache_data
from src.ui.interpret_box import show
from src.ui.navigation import ABOUT, go, link

COLOUR = {de.CALCULATED: "green", de.MODEL: "blue", de.TESTED: "blue", de.PATTERN: "orange"}
RULES = ("You are a critical adviser to a manager, in plain English. Use only the facts given. Never invent numbers, columns, causes or actions. "
         "Write three short paragraphs, starting with “The case for:”, “The case against:” and “Ask first:”. "
         "Under the first, say why the first action is sensible. Under the second, argue against it as strongly as the facts allow. Under the third, write two questions to answer before deciding. At most 140 words.")


@cache_data(show_spinner="Looking for what can be decided …", max_entries=8)
def _offered(df) -> list:
    return de.offered(df)


@cache_data(show_spinner="Calculating …", max_entries=32)
def _tell(df, kind: str, chosen: dict):
    return de.tell(df, kind, chosen)


@cache_data(show_spinner=False, max_entries=16)
def _changeable(df, target) -> list:
    return de.changeable(df, target)


def _pick(box, label, options, value, key, **more):
    return box.selectbox(label, options, index=options.index(value) if value in options else 0, key=key, help=tip(key.split("|")[0]), **more)


def _choices(df, kind: str, found: dict, table: str) -> dict | None:
    """What the user decides: amounts, columns and goals. None when something is missing."""
    k = lambda name: f"{name}|{table}|{kind}"
    a, b, c = st.columns(3)
    numbers = [x for x in facts.measures(df) if df[x].nunique() > 2]
    if kind == de.OUTCOME:
        two = [x for x in facts.class_targets(df) if df[x].nunique() == 2]
        target = _pick(a, "Column with the outcome", two, found.get("target"), k("dec_target"))
        values = sorted(df[target].dropna().unique(), key=str)
        hit = b.selectbox("You are looking for", values, index=values.index(found["hit"]) if target == found.get("target") else 1, key=f"{k('dec_hit')}|{target}", help=tip("dec_hit"))
        value = a.number_input("What a hit is worth", 0.0, None, 100.0, key=k("dec_value"), help=tip("dec_value"))
        cost = b.number_input("What a contact costs", 0.0, None, 10.0, key=k("dec_cost"), help=tip("dec_cost"))
        most = c.number_input("How many you have time for", 1, None, None, key=k("dec_most"), placeholder="No limit", help=tip("dec_most"))
        if (value, cost) == (100.0, 10.0):
            st.caption("⚠️ 100 and 10 are examples. Enter your own amounts: they decide where the list stops.")
        return {"target": target, "hit": hit, "value": value, "cost": cost, "most": most}
    if kind == de.NUMBER:
        target = _pick(a, "Number to influence", numbers, found.get("target"), k("dec_number"))
        able = _changeable(df, target)
        better = b.radio("Better is", ["Higher", "Lower"], horizontal=True, key=f"{k('dec_better')}|{target}", help=tip("dec_better"))
        change = st.multiselect("What can you change?", able, key=f"{k('dec_change')}|{target}", placeholder="Choose the columns you can do something about", help=tip("dec_change"))
        if not change:
            st.info("Choose the columns that you can do something about. You can change a price, but not someone's age. The app cannot see the difference." if able else f"No other column can explain {target}.")
            return None
        return {"target": target, "can_change": change, "higher_is_better": better == "Higher"}
    if kind == de.GROUPS:
        value = _pick(a, "Number", numbers, found.get("value"), k("dec_number"))
        sets = [x for x in df.columns if x != value and 3 <= df[x].nunique() <= 50 and (df[x].value_counts() >= 10).sum() >= 3]
        if not sets:
            st.info("There is no column with at least three groups of 10 rows.")
            return None
        group = _pick(b, "Groups", sets, found.get("group"), k("dec_group"))
        better = c.radio("Better is", ["Higher", "Lower"], horizontal=True, key=f"{k('dec_better')}|{value}", help=tip("dec_better"))
        return {"value": value, "group": group, "higher_is_better": better == "Higher"}
    if kind == de.THEMES:
        texts = [x for x in infer.text_columns(df) if scan._sentences(df[x].head(3000))]
        text = _pick(a, "Text", texts, found.get("text"), k("dec_text"))
        rating = _pick(b, "Rating", numbers, found.get("rating"), k("dec_rating"))
        st.caption("A high rating must mean satisfied.")
        return {"text": text, "rating": rating}
    if kind == de.BUDGET:
        units = [x for x in df.columns if x not in (found["date"], found["budget"], found["actual"]) and 2 <= df[x].nunique() <= 50 and not pd.api.types.is_float_dtype(df[x])]
        unit = _pick(a, "Share the change between", units, found["unit"], k("dec_unit"))
        protect = b.multiselect("Do not touch", sorted(df[unit].dropna().astype(str).unique()), key=f"{k('dec_protect')}|{unit}", help=tip("dec_protect"))
        cut = c.slider("Largest cut per unit (%)", 1, 100, 20, key=k("dec_cut"), help=tip("dec_cut"))
        st.caption(f"Budget is {found['budget']} and actual is {found['actual']}. Variance = actual − budget: overspend is positive.")
        return {**found, "unit": unit, "protect": tuple(protect), "most_cut": cut / 100}
    dates = infer.date_columns(df)
    when = _pick(a, "Date", dates, found.get("date"), k("dec_date"))
    value = _pick(b, "Number", numbers, found.get("value"), k("dec_number"))
    better = c.radio("Better is", ["Higher", "Lower"], horizontal=True, key=f"{k('dec_better')}|{value}", help=tip("dec_better"))
    goal = a.number_input("Your goal (optional)", value=None, key=f"{k('dec_goal')}|{value}", placeholder="No goal", help=tip("dec_goal"))
    ahead = b.slider("Periods ahead", 3, 36, 12, key=k("dec_ahead"), help=tip("dec_ahead"))
    return {"date": when, "value": value, "goal": goal, "ahead": ahead, "higher_is_better": better == "Higher"}


def _figure(fig) -> None:
    if fig is not None:
        st.pyplot(fig)
        ft.close_all()


def _actions(story, key: str) -> None:
    for i, a in enumerate(story.actions):
        with st.container(border=True):
            left, right = st.columns([6, 2], vertical_alignment="center")
            left.markdown(f"**{i + 1}. {a.name}** :{COLOUR[a.rests_on]}-badge[rests on {a.rests_on}]".replace("$", "\\$"), help=de.RESTS[a.rests_on])
            left.markdown(a.effect.replace("$", "\\$"))
            left.caption(f"**Risk:** {a.risk}")
            if a.page:
                right.button(a.page, key=f"btn_decide_{i}", on_click=go, args=(a.page,), width="stretch", help=ABOUT[a.page][1])
            if a.table is not None and len(a.table):
                with left.expander(f"See the {len(a.table):,} rows"):
                    st.dataframe(a.table.head(1000), hide_index=True, width="stretch")
                    st.download_button("Download as CSV", a.table.to_csv(index=False).encode("utf-8-sig"), "action_list.csv", "text/csv", key=f"btn_decide_csv_{i}", help=tip("btn_decide_csv"))


def _second_opinion(story, key: str) -> None:
    about = story.facts()
    with st.expander("✨ Ask the AI assistant to argue for and against"):
        st.caption("It gets the calculated results, never rows. It may explain and question the actions, but it cannot add any.")
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        model = pick_model(a, ai.models(), "dec_model", "you get the actions without a second opinion")
        kept = st.session_state.setdefault("dec_said", {})
        if b.button("✨ Argue for and against", key="btn_decide_ai", disabled=model is None, help=tip("btn_decide_ai")):
            try:
                with st.spinner(f"{model} is reading the results. It can take a minute or two on this machine."):
                    kept[key] = (about, *interpret.read("".join(ai.chat(model, RULES, about, 340)), about, False), model)
            except Exception as e:
                st.warning(f"The language model did not answer ({e}). The actions hold without it.")
        if key in kept and kept[key][0] == about:
            show(*kept[key][1:])


def _decide(story, file: str) -> None:
    st.subheader("6 · Your decision", help=tip("H: Your decision"))
    if demo.on():
        st.caption("In the full app you write down what you decide and why, and check later what came of it. The online demo does not save anything.")
        return
    with st.form("dec_form", clear_on_submit=True):
        a, b = st.columns(2)
        i = a.selectbox("Action", range(len(story.actions)), format_func=lambda n: story.actions[n].name, key="dec_action", help=tip("dec_action"))
        choice = b.radio("What do you decide?", store.CHOICES, horizontal=True, key="dec_choice", help=tip("dec_choice"))
        reason = a.text_input("Why?", key="dec_reason", placeholder="Needed for a change or a no", help=tip("dec_reason"))
        when = b.date_input("Check the result on", date.today() + timedelta(days=90), key="dec_when", help=tip("dec_when"))
        if st.form_submit_button("Save the decision", type="primary", help=tip("dec_save")):
            try:
                number = store.save(file, story, story.actions[i], choice, reason, when if choice != store.REJECTED else None)
                st.success(f"Saved as decision number {number}. It is in the log below.")
            except ValueError as e:
                st.warning(str(e))


def _log() -> None:
    d = store.log()
    if d.empty:
        return
    late = store.due()
    with st.expander(f"Decision log ({len(d)})" + (f" · {len(late)} to check" if len(late) else ""), expanded=bool(len(late))):
        shown = d[["id", "decided_at", "file", "question", "action", "rests_on", "expected", "low", "high", "choice", "reason", "follow_up", "happened", "hit", "note"]]
        st.dataframe(shown.rename(columns={"id": "No.", "decided_at": "Decided", "file": "File", "question": "Question", "action": "Action", "rests_on": "Rests on", "expected": "Expected", "low": "From", "high": "To", "choice": "Decision",
                                           "reason": "Why", "follow_up": "Check on", "happened": "What happened", "hit": "Compared", "note": "Note"}), hide_index=True, width="stretch")
        done = d[d.happened.notna() & d.hit.notna()]
        if len(done):
            st.caption(f"{(done.hit == 'As expected').sum()} of {len(done)} results were within the expected range.")
        with st.form("dec_follow", clear_on_submit=True):
            a, b, c = st.columns(3)
            order = [*late.id, *[x for x in d.id if x not in set(late.id)]] if len(late) else list(d.id)
            names = dict(zip(d.id, d.action))
            number = a.selectbox("What came of it?", order, format_func=lambda n: f"{n} · {names[n]}", key="dec_which", help=tip("dec_which"))
            value = b.number_input("Result as a number", value=None, key="dec_happened", help=tip("dec_happened"))
            note = c.text_input("In words", key="dec_note", help=tip("dec_note"))
            if st.form_submit_button("Save the result", help=tip("dec_follow_save")):
                try:
                    store.follow_up(int(number), value, note)
                    st.rerun()
                except ValueError as e:
                    st.warning(str(e))


def render(df, table: str, file: str) -> None:
    offers = _offered(df)
    if not offers:
        st.info("The app finds nothing to decide from this file. It needs at least 30 rows and one of these: a yes/no outcome, a number that other columns can explain, groups, a date with an amount, or texts with a rating.")
        for box, page in zip(st.columns(4), ("Statistics", "Explore data", "Optimization", "Connect files")):
            with box:
                link(page, f"dec_to_{page}", width="stretch")
        _log()
        return
    found = dict(offers)
    kind = st.selectbox("What do you want to decide?", list(found), format_func=lambda k: f"{k} – {de.KINDS[k]}", key=f"dec_kind_{table}", help=tip("dec_kind"))
    chosen = _choices(df, kind, found[kind], table)
    if chosen is None:
        _log()
        return
    try:
        story = _tell(df, kind, chosen)
    except ValueError as e:
        st.info(f"{e} Try other columns.")
        _log()
        return
    say = lambda text: st.markdown(text.replace("$", "\\$"))
    st.subheader("1 · The point", help=tip("H: The point"))
    st.success(story.point.replace("$", "\\$"), icon=":material/lightbulb:")
    st.subheader("2 · What happened", help=tip("H: What happened"))
    explain = not st.toggle("Show everything in the charts", key="dec_explore", help=tip("dec_explore"))
    say(story.happened)
    _figure(story_charts.draw(story, explain))
    st.subheader("3 · Why", help=tip("H: Why it happened"))
    say(story.why)
    _figure(story_charts.reasons(story, explain))
    st.caption(f"**Not explained:** {story.unexplained}".replace("$", "\\$"))
    st.subheader("4 · What comes", help=tip("H: What comes"))
    say(story.ahead)
    st.subheader("5 · What you can do", help=tip("H: What you can do"))
    _actions(story, table)
    _second_opinion(story, f"{table}|{kind}")
    _decide(story, file)
    _log()
