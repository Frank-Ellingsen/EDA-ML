"""Recommenders: what to suggest to whom, from ratings or purchases, and items that are like each other."""
import pandas as pd
import streamlit as st

from src import recommend as rc
from src.glossary import tip
from src.ui.cache import cache_data, cache_resource
from src.ui.interpret_box import explain
from src.ui.lazy_tabs import lazy_tabs

PEOPLE_TAB, ITEM_TAB = "👥 From ratings or purchases", "🧩 From what the items are like"
LONG, WIDE = "One row per rating or purchase", "One column per item"
KNOWN, NEW = "Someone in the table", "Someone new"
NONE = lambda x: "None" if x is None else str(x)


@cache_data(show_spinner=False, max_entries=4)
def _suggest(df):
    return rc.suggest(df), rc.wide_columns(df)


@cache_resource(show_spinner="Hides some of the answers and tries to predict them …", max_entries=2)
def _learn(df, person, item, rating, items: tuple):
    t = rc.table(rc.to_long(df, person, list(items)), "Person", "Item", "Rating") if items else rc.table(df, person, item, rating)
    tested = rc.compare(t)
    return t, tested, rc.fit(t.R, t.rated, rc.best(tested)), rc.fit(t.R, t.rated, rc.NEIGHBOURS)


def _people(df, table) -> None:
    found, wide = _suggest(df)
    columns, found = list(df.columns), found or {}
    layout = st.radio("How is the table built?", [LONG, WIDE], index=1 if wide and not found else 0, horizontal=True, key="rec_c_layout", help=tip("rec_c_layout"))
    a, b, c = st.columns(3)
    items, item, rating = (), None, None
    if layout == LONG:
        if not found:
            st.info("No columns here look like people and items. Choose them yourself if they are there: each must repeat, but seldom together.")
        person = a.selectbox("Who", columns, index=columns.index(found["person"]) if found else 0, key="rec_c_person", help=tip("rec_c_person"))
        rest = [x for x in columns if x != person]
        item = b.selectbox("What", rest, index=rest.index(found["item"]) if found.get("item") in rest else 0, key=f"rec_c_item_{person}", help=tip("rec_c_item"))
        able = [x for x in rest if x != item and rc.rating_like(df[x])]
        rating = c.selectbox("Rating", [None, *able], index=1 + able.index(found["rating"]) if found.get("rating") in able else 0, format_func=NONE, key=f"rec_c_rating_{person}_{item}", help=tip("rec_c_rating"))
    else:
        numbers = [x for x in columns if rc.rating_like(df[x])]
        person = a.selectbox("Who", [None, *columns], format_func=lambda x: "One person per row" if x is None else str(x), key="rec_c_row", help=tip("rec_c_person"))
        items = tuple(b.multiselect("The items", numbers, default=wide or numbers[:20], key="rec_c_items", help=tip("rec_c_items")))
        if len(items) < 4:
            st.info("Choose at least 4 columns with ratings.")
            return
    basis = (table, layout, person, item, rating, items, len(df))
    if st.button("🚀 Learn from the table", key="btn_rec_learn", help=tip("btn_rec_learn")):
        st.session_state["rec_basis"] = basis
    if st.session_state.get("rec_basis") != basis:
        return
    try:
        t, tested, model, near = _learn(df, person, item, rating, items)
    except ValueError as e:
        st.warning(str(e))
        return
    good = rc.best(tested) != rc.AVERAGE
    (st.success if good else st.warning)(f"**{rc.summary(t, tested)}**")
    known = t.R.nnz / (t.R.shape[0] * t.R.shape[1])
    st.caption(f"{t.R.nnz:,} {'ratings' if t.rated else 'purchases'} by {len(t.people):,} people of {len(t.items):,} items. {known:.1%} of all combinations are known." + (f" {t.left_out:,} rows are repeats, or outside the most active people and items." if t.left_out else ""))
    with st.expander("How the methods were tested"):
        name = "Typical error" if t.rated else "Hidden item among the first ten"
        style = "%.3f" if t.rated else "percent"
        st.dataframe(tested.rename(columns={"Measure": name}), hide_index=True, width="stretch", column_config={name: st.column_config.NumberColumn(format=style), "Gain": st.column_config.NumberColumn(format=style, help="Better than plain averages by this much."),
                     "Chance": st.column_config.NumberColumn(format=style, help="A gain smaller than this can be luck.")})
        st.caption("Some known answers were hidden four times, and each method had to predict them. Averages take no notice of personal taste, so a method that does not beat them is not worth using.")
    _suggestions(t, tested, model, near)
    st.markdown("#### Liked by the same people", help=tip("H: Liked by the same"))
    order = t.items[(-model.count).argsort()]
    one = st.selectbox("Item", order, key="rec_c_like", help=tip("rec_c_like"))
    alike = rc.alike(t, near, one)
    if alike.empty:
        st.info("Too few people have this and another item in common.")
    else:
        st.dataframe(alike, hide_index=True, width="stretch", column_config={"Likeness": st.column_config.ProgressColumn(min_value=0, max_value=1, help=tip("Cosine similarity"))})


def _suggestions(t, tested, model, near) -> None:
    st.markdown("#### What to suggest", help=tip("H: What to suggest"))
    who = st.radio("For whom?", [KNOWN, NEW], horizontal=True, key="rec_c_who", help=tip("rec_c_who"))
    if who == KNOWN:
        active = t.people[(-(t.R != 0).sum(1).A1).argsort()][:5000]
        person = st.selectbox("Person", active, key="rec_c_one", help=tip("rec_c_one"))
        got = rc.recommend(t, model, near, person)
    else:
        person = None
        likes = st.multiselect("Likes" if t.rated else "Has bought", t.items[(-model.count).argsort()], default=[t.items[int(model.count.argmax())]], key="rec_c_likes", help=tip("rec_c_likes"))
        if not likes:
            st.info("Choose at least one item.")
            return
        got = rc.recommend(t, model, near, None, likes)
    if got.empty:
        st.info("This person has already rated or bought everything.")
        return
    st.dataframe(got, hide_index=True, width="stretch", column_config={"Expected rating": st.column_config.NumberColumn(format="%.2f", help=tip("rec_expected")), "Match": st.column_config.NumberColumn(format="%.3f", help=tip("rec_match")), "Why": st.column_config.TextColumn(width="large")})
    st.download_button("Download suggestions for everyone", lambda: rc.for_everyone(t, model).to_csv(index=False).encode("utf-8-sig"), file_name="recommendations.csv", mime="text/csv", key="btn_rec_all", on_click="ignore", help=tip("btn_rec_all"))
    explain("rec", rc.facts(t, tested, person, got), rc.best(tested) != rc.AVERAGE)


def _items(df, table) -> None:
    texts = [c for c in df.columns if 5 <= df[c].nunique()]
    if not texts:
        st.info("Needs a column with at least 5 different names.")
        return
    guess = rc.name_column(df)
    a, b = st.columns([1, 2])
    name = a.selectbox("Name of the item", texts, index=texts.index(guess) if guess in texts else 0, key="rec_i_name", help=tip("rec_i_name"))
    able = rc.traits(df, name)
    use = b.multiselect("What describes it?", able, default=able[:25], key=f"rec_i_traits_{name}", help=tip("rec_i_traits"))
    if not use:
        st.info("Choose at least one column that describes the items.")
        return
    try:
        X, words, names, rows = _describe(df, name, tuple(use))
        chosen = st.multiselect("Find items like", names, default=[names[0]], key=f"rec_i_like_{name}", max_selections=10, help=tip("rec_i_like"))
        got = rc.similar(X, words, names, chosen)
    except ValueError as e:
        st.info(str(e))
        return
    if got.empty:
        st.info("No other item has anything in common with this.")
        return
    st.dataframe(got, hide_index=True, width="stretch", column_config={"Likeness": st.column_config.ProgressColumn(min_value=0, max_value=1, help=tip("Cosine similarity")), "In common": st.column_config.TextColumn(width="large")})
    st.caption("Works for new items that nobody has rated. It finds more of the same, not surprises, and there is no answer to test it against: judge it yourself, and leave out columns that do not matter.")


@cache_resource(show_spinner=False, max_entries=4)
def _describe(df, name, columns: tuple):
    return rc.describe(df, name, list(columns))


def render(df, dataset: str) -> None:
    people, items = lazy_tabs("rec_tab", {PEOPLE_TAB: ("rec_c_",), ITEM_TAB: ("rec_i_",)}, dataset)
    for tab, draw in ((people, _people), (items, _items)):
        if tab.open:
            with tab:
                draw(df, dataset)
