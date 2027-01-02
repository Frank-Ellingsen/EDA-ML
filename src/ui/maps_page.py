"""Maps: points, countries and areas from a map file."""
import hashlib
from html import escape

import streamlit as st

from src import chart_finder as cf
from src import geo
from src.glossary import tip
from src.ui.cache import cache_data

PLACES, LANDS, AREAS = "Points", "Countries", "A map file"
DOTS, DENSE = "Each point", "Where there are many"
HOW = {"count": "Number of rows", "sum": "Sum", "mean": "Mean"}


@cache_data(show_spinner="Reading the map ...", max_entries=3)
def _read(key: str, name: str, _data: bytes):
    return geo.read(name, _data)


@cache_data(show_spinner="Looking for places ...", max_entries=8)
def _found(df) -> tuple:
    return geo.coordinates(df), geo.country_columns(df)


@cache_data(show_spinner="Counting per country ...", max_entries=8)
def _countries(df, column, num, how) -> tuple:
    return geo.on_countries(df, column, num, how)


def _legend(title: str, legend: list) -> None:
    if legend:
        boxes = " &nbsp; ".join(f"<span style='display:inline-block;width:14px;height:14px;border-radius:3px;vertical-align:-2px;background:rgb({c[0]},{c[1]},{c[2]})'></span> {escape(t)}" for c, t in legend)
        st.html(f"<div style='font-size:0.9rem'><b>{escape(title)}</b> &nbsp; {boxes}</div>")


def _measure(df, key: str) -> tuple:
    """(column or None, how to combine, what it is called)."""
    a, b = st.columns(2)
    nums = cf.column_roles(df)["num"]
    how = a.selectbox("Show", ["count", *(["sum", "mean"] if nums else [])], format_func=HOW.get, key=f"map_how_{key}", help=tip("map_how"))
    num = b.selectbox("Measure", nums, key=f"map_num_{key}", help=tip("map_num")) if how != "count" else None
    return num, how, HOW[how] if num is None else f"{HOW[how]} of {num}"


def _areas(g, name: str, what: str, background: bool, file: str) -> None:
    """A map with coloured areas, the table behind it and a file to take away."""
    if st.toggle("Per square kilometre", key=f"map_per_{file}", help=tip("map_per")):
        g = g.assign(Value=g.Value / geo.area_km2(g))
        what += " per km²"
    if g.Value.notna().sum() == 0:
        st.info("No area has a value with these choices.")
        return
    deck, legend = geo.draw_areas(g, name, what, background)
    st.pydeck_chart(deck, height=560)
    _legend(what, legend)
    st.caption("Each colour has about as many areas in it. Rest the pointer on an area to see its value." + ("" if "km²" in what else " Large areas draw the eye also when the number is small, so compare with the table or show it per km²."))
    t = g[[name, "Value", "Rows"]].dropna(subset=["Value"]).sort_values("Value", ascending=False).rename(columns={"Value": what})
    with st.expander("The numbers in a table"):
        st.dataframe(t, hide_index=True, width="stretch")
    st.download_button("Download the map with the numbers (GeoJSON)", lambda: geo.export(g), f"{file}.geojson", "application/geo+json", key=f"btn_map_{file}", on_click="ignore", help=tip("btn_map"))


def _points(df, pairs: list, background: bool) -> None:
    g = _places(df, pairs)
    if g is None:
        return
    way = st.segmented_control("What do you want to see?", [DOTS, DENSE], default=DOTS, key="map_way", help=tip("map_way")) or DOTS
    roles = cf.column_roles(df)
    used = {c for c in (st.session_state.get("map_north"), st.session_state.get("map_east"))}
    nums = [c for c in roles["num"] if c not in used]
    a, b = st.columns(2)
    if way == DENSE:
        num = a.selectbox("Count", [None, *nums], format_func=lambda c: "Number of points" if c is None else f"Sum of {c}", key="map_weight", help=tip("map_weight"))
        deck, wide = geo.draw_density(g, num, background)
        st.pydeck_chart(deck, height=560)
        st.caption(f"Each hexagon is {wide:,} metres wide. Darker means more.")
    else:
        none = lambda c: "Nothing" if c is None else str(c)
        colour = a.selectbox("Colour by", [None, *roles["cat"], *nums], format_func=none, key="map_colour", help=tip("map_colour"))
        size = b.selectbox("Size by", [None, *nums], format_func=none, key="map_size", help=tip("map_size"))
        tell = list(dict.fromkeys([c for c in (colour, size) if c] + [c for c in df.columns if c not in used]))[:6]
        deck, legend, cut = geo.draw_points(g, colour, size, tell or None, background)
        st.pydeck_chart(deck, height=560)
        _legend(str(colour), legend)
        if cut:
            st.caption(f"A random selection of {geo.MOST_POINTS:,} of {len(g):,} points is drawn.")
    st.download_button("Download the points (GeoJSON)", lambda: geo.export(g), "points.geojson", "application/geo+json", key="btn_map_points", on_click="ignore", help=tip("btn_map"))


def _places(df, pairs: list):
    """The rows as points, from the columns the user confirms."""
    nums = [c for c in df.select_dtypes("number").columns]
    if len(nums) < 2:
        st.info("Points need two columns with numbers: latitude and longitude, or UTM north and east.")
        return None
    north, east, system = pairs[0] if pairs else (None, None, geo.DEGREES)
    if not pairs:
        st.info("No columns look like coordinates. Choose them yourself if the file has them.")
    a, b, c = st.columns(3)
    north = a.selectbox("Latitude or north", nums, index=nums.index(north) if north in nums else None, placeholder="Choose", key="map_north", help=tip("map_north"))
    east = b.selectbox("Longitude or east", nums, index=nums.index(east) if east in nums else None, placeholder="Choose", key="map_east", help=tip("map_east"))
    system = c.selectbox("Coordinate system", list(geo.SYSTEMS), index=list(geo.SYSTEMS).index(system), format_func=geo.SYSTEMS.get, key="map_system", help=tip("map_system"))
    if north is None or east is None or north == east:
        return None
    try:
        g, lost = geo.points(df, north, east, system)
    except ValueError as e:
        st.warning(str(e))
        return None
    st.caption(f"{len(g):,} points." + (f" {lost:,} rows have no place that can be used." if lost else ""))
    return g


def _file(df, pairs: list, background: bool) -> None:
    sent = st.file_uploader("Map file", type=list(geo.FILES), key="map_file", help=tip("map_file"))
    if sent is None:
        st.info("Upload a map with areas, such as municipalities, postcodes or sales districts. Norwegian borders are free to download from Geonorge.")
        return
    data = sent.getvalue()
    areas = _read(hashlib.sha256(data).hexdigest(), sent.name, data)
    texts = [c for c in areas.columns if c != "geometry"] or ["Area"]
    if "Area" in texts and "Area" not in areas:
        areas["Area"] = [f"Area {i + 1}" for i in range(len(areas))]
    wordy = max(texts, key=lambda c: (areas[c].nunique() > 1, areas[c].dtype == object and not areas[c].astype(str).str.fullmatch(r"[\d.\-: ]*").any(), areas[c].nunique()))
    flat = bool(areas.geom_type.str.contains("Polygon").any())
    st.caption(f"{len(areas):,} shapes.")
    hit = geo.match(areas, df) if df is not None else None
    ways = ([] if df is None or not flat else ["Same name or code", *(["Points inside"] if pairs else [])]) + ["Only the map"]
    a, b = st.columns(2)
    name = a.selectbox("Name of the areas", texts, index=texts.index(wordy), key="map_name", help=tip("map_name"))
    way = b.selectbox("Connect to the open file by", ways, index=0 if hit else ways.index("Points inside") if "Points inside" in ways else len(ways) - 1, key="map_join", help=tip("map_join"))
    if way == "Only the map":
        g = areas.assign(Value=geo.area_km2(areas) if flat else float("nan"), Rows=0)
        deck, legend = geo.draw_areas(g, name, "Square kilometres", background)
        st.pydeck_chart(deck, height=560)
        _legend("Square kilometres", legend)
        return
    if way == "Points inside":
        g = _places(df, pairs)
        if g is None:
            return
        num, how, what = _measure(df, "inside")
        out, lost = geo.points_in(areas, g, num, how)
        if lost:
            st.caption(f"{lost:,} points are outside all the areas.")
    else:
        a, b = st.columns(2)
        left = a.selectbox("Column in the map", texts, index=texts.index(hit[0]) if hit else 0, key="map_left", help=tip("map_left"))
        options = list(df.columns)
        right = b.selectbox("Column in the open file", options, index=options.index(hit[1]) if hit else 0, key="map_right", help=tip("map_right"))
        num, how, what = _measure(df, "file")
        out, lost = geo.on_areas(areas, df, left, right, num, how)
        _lost(lost)
    _areas(out, name, what, background, "map")


def _lost(values: list) -> None:
    if values:
        st.warning(f"{len(values):,} {'value was' if len(values) == 1 else 'values were'} not found on the map: {', '.join(v.strip() for v in values[:12])}{' …' if len(values) > 12 else ''}")


def render(df) -> None:
    pairs, lands = _found(df) if df is not None else ([], [])
    ways = [AREAS] if df is None else [PLACES, LANDS, AREAS]
    best = PLACES if pairs else LANDS if lands else AREAS
    a, b = st.columns([3, 2], vertical_alignment="bottom")
    way = a.radio("What does the file have?", ways, index=ways.index(best), horizontal=True, key="map_kind", help=tip("map_kind"))
    background = b.toggle("Street map behind", key="map_background", help=tip("map_background"))
    if background:
        st.caption("The street map is fetched from CARTO on the internet. They can see which area you look at, but not your numbers.")
    try:
        if way == PLACES:
            _points(df, pairs, background)
        elif way == AREAS:
            _file(df, pairs, background)
        else:
            options = lands or cf.column_roles(df)["cat"]
            if not options:
                st.info("Countries need a column with country names or codes.")
                return
            if not lands:
                st.info("No column looks like countries. Choose one yourself if the file has it.")
            column = st.selectbox("Country", options, key="map_country", help=tip("map_country"))
            num, how, what = _measure(df, "country")
            g, lost = _countries(df[list(dict.fromkeys([column, *([num] if num else [])]))], column, num, how)
            _lost(lost)
            _areas(g, "name", what, background, "countries")
    except ValueError as e:
        st.error(str(e))
