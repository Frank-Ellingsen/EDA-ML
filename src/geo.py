"""
Maps with GeoPandas: points from coordinates, countries from names or codes, and areas from a map file.

Coordinates are found from the values, with the column name only as a help when several pairs are possible. Nothing is
fetched from the internet: the country borders are in src/world.geojson (Natural Earth, public domain).
"""
from __future__ import annotations

import re
import tempfile
import unicodedata
from functools import lru_cache
from html import escape
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pydeck as pdk

DEGREES, EQUAL_AREA = 4326, 6933
SYSTEMS = {4326: "Latitude and longitude (WGS 84)", 25832: "UTM 32 (Southern Norway)", 25833: "UTM 33 (all of Norway)", 25835: "UTM 35 (Finnmark)", 3857: "Web Mercator"}
FILES = ("geojson", "json", "gpkg", "zip", "kml")
MOST_POINTS = 50_000
STEPS = [[222, 240, 240], [166, 212, 212], [102, 178, 178], [38, 143, 143], [0, 92, 92]]       # light to dark teal
GROUP_COLOURS = [[0, 128, 128], [31, 119, 180], [240, 173, 78], [127, 127, 127]]
EMPTY = [225, 225, 225]
# Names that Norwegian files use and the map file does not have
NORWEGIAN = {"norge": "NO", "noreg": "NO", "sverige": "SE", "danmark": "DK", "island": "IS", "tyskland": "DE", "frankrike": "FR", "spania": "ES", "italia": "IT", "storbritannia": "GB", "nederland": "NL",
             "belgia": "BE", "sveits": "CH", "østerrike": "AT", "polen": "PL", "tsjekkia": "CZ", "slovakia": "SK", "ungarn": "HU", "hellas": "GR", "irland": "IE", "estland": "EE", "latvia": "LV", "litauen": "LT",
             "russland": "RU", "ukraina": "UA", "hviterussland": "BY", "tyrkia": "TR", "kroatia": "HR", "bosnia-hercegovina": "BA", "nord-makedonia": "MK", "kypros": "CY", "usa": "US", "kina": "CN", "sør-korea": "KR",
             "nord-korea": "KP", "sør-afrika": "ZA", "brasil": "BR", "mexico": "MX", "filippinene": "PH", "egypt": "EG", "marokko": "MA", "saudi-arabia": "SA", "de forente arabiske emirater": "AE", "syria": "SY", "irak": "IQ",
             "etiopia": "ET", "elfenbenskysten": "CI", "færøyene": "FO", "grønland": "GL", "uk": "GB", "great britain": "GB", "england": "GB", "united states of america": "US", "czech republic": "CZ",
             "holland": "NL", "viet nam": "VN", "russian federation": "RU", "korea": "KR", "turkiye": "TR", "turkey": "TR", "luxembourg": "LU", "romania": "RO", "bulgaria": "BG", "serbia": "RS"}


def plain(v) -> str:
    """Text to compare by: small letters, no accents, and the same for United-States, United States and united_states."""
    text = unicodedata.normalize("NFKD", str(v).casefold().replace("ø", "o").replace("æ", "ae").replace("å", "a"))
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


# ---- Coordinates ------------------------------------------------------------
def _hint(name, words: str) -> bool:
    return bool(re.search(rf"(?:^|[^a-z])(?:{words})(?:$|[^a-z])", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(name)).casefold()))


def coordinates(df: pd.DataFrame) -> list:
    """[(north/south column, east/west column, coordinate system)], the most likely first. Empty when nothing looks like a place."""
    nums = {c: pd.to_numeric(df[c], errors="coerce").dropna() for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])}
    nums = {c: s for c, s in nums.items() if len(s) >= max(1, len(df) * 0.2)}
    fine = lambda s: int((np.abs(s * 100 - np.round(s * 100)) > 1e-6).mean() > 0.5)                # places have more than two decimals
    north, east, out = "lat|latitude|breddegrad|north|nord|y|ycoord|northing", "lon|lng|long|longitude|lengdegrad|east|ost|øst|x|xcoord|easting", []
    for a, sa in nums.items():
        for b, sb in nums.items():
            if a == b:
                continue
            named = _hint(a, north) + _hint(b, east)
            wrong = _hint(a, east) + _hint(b, north)
            if wrong:
                continue
            if sa.between(-90, 90).all() and sb.between(-180, 180).all():
                detail = fine(sa) + fine(sb)
                if named == 2 or named == 1 and detail == 2:
                    out.append((named * 10 + detail, a, b, DEGREES))
            elif sa.between(6.3e6, 8.0e6).mean() > 0.95 and sb.between(-1e5, 1.2e6).mean() > 0.95 and sb.abs().median() > 1e4:
                out.append((25 + named, a, b, 25833))                       # so large numbers in the north are hardly anything else
    return [t[1:] for t in sorted(out, key=lambda t: -t[0])]


def points(df: pd.DataFrame, north: str, east: str, system: int = DEGREES) -> tuple[gpd.GeoDataFrame, int]:
    """(points in degrees, rows without a place that can be used)."""
    y, x = (pd.to_numeric(df[c], errors="coerce").astype(float) for c in (north, east))
    ok = np.isfinite(x) & np.isfinite(y) & ~((x == 0) & (y == 0))             # 0, 0 is how missing places are often written
    g = gpd.GeoDataFrame(df[ok], geometry=gpd.points_from_xy(x[ok], y[ok]), crs=system).to_crs(DEGREES)
    inside = g.geometry.x.between(-180, 180) & g.geometry.y.between(-90, 90)
    g = g[inside]
    if g.empty:
        raise ValueError("No row has a place that can be drawn. Check that the columns and the coordinate system are right.")
    return g, len(df) - len(g)


# ---- Areas ------------------------------------------------------------------
@lru_cache(maxsize=1)
def world() -> gpd.GeoDataFrame:
    return gpd.read_file(Path(__file__).with_name("world.geojson"))


@lru_cache(maxsize=1)
def _countries() -> dict:
    """Text -> row number in the world file."""
    w, out = world(), {}
    for column in ("iso3", "iso2", "formal", "short", "name"):               # a full name wins over a code
        out |= {plain(v): i for i, v in w[column].items() if v}
    codes = {v: i for i, v in w.iso2.items() if v}
    return out | {plain(k): codes[v] for k, v in NORWEGIAN.items() if v in codes}


def country_columns(df: pd.DataFrame) -> list:
    """Columns where most of the different values are countries."""
    known, out = _countries(), []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        values = {plain(v) for v in df[c].dropna().astype(str).unique()[:2000]} - {""}
        hits = sum(v in known for v in values)
        if hits >= 2 and hits >= 0.7 * len(values):
            out.append((hits / len(values), c))
    return [c for _, c in sorted(out, key=lambda t: -t[0])]


def read(name: str, data: bytes) -> gpd.GeoDataFrame:
    """The areas in a map file, in degrees. GeoJSON, GeoPackage, KML, or a zipped Shapefile."""
    import pyogrio
    end = Path(name).suffix.lower()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"map{end}"
        path.write_bytes(data)
        try:
            layers = pyogrio.list_layers(path)
            layer = next((n for n, kind in layers if kind and "Polygon" in kind), next((n for n, kind in layers if kind), None))
            if layer is None:
                raise ValueError("no layer has a shape")
            g = gpd.read_file(path, layer=layer)
        except Exception as e:             # GDAL raises many kinds
            raise ValueError(f"{name} could not be read as a map: {str(e)[:150]}. Use GeoJSON, GeoPackage, KML or a zipped Shapefile.") from e
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if g.empty:
        raise ValueError(f"{name} has no shapes.")
    if g.crs is None or g.crs.is_geographic:
        x1, y1, x2, y2 = g.total_bounds
        if x1 < -181 or x2 > 181 or y1 < -91 or y2 > 91:                       # many files say degrees and are in metres
            if not (6.0e6 < y1 < 8.2e6):
                raise ValueError(f"{name} does not say which coordinate system it uses.")
            g = g.set_crs(25833, allow_override=True)
        elif g.crs is None:
            g = g.set_crs(DEGREES)
    g = g.to_crs(DEGREES)
    g.geometry = g.geometry.make_valid()
    for c in g.columns:
        if c != "geometry" and (pd.api.types.is_datetime64_any_dtype(g[c]) or g[c].map(lambda v: isinstance(v, (list, dict))).any()):
            g[c] = g[c].astype(str)
    return g.reset_index(drop=True)


def _keys(s: pd.Series) -> pd.Series:
    """Codes as text without lost zeros at the front: 301, 301.0 and 0301 are the same."""
    return s.map(lambda v: "" if pd.isna(v) else re.sub(r"^0+(?=\d)", "", re.sub(r"\.0$", "", str(v).strip())) if re.fullmatch(r"\s*\d+(\.0)?\s*", str(v)) else plain(v))


def match(areas: gpd.GeoDataFrame, df: pd.DataFrame) -> tuple | None:
    """(column in the map, column in the data) with the most equal values. None when nothing fits."""
    best = (0.0, None)
    shapes = {c: set(_keys(areas[c])) - {""} for c in areas.columns if c != "geometry"}
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]) and (df[c].dropna() % 1 != 0).any() or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        values = set(_keys(pd.Series(df[c].dropna().unique()[:5000]))) - {""}
        if len(values) < 2:
            continue
        for a, known in shapes.items():
            share = len(values & known) / len(values)
            if share >= 0.3 and len(values & known) >= 2 and share > best[0]:
                best = (share, (a, c))
    return best[1]


def on_countries(df: pd.DataFrame, column: str, num: str | None, how: str) -> tuple[gpd.GeoDataFrame, list]:
    """(the world with a Value, values that are not a country)."""
    known = _countries()
    rows = df[column].map(lambda v: known.get(plain(v)) if pd.notna(v) else None)
    lost = sorted(df[column][rows.isna() & df[column].notna()].astype(str).unique())
    return _with_value(world()[["name", "continent", "geometry"]], df, rows, num, how), lost


def on_areas(areas: gpd.GeoDataFrame, df: pd.DataFrame, a: str, column: str, num: str | None, how: str) -> tuple[gpd.GeoDataFrame, list]:
    """(the areas with a Value, values that are not in the map). Areas with the same key, such as islands, get the same value."""
    keys = _keys(areas[a])
    joined = areas.assign(_key=keys)[keys != ""].dissolve("_key", as_index=False) if keys[keys != ""].duplicated().any() else areas.assign(_key=keys)[keys != ""].reset_index(drop=True)
    place = {k: i for i, k in joined._key.items()}
    rows = _keys(df[column]).map(place)
    lost = sorted(df[column][rows.isna() & df[column].notna()].astype(str).unique())
    return _with_value(joined.drop(columns="_key"), df, rows, num, how), lost


def points_in(areas: gpd.GeoDataFrame, places: gpd.GeoDataFrame, num: str | None, how: str) -> tuple[gpd.GeoDataFrame, int]:
    """(the areas with a Value from the points inside, points outside all the areas). A point on a border is counted once."""
    hit = gpd.sjoin(places[["geometry"]], areas[["geometry"]], how="left", predicate="intersects")
    rows = hit.index_right[~hit.index.duplicated()].reindex(places.index)
    return _with_value(areas, places, rows, num, how), int(rows.isna().sum())


def _with_value(areas, df, rows, num, how) -> gpd.GeoDataFrame:
    g = (df.groupby(rows).size() if num is None or how == "count" else pd.to_numeric(df[num], errors="coerce").groupby(rows).agg("mean" if how == "mean" else lambda s: s.sum(min_count=1)))
    out = areas.copy()
    out["Value"] = g.reindex(out.index).astype(float)
    out["Rows"] = df.groupby(rows).size().reindex(out.index).fillna(0).astype(int)
    return out


def area_km2(areas: gpd.GeoDataFrame) -> pd.Series:
    """Size in square kilometres, in a projection where sizes are right everywhere."""
    return areas.to_crs(EQUAL_AREA).area / 1e6


# ---- Drawing ----------------------------------------------------------------
def classes(v: pd.Series) -> list:
    """Upper limits of up to five steps with about as many areas in each. Fewer when values repeat."""
    v = v.dropna()
    return [] if v.empty else sorted(set(np.quantile(v, [0.2, 0.4, 0.6, 0.8, 1.0], method="inverted_cdf").tolist()))


def _view(g: gpd.GeoDataFrame) -> pdk.ViewState:
    x1, y1, x2, y2 = g.total_bounds
    size = max((x2 - x1) / 2.0, (y2 - y1) / 1.0 / max(np.cos(np.radians((y1 + y2) / 2)), 0.2), 0.002)
    return pdk.ViewState(longitude=(x1 + x2) / 2, latitude=(y1 + y2) / 2, zoom=float(np.clip(np.log2(300 / size), 0.6, 15)))


def _deck(layers: list, g, tip: str, background: bool) -> pdk.Deck:
    """Without `background` nothing is asked for from a map server. An empty or missing style makes Streamlit fetch
    CARTO's, so the style is left at pydeck's own default, which Streamlit reads as no background."""
    more = {"map_provider": "carto", "map_style": "light"} if background else {"map_provider": None}
    return pdk.Deck(layers=layers, initial_view_state=_view(g), tooltip={"html": tip, "style": {"backgroundColor": "white", "color": "#222", "border": "1px solid #ccc", "fontSize": "13px"}}, **more)


def _number(v) -> str:
    return "–" if pd.isna(v) else f"{v:,.0f}" if abs(v) >= 100 or float(v).is_integer() else f"{v:,.2f}"


def _lines(g, columns: list) -> pd.Series:
    """Text for the pointer. Escaped, since it comes from the file and is shown as HTML."""
    return g[columns].apply(lambda r: "<br>".join(f"{escape(str(c))}: <b>{escape(_number(v) if isinstance(v, (int, float, np.number)) and not isinstance(v, bool) else str(v)[:80])}</b>" for c, v in r.items()), axis=1)


def _borders() -> pdk.Layer:
    return pdk.Layer("GeoJsonLayer", world().geometry.__geo_interface__, filled=True, stroked=True, get_fill_color=[244, 246, 246], get_line_color=[190, 196, 196], line_width_min_pixels=0.7)


def draw_areas(g: gpd.GeoDataFrame, name: str, what: str, background: bool = False) -> tuple[pdk.Deck, list]:
    """(map, [(colour, text)] for the legend)."""
    limits = classes(g.Value)
    colours = STEPS if len(limits) == 5 else [STEPS[i] for i in np.linspace(1, 4, max(len(limits), 1)).round().astype(int)]
    step = lambda v: EMPTY if pd.isna(v) else colours[min(int(np.searchsorted(limits, v - 1e-12 * abs(v))), len(limits) - 1)]
    size = max(g.total_bounds[2] - g.total_bounds[0], g.total_bounds[3] - g.total_bounds[1])
    shapes = gpd.GeoDataFrame({"tell": [f"<b>{escape(str(n))}</b><br>{escape(what)}: {_number(v)}<br>Rows: {r:,}" for n, v, r in zip(g[name], g.Value, g.Rows)], "fill": [[*step(v), 215] for v in g.Value]},
                              geometry=g.simplify(size / 3000).values, crs=g.crs)
    layer = pdk.Layer("GeoJsonLayer", shapes.__geo_interface__, pickable=True, auto_highlight=True, stroked=True, filled=True, get_fill_color="properties.fill", get_line_color=[255, 255, 255], line_width_min_pixels=0.8)
    low = [float(g.Value.min()), *limits[:-1]] if limits else []
    legend = [(c, _number(a) if a == b else f"{_number(a)} – {_number(b)}") for c, a, b in zip(colours, low, limits)]
    shown = g[g.Value.notna()] if g.Value.notna().any() else g
    return _deck([layer], shown, "{tell}", background), legend + ([(EMPTY, "No value")] if g.Value.isna().any() else [])


def draw_points(g: gpd.GeoDataFrame, colour: str | None = None, size: str | None = None, tell: list | None = None, background: bool = False) -> tuple[pdk.Deck, list, bool]:
    """(map, legend, whether only a selection is drawn)."""
    cut = len(g) > MOST_POINTS
    g = g.sample(MOST_POINTS, random_state=0) if cut else g
    legend, colours = [], [[*GROUP_COLOURS[0], 170]] * len(g)
    if colour is not None:
        v = g[colour]
        if pd.api.types.is_numeric_dtype(v) and v.nunique() > 5:
            limits = classes(v)
            at = np.minimum(np.searchsorted(limits, v), len(limits) - 1)
            used = [STEPS[i] for i in np.linspace(0, 4, len(limits)).round().astype(int)]
            colours = [[*EMPTY, 170] if pd.isna(x) else [*used[i], 210] for x, i in zip(v, at)]
            legend = [(c, f"{_number(a)} – {_number(b)}") for c, a, b in zip(used, [float(v.min()), *limits[:-1]], limits)]
        else:
            text = v.astype(str).where(v.notna(), "Empty")
            top = list(text.value_counts().index)
            names = top if len(top) <= 4 else [*top[:3], "The rest"]
            lookup = {n: GROUP_COLOURS[i] for i, n in enumerate(names)}
            colours = [[*lookup.get(t, GROUP_COLOURS[3]), 180] for t in text]
            legend = [(c, n) for n, c in lookup.items()]
    radius = np.full(len(g), 4.0)
    if size is not None:
        v = pd.to_numeric(g[size], errors="coerce").abs()
        radius = np.sqrt((v / (v.max() or 1)).fillna(0)) * 18 + 2              # the area of the circle follows the value
    shown = pd.DataFrame({"x": g.geometry.x, "y": g.geometry.y, "fill": colours, "radius": radius, "tell": _lines(g, tell or [c for c in g.columns if c != "geometry"][:6])})
    layer = pdk.Layer("ScatterplotLayer", shown, get_position="[x, y]", get_fill_color="fill", get_radius="radius", radius_units="'pixels'", stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=0.5, pickable=True)
    return _deck([layer] if background else [_borders(), layer], g, "{tell}", background), legend, cut


def draw_density(g: gpd.GeoDataFrame, num: str | None = None, background: bool = False) -> tuple[pdk.Deck, int]:
    """(map with hexagons, their width in metres). The colour and height follow the number of points, or the sum of `num`."""
    x1, y1, x2, y2 = g.total_bounds
    wide = max((x2 - x1) * 111_000 * np.cos(np.radians((y1 + y2) / 2)), (y2 - y1) * 111_000, 500)
    radius = int(float(f"{wide / 80:.1g}"))
    shown = pd.DataFrame({"x": g.geometry.x, "y": g.geometry.y, "v": 1.0 if num is None else pd.to_numeric(g[num], errors="coerce").fillna(0)})
    layer = pdk.Layer("HexagonLayer", shown, get_position="[x, y]", radius=radius, get_color_weight="v", color_aggregation="'SUM'", color_range=STEPS, extruded=False, pickable=True, coverage=0.95, gpu_aggregation=False)
    return _deck([layer] if background else [_borders(), layer], g, "Points here: <b>{count}</b>" if num is None else escape(str(num)) + ": <b>{colorValue}</b>", background), radius * 2


def export(g: gpd.GeoDataFrame) -> bytes:
    """GeoJSON that QGIS, ArcGIS and Power BI can open."""
    out = g.copy()
    for c in out.columns:
        if c != "geometry" and not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype(str).where(out[c].notna(), None)
    return out.to_json(drop_id=True, na="null").encode("utf-8")
