"""Places are found from the values, land in the right area, and the map asks nobody for anything unless told to."""
import io
import json
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box
from streamlit.testing.v1 import AppTest

from src import geo
from test_app import clean


@pytest.fixture(scope="module")
def towns():
    r = np.random.default_rng(2)
    return pd.DataFrame({"Town": ["Oslo", "Bergen", "Tromsø"] * 40, "aa": np.tile([59.9139, 60.3913, 69.6492], 40) + r.normal(0, .01, 120),
                         "bb": np.tile([10.7522, 5.3221, 18.9553], 40) + r.normal(0, .01, 120), "Sold": r.gamma(2, 100, 120)})


def squares(crs=4326, names=("0301", "4601"), at=((10, 59, 12, 61), (5, 60, 6, 61))):
    return gpd.GeoDataFrame({"nr": list(names), "label": ["East", "West"]}, geometry=[box(*b) for b in at], crs=4326).to_crs(crs)


def test_coordinates_are_found_and_other_numbers_are_not(towns):
    assert geo.coordinates(towns.rename(columns={"aa": "Latitude", "bb": "Longitude"})) == [("Latitude", "Longitude", 4326)]
    assert geo.coordinates(towns.rename(columns={"aa": "lat", "bb": "where"}))[0][:2] == ("lat", "where")
    r = np.random.default_rng(0)
    assert geo.coordinates(pd.DataFrame({"score": r.normal(0, 5, 50), "rate": r.normal(3, 1, 50), "Budget": r.normal(7e6, 2e5, 50)})) == []
    utm = geo.points(towns, "aa", "bb")[0].to_crs(25833)
    found = geo.coordinates(pd.DataFrame({"p": utm.geometry.x, "q": utm.geometry.y}))
    assert found == [("q", "p", 25833)]


def test_utm_gives_the_same_place_as_degrees(towns):
    g = geo.points(towns, "aa", "bb")[0]
    utm = g.to_crs(25833)
    back, lost = geo.points(pd.DataFrame({"p": utm.geometry.x, "q": utm.geometry.y}), "q", "p", 25833)
    assert lost == 0 and np.allclose(back.geometry.x, towns.bb) and np.allclose(back.geometry.y, towns.aa)


def test_rows_without_a_place_are_counted():
    d = pd.DataFrame({"a": [59.9, None, 0, 200.0], "b": [10.7, 5, 0, 10]})
    g, lost = geo.points(d, "a", "b")
    assert len(g) == 1 and lost == 3
    with pytest.raises(ValueError, match="No row"):
        geo.points(d[1:], "a", "b")


def test_countries_in_many_spellings():
    d = pd.DataFrame({"k": ["Norge", "NO", "NOR", "norway", "United-States", "USA", "Tyskland", "Sør-Korea", "Côte d'Ivoire", "Atlantis", None], "v": range(11)})
    assert geo.country_columns(d) == ["k"]
    g, lost = geo.on_countries(d, "k", "v", "sum")
    got = g.set_index("name").Value.dropna()
    assert lost == ["Atlantis"] and got["Norway"] == 6 and got["United States"] == 9 and len(got) == 5 and g.Rows.sum() == 9
    assert geo.country_columns(pd.DataFrame({"x": ["north", "south", "east"], "y": ["Sales", "IT", "HR"]})) == []


def test_sizes_are_right():
    w = geo.world()
    assert geo.area_km2(w)[w.iso2 == "DE"].iloc[0] == pytest.approx(357_000, rel=0.03)


def test_areas_by_code_with_lost_zeros_and_by_points(towns):
    areas = squares()
    d = pd.DataFrame({"kom": [301, 301, 4601, 9999], "v": [1.0, 2, 5, 7]})
    assert geo.match(areas, d) == ("nr", "kom")
    g, lost = geo.on_areas(areas, d, "nr", "kom", "v", "sum")
    assert g.set_index("label").Value.to_dict() == {"East": 3, "West": 5} and lost == ["9999"]
    places = geo.points(towns, "aa", "bb")[0]
    g, outside = geo.points_in(areas, places, None, "count")
    assert g.Value.tolist() == [40, 40] and outside == 40
    twice = squares(at=((10, 59, 11, 61), (10.5, 59, 12, 61)))           # a point in two areas is counted once
    g, outside = geo.points_in(twice, places, None, "count")
    assert g.Value.sum() + outside == 120


@pytest.mark.parametrize("crs", [4326, 25833])
@pytest.mark.parametrize("kind", ["GeoJSON", "GPKG", "ESRI Shapefile"])
def test_map_files(tmp_path, kind, crs):
    g, f = squares(crs), tmp_path / {"GeoJSON": "a.geojson", "GPKG": "a.gpkg", "ESRI Shapefile": "a.shp"}[kind]
    g.to_file(f, driver=kind)
    data, name = f.read_bytes(), f.name
    if kind == "ESRI Shapefile":
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            for p in tmp_path.glob("a.*"):
                z.write(p, p.name)
        data, name = out.getvalue(), "a.zip"
    got = geo.read(name, data)
    assert len(got) == 2 and np.allclose(got.total_bounds, [5, 59, 12, 61], atol=0.15)


def test_bad_map_files_say_why():
    for name, data in (("a.geojson", b"{}"), ("a.zip", b"no"), ("a.gpkg", b"")):
        with pytest.raises(ValueError, match="could not be read"):
            geo.read(name, data)


def test_text_from_the_file_is_not_run_and_nothing_is_fetched(towns):
    d = towns.assign(Town="<img src=x onerror=alert(1)>")
    g = geo.points(d, "aa", "bb")[0]
    deck, legend, _ = geo.draw_points(g, "Town", "Sold")
    text = deck.to_json()
    assert "<img" not in text and "http" not in text and "carto" not in text
    assert json.loads(text)["mapStyle"] == "__MAP_STYLE__"                  # Streamlit reads this as no background; empty makes it fetch one
    assert "carto" in geo.draw_points(g, background=True)[0].to_json()
    w, _ = geo.on_countries(pd.DataFrame({"k": ["NO", "SE"]}), "k", None, "count")
    assert "http" not in geo.draw_areas(w, "name", "x")[0].to_json()


def test_the_legend_covers_every_value():
    assert geo.classes(pd.Series([1, 1, 1, 1, 9.0])) == [1, 9] and geo.classes(pd.Series([None, None], dtype=float)) == []
    w, _ = geo.on_countries(pd.DataFrame({"k": list("ABCDEFG"), "v": range(7)}).assign(k=["NO", "SE", "DK", "FI", "IS", "DE", "FR"]), "k", "v", "sum")
    deck, legend = geo.draw_areas(w, "name", "v")
    assert len(legend) == 6 and legend[0][1].startswith("0") and legend[-1][1] == "No value"


# ---- The page ----------------------------------------------------------------
def page(df):
    def alone(df):
        from src.ui import maps_page
        maps_page.render(df)
    return clean(AppTest.from_function(alone, default_timeout=90, kwargs={"df": df}).run())


def test_points_on_the_page(towns):
    at = page(towns.rename(columns={"aa": "lat", "bb": "lon"}))
    assert at.radio(key="map_kind").value == "Points" and len(at.get("deck_gl_json_chart")) == 1
    clean(at.selectbox(key="map_colour").set_value("Town").run())
    clean(at.selectbox(key="map_size").set_value("Sold").run())
    clean(at.segmented_control(key="map_way").set_value("Where there are many").run())
    clean(at.toggle(key="map_background").set_value(True).run())
    assert any("CARTO" in c.value for c in at.caption) and len(at.get("deck_gl_json_chart")) == 1


def test_countries_and_files_without_places_on_the_page():
    at = page(pd.DataFrame({"land": ["Norge", "Sverige", "Narnia", "Danmark"] * 10, "kr": np.arange(40) * 1.5}))
    assert at.radio(key="map_kind").value == "Countries" and "Narnia" in at.warning[0].value
    clean(at.selectbox(key="map_how_country").set_value("sum").run())
    clean(at.toggle(key="map_per_countries").set_value(True).run())
    assert len(at.get("deck_gl_json_chart")) == 1
    at = page(pd.DataFrame({"a": list("xyz") * 10, "b": np.arange(30) * 1.1}))
    for kind in ("Points", "Countries", "A map file"):
        clean(at.radio(key="map_kind").set_value(kind).run())
    clean(page(None))
