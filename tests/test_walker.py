"""PyGWalker opens as a stand-alone page, keeps to this machine, and says so when it only gets a sample."""
import base64
import html as text
import json
import re
import socket
import threading
import zlib

import numpy as np
import pandas as pd
import pytest

from src.ui import walker_page
from test_app import clean, open_app

REPORTS = "🧩 Interactive & Automated Reports"


@pytest.fixture
def table():
    return pd.DataFrame({"q w": np.arange(90) * 1.5, "æ": ["north", "south", None] * 30, "t": pd.date_range("2025-01-01", periods=90)})


def test_the_page_is_made_without_contact_with_other_machines(table, monkeypatch):
    asked = []
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: asked.append(host) or (_ for _ in ()).throw(OSError("no network in this test")))
    walker_page.page.clear()
    html = walker_page.page(table)
    for t in threading.enumerate():
        if t is not threading.current_thread() and not t.daemon:
            t.join(3)
    assert len(html) > 100_000 and asked == []


def inside(page: str) -> dict:
    """The data in the page, read as strictly as a browser does."""
    def wrong(x):
        raise ValueError(f"{x} is not valid JSON")
    for packed in re.findall(r'"([A-Za-z0-9+/=]{200,})"', text.unescape(page)):
        try:
            found = zlib.decompress(base64.b64decode(packed)).decode()
        except (ValueError, zlib.error):
            continue
        if found.startswith("{") and "dataSource" in found:
            return json.loads(found, parse_constant=wrong)
    raise AssertionError("no data in the page")


DAY = 1_735_689_600_000      # 1 January 2025
KINDS = {
    "category": (pd.Series(["a", None, "b"], dtype="category"), ["a", None, "b"], "nominal"),
    "number category": (pd.Series([1.0, None, 2.0]).astype("category"), [1, None, 2], "quantitative"),
    "whole category": (pd.Series([1, 2, 1]).astype("category"), [1, 2, 1], "quantitative"),
    "infinite": (pd.Series([1.5, np.inf, -np.inf]), [1.5, None, None], "quantitative"),
    "whole with gap": (pd.Series([1, None, 2], dtype="Int64"), [1, None, 2], "quantitative"),
    "yes or no": (pd.Series([True, None, False], dtype="boolean"), [True, None, False], "nominal"),
    "date": (pd.Series(pd.to_datetime(["2025-01-01", None, "2025-01-02"])), [DAY, None, DAY + 86_400_000], "temporal"),
    "month": (pd.Series(pd.period_range("2025-01", periods=3, freq="M")), [DAY, DAY + 31 * 86_400_000, DAY + 59 * 86_400_000], "temporal"),
    "mixed": (pd.Series([1, None, "x"], dtype=object), [1, None, "x"], "nominal"),
}


@pytest.mark.parametrize("name", KINDS)
def test_every_kind_of_column_reaches_the_browser(name):
    values, want, kind = KINDS[name]
    data = inside(walker_page.page(values.to_frame("zz")))
    assert [next(iter(row.values())) for row in data["dataSource"]] == want
    assert data["rawFields"][0]["semanticType"] == kind


def test_columns_with_the_same_name(table):
    twice = pd.concat([table[["æ"]], table[["æ"]]], axis=1)
    assert len(inside(walker_page.page(twice))["dataSource"][0]) == 2


def test_the_page_may_not_fetch_anything(table):
    page = walker_page.page(table)
    assert page.startswith("<meta http-equiv=\"Content-Security-Policy\"") and "http" not in walker_page.ONLY_LOCAL.split("content=")[1]


def test_the_same_table_gives_the_same_page(table):
    """A new page would wipe the chart someone is making."""
    assert walker_page.page(table) == walker_page.page(table.copy())
    assert walker_page.page(table) != walker_page.page(table.assign(t=table.t + pd.Timedelta("1D")))


def test_only_tables_that_are_too_large_are_sampled(monkeypatch, table):
    assert walker_page.sample(table) is table
    monkeypatch.setattr(walker_page, "MOST_VALUES", 60)
    some = walker_page.sample(table)
    assert len(some) == 20 and some.index.is_monotonic_increasing and some.index.isin(table.index).all()


@pytest.mark.parametrize("most,warned", [(1_000_000, False), (500, True)])
def test_it_opens_in_the_app(monkeypatch, tmp_path, most, warned):
    monkeypatch.setattr(walker_page, "MOST_VALUES", most)
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Explore data")
    at.session_state["part2_tab"] = REPORTS
    clean(at.run())
    assert not any("not installed" in i.value for i in at.info)
    assert any("random sample" in w.value for w in at.warning) == warned
