"""The app starts without the libraries that only a few parts use, and reads long text columns by their distinct values."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import automated_eda
from src.data_pipeline import clean_frame

START = """
import sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=120)
at.session_state["select_dataset_sidebar"] = "financial_test_data.csv"
at.session_state["page"] = "Explore data"
at.run()
assert not at.exception, at.exception
import matplotlib.units, pandas
assert pandas.Period in matplotlib.units.registry
print("LOADED", [m for m in ("data_profiling", "pygwalker", "sweetviz") if m in sys.modules])
"""


def test_the_report_libraries_wait_until_they_are_used(request):
    out = subprocess.run([sys.executable, "-c", START], cwd=request.config.rootpath, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    assert "LOADED []" in out.stdout, out.stdout[-500:] + out.stderr[-1500:]


@pytest.mark.parametrize("make", [automated_eda.generate_ydata_report, automated_eda.generate_sweetviz_report])
def test_the_reports_are_still_made(make, tmp_path):
    df = pd.DataFrame({"x": np.arange(60) % 7 * 1.5, "g": ["a", "b", "c"] * 20})
    path = tmp_path / "out" / "report.html"
    make(df, str(path))
    assert path.stat().st_size > 10_000


def plain(s):
    """What cleaning did before: every cell on its own."""
    return s.astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})


COLUMNS = {
    "repeated text": [" north", "south ", "north", None, "", "  ", "nan", "None", np.nan] * 30,
    "all different": [f" value {i} " for i in range(200)],
    "mixed kinds": [1, True, 1.0, "1", " 1 ", None, "x", 0, False] * 30,
    "lists": [[1], [1, 2], "x"] * 20,
    "one value": [" yes "] * 90,
}


@pytest.mark.parametrize("name", COLUMNS)
def test_text_is_cleaned_as_before(name):
    s = pd.Series(COLUMNS[name], dtype=object, name="zz", index=range(5, 5 + len(COLUMNS[name])))
    pd.testing.assert_series_equal(clean_frame(s.to_frame())["zz"], plain(s))


@pytest.mark.parametrize("values", [[None, "", " "] * 50, []])
def test_an_empty_column_stays_empty(values):
    out = clean_frame(pd.DataFrame({"zz": pd.Series(values, dtype=object)}))["zz"]
    assert len(out) == len(values) and out.isna().all() and out.dtype == plain(pd.Series(values, dtype=object)).dtype


def test_repeated_values_are_cleaned_once(monkeypatch):
    from src import data_pipeline
    seen, real = [], data_pipeline._trimmed
    monkeypatch.setattr(data_pipeline, "_trimmed", lambda s: seen.append(len(s)) or real(s))
    clean_frame(pd.DataFrame({"zz": ["red ", " blue", None] * 20_000}))
    assert seen == [2]
