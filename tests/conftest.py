import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _own_settings_do_not_matter(monkeypatch):
    """Tests give the same answer, and do not index someone's own documents, whatever is set on the machine."""
    monkeypatch.delenv("EDA_ML_KNOWLEDGE", raising=False)
