import os
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.runtime.scriptrunner.script_cache import ScriptCache

# AppTest compiles app.py again for every run, which takes longer than the run. The compiled script is shared until the file changes
_compile, _compiled = ScriptCache.get_bytecode, {}


def _bytecode(self, path):
    about = os.stat(path)
    key = (os.path.abspath(path), about.st_mtime_ns, about.st_size)
    if key not in _compiled:
        _compiled[key] = _compile(self, path)
    return _compiled[key]


ScriptCache.get_bytecode = _bytecode


@pytest.fixture(autouse=True)
def _own_settings_do_not_matter(monkeypatch):
    """Tests give the same answer, and do not index someone's own documents, whatever is set on the machine."""
    for name in ("EDA_ML_KNOWLEDGE", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "KAGGLE_API_TOKEN", "KAGGLE_API_KEY", "KAGGLE_KEY", "KAGGLE_USERNAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EDA_ML_ENV", os.devnull + "-none")      # the keys in someone's own .env are never read by a test
    from src.ui import local_ai
    local_ai.forget()              # the language models one test pretends to have are not there in the next
