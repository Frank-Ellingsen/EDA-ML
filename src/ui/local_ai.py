"""Which language models this machine has. Asking Ollama takes a second or two, so the answer is kept for a short while and not fetched on every click."""

import time

from src import assistant as ai
from src.ui.cache import cache_data

KEEP = 30          # seconds; a model that is started or stopped is seen after this


class _Off(Exception):
    """No model answered. Raised so that it is not kept: someone who starts Ollama sees it on the next click."""


@cache_data(ttl=KEEP, max_entries=1, show_spinner=False)
def _running() -> tuple:
    found = ai.models()
    if not found:
        raise _Off
    return found, ai.loaded()


_doubt = [0.0]     # until then, every answer is fetched


def _now() -> tuple:
    if time.monotonic() < _doubt[0]:
        found = ai.models()
        return found, ai.loaded() if found else set()
    try:
        return _running()
    except _Off:
        return [], set()


def models() -> list:
    """(name, size) of the installed chat models, smallest first. Empty when Ollama is not running."""
    return _now()[0]


def loaded() -> set:
    """Names of the models that are in memory."""
    return _now()[1]


def failed() -> None:
    """A model did not answer, so it may have been stopped. What is kept cannot be trusted for a while."""
    _running.clear()
    _doubt[0] = time.monotonic() + KEEP


def forget() -> None:
    """As when the app starts."""
    _running.clear()
    _doubt[0] = 0.0
