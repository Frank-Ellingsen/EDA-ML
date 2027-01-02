"""
Demo mode for a public server, where many visitors share one machine: sample data only, and nothing is saved.
demo_app.py turns it on. On your own machine it is off, and the app works as before.
"""
import os
import threading
from contextlib import contextmanager

SAMPLES = ("simulated_erp_oppvekst_2026.csv", "financial_test_data.csv", "Social_Network_Ads.csv")      # small, so every analysis is quick
HIDDEN = frozenset({"Connect files", "Kaggle", "Monitoring", "Courses", "AI assistant"})      # need uploads, saving, a folder or a language model
SQL_SECONDS = 10
NOTE = ("**Online demo** with sample data. It does not save anything. Do not type in anything private. "
        "To try your own CSV file, use the [light version](https://frank-ellingsen.github.io/EDA-ML/), where the file stays in your browser.")


class NotInDemo(ValueError):
    """The pages already show a ValueError as a message."""


def on() -> bool:
    return os.environ.get("EDA_ML_DEMO") == "1"


def no_saving() -> None:
    """First line in everything that writes: what one visitor saves could be seen by the next."""
    if on():
        raise NotInDemo("The online demo does not save anything.")


@contextmanager
def limited(con):
    """A query from a visitor may not use up the server."""
    if not on():
        yield
        return
    con.execute("SET memory_limit = '300MB'")
    con.execute("SET threads = 1")
    stopped = threading.Event()
    timer = threading.Timer(SQL_SECONDS, lambda: (stopped.set(), con.interrupt()))
    timer.start()
    try:
        yield
    except Exception as e:
        if stopped.is_set():
            raise NotInDemo(f"The query was stopped after {SQL_SECONDS} second{'s' if SQL_SECONDS > 1 else ''}, which is the limit in the online demo.") from e
        raise
    finally:
        timer.cancel()
