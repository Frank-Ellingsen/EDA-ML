"""Rotating technical log (mlops/app.log). The audit trail lives in the registry database."""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def get_logger(home) -> logging.Logger:
    path = (Path(home) / "app.log").resolve()
    log = logging.getLogger(f"eda_ml.{path}")
    if not log.handlers:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=5, encoding="utf-8", delay=True)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log
