"""Keys for services on the internet. Read from the environment or from `.env` in the project folder, and never written, shown or logged."""
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def _file() -> Path:
    return Path(os.environ.get("EDA_ML_ENV") or ROOT / ".env")


def get(*names: str) -> str | None:
    """The first of `names` that has a value. The environment goes before the file."""
    return find(*names)[0]


def find(*names: str) -> tuple[str | None, str | None]:
    """(key, where it was found). The place can be shown to the user; the key cannot."""
    for n in names:
        if value := os.environ.get(n, "").strip():
            return value, f"{n} in the environment"
    f = _file()
    if f.is_file():
        inside = dotenv_values(f, interpolate=False)
        for n in names:
            if value := (inside.get(n) or "").strip():
                return value, f"{n} in the file {f.name}"
    return None, None
