"""
Finds the texts that fit a mood or a subject in free words, such as "dark" or "feelgood". Matches on meaning with the embedding model in
Ollama on this machine. Reading a text takes about half a second without a graphics card, so what has been read is kept on disk.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from src import assistant as ai

CHARS = 600             # the start of a text says what it is about, and a longer part takes longer to read
MOST, TOP = 5, 5        # phrases at a time, rows per phrase
SECONDS = 0.45          # per text, measured on a laptop without a graphics card
_PHRASES: dict = {}


def phrases(free: str) -> list:
    """The words or phrases between commas, each one once."""
    out = {}
    for p in re.split(r"[,;\n]", free):
        p = p.strip().strip("\"'“”").strip()
        if p:
            out.setdefault(p.casefold(), p)
    return list(out.values())[:MOST]


def _file():
    return ai.home() / "text_vectors.parquet"


def _keys(texts: pd.Series) -> pd.Series:
    """A fingerprint per text, so the file on disk holds no text."""
    return texts.astype(str).str[:CHARS].map(lambda t: hashlib.sha1(t.encode("utf-8", "replace")).hexdigest())


def _known() -> pd.Series:
    f = _file()
    return pd.read_parquet(f).set_index("key").vector if f.exists() else pd.Series(dtype=object)


def vectors(texts: pd.Series) -> pd.DataFrame:
    """One row per text that has been read, with the index of `texts`."""
    t = texts.dropna()
    known, keys = _known(), _keys(t)
    keys = keys[keys.isin(known.index)]
    return pd.DataFrame(np.vstack(known[keys].to_list()) if len(keys) else np.zeros((0, 1)), index=keys.index)


def read(texts: pd.Series, progress=None, batch: int = 16) -> None:
    """Reads the texts that are new, and saves along the way, so a stopped run goes on where it was."""
    t = texts.dropna().astype(str).str[:CHARS]
    keys, known = _keys(t), _known()
    new = pd.Series(t.to_numpy(), index=keys.to_numpy())
    new = new[~new.index.duplicated() & ~new.index.isin(known.index)]
    for i in range(0, len(new), batch):
        part = new.iloc[i:i + batch]
        v = ai.embed([f"search_document: {x}" for x in part])
        if v is None:
            raise ValueError("Ollama stopped answering. What has been read is kept, so press the button again to go on.")
        known = pd.concat([known, pd.Series(list(v), index=part.index, dtype=object)])
        known.rename("vector").rename_axis("key").reset_index().to_parquet(_file(), index=False)
        if progress:
            progress(min(1.0, (i + len(part)) / len(new)))


def phrase_vector(phrase: str) -> np.ndarray | None:
    """None when Ollama or the model is not there."""
    if phrase not in _PHRASES:
        v = ai.embed([f"search_query: {phrase}"])
        if v is None:
            return None
        if len(_PHRASES) > 200:
            _PHRASES.clear()
        _PHRASES[phrase] = v[0]
    return _PHRASES[phrase]


def match(read_texts: pd.DataFrame, phrase: np.ndarray) -> pd.Series:
    """How close each text is in meaning. Only good for comparing texts: also texts that do not fit get a middling number."""
    return pd.Series(read_texts.to_numpy(float) @ np.asarray(phrase, float), index=read_texts.index).round(3)


def best(df: pd.DataFrame, score: pd.Series, top: int = TOP) -> pd.DataFrame:
    """The whole rows that fit best, with the match first."""
    score = score.dropna().sort_values(ascending=False, kind="stable").head(top)
    name = "Match" if "Match" not in df else "Match with the words"
    out = df.loc[score.index].copy()
    out.insert(0, name, score)
    return out
