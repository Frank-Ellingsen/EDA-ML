"""
Caches that compare all the data. Streamlit only compares a random sample of tables from 50,000 rows, so an answer could
stay on screen after a few values had changed. Use these in place of st.cache_data and st.cache_resource.
"""
import hashlib
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import streamlit as st


def _add(h, values):
    """Adds one column, or the row labels, to the fingerprint `h`. The quick ways come first; all of them use every value."""
    kind = values.dtype
    h.update(repr(kind).encode())
    if isinstance(kind, pd.CategoricalDtype):              # repr shortens long lists of categories
        codes = values.codes if isinstance(values, pd.Index) else values.cat.codes
        h.update(codes.to_numpy().tobytes() if isinstance(codes, pd.Series) else codes.tobytes())
        _add(h, kind.categories)
    elif isinstance(kind, np.dtype) and not kind.hasobject:
        h.update(values.to_numpy().tobytes())
    else:
        try:
            text = pa.array(values, from_pandas=True)
            text = text.combine_chunks() if isinstance(text, pa.ChunkedArray) else text
            if not pa.types.is_string(text.type):          # e.g. a column of whole numbers and None
                raise TypeError(text.type)
            for part in text.buffers():
                h.update(b"-" if part is None else part)
        except (TypeError, ValueError, pa.ArrowException):
            h.update(pickle.dumps(values.tolist()))


def table_key(data) -> bytes:
    """A fingerprint of every value, row label, name and type in a table, a column or an array."""
    h = hashlib.sha256()
    if isinstance(data, np.ndarray):
        h.update(repr((data.shape, data.dtype)).encode())
        h.update(pickle.dumps(data) if data.dtype.hasobject else data.tobytes())
        return h.digest()
    frame = isinstance(data, pd.DataFrame)
    names = (list(data.columns), data.columns.names) if frame else data.name
    h.update(repr((data.shape, names, data.index.names)).encode())
    if isinstance(data.index, pd.RangeIndex):
        h.update(repr(data.index).encode())
    else:
        _add(h, data.index)
    for i in range(data.shape[1] if frame else 1):         # by position: two columns can have the same name
        _add(h, data.iloc[:, i] if frame else data)
    return h.digest()


_KEYS = {pd.DataFrame: table_key, pd.Series: table_key, np.ndarray: table_key}


def cache_data(**settings):
    return st.cache_data(hash_funcs=_KEYS, **settings)


def cache_resource(**settings):
    return st.cache_resource(hash_funcs=_KEYS, **settings)
