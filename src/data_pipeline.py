import glob
import hashlib
import json
import os

import duckdb
import numpy as np
import pandas as pd

from src import demo, infer, reader

CLEAN_VERSION = 6   # raise when the cleaning rules change, so old cache files are ignored


def run_sql(df: pd.DataFrame | dict, query: str) -> pd.DataFrame:
    """Runs a query against `df` as the table df_clean, or against {name: table}, without access to files, network or extensions."""
    con = duckdb.connect(config={"enable_external_access": "false"})
    try:
        for name, table in (df if isinstance(df, dict) else {"df_clean": df}).items():
            # Categories go in as text: comparing with a value that is not a category, or joining texts, must work as usual
            con.register(name, table.astype({c: object for c in table.columns if isinstance(table[c].dtype, pd.CategoricalDtype)}))
        with demo.limited(con):
            con.execute("SET lock_configuration = true")
            return con.execute(query).df()
    finally:
        con.close()


def read_and_clean(file_path, plan: reader.Layout | None = None) -> pd.DataFrame:
    """Reads CSV, Excel or Parquet and turns text that holds numbers or dates into numbers and dates. Keeps every row."""
    file_path = str(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    return clean_frame(reader.read(file_path, plan))


def _trimmed(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().replace({'nan': np.nan, 'None': np.nan, '': np.nan})


def _clean_text(s: pd.Series) -> pd.Series:
    """Text without spaces around it, and real gaps for empty values. Each distinct text is trimmed once."""
    # Text only: factorize sees 1, 1.0 and True as the same value
    if pd.api.types.infer_dtype(s, skipna=True) != "string":
        return _trimmed(s)
    codes, distinct = pd.factorize(s)
    if len(distinct) > 0.5 * len(s):
        return _trimmed(s)
    values = np.append(_trimmed(pd.Series(distinct, dtype=object)).to_numpy(dtype=object), np.nan)      # code -1, a gap, is the last
    out = pd.Series(values[codes], index=s.index, name=s.name, dtype=object)
    return out if out.notna().any() else out.astype(float)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Turns text that holds numbers or dates into numbers and dates."""
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = _clean_text(df[col])
        if df[col].dtype != object:     # column was empty
            continue
        numbers = infer.parse_numbers(df[col])
        if numbers is not None:
            df[col] = numbers
    return infer.convert_dates(df)


def run_cleaning_pipeline(file_path: str, plan: reader.Layout | None = None):
    """
    Cleans a dataset. Returns (all rows, rows that repeat an earlier row, their count). Nothing is removed: two equal
    rows can be two sales or two people, so removing them is the user's choice.
    The Parquet cache is keyed on file content, so a new file with an old name is read again. `plan` is how to read the
    file (see reader.layout); a sheet or header row that someone chose gets a cache of its own.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    with open(file_path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()[:16]

    cache_dir = os.path.join(os.path.dirname(file_path), "cache")
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.join(cache_dir, f"{os.path.basename(file_path)}.")
    chosen = f".{hashlib.sha256(repr((plan.sheet, plan.header, plan.table)).encode()).hexdigest()[:8]}" if plan and plan.chosen else ""
    base = f"{stem}{digest}{chosen}.v{CLEAN_VERSION}"
    files = [f"{base}.clean.parquet", f"{base}.duplicates.parquet"]
    if all(os.path.exists(p) for p in files):
        try:
            clean_df, exceptions_df = (pd.read_parquet(p) for p in files)
            return clean_df, exceptions_df, len(exceptions_df)
        except Exception:
            pass    # unreadable cache: read the source again

    df = read_and_clean(file_path, plan)
    dup_mask = df.duplicated()
    clean_df, exceptions_df = df, df[dup_mask].copy()

    for old in glob.glob(glob.escape(stem) + "*.v*.parquet"):   # earlier versions of the same file
        os.remove(old)
    try:
        clean_df.to_parquet(files[0], index=False)
        exceptions_df.to_parquet(files[1], index=False)
    except Exception:       # e.g. mixed types in one column: work without cache
        for p in files:
            if os.path.exists(p):
                os.remove(p)
    return clean_df, exceptions_df, len(exceptions_df)
