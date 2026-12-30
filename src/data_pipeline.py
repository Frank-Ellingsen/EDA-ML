import csv
import glob
import hashlib
import json
import os

import duckdb
import numpy as np
import pandas as pd

from src import infer

CLEAN_VERSION = 4   # raise when the cleaning rules change, so old cache files are ignored


def run_sql(df: pd.DataFrame | dict, query: str) -> pd.DataFrame:
    """Runs a query against `df` as the table df_clean, or against {name: table}, without access to files, network or extensions."""
    con = duckdb.connect(config={"enable_external_access": "false"})
    try:
        for name, table in (df if isinstance(df, dict) else {"df_clean": df}).items():
            # Categories go in as text: comparing with a value that is not a category, or joining texts, must work as usual
            con.register(name, table.astype({c: object for c in table.columns if isinstance(table[c].dtype, pd.CategoricalDtype)}))
        con.execute("SET lock_configuration = true")
        return con.execute(query).df()
    finally:
        con.close()


def _separator(header: str) -> str:
    """The separator in the header line. A file with one column has none, and must not be split on a letter."""
    try:
        return csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
    except csv.Error:
        return max(",;\t|", key=header.count)


def read_and_clean(file_path) -> pd.DataFrame:
    """Reads CSV, Excel or Parquet and turns text that holds numbers or dates into numbers and dates. Keeps every row."""
    file_path = str(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    file_ext = os.path.splitext(file_path)[1].lower()

    if file_ext == '.csv':
        try:
            with open(file_path, encoding='utf-8-sig', newline='') as f:
                sep = _separator(next((line for line in f if line.strip()), ''))
            df = pd.read_csv(file_path, sep=sep, skipinitialspace=True, encoding='utf-8-sig', low_memory=False, float_precision='round_trip')
        except Exception:
            df = pd.read_csv(file_path, encoding='latin1')
    elif file_ext in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    elif file_ext == '.parquet':
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_ext}")
    return clean_frame(df)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Turns text that holds numbers or dates into numbers and dates."""
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip().replace({'nan': np.nan, 'None': np.nan, '': np.nan})
        if df[col].dtype != object:     # column was empty
            continue
        numbers = infer.parse_numbers(df[col])
        if numbers is not None:
            df[col] = numbers
    return infer.convert_dates(df)


def run_cleaning_pipeline(file_path: str):
    """
    Cleans a dataset. Returns (all rows, rows that repeat an earlier row, their count). Nothing is removed: two equal
    rows can be two sales or two people, so removing them is the user's choice.
    The Parquet cache is keyed on file content, so a new file with an old name is read again.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    with open(file_path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()[:16]

    cache_dir = os.path.join(os.path.dirname(file_path), "cache")
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.join(cache_dir, f"{os.path.basename(file_path)}.")
    base = f"{stem}{digest}.v{CLEAN_VERSION}"
    files = [f"{base}.clean.parquet", f"{base}.duplicates.parquet"]
    if all(os.path.exists(p) for p in files):
        try:
            clean_df, exceptions_df = (pd.read_parquet(p) for p in files)
            return clean_df, exceptions_df, len(exceptions_df)
        except Exception:
            pass    # unreadable cache: read the source again

    df = read_and_clean(file_path)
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
