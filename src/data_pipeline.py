import os
import shutil
import duckdb
import pandas as pd
import numpy as np

def run_sql(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Runs a query against `df` as the table df_clean, without access to files, network or extensions."""
    con = duckdb.connect(config={"enable_external_access": "false"})
    try:
        con.register("df_clean", df)
        con.execute("SET lock_configuration = true")
        return con.execute(query).df()
    finally:
        con.close()


def run_cleaning_pipeline(file_path: str):
    """
    Cleans and standardizes raw financial/audit datasets.
    Supports CSV, XLSX, and Parquet files.
    Uses Parquet or CSV caching when available, with automatic fallback
    if pyarrow/fastparquet is missing in the local environment.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    filename = os.path.basename(file_path)
    file_ext = os.path.splitext(filename)[1].lower()
    
    cache_dir = os.path.join(os.path.dirname(file_path), "cache") if os.path.dirname(file_path) else "cache"
    os.makedirs(cache_dir, exist_ok=True)
    
    parquet_cache_path = os.path.join(cache_dir, f"{filename}_clean.parquet")
    csv_cache_path = os.path.join(cache_dir, f"{filename}_clean.csv")

    # Check Parquet availability in local Python environment
    has_parquet = False
    try:
        import pyarrow
        has_parquet = True
    except ImportError:
        try:
            import fastparquet
            has_parquet = True
        except ImportError:
            has_parquet = False

    # 1. Try reading from cache
    if has_parquet and os.path.exists(parquet_cache_path):
        try:
            clean_df = pd.read_parquet(parquet_cache_path)
            exceptions_df = pd.DataFrame()
            dup_count = 0
            return clean_df, exceptions_df, dup_count
        except Exception:
            pass

    if os.path.exists(csv_cache_path):
        try:
            clean_df = pd.read_csv(csv_cache_path)
            exceptions_df = pd.DataFrame()
            dup_count = 0
            return clean_df, exceptions_df, dup_count
        except Exception:
            pass

    # 2. Read raw file
    if file_ext == '.csv':
        try:
            df = pd.read_csv(file_path, sep=None, engine='python', encoding='utf-8-sig')
        except Exception:
            df = pd.read_csv(file_path, encoding='latin1')
    elif file_ext in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    elif file_ext == '.parquet':
        if not has_parquet:
            raise ImportError(
                "Missing optional dependency 'pyarrow' or 'fastparquet' required for Parquet files. "
                "Please run in your terminal: pip install pyarrow"
            )
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_ext}")

    # 3. Clean raw dataframe
    df_raw = df.copy()
    
    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include=['object']).columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({'nan': np.nan, 'None': np.nan, '': np.nan})

    # Convert Norwegian number strings if needed (e.g. "1.234,56" -> 1234.56)
    for col in df.columns:
        if df[col].dtype == 'object':
            sample_val = df[col].dropna().astype(str).head(10)
            if sample_val.str.contains(r'^-?\d{1,3}(?:\.\d{3})*,\d+$', regex=True).any():
                df[col] = df[col].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False)
                df[col] = pd.to_numeric(df[col], errors='coerce')

    # Detect duplicates
    dup_mask = df.duplicated()
    dup_count = int(dup_mask.sum())
    clean_df = df.drop_duplicates().copy()
    exceptions_df = df[dup_mask].copy() if dup_count > 0 else pd.DataFrame()

    # 4. Save to cache safely
    if has_parquet:
        try:
            clean_df.to_parquet(parquet_cache_path, index=False)
        except Exception:
            clean_df.to_csv(csv_cache_path, index=False)
    else:
        clean_df.to_csv(csv_cache_path, index=False)

    return clean_df, exceptions_df, dup_count
