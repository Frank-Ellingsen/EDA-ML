"""Shared, cached dataset context passed to every workflow view."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd
import streamlit as st

from src.data_pipeline import run_cleaning_pipeline

logger = logging.getLogger(__name__)


@dataclass
class AppContext:
    df_clean: pd.DataFrame
    df_exceptions: pd.DataFrame
    dup_count: int
    active_file_path: str
    selected_file: Optional[str] = None
    uploaded_file: Optional[Any] = None
    num_cols: list = field(default_factory=list)
    cat_cols: list = field(default_factory=list)
    date_cols: list = field(default_factory=list)
    binary_target_cols: list = field(default_factory=list)
    low_card_num_cols: list = field(default_factory=list)
    hue_options: list = field(default_factory=list)
    group_options: list = field(default_factory=list)


@st.cache_data(show_spinner="Loading and cleaning dataset ...", max_entries=3)
def _load_dataset(file_path: str, mtime: float, size: int) -> dict:
    """Run the cleaning pipeline and column-type detection once per file version.

    ``mtime`` and ``size`` are part of the cache key so an edited or re-uploaded
    file invalidates the entry. ``max_entries`` caps memory to three datasets.
    """
    df_clean, df_exceptions, dup_count = run_cleaning_pipeline(file_path)

    num_cols = df_clean.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df_clean.select_dtypes(include=["object", "category"]).columns.tolist()
    date_cols = df_clean.select_dtypes(include=["datetime"]).columns.tolist()

    # Binary 0/1 target columns and low-cardinality numerics usable as hue/group
    binary_target_cols = [
        c for c in num_cols
        if set(df_clean[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
    ]
    low_card_num_cols = [
        c for c in num_cols
        if c not in binary_target_cols and df_clean[c].nunique() <= 5
    ]
    hue_options = list(dict.fromkeys(cat_cols + binary_target_cols + low_card_num_cols))
    group_options = list(dict.fromkeys(hue_options + df_clean.columns.tolist()))

    return dict(
        df_clean=df_clean,
        df_exceptions=df_exceptions,
        dup_count=dup_count,
        num_cols=num_cols,
        cat_cols=cat_cols,
        date_cols=date_cols,
        binary_target_cols=binary_target_cols,
        low_card_num_cols=low_card_num_cols,
        hue_options=hue_options,
        group_options=group_options,
    )


def build_context(file_path: str, selected_file=None, uploaded_file=None) -> AppContext:
    stat = os.stat(file_path)
    payload = _load_dataset(file_path, stat.st_mtime, stat.st_size)
    logger.info("Loaded %s (%d rows)", file_path, len(payload["df_clean"]))
    return AppContext(
        active_file_path=file_path,
        selected_file=selected_file,
        uploaded_file=uploaded_file,
        **payload,
    )
