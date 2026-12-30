import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import List, Tuple, Dict, Optional


def scale_frames(
    fit_on: pd.DataFrame,
    cols: List[str],
    method: str,
    frames: List[Optional[pd.DataFrame]]
) -> List[Optional[pd.DataFrame]]:
    """
    Fits the scaler on `fit_on` (the training rows) only and applies it to every frame.
    Returns scaled copies; None stays None.
    """
    scaler = StandardScaler() if method.startswith("StandardScaler") else MinMaxScaler()
    scaler.fit(fit_on[cols])
    out = []
    for frame in frames:
        if frame is not None:
            scaled = pd.DataFrame(scaler.transform(frame[cols]), columns=cols, index=frame.index)
            frame = frame.assign(**{c: scaled[c] for c in cols})
        out.append(frame)
    return out


def apply_math_calculation(
    df: pd.DataFrame,
    col1: str,
    col2: str,
    operation: str,
    new_col_name: Optional[str] = None
) -> Tuple[pd.DataFrame, str]:
    """
    Performs arithmetic calculations between two numeric columns.
    Supported operations: 'Add (+)', 'Subtract (-)', 'Multiply (*)', 'Ratio / Division (/)'
    """
    res_df = df.copy()
    if not new_col_name:
        op_symbol = {'Add (+)': 'plus', 'Subtract (-)': 'minus', 'Multiply (*)': 'times', 'Ratio / Division (/)': 'div_by'}.get(operation, 'op')
        new_col_name = f"{col1}_{op_symbol}_{col2}"

    if operation == 'Add (+)':
        res_df[new_col_name] = res_df[col1] + res_df[col2]
    elif operation == 'Subtract (-)':
        res_df[new_col_name] = res_df[col1] - res_df[col2]
    elif operation == 'Multiply (*)':
        res_df[new_col_name] = res_df[col1] * res_df[col2]
    elif operation == 'Ratio / Division (/)':
        res_df[new_col_name] = np.where(res_df[col2] != 0, res_df[col1] / res_df[col2], 0.0)
    
    return res_df, new_col_name


def apply_curve_transformation(
    df: pd.DataFrame,
    col: str,
    transform_type: str,
    new_col_name: Optional[str] = None
) -> Tuple[pd.DataFrame, str]:
    """
    Applies non-linear or curve transformations to a numerical column.
    Supported types: 'Log (log1p)', 'Square Root (sqrt)', 'Square (x^2)', 'Cube (x^3)', 'Sigmoid (S-Curve)'
    """
    res_df = df.copy()
    if not new_col_name:
        suffix = transform_type.split()[0].lower()
        new_col_name = f"{col}_{suffix}"

    valid_vals = res_df[col].fillna(0)

    if transform_type == 'Log (log1p)':
        # Ensure non-negative input
        min_val = valid_vals.min()
        shift = abs(min_val) if min_val < 0 else 0
        res_df[new_col_name] = np.log1p(valid_vals + shift)
    elif transform_type == 'Square Root (sqrt)':
        min_val = valid_vals.min()
        shift = abs(min_val) if min_val < 0 else 0
        res_df[new_col_name] = np.sqrt(valid_vals + shift)
    elif transform_type == 'Square (x^2)':
        res_df[new_col_name] = valid_vals ** 2
    elif transform_type == 'Cube (x^3)':
        res_df[new_col_name] = valid_vals ** 3
    elif transform_type == 'Sigmoid (S-Curve)':
        # Standardize first then apply logistic sigmoid 1 / (1 + exp(-z))
        mean_v = valid_vals.mean()
        std_v = valid_vals.std() if valid_vals.std() != 0 else 1.0
        z = (valid_vals - mean_v) / std_v
        res_df[new_col_name] = 1.0 / (1.0 + np.exp(-z))
    
    return res_df, new_col_name


def apply_datetime_features(
    df: pd.DataFrame,
    date_col: str
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Extracts date/time features from a datetime column.
    Extracts: Year, Month, Day, DayOfWeek, Quarter, Is_Weekend, Days_Elapsed
    """
    res_df = df.copy()
    new_cols = []
    
    dt_series = pd.to_datetime(res_df[date_col], errors='coerce')
    
    y_col = f"{date_col}_year"
    m_col = f"{date_col}_month"
    d_col = f"{date_col}_day"
    dow_col = f"{date_col}_dayofweek"
    q_col = f"{date_col}_quarter"
    w_col = f"{date_col}_is_weekend"
    el_col = f"{date_col}_days_elapsed"

    res_df[y_col] = dt_series.dt.year
    res_df[m_col] = dt_series.dt.month
    res_df[d_col] = dt_series.dt.day
    res_df[dow_col] = dt_series.dt.dayofweek
    res_df[q_col] = dt_series.dt.quarter
    res_df[w_col] = dt_series.dt.dayofweek.isin([5, 6]).astype(int)
    
    min_date = dt_series.min()
    if pd.notna(min_date):
        res_df[el_col] = (dt_series - min_date).dt.days
        new_cols.append(el_col)
        
    new_cols.extend([y_col, m_col, d_col, dow_col, q_col, w_col])
    return res_df, new_cols


def apply_group_aggregation_features(
    df: pd.DataFrame,
    group_col: str,
    num_col: str,
    agg_func: str = 'mean',
    include_diff: bool = True
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Calculates group aggregations (e.g. mean salary by department) and appends them as new features.
    Also optionally calculates difference from group mean (col - group_agg).
    """
    res_df = df.copy()
    added_cols = []
    
    agg_col_name = f"{num_col}_{agg_func}_by_{group_col}"
    group_stats = res_df.groupby(group_col, observed=True)[num_col].transform(agg_func)
    res_df[agg_col_name] = group_stats
    added_cols.append(agg_col_name)

    if include_diff:
        diff_col_name = f"{num_col}_diff_from_{group_col}_{agg_func}"
        res_df[diff_col_name] = res_df[num_col] - res_df[agg_col_name]
        added_cols.append(diff_col_name)

    return res_df, added_cols


def apply_category_mapping(
    df: pd.DataFrame,
    cat_col: str,
    method: str = 'Frequency Encoding',
    target_col: Optional[str] = None
) -> Tuple[pd.DataFrame, str]:
    """
    Applies advanced category mapping:
    - Frequency Encoding (replaces category with occurrence count/frequency)
    - Target / Mean Encoding (replaces category with mean of target y)
    - Ordinal Frequency Ranking (0, 1, 2... based on popularity)
    """
    res_df = df.copy()
    new_col_name = f"{cat_col}_{method.lower().replace(' ', '_')}"
    if isinstance(res_df[cat_col].dtype, pd.CategoricalDtype):      # a mapped category is still a category, not a number
        res_df[cat_col] = res_df[cat_col].astype(object)

    if method == 'Frequency Encoding':
        freq = res_df[cat_col].value_counts(normalize=True)
        res_df[new_col_name] = res_df[cat_col].map(freq).fillna(0.0)

    elif method == 'Ordinal Frequency Rank':
        ranks = {cat: i for i, cat in enumerate(res_df[cat_col].value_counts().index)}
        res_df[new_col_name] = res_df[cat_col].map(ranks).fillna(-1)

    elif method == 'Target / Mean Encoding' and target_col and target_col in res_df.columns:
        # Calculate target mean per category
        target_means = res_df.groupby(cat_col, observed=True)[target_col].mean()
        global_mean = res_df[target_col].mean()
        res_df[new_col_name] = res_df[cat_col].map(target_means).fillna(global_mean)

    else:
        # Fallback to frequency rank
        ranks = {cat: i for i, cat in enumerate(res_df[cat_col].value_counts().index)}
        res_df[new_col_name] = res_df[cat_col].map(ranks).fillna(-1)

    return res_df, new_col_name
