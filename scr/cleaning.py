#Cleaning functions
"""
cleaning.py
Cleaning functions for dielectron data.
Functions:
    - clean_missing_values
    - cap_outliers_iqr
    - fix_dtypes
    - save_processed_df
"""

from typing import List, Dict, Tuple
import pandas as pd
import numpy as np

def clean_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    numeric_thresh: float = 0.2,
    cat_strategy: str = "mode",
    cat_thresh: float = 0.2
) -> Tuple[pd.DataFrame, Dict]:
    """
    Impute missing values using simple, documented rules.

    Numeric columns:
        - if missing proportion < numeric_thresh: impute with median (or mean)
        - else: leave as-is (caller can decide to drop)
    Categorical columns:
        - if missing proportion < cat_thresh: impute with mode
        - else: fill with string 'Missing'

    Args:
        df: pandas.DataFrame
        numeric_strategy: "median" or "mean"
        numeric_thresh: float between 0 and 1
        cat_strategy: "mode" (only supported)
        cat_thresh: float between 0 and 1

    Returns:
        (df_imputed, imputation_summary)
    """
    df2 = df.copy()
    numeric = df2.select_dtypes(include=["number"]).columns.tolist()
    cat = [c for c in df2.columns if c not in numeric]
    summary = {"numeric": {}, "categorical": {}}

    for col in numeric:
        pct = df2[col].isnull().mean()
        if pct == 0:
            summary["numeric"][col] = ("none", 0.0)
            continue
        if pct < numeric_thresh:
            if numeric_strategy == "median":
                val = df2[col].median()
            elif numeric_strategy == "mean":
                val = df2[col].mean()
            else:
                raise ValueError("Unsupported numeric_strategy")
            df2[col] = df2[col].fillna(val)
            summary["numeric"][col] = (numeric_strategy, float(val))
        else:
            summary["numeric"][col] = ("left_as_is", float(pct))

    for col in cat:
        pct = df2[col].isnull().mean()
        if pct == 0:
            summary["categorical"][col] = ("none", 0.0)
            continue
        if pct < cat_thresh:
            mode = df2[col].mode()
            mode_val = mode.iloc[0] if not mode.empty else "Missing"
            df2[col] = df2[col].fillna(mode_val)
            summary["categorical"][col] = ("mode", str(mode_val))
        else:
            df2[col] = df2[col].fillna("Missing")
            summary["categorical"][col] = ("filled_Missing", float(pct))

    return df2, summary

def cap_outliers_iqr(df: pd.DataFrame, numeric_cols: List[str]=None) -> Tuple[pd.DataFrame, Dict]:
    """
    Cap numeric columns using IQR rule.

    Args:
        df: DataFrame
        numeric_cols: list of numeric columns (default: auto-detected)

    Returns:
        (df_capped, outlier_info)
    """
    df2 = df.copy()
    if numeric_cols is None:
        numeric_cols = df2.select_dtypes(include=["number"]).columns.tolist()
    info = {}
    for col in numeric_cols:
        s = df2[col].dropna()
        if s.empty:
            info[col] = {"lower": None, "upper": None, "n_outliers": 0}
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_out = ((df2[col] < lower) | (df2[col] > upper)).sum()
        df2[col] = df2[col].clip(lower, upper)
        info[col] = {"lower": float(lower), "upper": float(upper), "n_outliers": int(n_out)}
    return df2, info

def fix_dtypes(df: pd.DataFrame, cat_as_category: bool=True) -> pd.DataFrame:
    """
    Convert object-like small-cardinality columns to category dtype.

    Args:
        df: DataFrame
        cat_as_category: whether to convert object dtypes to 'category'

    Returns:
        DataFrame with adjusted dtypes.
    """
    df2 = df.copy()
    if cat_as_category:
        for col in df2.select_dtypes(include=["object"]).columns:
            # Convert if unique fraction less than 0.5 or number of uniques small
            nunique = df2[col].nunique(dropna=False)
            frac = nunique / max(1, len(df2))
            if nunique < 100 or frac < 0.5:
                df2[col] = df2[col].astype("category")
    return df2

def save_processed_df(df: pd.DataFrame, path):
    """
    Save processed dataframe to CSV.

    Args:
        df: DataFrame
        path: str or Path
    """
    df.to_csv(path, index=False)
