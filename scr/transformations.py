#Feature engineering & transformations
"""
transformations.py

Feature engineering and transformations.

Functions:
- encode_categoricals
- scale_numeric_features
- create_domain_features
"""

from typing import List, Dict
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np

def encode_categoricals(df: pd.DataFrame, categorical_cols: List[str]=None, drop_first: bool=True) -> pd.DataFrame:
    """
    One-hot encode categorical variables (pandas.get_dummies).

    Args:
        df: DataFrame
        categorical_cols: list or None (auto-detect)
        drop_first: Drop first category to avoid multicollinearity

    Returns:
        DataFrame with encoded variables appended.
    """
    df2 = df.copy()
    if categorical_cols is None:
        categorical_cols = df2.select_dtypes(include=["category", "object"]).columns.tolist()
    if not categorical_cols:
        return df2
    dummies = pd.get_dummies(df2[categorical_cols], dummy_na=False, drop_first=drop_first)
    df2 = pd.concat([df2.drop(columns=categorical_cols), dummies], axis=1)
    return df2

def scale_numeric_features(df: pd.DataFrame, numeric_cols: List[str]=None) -> (pd.DataFrame, Dict):
    """
    Standard scale numeric features; returns scaler info as dict (mean/std).

    Args:
        df: DataFrame
        numeric_cols: list or None (auto-detect)

    Returns:
        (df_scaled, scaler_stats)
    """
    df2 = df.copy()
    if numeric_cols is None:
        numeric_cols = df2.select_dtypes(include=["number"]).columns.tolist()
    scaler = StandardScaler()
    if numeric_cols:
        arr = scaler.fit_transform(df2[numeric_cols].fillna(0))
        df2[[f"{c}_z" for c in numeric_cols]] = arr
    stats = {"mean": scaler.mean_.tolist() if hasattr(scaler, "mean_") else None,
             "scale": scaler.scale_.tolist() if hasattr(scaler, "scale_") else None,
             "cols": numeric_cols}
    return df2, stats

def create_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Placeholder for domain-specific engineering.
    For dielectron data you may want to add features such as:
      - invariant mass (if momenta columns present)
      - transverse momentum (pT) calculations
    This function will try to detect common columns and compute derived features if possible.

    Args:
        df: DataFrame

    Returns:
        df with additional features (if derivable).
    """
    df2 = df.copy()
    # Example: if px, py, pz exist compute p = sqrt(px^2 + py^2 + pz^2)
    if set(["px", "py", "pz"]).issubset(df2.columns):
        df2["p_mag"] = (df2["px"]**2 + df2["py"]**2 + df2["pz"]**2)**0.5
    # Example: if energy and mass available compute gamma
    if "energy" in df2.columns and "mass" in df2.columns:
        df2["gamma"] = df2["energy"] / df2["mass"].replace({0: np.nan})
    return df2
