#Shared helper functions
"""
utils.py
Shared helper functions used across notebooks and scripts.
Author: (Aliakbar Ghafari)
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import os

# def load_raw_csv(path):
#     """
#     Load CSV with robust dtype inference.
#     Args:
#         path (str or Path): Path to csv file.
#     Returns:
#         pandas.DataFrame: loaded DataFrame.
#     Raises:
#         FileNotFoundError: if path does not exist.
#     """
#     p = Path(path)
#     if not p.exists():
#         raise FileNotFoundError(f"{path} not found")
#     return pd.read_csv(p, low_memory=False)

# def ensure_dirs(project_root):
#     """
#     Ensure the project's directories exist.
#     Args:
#         project_root (str or Path): root directory.
#     """
#     p = Path(project_root)
#     for d in ["data/raw", "data/processed", "notebooks", "src", "reports", "reports/slides"]:
#         Path(p / d).mkdir(parents=True, exist_ok=True)

def save_figure(fig, outdir, name, dpi=150):
    """
    Save a Matplotlib figure into outdir.
    Args:
        fig (matplotlib.figure.Figure): figure object.
        outdir (str or Path): directory to save.
        name (str): filename (png).
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    return path

# def numeric_and_categorical(df):
#     """
#     Return lists of numeric and categorical column names.
#     Args:
#         df (DataFrame)
#     Returns:
#         tuple(list, list)
#     """
#     numeric = df.select_dtypes(include=["number"]).columns.tolist()
#     categorical = [c for c in df.columns if c not in numeric]
#     return numeric, categorical
