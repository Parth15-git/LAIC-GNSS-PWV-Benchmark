"""
investigation2/data_loader.py
Enforces discrete 3-state quality masking without temporal interpolation.
"""
from enum import IntEnum
import numpy as np
import pandas as pd
from pathlib import Path


class QualityFlag(IntEnum):
    MISSING = 0
    INVALID = 1
    VALID = 2


def load_atmospheric_composition_series(csv_path: Path) -> pd.DataFrame:
    """
    Loads Sentinel-5P daily trace gas series.
    Missing dates remain NaN with QualityFlag.MISSING.
    Unscreened or negative values (e.g. unphysical SO2) are flagged as INVALID.
    NEVER calls .interpolate(), .ffill(), or .bfill().
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Trace gas dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Required gas channels
    channels = ["CO", "CH4", "NO2", "SO2"]
    
    for ch in channels:
        if ch not in df.columns:
            continue
        
        flag_col = f"{ch}_quality"
        df[flag_col] = QualityFlag.VALID
        
        # Explicit missingness
        df.loc[df[ch].isna(), flag_col] = QualityFlag.MISSING
        
        # Domain quality screening: negative physical columns flagged invalid
        if ch == "SO2":
            # Native L2 screening will replace this; pilot sanity screen
            df.loc[df[ch] < 0, flag_col] = QualityFlag.INVALID

    return df