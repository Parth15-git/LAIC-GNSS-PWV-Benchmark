
"""
investigation2/space_weather.py
OMNIWeb solar and geomagnetic disturbance gating for ionospheric channels.
Enforces strict screening against geomagnetic storm contamination.
"""
from enum import IntEnum
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


class SpaceWeatherState(IntEnum):
    QUIET = 1
    DISTURBED = 2
    MISSING = 0


class SpaceWeatherGate:
    """
    Standard space-weather gating criteria:
    - Kp index: Disturbed if max(Kp) >= 3.0 (or daily Ap >= 15)
    - Dst index: Disturbed if min(Dst) <= -30 nT
    - AE index: Disturbed if max(AE) >= 500 nT (or auroral electrojet burst)
    """
    def __init__(self, kp_thresh: float = 3.0, dst_thresh: float = -30.0, ae_thresh: float = 500.0):
        self.kp_thresh = kp_thresh
        self.dst_thresh = dst_thresh
        self.ae_thresh = ae_thresh

    def evaluate_daily_state(self, row: pd.Series) -> SpaceWeatherState:
        kp = row.get("kp_max")
        dst = row.get("dst_min")
        ae = row.get("ae_max")

        # If core indices are completely missing, return MISSING
        if pd.isna(kp) and pd.isna(dst):
            return SpaceWeatherState.MISSING

        # Disturbance checks
        if pd.notna(kp) and kp >= self.kp_thresh:
            return SpaceWeatherState.DISTURBED
        if pd.notna(dst) and dst <= self.dst_thresh:
            return SpaceWeatherState.DISTURBED
        if pd.notna(ae) and ae >= self.ae_thresh:
            return SpaceWeatherState.DISTURBED

        return SpaceWeatherState.QUIET

    def screen_ionospheric_series(self, df_iono: pd.DataFrame, df_sw: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Merges daily ionospheric metrics with space weather indices.
        Applies geomagnetic mask: any day classified as DISTURBED sets
        the ionospheric quality flag to INVALID (geomagnetically confounded).
        """
        merged = df_iono.copy()
        if df_sw is not None and df_sw is not df_iono:
            overlap = [c for c in df_sw.columns if c in merged.columns and c != "date"]
            df_sw_clean = df_sw.drop(columns=overlap)
            merged = pd.merge(merged, df_sw_clean, on="date", how="left")

        merged["sw_state"] = merged.apply(self.evaluate_daily_state, axis=1)

        if "iono_quality" not in merged.columns:
            merged["iono_quality"] = 2  # default valid

        # Invalidate any ionospheric readings on geomagnetically disturbed days
        disturbed_mask = merged["sw_state"] == SpaceWeatherState.DISTURBED
        merged.loc[disturbed_mask, "iono_quality"] = 1  # QualityFlag.INVALID
        merged.loc[disturbed_mask, "gate_reason"] = "GEOMAGNETIC_DISTURBANCE"

        return merged

