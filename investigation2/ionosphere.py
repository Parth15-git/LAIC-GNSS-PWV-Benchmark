"""
investigation2/ionosphere.py
Regional dual-frequency GNSS ionospheric metrics and domain aggregation.
"""
from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IonosphericObservation:
    epoch_utc: str
    prn: str
    stec: float          # Slant TEC in TECU (1 TECU = 10^16 e-/m^2)
    vtec: float          # Vertical TEC mapped at IPP (350 km altitude)
    rot: float           # Rate of TEC change: d(sTEC)/dt [TECU/min]
    elevation_deg: float


def compute_vertical_mapping_factor(elevation_deg: float, h_ion_km: float = 350.0, r_earth_km: float = 6371.0) -> float:
    """
    Computes single-layer ionospheric mapping factor at IPP height.
    F(z) = cos(z') where sin(z') = (R / (R + h)) * sin(z)
    """
    zenith_rad = np.radians(90.0 - elevation_deg)
    sin_z_prime = (r_earth_km / (r_earth_km + h_ion_km)) * np.sin(zenith_rad)
    cos_z_prime = np.sqrt(1.0 - sin_z_prime**2)
    return float(cos_z_prime)


def compute_roti(rot_series: pd.Series, window_samples: int = 10) -> float:
    """
    Computes Rate of TEC Index (ROTI) over a sliding window:
    ROTI = sqrt( <ROT^2> - <ROT>^2 )
    """
    rot_clean = rot_series.dropna()
    if len(rot_clean) < window_samples:
        return np.nan
    mean_rot = rot_clean.mean()
    mean_rot_sq = (rot_clean**2).mean()
    var = mean_rot_sq - (mean_rot**2)
    return float(np.sqrt(max(0.0, var)))


def collapse_ionospheric_domain(vtec_hit: bool, rot_hit: bool, roti_hit: bool) -> Dict[str, Any]:
    """
    Enforces Rule 4: Correlated ionospheric metrics (VTEC, ROT, ROTI) cannot
    be counted as multiple independent domain confirmations.
    They collapse strictly into a single binary domain state.
    """
    raw_hits = [vtec_hit, rot_hit, roti_hit]
    domain_triggered = any(raw_hits)
    
    return {
        "domain_name": "Ionosphere_GNSS",
        "domain_triggered": domain_triggered,
        "active_submetrics": sum(raw_hits),
        "independent_credit": 1 if domain_triggered else 0  # Capped at 1
    }