"""Shared configuration, paths and helpers for the global census (see ANALYSIS_PLAN_CENSUS.md)."""
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import step13_final_pipeline as S13  # noqa: E402  (validated Step 13 functions are reused unchanged)

DATA = Path(os.environ.get("LAIC_CENSUS_DATA", REPO / "census_data"))
OUT = REPO / "census_outputs"
for sub in ("catalog", "ngl_daily", "ionex_grids", "omni2", "era5", "tmp"):
    (DATA / sub).mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

# Directories that may already hold raw files from earlier work (read-only seeds, avoids re-downloading).
SEED_TROP_DIRS = [p for p in os.environ.get("LAIC_SEED_TROP", "").split(os.pathsep) if p]
SEED_IONEX_DIRS = [p for p in os.environ.get("LAIC_SEED_IONEX", "").split(os.pathsep) if p]

CFG = {
    "event_min_mag": 7.0,
    "event_max_depth_km": 70.0,
    "event_start": "2008-01-01",
    "event_end": "2025-07-01",
    "decluster_days": 30,
    "decluster_km": 300.0,
    "k_near": 3, "n_near_candidates": 8, "n_ctrl_candidates": 4,
    "pool_min_years_before": 3,
    "pool_min_nsol": 1500,
    "ctrl_rd_min": 1.5, "ctrl_rd_max": 3.0, "ctrl_km_cap": 6000.0, "ctrl_dlat_max": 10.0,
    "years_before": 4, "years_after": 1, "last_year": 2025,
    "window_len": 10, "min_valid": 8, "target_far": 0.05, "held_out_days": 180, "min_cal": 30,
    "quiet_m_near": 5.5, "quiet_r_near_km": 300.0, "quiet_m_far": 6.5, "quiet_r_far_km": 800.0,
    "quiet_buffer_days": 10, "event_exclusion_days": 30,
    "iono_ctrl_dlon": [-90.0, -45.0, 45.0, 90.0],
    "iono_ref_days": 28, "iono_min_ref": 15,
    "gate_kp": 4.0, "gate_dst": -50.0,
    "night_lt": [0.0, 4.0],
    "alpha_primary": 0.025,
    "seed": 20261218,
}


def rd_km(m):
    return 10.0 ** (0.43 * np.asarray(m, dtype=float))


hav = S13._haversine_km


def plan_sha256():
    p = REPO / "ANALYSIS_PLAN_CENSUS.md"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def http_get(url, timeout=180, tries=3, pause=5.0):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "laic-census/1.0 (research)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last = e
        except Exception as e:  # network error: retry
            last = e
        time.sleep(pause * (k + 1))
    raise last


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


def event_years(t0):
    y = pd.Timestamp(t0).year
    return list(range(y - CFG["years_before"], min(y + CFG["years_after"], CFG["last_year"]) + 1))
