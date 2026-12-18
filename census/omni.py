"""OMNI2 hourly (NASA SPDF) -> daily Kp_max, Dst_min, F10.7 and the pre-registered geomagnetic gate."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from census.common import CFG, DATA, http_get

BASE = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
SEED = Path(os.environ.get("LAIC_SEED_OMNI", ""))


def _year_file(y):
    p = DATA / "omni2" / f"omni2_{y}.dat"
    if not p.exists():
        s = SEED / f"omni2_{y}.dat"
        p.write_bytes(s.read_bytes() if s.is_file() else http_get(f"{BASE}/omni2_{y}.dat"))
    return p


def daily(y0=2003, y1=2025):
    cache = DATA / "omni2" / f"daily_{y0}_{y1}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    rows = []
    for y in range(y0, y1 + 1):
        for ln in _year_file(y).read_text().splitlines():
            f = ln.split()
            if len(f) < 51:
                continue
            kp, dst, f107 = float(f[38]), float(f[40]), float(f[50])
            rows.append((pd.Timestamp(int(f[0]), 1, 1) + pd.Timedelta(days=int(f[1]) - 1),
                         np.nan if kp >= 99 else kp / 10.0, np.nan if abs(dst) >= 99999 else dst,
                         np.nan if f107 >= 999 else f107))
    h = pd.DataFrame(rows, columns=["date", "kp", "dst", "f107"])
    d = h.groupby("date").agg(kp_max=("kp", "max"), dst_min=("dst", "min"), f107=("f107", "mean"))
    d["disturbed"] = (d.kp_max >= CFG["gate_kp"]) | (d.dst_min <= CFG["gate_dst"])
    d.to_csv(cache)
    return d


if __name__ == "__main__":
    d = daily()
    print(len(d), "days; disturbed fraction", round(d.disturbed.mean(), 3))
    print(d.loc["2016-01-01":"2016-01-02"])
