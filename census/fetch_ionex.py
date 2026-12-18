"""Stage 3: CODE final GIMs (IONEX) -> compact daily grids (12 maps at 00,02,..,22 UTC; 71 lat x 73 lon; int16, 0.1 TECU).

Source: AIUB CODE archive (anonymous HTTP). Old names CODGDDD0.YYI.Z until 2022-11-26, then
COD0OPSFIN_YYYYDDD0000_01D_01H_GIM.INX.gz. Missing grid values (9999) are stored as -1.
"""
import argparse
import os
import gzip
import hashlib
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from census.common import DATA, SEED_IONEX_DIRS, http_get

BASE = "http://www.aiub.unibe.ch/download/CODE"
GRID = DATA / "ionex_grids"
PROV = DATA / "ionex_provenance.csv"
LATS = np.arange(87.5, -87.5 - 1e-9, -2.5)
LONS = np.arange(-180.0, 180.0 + 1e-9, 5.0)
HOURS = list(range(0, 24, 2))
_plock = threading.Lock()


def _decompress(raw, name):
    if name.endswith(".gz"):
        return gzip.decompress(raw).decode("ascii", "ignore")
    if name.endswith(".Z"):
        import unlzw3
        return unlzw3.unlzw(raw).decode("ascii", "ignore")
    return raw.decode("ascii", "ignore")


def parse_ionex(text, day=None):
    """Return int16 array (12, 71, 73) of 0.1-TECU values at even UTC hours, -1 where missing."""
    out = np.full((len(HOURS), len(LATS), len(LONS)), -1, dtype=np.int16)
    lines = text.splitlines()
    exp, i, n, hour, in_map = -1, 0, len(lines), None, False
    while i < n:
        ln = lines[i]
        lab = ln[60:].strip()
        if lab == "EXPONENT":
            exp = int(ln[:6])
        elif lab == "START OF TEC MAP":
            in_map, hour = True, None
        elif lab == "END OF TEC MAP":
            in_map = False
        elif lab.startswith("START OF RMS MAP") or lab.startswith("START OF HEIGHT MAP"):
            break
        elif in_map and lab == "EPOCH OF CURRENT MAP":
            f = [int(x) for x in ln[:36].split()]
            same_day = day is None or (f[0], f[1], f[2]) == (day.year, day.month, day.day)
            hour = f[3] if same_day and f[4] == 0 else None  # skips the 24:00 map (next day) and odd epochs
        elif in_map and lab == "LAT/LON1/LON2/DLON/H":
            lat, lon1, lon2, dlon = float(ln[2:8]), float(ln[8:14]), float(ln[14:20]), float(ln[20:26])
            nl = int(round((lon2 - lon1) / dlon)) + 1
            vals = []
            while len(vals) < nl and i + 1 < n:
                i += 1
                s = lines[i]
                vals += [int(s[k:k + 5]) for k in range(0, len(s.rstrip()), 5) if s[k:k + 5].strip()]
            if hour is not None and hour in HOURS and nl == len(LONS):
                li = int(round((87.5 - lat) / 2.5))
                v = np.array(vals[:nl], dtype=float)
                v = np.where(v >= 9999, -1, np.round(v * 10.0 ** (exp + 1)))
                out[HOURS.index(hour), li, :] = v.astype(np.int16)
        i += 1
    return out


def _names(day):
    yy, ddd = day.strftime("%y"), day.strftime("%j")
    old = f"CODG{ddd}0.{yy}I.Z"
    new = f"COD0OPSFIN_{day.year}{ddd}0000_01D_01H_GIM.INX.gz"
    return [new, old] if day >= pd.Timestamp("2022-11-27") else [old, new]


def fetch_day(day):
    out = GRID / str(day.year) / f"{day.strftime('%j')}.npz"
    if out.exists() or out.with_suffix(".missing").exists():
        return "cached"
    out.parent.mkdir(parents=True, exist_ok=True)
    seed = next((Path(d) / f"CODG_{day.year}_{day.strftime('%j')}.INX" for d in SEED_IONEX_DIRS
                 if (Path(d) / f"CODG_{day.year}_{day.strftime('%j')}.INX").exists()), None)
    try:
        if seed is not None:
            raw, name, origin = seed.read_bytes(), seed.name, f"seed:{seed}"
        else:
            raw = name = None
            for nm in _names(day):
                try:
                    raw, name = http_get(f"{BASE}/{day.year}/{nm}", timeout=120), nm
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        raise
            if raw is None:
                out.with_suffix(".missing").write_text("404")
                return "missing"
            origin = f"{BASE}/{day.year}/{name}"
        grid = parse_ionex(_decompress(raw, name), day)
        if (grid >= 0).mean() < 0.5:
            out.with_suffix(".missing").write_text("unparseable")
            return "bad"
        part = out.with_name(out.stem + f".{threading.get_ident()}.part.npz")
        np.savez_compressed(part, tec=grid)
        os.replace(part, out)
        with _plock:
            pd.DataFrame([dict(day=day.date(), origin=origin, sha256=hashlib.sha256(raw).hexdigest(),
                               n_maps=int((grid[:, 35, 36] >= 0).sum()))]).to_csv(PROV, mode="a", header=not PROV.exists(), index=False)
        return "ok"
    except Exception as e:
        return f"error {e}"


def load_day(day):
    p = GRID / str(day.year) / f"{day.strftime('%j')}.npz"
    if not p.exists():
        return None
    try:
        g = np.load(p)["tec"].astype(float) / 10.0
    except Exception:  # truncated file from an interrupted run: treat as missing
        return None
    g[g < 0] = np.nan
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2004-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    days = pd.date_range(a.start, a.end, freq="D")
    stats = {}
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(fetch_day, d): d for d in days}
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            key = r.split()[0]
            stats[key] = stats.get(key, 0) + 1
            if key == "error":
                print(futs[f].date(), r, flush=True)
            if k % 200 == 0:
                print(f"{k}/{len(days)} {stats}", flush=True)
    print("done", stats)


if __name__ == "__main__":
    main()
