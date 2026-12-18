"""Vectorised re-implementation of step13_final_pipeline.parse_station_trop_zips (same rules, ~20x faster).

Equivalence with the Step 13 parser is asserted in tests/test_census.py on real NGL archives.
"""
import gzip
import zipfile

import numpy as np
import pandas as pd

COLS = ["ZWD_mean", "PWV_mean", "PWV_sig_med", "G_mean", "count"]


def _members(zpath):
    with zipfile.ZipFile(zpath) as z:
        for m in sorted(n for n in z.namelist() if not n.endswith("/")):
            raw = z.read(m)
            yield gzip.decompress(raw).decode("ascii", "ignore") if raw[:2] == b"\x1f\x8b" else raw.decode("ascii", "ignore")


def parse_zip(zpath):
    df5 = parse_zip_epochs(zpath)
    if df5.empty:
        return pd.DataFrame(columns=COLS)
    daily = df5.resample("1D").agg(ZWD_mean=("ZWD_mm", "mean"), PWV_mean=("PWV_mm", "mean"),
                                   PWV_sig_med=("WVSIG_mm", "median"), G_mean=("G_mm", "mean"), count=("PWV_mm", "count"))
    return daily[daily["count"] >= 200].copy()


def parse_zip_epochs(zpath):
    """5-minute records after the Step 13 validity filters (index: epoch time)."""
    ep_l, zwd_l, pwv_l, sig_l, gn_l, ge_l = [], [], [], [], [], []
    for text in _members(zpath):
        in_sol, header, ix = False, [], {}
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("+TROP/SOLUTION"):
                in_sol = True
                continue
            if s.startswith("-TROP/SOLUTION"):
                in_sol = False
                continue
            if in_sol and s.startswith("*SITE"):
                header = s.lstrip("*").split()
                ix = {}
                for pos, tok in enumerate(header):
                    tu = tok.upper()
                    if "EPOCH" in tu:
                        ix["epoch"] = pos
                    elif tu in ("TGNTOT", "TGETOT", "TRWET", "WVAPOR"):
                        ix[tu] = pos
                if "WVAPOR" in ix:
                    ix["WVSIG"] = ix["WVAPOR"] + 1
                continue
            if not (in_sol and header and len(ix) == 6 and s[0] not in "*#%"):
                continue
            p = s.split()
            if len(p) < len(header):
                continue
            ep_l.append(p[ix["epoch"]]); zwd_l.append(p[ix["TRWET"]]); pwv_l.append(p[ix["WVAPOR"]])
            sig_l.append(p[ix["WVSIG"]]); gn_l.append(p[ix["TGNTOT"]]); ge_l.append(p[ix["TGETOT"]])
    if not ep_l:
        return pd.DataFrame()
    num = pd.DataFrame({"zwd": zwd_l, "pwv": pwv_l, "sig": sig_l, "g_n": gn_l, "g_e": ge_l}).apply(pd.to_numeric, errors="coerce")
    ep = pd.Series(ep_l).str.split(":", expand=True)
    if ep.shape[1] < 3:
        return pd.DataFrame()
    yy, doy, sod = (pd.to_numeric(ep[i], errors="coerce") for i in range(3))
    ok = yy.notna() & doy.notna() & sod.notna() & num.notna().all(axis=1)
    yy, doy, sod, num = yy[ok].astype(int), doy[ok].astype(int), np.floor(sod[ok]).astype(np.int64), num[ok]
    year = np.where(yy < 80, 2000 + yy, 1900 + yy)
    base = pd.to_datetime(pd.Series(year).astype(str) + "-01-01").to_numpy()
    dtm = base + ((doy.to_numpy() - 1) * 86400 + sod.to_numpy()).astype("timedelta64[s]")
    m = ((num.pwv > 0) & (num.pwv <= 120) & (num.zwd > -50) & (num.zwd < 800) & (num.g_n.abs() < 50) & (num.g_e.abs() < 50)).to_numpy()
    df5 = pd.DataFrame({"datetime": dtm[m], "ZWD_mm": num.zwd.to_numpy()[m], "PWV_mm": num.pwv.to_numpy()[m],
                        "WVSIG_mm": num.sig.to_numpy()[m], "G_mm": np.hypot(num.g_n.to_numpy()[m], num.g_e.to_numpy()[m])})
    return df5.drop_duplicates("datetime").set_index("datetime").sort_index()
