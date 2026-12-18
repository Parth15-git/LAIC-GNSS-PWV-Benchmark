"""Stage 2: fetch NGL IGS20 SINEX_TRO station-years, reduce to daily means, choose stations by data availability.

Only data AVAILABILITY decides which candidate stations are used (plan section 2); PWV values are not inspected.
Raw zips are parsed with the unchanged Step 13 parser and then deleted; URL, size and SHA-256 are logged.
"""
import argparse
import hashlib
import os
import shutil
import urllib.error
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from census.common import CFG, DATA, OUT, S13, SEED_TROP_DIRS, event_years, http_get
from census.fastparse import parse_zip

NGL = "https://geodesy.unr.edu/gps_timeseries/IGS20/trop"
DAILY = DATA / "ngl_daily"
def _log(rec):
    """One provenance file per process (no cross-process append races); merged by main()."""
    prov = DATA / f"ngl_provenance_{os.getpid()}.csv"
    pd.DataFrame([rec]).to_csv(prov, mode="a", header=not prov.exists(), index=False)


def station_year(stn, year):
    """Daily DataFrame for one station-year (cached). Empty frame if NGL has no file."""
    out = DAILY / f"{stn}.{year}.csv"
    miss = DAILY / f"{stn}.{year}.missing"
    if out.exists():
        return pd.read_csv(out, index_col=0, parse_dates=True)
    if miss.exists():
        return pd.DataFrame()
    fname = f"{stn}.{year}.trop.zip"
    src = next((Path(d) / fname for d in SEED_TROP_DIRS if (Path(d) / fname).exists()), None)
    tmpdir = DATA / "tmp" / f"{stn}_{year}_{os.getpid()}"
    tmpdir.mkdir(parents=True, exist_ok=True)
    try:
        if src is None:
            url = f"{NGL}/{stn}/{fname}"
            try:
                raw = http_get(url, timeout=240)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    miss.write_text("404")
                    _log(dict(file=fname, origin="NOT_AVAILABLE_404", bytes=0, sha256=""))
                    return pd.DataFrame()
                raise
            (tmpdir / fname).write_bytes(raw)
            origin = url
        else:
            shutil.copy(src, tmpdir / fname)
            origin = f"seed:{src}"
        sha = hashlib.sha256((tmpdir / fname).read_bytes()).hexdigest()
        df = parse_zip(tmpdir / fname)
        df = df[df.index.year == year] if len(df) else df
        df.index.name = "datetime"
        part = out.with_suffix(f".{os.getpid()}.part")
        df.to_csv(part)
        os.replace(part, out)
        _log(dict(file=fname, origin=origin, bytes=(tmpdir / fname).stat().st_size, sha256=sha))
        return df
    except Exception as e:  # network failure: do NOT mark missing, so a rerun retries
        print(f"   [fetch error] {fname}: {e}", flush=True)
        return None
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def station_series(stn, years):
    parts, err = [], False
    for y in years:
        d = station_year(stn, y)
        if d is None:
            err = True
        elif len(d):
            parts.append(d)
    if not parts:
        return pd.DataFrame(), err
    return pd.concat(parts).sort_index(), err


def availability(stn, s, t0, cat, excl):
    """Availability check only: valid pre-event days and number of held-out calibration windows."""
    if s.empty:
        return 0, 0
    pwv = s["PWV_mean"].dropna()
    pre = pwv.loc[t0 - pd.Timedelta(days=10): t0 - pd.Timedelta(days=1)]
    if len(pre) < CFG["min_valid"]:
        return len(pre), 0
    z = S13.guarded_baseline(pwv)
    return len(pre), z  # caller builds windows (needs station coordinates)


def process_event(ev, cands, cat, excl_by_stn):
    ev = pd.Series(ev)
    t0 = pd.Timestamp(ev.date0)
    years = event_years(t0)
    chosen, log = [], []
    for role, need in (("near", CFG["k_near"]), ("control", 1)):
        got = 0
        for c in cands[cands.role == role].sort_values("rank").itertuples():
            if got >= need:
                break
            s, err = station_series(c.stn, years)
            n_pre, z = availability(c.stn, s, t0, cat, None)
            n_cal = 0
            if isinstance(z, pd.DataFrame) and not z.empty:
                qw = S13.build_quiet_windows(c.lat, c.lon, z, cat, years, excl_by_stn.get(c.stn, []))
                n_cal = sum(1 for w in qw if abs((w["mid_ts"] - t0).days) > CFG["held_out_days"])
            ok = n_pre >= CFG["min_valid"] and n_cal >= CFG["min_cal"]
            log.append(dict(event_id=ev.event_id, role=role, rank=c.rank, stn=c.stn, d_km=c.d_km,
                            n_pre_valid=n_pre, n_cal=n_cal, fetch_error=err, accepted=ok))
            if ok:
                got += 1
                chosen.append({k: v for k, v in c._asdict().items() if k != 'Index'})
    return chosen, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N events (testing)")
    a = ap.parse_args()
    S13.CONFIG["quiet_buffer_days"] = CFG["quiet_buffer_days"]
    ev = pd.read_csv(OUT / "census_events_all.csv", parse_dates=["date0"])
    ev = ev[ev.kept]
    sel = pd.read_csv(OUT / "census_station_selection.csv", parse_dates=["date0"])
    cat = pd.read_csv(DATA / "catalog" / "background_m55.csv", parse_dates=["t"]).rename(columns={"t": "time_dt"})
    # census events whose R_D contains a station are excluded from that station's quiet windows (+/-30 d)
    excl = {}
    for r in sel.itertuples():
        excl.setdefault(r.stn, set()).add(pd.Timestamp(r.date0))
    for stn in list(excl):
        excl[stn] = sorted(excl[stn])
    events = [e for e in ev.to_dict("records") if e["event_id"] in set(sel.event_id)]
    if a.limit:
        events = events[: a.limit]
    chosen_all, log_all = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        futs = {pool.submit(process_event, e, sel[sel.event_id == e["event_id"]], cat, excl): e for e in events}
        for i, f in enumerate(as_completed(futs), 1):
            e = futs[f]
            try:
                ch, lg = f.result()
            except Exception as ex:
                print(f"[{i}/{len(events)}] {e['event_id']}: FAILED {ex}", flush=True)
                continue
            chosen_all += ch
            log_all += lg
            nn = sum(1 for c in ch if c["role"] == "near")
            nc = sum(1 for c in ch if c["role"] == "control")
            print(f"[{i}/{len(events)}] {e['event_id']}: near={nn} control={nc}", flush=True)
    pd.DataFrame(log_all).to_csv(OUT / "census_station_availability_log.csv", index=False)
    provs = sorted(DATA.glob("ngl_provenance*.csv"))
    if provs:
        pd.concat([pd.read_csv(p) for p in provs]).drop_duplicates("file", keep="last").to_csv(OUT / "ngl_provenance.csv", index=False)
    pd.DataFrame(chosen_all).to_csv(OUT / "census_stations_used.csv", index=False)
    print("done:", len(chosen_all), "station-event pairs")


if __name__ == "__main__":
    main()
