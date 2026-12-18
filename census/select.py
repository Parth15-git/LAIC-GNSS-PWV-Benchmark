"""Stage 1: event census, global background catalogue, NGL station selection (no outcome data used)."""
import io

import numpy as np
import pandas as pd

from census.common import CFG, DATA, OUT, hav, http_get, rd_km

USGS = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&orderby=time-asc"
HOLDINGS_URL = "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt"


def _usgs(params, cache):
    p = DATA / "catalog" / cache
    if not p.exists():
        q = "&".join(f"{k}={v}" for k, v in params.items())
        p.write_bytes(http_get(f"{USGS}&{q}", timeout=300))
    df = pd.read_csv(p)
    df["t"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
    return df


def background_catalog():
    """Global M >= 5.5 catalogue 2003-2026 (for quiet-window certification), fetched in 4-year chunks."""
    parts = []
    for y0 in range(2003, 2027, 4):
        parts.append(_usgs({"starttime": f"{y0}-01-01", "endtime": f"{y0 + 4}-01-01", "minmagnitude": 5.5},
                           f"usgs_m55_{y0}_{y0 + 3}.csv"))
    cat = pd.concat(parts, ignore_index=True).drop_duplicates("id").sort_values("t").reset_index(drop=True)
    return cat[["id", "t", "latitude", "longitude", "depth", "mag", "place"]]


def event_census():
    eq = _usgs({"starttime": CFG["event_start"], "endtime": CFG["event_end"],
                "minmagnitude": CFG["event_min_mag"], "maxdepth": CFG["event_max_depth_km"]}, "usgs_m70_census.csv")
    eq = eq.sort_values("t").reset_index(drop=True)
    keep, reason = [], []
    for i, r in eq.iterrows():
        prev = eq[(eq.t < r.t) & (eq.t >= r.t - pd.Timedelta(days=CFG["decluster_days"])) & (eq.mag >= r.mag)]
        if len(prev) and (hav(r.latitude, r.longitude, prev.latitude.values, prev.longitude.values) < CFG["decluster_km"]).any():
            reason.append("declustered (equal/larger event within 30 d, 300 km)")
            keep.append(False)
        else:
            reason.append("")
            keep.append(True)
    eq["decluster_note"] = reason
    eq["kept"] = keep
    eq["date0"] = eq["t"].dt.normalize()
    eq["rd_km"] = rd_km(eq["mag"])
    eq["event_id"] = eq["t"].dt.strftime("%Y%m%d") + "_M" + eq["mag"].map(lambda m: f"{m:.1f}") + "_" + eq["id"]
    return eq


def ngl_pool():
    p = DATA / "catalog" / "DataHoldings.txt"
    if not p.exists():
        p.write_bytes(http_get(HOLDINGS_URL, timeout=300))
    rows = []
    for line in p.read_text(errors="ignore").splitlines()[1:]:
        f = line.split()
        if len(f) < 11:
            continue
        try:
            rows.append((f[0], float(f[1]), float(f[2]), pd.Timestamp(f[7]), pd.Timestamp(f[8]), int(f[10])))
        except Exception:
            continue
    st = pd.DataFrame(rows, columns=["stn", "lat", "lon", "beg", "end", "nsol"])
    st["lon"] = ((st["lon"] + 180.0) % 360.0) - 180.0
    return st


def select_stations(eq, pool):
    rows = []
    for _, e in eq[eq.kept].iterrows():
        t0 = e.date0
        ok = pool[(pool.beg <= t0 - pd.Timedelta(days=365 * CFG["pool_min_years_before"]))
                  & (pool.end >= t0 + pd.Timedelta(days=30)) & (pool.nsol >= CFG["pool_min_nsol"])].copy()
        ok["d_km"] = hav(e.latitude, e.longitude, ok.lat.values, ok.lon.values)
        near = ok[ok.d_km <= e.rd_km].nsmallest(CFG["n_near_candidates"], "d_km")
        for rank, (_, s) in enumerate(near.iterrows(), 1):
            rows.append(dict(event_id=e.event_id, role="near", rank=rank, stn=s.stn, lat=s.lat, lon=s.lon, d_km=s.d_km))
        lo, hi = CFG["ctrl_rd_min"] * e.rd_km, min(CFG["ctrl_rd_max"] * e.rd_km, CFG["ctrl_km_cap"])
        c = ok[(ok.d_km >= lo) & (ok.d_km <= hi) & ((ok.lat - e.latitude).abs() <= CFG["ctrl_dlat_max"])]
        c = c.assign(off=np.abs(c.d_km.values - 2.0 * e.rd_km)).nsmallest(CFG["n_ctrl_candidates"], "off")
        for rank, (_, s) in enumerate(c.iterrows(), 1):
            rows.append(dict(event_id=e.event_id, role="control", rank=rank, stn=s.stn, lat=s.lat, lon=s.lon, d_km=s.d_km))
    sel = pd.DataFrame(rows)
    sel = sel.merge(eq[["event_id", "date0", "mag", "rd_km", "latitude", "longitude"]], on="event_id")
    sel["d_over_rd"] = sel.d_km / sel.rd_km
    return sel


def main():
    eq = event_census()
    cat = background_catalog()
    pool = ngl_pool()
    sel = select_stations(eq, pool)
    eq.to_csv(OUT / "census_events_all.csv", index=False)
    cat.to_csv(DATA / "catalog" / "background_m55.csv", index=False)
    sel.to_csv(OUT / "census_station_selection.csv", index=False)
    kept = eq[eq.kept]
    print(f"events M>={CFG['event_min_mag']}: {len(eq)}, kept after declustering: {len(kept)}")
    print(f"events with >=1 near station: {sel[sel.role == 'near'].event_id.nunique()}; with control: "
          f"{sel[sel.role == 'control'].event_id.nunique()}; unique stations: {sel.stn.nunique()}")
    from census.common import event_years
    sy = {(r.stn, y) for r in sel.itertuples() for y in event_years(r.date0)}
    print(f"station-years to fetch: {len(sy)}")
    print(f"background catalogue M>=5.5: {len(cat)} events")


if __name__ == "__main__":
    main()
