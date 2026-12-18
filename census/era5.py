"""Stage 6 (S6): weather attribution of every Arm 1 candidate (station p < 0.10) with ERA5 TCWV.

ERA5 hourly total-column water vapour from the Open-Meteo archive with models=era5 (pinned, so the
series is a single reanalysis product), UTC daily means with >= 20/24 hours. The residual
GNSS PWV - ERA5 TCWV is scored with the Step 13 guarded baseline and the 1.5 mm spread floor.
"""
import json
import time

import numpy as np
import pandas as pd

from census.common import CFG, DATA, OUT, S13, event_years, http_get
from census.score_pwv import load_series

URL = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat:.4f}&longitude={lon:.4f}&start_date={s}"
       "&end_date={e}&hourly=total_column_integrated_water_vapour&models=era5&timezone=GMT")


def era5_daily(stn, lat, lon, years):
    p = DATA / "era5" / f"{stn}_{min(years)}_{max(years)}.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]
    parts = []
    for y in years:  # one year per request keeps each call small (Open-Meteo counts long ranges as several calls)
        raw = json.loads(http_get(URL.format(lat=lat, lon=lon, s=f"{y}-01-01", e=f"{y}-12-31"), timeout=120, tries=5, pause=30))
        h = pd.Series(raw["hourly"]["total_column_integrated_water_vapour"], index=pd.to_datetime(raw["hourly"]["time"]), dtype=float)
        parts.append(h)
        time.sleep(1.0)
    h = pd.concat(parts)
    g = h.groupby(h.index.normalize())
    d = g.mean().where(g.count() >= 20).rename("tcwv_mm")
    d.to_csv(p)
    return d


def main(p_max=0.10):
    sc = pd.read_csv(OUT / "pwv_station_scores.csv", parse_dates=["date0"])
    used = pd.read_csv(OUT / "census_stations_used.csv")
    sel = pd.read_csv(OUT / "census_station_selection.csv", parse_dates=["date0"])
    cat = pd.read_csv(DATA / "catalog" / "background_m55.csv", parse_dates=["t"]).rename(columns={"t": "time_dt"})
    excl = {}
    for r in sel.itertuples():
        excl.setdefault(r.stn, set()).add(pd.Timestamp(r.date0))
    cand = sc[sc.p < p_max].merge(used[["event_id", "stn", "lat", "lon"]].drop_duplicates(), on=["event_id", "stn"])
    rows = []
    for r in cand.itertuples():
        t0 = pd.Timestamp(r.date0)
        years = event_years(t0)
        try:
            tc = era5_daily(r.stn, r.lat, r.lon, years)
        except Exception as e:
            rows.append(dict(event_id=r.event_id, stn=r.stn, error=str(e)))
            continue
        pwv = load_series(r.stn, years)["PWV_mean"].dropna()
        both = pd.concat([pwv, tc], axis=1, join="inner").dropna()
        zg = S13.guarded_baseline(both.iloc[:, 0])
        ze = S13.guarded_baseline(both.iloc[:, 1])
        resid = S13.apply_floor(S13.guarded_baseline(both.iloc[:, 0] - both.iloc[:, 1]), S13.CONFIG["residual_floor_mm"])
        qw = S13.build_quiet_windows(r.lat, r.lon, resid, cat, years, sorted(excl.get(r.stn, [])))
        res = S13.evaluate_variant(resid, qw, t0, n_boot=0)
        pre = slice(t0 - pd.Timedelta(days=10), t0 - pd.Timedelta(days=1))
        zz = pd.concat([zg["Z"].loc[pre], ze["Z"].loc[pre]], axis=1).dropna()
        rows.append(dict(event_id=r.event_id, stn=r.stn, role=r.role, d_km=r.d_km, p_raw=r.p, hit_raw=r.hit,
                         r_daily=float(both.corr().iloc[0, 1]), r_anom_all=float(pd.concat([zg.Z, ze.Z], axis=1).dropna().corr().iloc[0, 1]),
                         pre_gnss_z2=float(np.sort(zz.iloc[:, 0])[-2]) if len(zz) >= 2 else np.nan,
                         pre_era5_z2=float(np.sort(zz.iloc[:, 1])[-2]) if len(zz) >= 2 else np.nan,
                         p_resid=res["raw_p"] if res else np.nan, hit_resid=res["hit"] if res else None,
                         n_cal_resid=res["N_cal"] if res else 0))
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pwv_era5_attribution.csv", index=False)
    ok = out.dropna(subset=["p_resid"]) if "p_resid" in out else out
    print(f"candidates: {len(cand)}; attributed: {len(ok)}; raw hits: {int(ok.hit_raw.sum())}; "
          f"hits surviving ERA5 residual: {int(ok.hit_resid.fillna(False).astype(bool).sum())}")


if __name__ == "__main__":
    main()
