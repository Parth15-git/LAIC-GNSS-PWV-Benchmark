"""Addendum A (ANALYSIS_PLAN_CENSUS.md section 9): out-of-sample replication on 6.5 <= M < 7.0 events.

Scoring is the unchanged night_gated / primary code path of census.score_iono (window rules, gate, calibration);
grid extraction uses the vectorised extractor of census.explore_placebo_epicentre.
"""
import numpy as np
import pandas as pd

from census import omni
from census.common import CFG, DATA, OUT, event_years, hav, rd_km
from census.explore_placebo_epicentre import SHIFTS, extract_vec
from census.score_iono import _wrap, score_series, windows
from census.select import _usgs
from census.stats import event_test


def replication_catalog():
    eq = _usgs({"starttime": CFG["event_start"], "endtime": CFG["event_end"], "minmagnitude": 6.5,
                "maxdepth": CFG["event_max_depth_km"]}, "usgs_m65_census.csv").sort_values("t").reset_index(drop=True)
    keep, why = [], []
    for _, r in eq.iterrows():
        prev = eq[(eq.t < r.t) & (eq.t >= r.t - pd.Timedelta(days=30)) & (eq.mag >= r.mag)]
        if len(prev) and (hav(r.latitude, r.longitude, prev.latitude.values, prev.longitude.values) < 300).any():
            keep.append(False); why.append("declustered"); continue
        if r.mag >= 7.0:
            keep.append(False); why.append("discovery magnitude"); continue
        big = eq[(eq.mag >= 7.0) & ((eq.t - r.t).abs() <= pd.Timedelta(days=30))]
        if len(big) and (hav(r.latitude, r.longitude, big.latitude.values, big.longitude.values) <= 1000).any():
            keep.append(False); why.append("within 1000 km / 30 d of a discovery event"); continue
        keep.append(True); why.append("")
    eq["kept"], eq["note"] = keep, why
    eq["date0"] = eq.t.dt.normalize()
    eq["rd_km"] = rd_km(eq.mag)
    eq["event_id"] = eq.t.dt.strftime("%Y%m%d") + "_M" + eq.mag.map(lambda m: f"{m:.1f}") + "_" + eq.id
    return eq


def main():
    eq = replication_catalog()
    eq.to_csv(OUT / "replication_events_all.csv", index=False)
    ev = eq[eq.kept].reset_index(drop=True)
    print(f"replication catalogue: {len(eq)} events with 6.5<=M, kept {len(ev)} (6.5<=M<7.0, independent)")
    cat = pd.read_csv(DATA / "catalog" / "background_m55.csv", parse_dates=["t"])
    cat_t = cat.t.values.astype("datetime64[ns]")
    names, lats, lons = [], [], []
    for r in ev.itertuples():
        for s in [0.0] + SHIFTS:
            for o in [0.0] + CFG["iono_ctrl_dlon"]:
                names.append((r.event_id, s, o)); lats.append(r.latitude); lons.append(r.longitude + s + o)
    days, dm, nm = extract_vec(lats, lons)
    col = {n: i for i, n in enumerate(names)}
    gate = omni.daily().disturbed.reindex(days).fillna(False).astype(bool).to_numpy()
    rows = []
    for r in ev.itertuples():
        t0 = pd.Timestamp(r.date0)
        # same exclusion rule as score_iono: census/replication events whose R_D contains this epicentre
        near = eq[(eq.kept | (eq.mag >= 7.0))]
        excl = [pd.Timestamp(o.date0) for o in near.itertuples()
                if hav(o.latitude, o.longitude, np.array([r.latitude]), np.array([r.longitude]))[0] <= o.rd_km]
        for s in [0.0] + SHIFTS:
            pe = pd.Series({"latitude": r.latitude, "longitude": float(_wrap(r.longitude + s))})
            for var, arr in (("night_gated", nm), ("primary", dm)):
                epi = arr[:, col[(r.event_id, s, 0.0)]]
                ctrl = np.column_stack([arr[:, col[(r.event_id, s, o)]] for o in CFG["iono_ctrl_dlon"]])
                with np.errstate(invalid="ignore"):
                    x = pd.Series(np.where((np.isfinite(ctrl).sum(1) >= 3) & ~gate, epi - np.nanmean(ctrl, 1), np.nan), index=days)
                ex = excl if s == 0.0 else [t0]
                qw = windows(x, pe, cat_t, cat.latitude.values, cat.longitude.values, cat.mag.values, ex, event_years(t0))
                res = score_series(x, pe, t0, qw)
                rows.append(dict(event_id=r.event_id, mag=r.mag, lat=r.latitude, lon=r.longitude, shift=s, variant=var,
                                 ok=res is not None, hit=res["hit"] if res else np.nan,
                                 far=res["far_achieved"] if res else np.nan, p=res["p"] if res else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replication_scores.csv", index=False)
    for var in ("night_gated", "primary"):
        for s in [0.0] + SHIFTS:
            o = df[(df.variant == var) & (df["shift"] == s) & df.ok]
            t = event_test(o.hit.astype(bool), o.far)
            print(f"{var:12s} shift {s:+5.0f}: n={t['n']} hits={t['k']} expected={t['expected']:.1f} "
                  f"rate={100 * t['rate']:.1f}% p={t['p_one_sided']:.4f}")


if __name__ == "__main__":
    main()
