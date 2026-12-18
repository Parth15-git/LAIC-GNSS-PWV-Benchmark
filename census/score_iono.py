"""Stage 4 (Arm 2): ionospheric scoring from CODE GIMs at every census epicentre (plan section 3)."""
import pickle
import zlib

import numpy as np
import pandas as pd

from census import omni
from census.common import CFG, DATA, OUT, S13, event_years, hav
from census.fetch_ionex import HOURS, LATS, LONS, load_day
from census.score_pwv import AMPS, N_PLACEBO, SEA_LAGS, literature_flag

D0, D1 = "2003-12-01", "2025-12-31"


def _wrap(lon):
    return ((np.asarray(lon) + 180.0) % 360.0) - 180.0


def bilinear(grid, lat, lon):
    """grid: (..., 71, 73) on LATS (descending) x LONS; returns (...,) values."""
    fi = (87.5 - lat) / 2.5
    fj = (lon + 180.0) / 5.0
    i0, j0 = int(np.clip(np.floor(fi), 0, 69)), int(np.clip(np.floor(fj), 0, 71))
    a, b = fi - i0, fj - j0
    return ((1 - a) * (1 - b) * grid[..., i0, j0] + (1 - a) * b * grid[..., i0, j0 + 1]
            + a * (1 - b) * grid[..., i0 + 1, j0] + a * b * grid[..., i0 + 1, j0 + 1])


def extract_points(points):
    """points: DataFrame(name, lat, lon). Returns dict name -> DataFrame(date, day_mean, night_mean)."""
    cache = DATA / "ionex_points.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            got = pickle.load(f)
        if set(points.name) <= set(got):
            return got
    days = pd.date_range(D0, D1)
    lat, lon = points.lat.to_numpy(), _wrap(points.lon.to_numpy())
    night = np.array([[(0 <= ((h + lo / 15.0) % 24.0) < 4) for h in HOURS] for lo in lon])  # (P, 12)
    dm = np.full((len(days), len(points)), np.nan)
    nm = np.full_like(dm, np.nan)
    for k, d in enumerate(days):
        g = load_day(d)
        if g is None:
            continue
        v = np.stack([bilinear(g, la, lo) for la, lo in zip(lat, lon)])  # (P, 12)
        ok = np.isfinite(v)
        with np.errstate(invalid="ignore"):
            dm[k] = np.where(ok.sum(1) >= 10, np.nanmean(v, 1), np.nan)
            nv = np.where(night & ok, v, np.nan)
            nm[k] = np.where((night & ok).sum(1) >= 1, np.nanmean(nv, 1), np.nan)
        if k % 1000 == 0:
            print(f"  extract {d.date()}", flush=True)
    got = {n: pd.DataFrame({"day": dm[:, i], "night": nm[:, i]}, index=days) for i, n in enumerate(points.name)}
    with open(cache, "wb") as f:
        pickle.dump(got, f)
    return got


def window_z(x, w0, w1):
    ref = x.loc[w0 - pd.Timedelta(days=CFG["iono_ref_days"]): w0 - pd.Timedelta(days=1)].dropna()
    if len(ref) < CFG["iono_min_ref"]:
        return None
    med = ref.median()
    mad = 1.4826 * np.median(np.abs(ref - med))
    if not mad > 0:
        return None
    z = ((x.loc[w0:w1] - med) / mad).dropna()
    return z if len(z) >= CFG["min_valid"] else None, mad


def windows(x, ev, cat_t, cat_lat, cat_lon, cat_m, excl, years):
    """Non-overlapping quiet windows at the epicentre (Step 13 rule, distances from the epicentre)."""
    d = hav(ev.latitude, ev.longitude, cat_lat, cat_lon)
    big = ((cat_m >= CFG["quiet_m_near"]) & (d <= CFG["quiet_r_near_km"])) | ((cat_m >= CFG["quiet_m_far"]) & (d <= CFG["quiet_r_far_km"]))
    bt = np.sort(cat_t[big])
    buf, exd = pd.Timedelta(days=CFG["quiet_buffer_days"]), pd.Timedelta(days=CFG["event_exclusion_days"])
    out, cur, end = [], pd.Timestamp(f"{min(years)}-01-01"), pd.Timestamp(f"{max(years)}-12-31")
    L = CFG["window_len"]
    while cur + pd.Timedelta(days=L - 1) <= end:
        w0, w1 = cur, cur + pd.Timedelta(days=L - 1)
        cur += pd.Timedelta(days=L)
        if any(w0 <= e + exd and w1 >= e - exd for e in excl):
            continue
        if len(bt) and np.any((bt >= np.datetime64(w0 - buf)) & (bt <= np.datetime64(w1 + buf))):
            continue
        r = window_z(x, w0, w1)
        if r is None or r[0] is None:
            continue
        z = r[0].to_numpy()
        out.append(dict(start=w0, end=w1, mid_ts=w0 + pd.Timedelta(days=L // 2), year=w0.year, z_values=z,
                        z2_abs=float(np.sort(np.abs(z))[-2])))
    return out


def score_series(x, ev, t0, qw):
    held = [w for w in qw if abs((w["mid_ts"] - t0).days) > CFG["held_out_days"]]
    if len(held) < CFG["min_cal"]:
        return None
    r = window_z(x, t0 - pd.Timedelta(days=10), t0 - pd.Timedelta(days=1))
    if r is None or r[0] is None:
        return None
    z, mad = r
    sc = np.array([w["z2_abs"] for w in held])
    k = S13.k_star_from_scores(sc, CFG["target_far"])
    stat = float(np.sort(np.abs(z.to_numpy()))[-2])
    return dict(n_cal=len(held), k_star=k, far_achieved=float(np.mean(sc > k)), z2=stat,
                days_over=int(np.sum(np.abs(z.to_numpy()) > k)), hit=bool(np.sum(np.abs(z.to_numpy()) > k) >= 2),
                p=float((1 + np.sum(sc >= stat)) / (len(sc) + 1)), spread_tecu=float(mad), held=held)


def sea_segment(x, day0):
    s0 = day0 + pd.Timedelta(days=int(SEA_LAGS[0]))
    ref = x.loc[s0 - pd.Timedelta(days=28): s0 - pd.Timedelta(days=1)].dropna()
    if len(ref) < CFG["iono_min_ref"]:
        return np.full(len(SEA_LAGS), np.nan)
    mad = 1.4826 * np.median(np.abs(ref - ref.median()))
    idx = [day0 + pd.Timedelta(days=int(l)) for l in SEA_LAGS]
    return ((x.reindex(idx) - ref.median()) / mad).to_numpy(dtype=float) if mad > 0 else np.full(len(SEA_LAGS), np.nan)


def main():
    ev = pd.read_csv(OUT / "census_events_all.csv", parse_dates=["date0", "t"])
    ev = ev[ev.kept].reset_index(drop=True)
    cat = pd.read_csv(DATA / "catalog" / "background_m55.csv", parse_dates=["t"])
    cat_t = cat.t.values.astype("datetime64[ns]")
    pts = []
    for e in ev.itertuples():
        pts.append((f"{e.event_id}|epi", e.latitude, e.longitude))
        pts += [(f"{e.event_id}|c{int(o)}", e.latitude, e.longitude + o) for o in CFG["iono_ctrl_dlon"]]
    P = extract_points(pd.DataFrame(pts, columns=["name", "lat", "lon"]))
    gate = omni.daily().disturbed.reindex(pd.date_range(D0, D1)).fillna(False).astype(bool)
    rows, aux = [], {}
    for e in ev.itertuples():
        t0 = pd.Timestamp(e.date0)
        years = event_years(t0)
        epi = P[f"{e.event_id}|epi"]
        ctrl = [P[f"{e.event_id}|c{int(o)}"] for o in CFG["iono_ctrl_dlon"]]
        series = {}
        for col in ("day", "night"):
            cm = pd.concat([c[col] for c in ctrl], axis=1)
            series[col] = (epi[col] - cm.mean(axis=1)).where(cm.notna().sum(axis=1) >= 3)
        x_gated = series["day"].where(~gate)
        variants = {"primary": x_gated, "night_gated": series["night"].where(~gate), "ungated": series["day"]}
        excl = [pd.Timestamp(o.date0) for o in ev.itertuples()
                if hav(o.latitude, o.longitude, np.array([e.latitude]), np.array([e.longitude]))[0] <= o.rd_km]
        row = dict(event_id=e.event_id, mag=e.mag, date0=t0.date(), lat=e.latitude, lon=e.longitude,
                   gated_pre_days=int(gate.loc[t0 - pd.Timedelta(days=10): t0 - pd.Timedelta(days=1)].sum()))
        rng = np.random.default_rng(CFG["seed"] + zlib.crc32(e.event_id.encode()))
        for name, x in variants.items():
            qw = windows(x, e, cat_t, cat.latitude.values, cat.longitude.values, cat.mag.values, excl, years)
            r = score_series(x, e, t0, qw)
            if r is None:
                row[f"{name}_ok"] = False
                continue
            row.update({f"{name}_{k}": v for k, v in r.items() if k != "held"})
            row[f"{name}_ok"] = True
            if name == "primary":
                thr = [(e.event_id, w, r["k_star"]) for w in r["held"]]
                inj = S13.injection_curve(thr, "two_sided_abs", AMPS, [3], rng, reps=5)
                pick = rng.choice(len(r["held"]), size=min(N_PLACEBO, len(r["held"])), replace=False)
                raw = epi["day"].where(~gate)
                aux[e.event_id] = dict(
                    inj=inj.set_index("amplitude_sigma")["recovery_pct"].reindex(AMPS).to_numpy() / 100.0,
                    sea_event=sea_segment(x, t0),
                    sea_placebo=np.array([sea_segment(x, r["held"][i]["end"] + pd.Timedelta(days=1)) for i in pick]),
                    lit_event=literature_flag(raw.dropna(), t0 - pd.Timedelta(days=10), t0 - pd.Timedelta(days=1)),
                    lit_quiet=np.array([literature_flag(raw.dropna(), w["start"], w["end"]) for w in r["held"]]))
        rows.append(row)
        print(f"{e.event_id}: primary_ok={row.get('primary_ok')} p={row.get('primary_p')}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "iono_event_scores.csv", index=False)
    with open(DATA / "iono_aux.pkl", "wb") as f:
        pickle.dump(dict(amps=AMPS, lags=SEA_LAGS, aux=aux), f)
    print(f"ionosphere: {int(df.primary_ok.sum())} / {len(df)} events scored")


if __name__ == "__main__":
    main()
