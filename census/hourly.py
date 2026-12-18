"""Addendum B (ANALYSIS_PLAN_CENSUS.md section 10): final-24-hour test of PWV (hourly) and dVTEC (2-hourly).

    python -m census.hourly fetch     # re-fetch NGL 5-min archives (years Y-1..Y) of each event's nearest station
    python -m census.hourly score     # score both arms, write tables
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import urllib.error
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from census import omni
from census.common import CFG, DATA, OUT, S13, SEED_TROP_DIRS, event_years, hav, http_get
from census.fastparse import parse_zip_epochs
from census.fetch_ionex import HOURS, load_day
from census.score_iono import D0, D1, _wrap

NGL = "https://geodesy.unr.edu/gps_timeseries/IGS20/trop"
HOURLY = DATA / "ngl_hourly"
HOURLY.mkdir(exist_ok=True)
N_REF, MIN_REF = 15, 10
N_PLACEBO = 40


# ------------------------------------------------------------------------------------------------ fetch
def fetch_station_year(args):
    stn, year = args
    out = HOURLY / f"{stn}.{year}.csv"
    if out.exists() or out.with_suffix(".missing").exists():
        return stn, year, "cached"
    fname = f"{stn}.{year}.trop.zip"
    tmp = DATA / "tmp" / f"h_{stn}_{year}_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        src = next((Path(d) / fname for d in SEED_TROP_DIRS if (Path(d) / fname).exists()), None)
        if src is not None:
            shutil.copy(src, tmp / fname)
        else:
            try:
                (tmp / fname).write_bytes(http_get(f"{NGL}/{stn}/{fname}", timeout=240))
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    out.with_suffix(".missing").write_text("404")
                    return stn, year, "missing"
                raise
        sha = hashlib.sha256((tmp / fname).read_bytes()).hexdigest()
        e5 = parse_zip_epochs(tmp / fname)
        if e5.empty:
            out.with_suffix(".missing").write_text("empty")
            return stn, year, "empty"
        g = e5["PWV_mm"].resample("1h")
        h = pd.DataFrame({"pwv": g.mean(), "n": g.count()})
        h = h[h.n >= 9]
        h = h[h.index.year == year]
        part = out.with_suffix(f".{os.getpid()}.part")
        h.to_csv(part)
        os.replace(part, out)
        return stn, year, f"ok {sha}"
    except Exception as e:
        return stn, year, f"error {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def nearest_sites():
    used = pd.read_csv(OUT / "census_stations_used.csv")
    near = used[used.role == "near"].sort_values("d_km").groupby("event_id").first().reset_index()
    ev = pd.read_csv(OUT / "census_events_all.csv", parse_dates=["t", "date0"])
    return near.merge(ev[["event_id", "t"]], on="event_id")


def fetch(workers=8):
    sites = nearest_sites()
    jobs = sorted({(r.stn, y) for r in sites.itertuples() for y in (r.t.year - 1, r.t.year)})
    print(f"{len(jobs)} station-years for {len(sites)} events", flush=True)
    log = []
    with ProcessPoolExecutor(workers) as pool:
        for k, res in enumerate(pool.map(fetch_station_year, jobs), 1):
            log.append(res)
            if res[2].startswith("error"):
                print(res, flush=True)
            if k % 50 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    pd.DataFrame(log, columns=["stn", "year", "status"]).to_csv(OUT / "hourly_ngl_provenance.csv", index=False)


# ------------------------------------------------------------------------------------------------ scoring core
def same_hour_z(x, step_per_day):
    """Z of each sample against the same time of day on the N_REF preceding days (median, 1.4826 MAD)."""
    arr = x.to_numpy(float)
    n = len(arr)
    lagged = np.full((N_REF, n), np.nan)
    for k in range(1, N_REF + 1):
        s = k * step_per_day
        lagged[k - 1, s:] = arr[: n - s]
    ok = np.isfinite(lagged).sum(0) >= MIN_REF
    with np.errstate(all="ignore"):
        med = np.nanmedian(lagged, 0)
        mad = 1.4826 * np.nanmedian(np.abs(lagged - med), 0)
        z = (arr - med) / mad
    z[~ok | ~(mad > 0)] = np.nan
    return pd.Series(z, index=x.index)


def window_stat(z, end, n_steps, step, two_sided, min_valid):
    idx = pd.date_range(end=end, periods=n_steps, freq=step)
    v = z.reindex(idx).to_numpy()
    v = v[np.isfinite(v)]
    if len(v) < min_valid:
        return np.nan, None
    v = np.abs(v) if two_sided else v
    return float(np.sort(v)[-2]), v


def quiet_ok_mask(ends, lat, lon, cat, excl, t_o):
    """Catalogue-quiet (Section 2 rule around the site), +/-30 d of census events, > 180 d from t_o."""
    d = hav(lat, lon, cat.latitude.values, cat.longitude.values)
    big = ((cat.mag.values >= CFG["quiet_m_near"]) & (d <= CFG["quiet_r_near_km"])) | \
          ((cat.mag.values >= CFG["quiet_m_far"]) & (d <= CFG["quiet_r_far_km"]))
    bt = np.sort(cat.t.values[big].astype("datetime64[ns]"))
    e = ends.values.astype("datetime64[ns]")
    lo = e - np.timedelta64(24 + 24 * CFG["quiet_buffer_days"], "h")
    hi = e + np.timedelta64(24 * CFG["quiet_buffer_days"], "h")
    n_in = np.searchsorted(bt, hi, side="right") - np.searchsorted(bt, lo, side="left")
    ok = (n_in == 0) & (np.abs((ends - t_o).total_seconds().values) > CFG["held_out_days"] * 86400)
    for x in excl:
        ok &= np.abs((ends - x).total_seconds().values) > CFG["event_exclusion_days"] * 86400
    return ok


def score_site(z, t_o, end, n_steps, step, two_sided, min_valid, lat, lon, cat, excl, rng, sea_steps, bad_days=None):
    stat, _ = window_stat(z, end, n_steps, step, two_sided, min_valid)
    if not np.isfinite(stat):
        return None
    days = pd.date_range(z.index.min().normalize(), z.index.max().normalize(), freq="D")
    ends = pd.DatetimeIndex([dd + (end - end.normalize()) for dd in days])
    ends = ends[quiet_ok_mask(ends, lat, lon, cat, excl, t_o)]
    if bad_days is not None:  # ionosphere: quiet windows must not touch a gated day (Addendum B)
        span = pd.Timedelta(step) * (n_steps - 1)
        first, last = (ends - span).normalize(), ends.normalize()
        ends = ends[~(first.isin(bad_days) | last.isin(bad_days))]
    sc, kept = [], []
    for e in ends:
        s, _ = window_stat(z, e, n_steps, step, two_sided, min_valid)
        if np.isfinite(s):
            sc.append(s); kept.append(e)
    sc = np.array(sc)
    if len(sc) < CFG["min_cal"]:
        return None
    k = S13.k_star_from_scores(sc, CFG["target_far"])
    m = math.floor(CFG["target_far"] * len(sc) + 1e-9)
    _, v = window_stat(z, end, n_steps, step, two_sided, min_valid)
    seq = lambda e: z.reindex(pd.date_range(end=e, periods=sea_steps, freq=step)).to_numpy()  # noqa: E731
    pick = rng.choice(len(kept), size=min(N_PLACEBO, len(kept)), replace=False)
    return dict(n_cal=len(sc), k_star=k, z2=stat, hit=bool(np.sum(v > k) >= 2), p=float((1 + np.sum(sc >= stat)) / (len(sc) + 1)),
                p0=(m + 1) / (len(sc) + 1)), dict(sea_event=seq(end), sea_placebo=np.array([seq(kept[i]) for i in pick]))


# ------------------------------------------------------------------------------------------------ arms
def score_pwv(cat, excl_by_stn):
    rows, aux = [], {}
    for r in nearest_sites().itertuples():
        parts = [pd.read_csv(HOURLY / f"{r.stn}.{y}.csv", index_col=0, parse_dates=True) for y in (r.t.year - 1, r.t.year)
                 if (HOURLY / f"{r.stn}.{y}.csv").exists()]
        if not parts:
            continue
        h = pd.concat(parts)["pwv"]
        h = h.reindex(pd.date_range(h.index.min(), h.index.max(), freq="1h"))
        z = same_hour_z(h, 24)
        end = pd.Timestamp(r.t).floor("1h") - pd.Timedelta(hours=1)  # last whole hour ending at or before t_o
        rng = np.random.default_rng(CFG["seed"] + int(hashlib.md5(r.event_id.encode()).hexdigest()[:6], 16))
        out = score_site(z, pd.Timestamp(r.t), end, 24, "1h", False, 20, r.lat, r.lon, cat,
                         excl_by_stn.get(r.stn, []), rng, 48)
        if out is None:
            continue
        res, a = out
        rows.append(dict(event_id=r.event_id, stn=r.stn, d_km=r.d_km, **res))
        aux[r.event_id] = a
    return pd.DataFrame(rows), aux


def extract_epochs(lat, lon):
    cache = DATA / "ionex_epochs_epi.npz"
    days = pd.date_range(D0, D1)
    if cache.exists():
        z = np.load(cache)
        if z["v"].shape[2] == len(lat):
            return days, z["v"]
    lat, lon = np.asarray(lat, float), _wrap(lon)
    fi, fj = (87.5 - lat) / 2.5, (lon + 180.0) / 5.0
    i0, j0 = np.clip(np.floor(fi), 0, 69).astype(int), np.clip(np.floor(fj), 0, 71).astype(int)
    a, b = (fi - i0)[None, :], (fj - j0)[None, :]
    v = np.full((len(days), len(HOURS), len(lat)), np.nan, np.float32)
    for k, d in enumerate(days):
        g = load_day(d)
        if g is not None:
            v[k] = ((1 - a) * (1 - b) * g[:, i0, j0] + (1 - a) * b * g[:, i0, j0 + 1]
                    + a * (1 - b) * g[:, i0 + 1, j0] + a * b * g[:, i0 + 1, j0 + 1])
    np.savez(cache, v=v)
    return days, v


def score_iono(cat, ev):
    pts_lat, pts_lon = [], []
    for e in ev.itertuples():
        for o in [0.0] + CFG["iono_ctrl_dlon"]:
            pts_lat.append(e.latitude); pts_lon.append(e.longitude + o)
    days, v = extract_epochs(pts_lat, pts_lon)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in HOURS])
    gate_day = omni.daily().disturbed.reindex(days).fillna(False).astype(bool).to_numpy()
    gate_ep = np.repeat(gate_day, len(HOURS))
    rows, aux = {"primary": [], "ungated": []}, {}
    bad_days = days[gate_day]
    for i, e in enumerate(ev.itertuples()):
        c = 5 * i
        epi = v[:, :, c].reshape(-1)
        ctrl = np.stack([v[:, :, c + j].reshape(-1) for j in range(1, 5)], 1)
        with np.errstate(invalid="ignore"):
            dv = np.where(np.isfinite(ctrl).sum(1) >= 3, epi - np.nanmean(ctrl, 1), np.nan)
        t_o = pd.Timestamp(e.t)
        end = t_o.floor("2h") if t_o.floor("2h") < t_o else t_o.floor("2h") - pd.Timedelta(hours=2)
        yrs = event_years(t_o)
        sel = (idx >= pd.Timestamp(f"{min(yrs)}-01-01") - pd.Timedelta(days=20)) & (idx <= pd.Timestamp(f"{max(yrs)}-12-31 23:00"))
        excl = [pd.Timestamp(o.t) for o in ev.itertuples()
                if hav(o.latitude, o.longitude, np.array([e.latitude]), np.array([e.longitude]))[0] <= o.rd_km]
        rng = np.random.default_rng(CFG["seed"] + i)
        for var in ("primary", "ungated"):
            x = pd.Series(np.where(gate_ep & (var == "primary"), np.nan, dv)[sel], index=idx[sel])
            if var == "primary":
                touched = pd.date_range((end - pd.Timedelta(hours=22)).normalize(), end.normalize())
                if gate_day[np.searchsorted(days, touched)].any():
                    continue
            z = same_hour_z(x, len(HOURS))
            cat_e = cat
            out = score_site(z, t_o, end, 12, "2h", True, 10, e.latitude, e.longitude, cat_e, excl, rng, 24,
                             bad_days=bad_days if var == "primary" else None)
            if out is None:
                continue
            res, a = out
            if var == "primary":
                # quiet windows touching a gated day carry NaN epochs; require the same 10/12 validity (already enforced)
                aux[e.event_id] = a
            rows[var].append(dict(event_id=e.event_id, mag=e.mag, **res))
    return {k: pd.DataFrame(v_) for k, v_ in rows.items()}, aux


def summarise(df):
    from census.stats import event_test
    return event_test(df.hit.astype(bool), df.p0)


def score():
    ev = pd.read_csv(OUT / "census_events_all.csv", parse_dates=["t", "date0"])
    ev = ev[ev.kept].reset_index(drop=True)
    cat = pd.read_csv(DATA / "catalog" / "background_m55.csv", parse_dates=["t"])
    sel = pd.read_csv(OUT / "census_station_selection.csv", parse_dates=["date0"])
    excl = {}
    for r in sel.itertuples():
        excl.setdefault(r.stn, set()).add(pd.Timestamp(r.date0))
    excl = {k: sorted(v) for k, v in excl.items()}
    pw, pw_aux = score_pwv(cat, excl)
    pw.to_csv(OUT / "hourly_pwv_scores.csv", index=False)
    io, io_aux = score_iono(cat, ev)
    for k, d in io.items():
        d.to_csv(OUT / f"hourly_iono_{k}_scores.csv", index=False)
    import pickle
    with open(DATA / "hourly_aux.pkl", "wb") as f:
        pickle.dump(dict(pwv=pw_aux, iono=io_aux), f)
    for name, d in (("H1 PWV hourly", pw), ("H2 dVTEC 2-hourly gated", io["primary"]), ("dVTEC ungated", io["ungated"])):
        t = summarise(d)
        print(f"{name}: n={t['n']} hits={t['k']} expected={t['expected']:.1f} p={t['p_one_sided']:.3f} "
              f"CP95 upper={100 * t['cp_hi']:.1f}%", flush=True)


# ------------------------------------------------------------------------------------------------ report
def report():
    """Superposed-epoch stacks for the final 48 h (decision rule), figure, and hourly_numbers.tex."""
    import pickle
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from census import omni as _omni
    from census.common import REPO
    from census.stats import BLUE, GREY, INK2, event_test, write_json
    rng = np.random.default_rng(CFG["seed"])
    with open(DATA / "hourly_aux.pkl", "rb") as f:
        A = pickle.load(f)
    pw = pd.read_csv(OUT / "hourly_pwv_scores.csv")
    ig = pd.read_csv(OUT / "hourly_iono_primary_scores.csv")
    iu = pd.read_csv(OUT / "hourly_iono_ungated_scores.csv")
    res, stacks = {}, {}
    for name, aux, steps, hrs in (("pwv", A["pwv"], 48, 1), ("iono", A["iono"], 24, 2)):
        keys = list(aux)
        obs = np.nanmean(np.array([aux[k]["sea_event"] for k in keys]), 0)
        pl = [aux[k]["sea_placebo"] for k in keys if len(aux[k]["sea_placebo"])]
        null = np.array([np.nanmean(np.array([p[rng.integers(0, len(p))] for p in pl]), 0) for _ in range(1000)])
        lo, hi = np.nanpercentile(null, 2.5, 0), np.nanpercentile(null, 97.5, 0)
        lag = -np.arange(steps)[::-1] * hrs - hrs  # hours before the window end (last step = -hrs.. )
        final = lag >= -24
        out_band = [int(l) for l, o, a, b in zip(lag, obs, lo, hi) if (o > b or o < a) and l >= -24]
        res[f"S_{name}"] = dict(n=len(keys), steps_outside_band_final24h=out_band,
                                p_global=float(np.mean(np.nanmax(np.abs(null[:, final]), 1) >= np.nanmax(np.abs(obs[final])))))
        stacks[name] = (lag, obs, lo, hi)
    res["H1"], res["H2"], res["ungated"] = event_test(pw.hit, pw.p0), event_test(ig.hit, ig.p0), event_test(iu.hit, iu.p0)
    # storm attribution of ungated hits (descriptive)
    ev = pd.read_csv(OUT / "census_events_all.csv", parse_dates=["t"]).set_index("event_id")
    g = _omni.daily()
    def storm(t):
        days = pd.date_range((t - pd.Timedelta(hours=24)).normalize(), t.normalize())
        return bool(g.disturbed.reindex(days).fillna(False).any())
    iu["storm"] = [storm(t) for t in ev.loc[iu.event_id, "t"]]
    res["ungated_storm"] = dict(hits=int(iu.hit.sum()), hits_storm=int((iu.hit & iu.storm).sum()),
                                frac_storm_all=float(iu.storm.mean()),
                                hits_quiet=int((iu.hit & ~iu.storm).sum()),
                                exp_quiet=float(iu.p0[~iu.storm].sum()), n_quiet=int((~iu.storm).sum()))
    write_json(OUT / "hourly_summary.json", res)
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for ax, key, ttl, yl in ((axs[0], "pwv", "(a) GNSS PWV, hourly (nearest station)", "Mean Z"),
                             (axs[1], "iono", r"(b) $\Delta$VTEC, 2-hourly (epicentre, gated)", "Mean Z")):
        lag, obs, lo, hi = stacks[key]
        ax.fill_between(lag, lo, hi, color=GREY, alpha=0.5, lw=0, label="95% placebo band")
        ax.plot(lag, obs, color=BLUE, label="Census stack", marker="o" if key == "iono" else None, ms=3)
        ax.axvspan(-24, 0, color=BLUE, alpha=0.06, lw=0)
        ax.set_xlim(-50, 1); ax.set_xlabel("Hours before mainshock"); ax.set_ylabel("Mean Z")
        ax.set_title(ttl, loc="left", fontsize=8, pad=18)
        ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0)
    fig.tight_layout(); fig.savefig(OUT / "Fig_Hourly.png"); plt.close(fig)
    f = lambda x: f"{x:.2f}"  # noqa: E731
    pct = lambda x: f"{100 * x:.1f}\\%"  # noqa: E731
    m = {"HrN": res["H1"]["n"], "HrK": res["H1"]["k"], "HrExp": f"{res['H1']['expected']:.1f}", "HrP": f(res["H1"]["p_one_sided"]),
         "HrCI": pct(res["H1"]["cp_hi"]), "HiN": res["H2"]["n"], "HiK": res["H2"]["k"], "HiExp": f"{res['H2']['expected']:.1f}",
         "HiP": f(res["H2"]["p_one_sided"]), "HiCI": pct(res["H2"]["cp_hi"]), "HuN": res["ungated"]["n"], "HuK": res["ungated"]["k"],
         "HuExp": f"{res['ungated']['expected']:.1f}", "HuP": f"{res['ungated']['p_one_sided']:.3f}",
         "HuStorm": res["ungated_storm"]["hits_storm"], "HuStormFrac": pct(res["ungated_storm"]["frac_storm_all"]),
         "HuQuietK": res["ungated_storm"]["hits_quiet"], "HuQuietExp": f"{res['ungated_storm']['exp_quiet']:.1f}",
         "HsPwvP": f(res["S_pwv"]["p_global"]), "HsIonoP": f(res["S_iono"]["p_global"]),
         "HrNcal": int(pw.n_cal.median()), "HiNcal": int(ig.n_cal.median())}
    (REPO / "hourly_numbers.tex").write_text("% Auto-generated by census/hourly.py report. DO NOT EDIT BY HAND.\n" +
                                             "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fetch", "score", "report"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"fetch": lambda: fetch(a.workers), "score": score, "report": report}[a.stage]()
