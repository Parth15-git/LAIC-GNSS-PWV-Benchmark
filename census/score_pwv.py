"""Stage 4 (Arm 1): score every station-event pair with the unchanged Step 13 primary family.

Outputs census_outputs/pwv_station_scores.csv and census_data/pwv_aux.pkl (injection curves, SEA segments,
literature-rule window flags) for census/stats.py.
"""
import pickle
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from census.common import CFG, DATA, OUT, S13, event_years

AMPS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
SEA_LAGS = np.arange(-30, 11)
N_PLACEBO = 40


def load_series(stn, years):
    parts = []
    for y in years:
        p = DATA / "ngl_daily" / f"{stn}.{y}.csv"
        if p.exists():
            d = pd.read_csv(p, index_col=0, parse_dates=True)
            if len(d):
                parts.append(d)
    return pd.concat(parts).sort_index() if parts else pd.DataFrame()


def literature_flag(x, w0, w1):
    """>= 1 day in [w0, w1] outside trailing-30-day mean +/- 2 sigma (needs >= 20 trailing days)."""
    for t in pd.date_range(w0, w1):
        if t not in x.index:
            continue
        ref = x.loc[t - pd.Timedelta(days=30): t - pd.Timedelta(days=1)]
        if len(ref) >= 20 and abs(x.loc[t] - ref.mean()) > 2.0 * ref.std():
            return True
    return False


def segment(z, day0):
    idx = [day0 + pd.Timedelta(days=int(l)) for l in SEA_LAGS]
    return z.reindex(idx).to_numpy(dtype=float)


def score(args):
    r, cat, excl = args
    t0 = pd.Timestamp(r["date0"])
    years = event_years(t0)
    s = load_series(r["stn"], years)
    if s.empty:
        return None
    pwv = s["PWV_mean"].dropna()
    z = S13.guarded_baseline(pwv)
    qw = S13.build_quiet_windows(r["lat"], r["lon"], z, cat, years, excl)
    rng = np.random.default_rng(CFG["seed"] + zlib.crc32((r["stn"] + r["event_id"]).encode()))
    res = S13.evaluate_variant(z, qw, t0, n_boot=200, rng=rng)
    if res is None or not res["reliable"]:
        return None
    held = [w for w in qw if abs((w["mid_ts"] - t0).days) > CFG["held_out_days"]]
    thr = [(r["stn"], w, res["k_star"]) for w in held]
    inj = S13.injection_curve(thr, "one_sided_positive", AMPS, [3], rng, reps=5)
    pre = z.loc[t0 - pd.Timedelta(days=10): t0 - pd.Timedelta(days=1)]
    lit_ev = literature_flag(pwv, t0 - pd.Timedelta(days=10), t0 - pd.Timedelta(days=1))
    lit_q = [literature_flag(pwv, w["start"], w["end"]) for w in held]
    pick = rng.choice(len(held), size=min(N_PLACEBO, len(held)), replace=False)
    aux = dict(inj=inj.set_index("amplitude_sigma")["recovery_pct"].reindex(AMPS).to_numpy() / 100.0,
               sea_event=segment(z["Z"], t0),
               sea_placebo=np.array([segment(z["Z"], held[i]["end"] + pd.Timedelta(days=1)) for i in pick]),
               lit_event=lit_ev, lit_quiet=np.array(lit_q, dtype=bool))
    row = dict(event_id=r["event_id"], role=r["role"], rank=r["rank"], stn=r["stn"], d_km=r["d_km"],
               d_over_rd=r["d_km"] / r["rd_km"], mag=r["mag"], date0=t0.date(),
               n_cal=res["N_cal"], k_star=res["k_star"], far_achieved=res["FAR_achieved"],
               z2=res["ev_stat"], days_over=res["days_over"], p=res["raw_p"], hit=res["hit"],
               pre_valid=int(pre["Z"].notna().sum()), spread_mm=float(pre["mad"].median()),
               pre_max_pwv_mm=float(pre["raw"].max()), lit_event=lit_ev, lit_quiet_rate=float(np.mean(lit_q)) if lit_q else np.nan)
    return row, (r["event_id"], r["stn"], r["role"]), aux


def main(workers=6):
    used = pd.read_csv(OUT / "census_stations_used.csv", parse_dates=["date0"])
    sel = pd.read_csv(OUT / "census_station_selection.csv", parse_dates=["date0"])
    cat = pd.read_csv(DATA / "catalog" / "background_m55.csv", parse_dates=["t"]).rename(columns={"t": "time_dt"})
    excl = {}
    for r in sel.itertuples():
        excl.setdefault(r.stn, set()).add(pd.Timestamp(r.date0))
    jobs = [(r, cat, sorted(excl.get(r["stn"], []))) for r in used.to_dict("records")]
    rows, aux = [], {}
    with ProcessPoolExecutor(workers) as pool:
        for k, out in enumerate(pool.map(score, jobs, chunksize=2), 1):
            if out is not None:
                rows.append(out[0])
                aux[out[1]] = out[2]
            if k % 50 == 0:
                print(f"{k}/{len(jobs)} scored", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pwv_station_scores.csv", index=False)
    with open(DATA / "pwv_aux.pkl", "wb") as f:
        pickle.dump(dict(amps=AMPS, lags=SEA_LAGS, aux=aux), f)
    print(f"scored {len(df)} station-event pairs over {df.event_id.nunique()} events")


if __name__ == "__main__":
    main()
