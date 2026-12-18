"""EXPLORATORY (not pre-registered; added after the night-time secondary variant showed an excess).

Placebo-epicentre test: score each event's dates at pseudo-epicentres on the same latitude, shifted in longitude
by +120, 180 and -120 deg (each with its own +/-45, +/-90 deg controls). A seismic precursor is local to the
rupture; an excess that also appears at pseudo-epicentres on the same dates is not.
"""
import numpy as np
import pandas as pd

from census import omni
from census.common import CFG, DATA, OUT, event_years, hav
from census.fetch_ionex import HOURS, load_day
from census.score_iono import D0, D1, _wrap, score_series, windows
from census.stats import event_test

SHIFTS = [120.0, 180.0, -120.0]


def extract_vec(lat, lon):
    """Vectorised bilinear extraction: returns day-mean and night-mean arrays (days, points)."""
    lat, lon = np.asarray(lat, float), _wrap(lon)
    fi, fj = (87.5 - lat) / 2.5, (lon + 180.0) / 5.0
    i0, j0 = np.clip(np.floor(fi), 0, 69).astype(int), np.clip(np.floor(fj), 0, 71).astype(int)
    a, b = (fi - i0)[None, :], (fj - j0)[None, :]
    night = np.array([[(0 <= ((h + lo / 15.0) % 24.0) < 4) for lo in lon] for h in HOURS])  # (12, P)
    days = pd.date_range(D0, D1)
    dm, nm = np.full((len(days), len(lat)), np.nan), np.full((len(days), len(lat)), np.nan)
    for k, d in enumerate(days):
        g = load_day(d)
        if g is None:
            continue
        v = ((1 - a) * (1 - b) * g[:, i0, j0] + (1 - a) * b * g[:, i0, j0 + 1]
             + a * (1 - b) * g[:, i0 + 1, j0] + a * b * g[:, i0 + 1, j0 + 1])  # (12, P)
        ok = np.isfinite(v)
        with np.errstate(invalid="ignore", divide="ignore"):
            dm[k] = np.where(ok.sum(0) >= 10, np.nansum(np.where(ok, v, 0), 0) / ok.sum(0), np.nan)
            nok = night & ok
            nm[k] = np.where(nok.sum(0) >= 1, np.nansum(np.where(nok, v, 0), 0) / np.maximum(nok.sum(0), 1), np.nan)
    return days, dm, nm


def main():
    sc = pd.read_csv(OUT / "iono_event_scores.csv", parse_dates=["date0"])
    ev = pd.read_csv(OUT / "census_events_all.csv", parse_dates=["date0"])
    ev = ev[ev.kept].set_index("event_id")
    cat = pd.read_csv(DATA / "catalog" / "background_m55.csv", parse_dates=["t"])
    cat_t = cat.t.values.astype("datetime64[ns]")
    use = sc[sc.night_gated_ok == True].event_id.tolist()  # noqa: E712  same 115 events as the real test
    names, lats, lons = [], [], []
    for e in use:
        r = ev.loc[e]
        for s in [0.0] + SHIFTS:
            base = r.longitude + s
            for o in [0.0] + CFG["iono_ctrl_dlon"]:
                names.append((e, s, o)); lats.append(r.latitude); lons.append(base + o)
    days, dm, nm = extract_vec(lats, lons)
    col = {n: i for i, n in enumerate(names)}
    gate = omni.daily().disturbed.reindex(days).fillna(False).astype(bool).to_numpy()
    rows = []
    for e in use:
        r = ev.loc[e]
        t0 = pd.Timestamp(r.date0)
        for s in [0.0] + SHIFTS:
            epi = nm[:, col[(e, s, 0.0)]]
            ctrl = np.column_stack([nm[:, col[(e, s, o)]] for o in CFG["iono_ctrl_dlon"]])
            x = pd.Series(np.where((np.isfinite(ctrl).sum(1) >= 3) & ~gate, epi - np.nanmean(ctrl, 1), np.nan), index=days)
            plat, plon = r.latitude, float(_wrap(r.longitude + s))
            pe = pd.Series({"latitude": plat, "longitude": plon})
            excl = [t0]
            qw = windows(x, pe, cat_t, cat.latitude.values, cat.longitude.values, cat.mag.values, excl, event_years(t0))
            res = score_series(x, pe, t0, qw)
            rows.append(dict(event_id=e, shift=s, ok=res is not None, hit=res["hit"] if res else np.nan,
                             far=res["far_achieved"] if res else np.nan, p=res["p"] if res else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "explore_placebo_epicentre_night.csv", index=False)
    real = sc.set_index("event_id").loc[use]
    print("check: real-epicentre hits (vectorised) =", int(df[(df["shift"] == 0) & df.ok].hit.sum()),
          "vs score_iono =", int(real.night_gated_hit.sum()))
    for s in [0.0] + SHIFTS:
        o = df[(df["shift"] == s) & df.ok]
        t = event_test(o.hit.astype(bool), o.far)
        print(f"shift {s:+6.0f} deg: n={t['n']} hits={t['k']} expected={t['expected']:.1f} p={t['p_one_sided']:.4f}")


if __name__ == "__main__":
    main()
