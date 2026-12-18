"""Stage 5: pre-registered statistics (plan sections 4-7), figures and LaTeX macros for the census."""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402

from census.common import CFG, DATA, OUT, REPO, S13, plan_sha256, write_json  # noqa: E402

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#bdbdbd", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
RNG = np.random.default_rng(CFG["seed"])
NB = 2000


def pb_cdf(k, ps):
    """P(X <= k) for a Poisson-binomial sum."""
    return 1.0 - S13.poisson_binomial_tail(k + 1, ps) if k + 1 <= len(ps) else 1.0


def event_test(hits, p0):
    hits, p0 = np.asarray(hits, bool), np.asarray(p0, float)
    k, n = int(hits.sum()), len(hits)
    lo, hi = S13.clopper_pearson(k, n)
    return dict(n=n, k=k, expected=float(p0.sum()), p_one_sided=S13.poisson_binomial_tail(k, list(p0)),
                rate=k / n if n else np.nan, cp_lo=lo, cp_hi=hi, mean_p0=float(p0.mean()),
                excess_upper=hi - float(p0.mean()))


def cluster_boot(df, key, fn, nb=NB):
    groups = [g for _, g in df.groupby(key)]
    out = []
    for _ in range(nb):
        s = pd.concat([groups[i] for i in RNG.integers(0, len(groups), len(groups))])
        out.append(fn(s))
    return np.nanpercentile(out, [2.5, 97.5])


def sea(aux, keys, n_null=1000):
    ev = np.array([aux[k]["sea_event"] for k in keys])
    obs = np.nanmean(ev, 0)
    pl = [aux[k]["sea_placebo"] for k in keys]
    null = np.array([np.nanmean(np.array([p[RNG.integers(0, len(p))] for p in pl if len(p)]), 0) for _ in range(n_null)])
    return obs, np.nanpercentile(null, 2.5, 0), np.nanpercentile(null, 97.5, 0), null, ev


def exclusion(r_e, p0, k_obs, fracs):
    """r_e: (n_events, n_amps) recovery; returns boolean (n_fracs, n_amps): True = excluded at 95 %."""
    ex = np.zeros((len(fracs), r_e.shape[1]), bool)
    for i, f in enumerate(fracs):
        for j in range(r_e.shape[1]):
            ps = f * r_e[:, j] + (1 - f) * p0
            ex[i, j] = pb_cdf(k_obs, list(np.clip(ps, 0, 1))) < 0.05
    return ex


def lit_rule(aux, keys):
    ev = np.array([aux[k]["lit_event"] for k in keys], float)
    q = np.array([np.mean(aux[k]["lit_quiet"]) if len(aux[k]["lit_quiet"]) else np.nan for k in keys])
    diffs = []
    for _ in range(NB):
        i = RNG.integers(0, len(keys), len(keys))
        diffs.append(np.nanmean(ev[i]) - np.nanmean(q[i]))
    return dict(event_rate=float(np.nanmean(ev)), quiet_rate=float(np.nanmean(q)),
                diff_ci=list(np.percentile(diffs, [2.5, 97.5])), n=len(keys))


# ---------------------------------------------------------------------------------------------- Arm 1
def arm_pwv():
    sc = pd.read_csv(OUT / "pwv_station_scores.csv")
    with open(DATA / "pwv_aux.pkl", "rb") as f:
        A = pickle.load(f)
    aux, amps = A["aux"], np.array(A["amps"])
    near = sc[sc.role == "near"].copy()
    ev = near.groupby("event_id").agg(n_st=("stn", "size"), min_p=("p", "min"), hit=("hit", "any"), mag=("mag", "first"),
                                      d_min=("d_km", "min"), d_rd_min=("d_over_rd", "min"),
                                      p0=("far_achieved", lambda x: 1 - np.prod(1 - np.asarray(x))))
    ev["p_event"] = np.minimum(1, ev.n_st * ev.min_p)
    res = {"P1": event_test(ev.hit, ev.p0)}
    res["P1"]["n_station_pairs"] = int(len(near))
    res["P1"]["station_hits"] = int(near.hit.sum())
    res["P1"]["n_p_event_le_005"] = int((ev.p_event <= 0.05).sum())
    res["P1"]["binom_p_event_le_005"] = S13.binom_tail(int((ev.p_event <= 0.05).sum()), len(ev), 0.05)
    # S7 subsets
    for name, m in {"M>=7.5": ev.mag >= 7.5, "d<=0.3RD": ev.d_rd_min <= 0.3, "d<=100km": ev.d_min <= 100}.items():
        res[f"S7_{name}"] = event_test(ev.hit[m], ev.p0[m])
    # S1 dose-response (near + control)
    allr = sc.copy()
    allr["nlp"] = -np.log10(allr.p)
    allr["lr"] = np.log10(allr.d_over_rd)
    rho = st.spearmanr(allr.nlp, allr.lr).statistic
    ci = cluster_boot(allr, "event_id", lambda d: st.spearmanr(d.nlp, d.lr).statistic)
    res["S1"] = dict(rho=float(rho), ci=list(ci), n=len(allr))
    # S2 nearest vs control
    nearest = near.sort_values("d_km").groupby("event_id").first()
    ctrl = sc[sc.role == "control"].set_index("event_id")
    pair = nearest[["p"]].join(ctrl[["p"]], rsuffix="_ctrl", how="inner")
    w = st.wilcoxon(pair.p, pair.p_ctrl) if len(pair) > 5 else None
    res["S2"] = dict(n=len(pair), median_near=float(pair.p.median()), median_ctrl=float(pair.p_ctrl.median()),
                     wilcoxon_p=float(w.pvalue) if w else np.nan)
    # S3 superposed epoch (nearest station per event)
    keys = [(e, r.stn, "near") for e, r in nearest.iterrows() if (e, r.stn, "near") in aux]
    obs, lo, hi, null, _ = sea(aux, keys)
    pre = (A["lags"] >= -10) & (A["lags"] <= -1)
    res["S3"] = dict(n=len(keys), max_pre=float(np.nanmax(obs[pre])),
                     p_global=float(np.mean(np.nanmax(null[:, pre], 1) >= np.nanmax(obs[pre]))),
                     days_above_band=[int(l) for l, o, h in zip(A["lags"], obs, hi) if o > h])
    # S4 literature rule
    res["S4"] = lit_rule(aux, keys)
    # S5 exclusion (event recovery = best near station; anomaly assumed present at all near stations)
    rec = near.assign(key=list(zip(near.event_id, near.stn, near.role)))
    rec = rec[rec.key.isin(aux)]
    r_st = {k: aux[k]["inj"] for k in rec.key}
    r_e = np.array([np.nanmax([r_st[k] for k in g.key], 0) for _, g in rec.groupby("event_id")])
    p0 = ev.loc[[e for e, _ in rec.groupby("event_id")], "p0"].to_numpy()
    fracs = np.round(np.arange(0.05, 1.0001, 0.05), 2)
    exc = exclusion(r_e, p0, res["P1"]["k"], fracs)
    spread = float(near.spread_mm.median())
    res["S5"] = dict(spread_mm_median=spread, amps=list(amps), fracs=list(fracs),
                     min_excluded_frac_at_amp={f"{a:g}": (float(fracs[exc[:, j]].min()) if exc[:, j].any() else None)
                                               for j, a in enumerate(amps)})
    return res, ev, near, sc, (obs, lo, hi, A["lags"]), (fracs, amps, exc, spread)


# ---------------------------------------------------------------------------------------------- Arm 2
def arm_iono():
    df = pd.read_csv(OUT / "iono_event_scores.csv")
    with open(DATA / "iono_aux.pkl", "rb") as f:
        A = pickle.load(f)
    aux, amps = A["aux"], np.array(A["amps"])
    ok = df[df.primary_ok == True].copy()  # noqa: E712
    res = {"P2": event_test(ok.primary_hit.astype(bool), ok.primary_far_achieved)}
    for v in ("night_gated", "ungated"):
        o = df[df[f"{v}_ok"] == True]  # noqa: E712
        res[f"P2_{v}"] = event_test(o[f"{v}_hit"].astype(bool), o[f"{v}_far_achieved"])
    for name, m in {"M>=7.5": ok.mag >= 7.5}.items():
        res[f"S7_{name}"] = event_test(ok.primary_hit[m].astype(bool), ok.primary_far_achieved[m])
    keys = [e for e in ok.event_id if e in aux]
    obs, lo, hi, null, _ = sea(aux, keys)
    pre = (A["lags"] >= -10) & (A["lags"] <= -1)
    above = [int(l) for l, o, h, lw in zip(A["lags"], obs, hi, lo) if (o > h or o < lw) and -10 <= l <= -1]
    consec = any(b - a == 1 for a, b in zip(above, above[1:]))
    res["S3"] = dict(n=len(keys), days_outside_band_pre=above, two_consecutive=bool(consec),
                     p_global=float(np.mean(np.nanmax(np.abs(null[:, pre]), 1) >= np.nanmax(np.abs(obs[pre])))))
    res["S4"] = lit_rule(aux, keys)
    r_e = np.array([aux[e]["inj"] for e in keys])
    p0 = ok.set_index("event_id").loc[keys, "primary_far_achieved"].to_numpy()
    fracs = np.round(np.arange(0.05, 1.0001, 0.05), 2)
    exc = exclusion(r_e, p0, res["P2"]["k"], fracs)
    spread = float(ok.primary_spread_tecu.median())
    res["S5"] = dict(spread_tecu_median=spread, min_excluded_frac_at_amp={
        f"{a:g}": (float(fracs[exc[:, j]].min()) if exc[:, j].any() else None) for j, a in enumerate(amps)})
    return res, ok, (obs, lo, hi, A["lags"]), (fracs, amps, exc, spread)


# ---------------------------------------------------------------------------------------------- figures
def fig_census(near_pwv, iono_ok):
    ev = pd.read_csv(OUT / "census_events_all.csv")
    ev = ev[ev.kept]
    fig, ax = plt.subplots(figsize=(7.16, 3.3))
    ax.grid(False)
    ax.scatter(ev.longitude, ev.latitude, s=10, facecolors="none", edgecolors=GREY, lw=0.8, label="Census event (not scored)")
    sp = ev[ev.event_id.isin(iono_ok.event_id)]
    ax.scatter(sp.longitude, sp.latitude, s=(sp.mag - 6.5) * 22, c=ORANGE, alpha=0.75, edgecolors="white", lw=0.5, label="Ionosphere arm")
    pp = ev[ev.event_id.isin(near_pwv.event_id)]
    ax.scatter(pp.longitude, pp.latitude, s=8, c=BLUE, marker="s", edgecolors="white", lw=0.4, label="Troposphere arm (+ NGL stations)")
    ax.set_xlim(-180, 180); ax.set_ylim(-65, 75)
    ax.set_xlabel("Longitude (deg)"); ax.set_ylabel("Latitude (deg)")
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "Fig_Census_Map.png"); plt.close(fig)


def fig_arm(name, p_values, sea_t, unit_note, path, dose=None):
    obs, lo, hi, lags = sea_t
    ncol = 3 if dose is not None else 2
    fig, axs = plt.subplots(1, ncol, figsize=(7.16, 2.5))
    ax = axs[0]
    ax.hist(p_values, bins=np.linspace(0, 1, 11), color=BLUE, edgecolor="white", lw=2)
    ax.axhline(len(p_values) / 10, color=INK2, ls="--", lw=1)
    ax.text(0.98, len(p_values) / 10, "uniform (null)", ha="right", va="bottom", color=INK2, fontsize=7)
    ax.set_xlabel("Empirical p (pre-event window)"); ax.set_ylabel("Count"); ax.set_title("(a)", loc="left", fontsize=8)
    ax = axs[1]
    ax.fill_between(lags, lo, hi, color=GREY, alpha=0.5, lw=0, label="95% placebo band")
    ax.plot(lags, obs, color=BLUE, label="Census stack")
    ax.axvline(0, color=INK2, lw=1); ax.axvspan(-10, -1, color=BLUE, alpha=0.06, lw=0)
    ax.set_xlabel("Day relative to mainshock"); ax.set_ylabel(f"Mean Z {unit_note}"); ax.set_title("(b)", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    if dose is not None:
        ax = axs[2]
        d = dose
        for role, col, lab in (("near", BLUE, "Near (d<=R_D)"), ("control", ORANGE, "Far control")):
            s = d[d.role == role]
            ax.scatter(s.d_over_rd, -np.log10(s.p), s=9, c=col, alpha=0.55, edgecolors="none", label=lab)
        bins = np.logspace(np.log10(max(d.d_over_rd.min(), 1e-3)), np.log10(d.d_over_rd.max()), 8)
        cen = 0.5 * (bins[1:] + bins[:-1])
        med = [(-np.log10(d.p[(d.d_over_rd >= a) & (d.d_over_rd < b)])).mean() for a, b in zip(bins[:-1], bins[1:])]
        ax.plot(cen, med, color=INK, lw=1.5, marker="o", ms=4, label="Bin mean")
        ax.axhline(np.log10(np.e) * 1.0, color=INK2, ls="--", lw=1)  # E[-log10 U] = 1/ln10
        ax.set_xscale("log"); ax.set_xlabel("Distance / Dobrovolsky radius"); ax.set_ylabel("-log10 p")
        ax.set_title("(c)", loc="left", fontsize=8); ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_exclusion(pwv_x, iono_x, path):
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6))
    for ax, (fracs, amps, exc, spread), unit, title in ((axs[0], pwv_x, "mm", "(a) GNSS PWV"), (axs[1], iono_x, "TECU", "(b) GIM dVTEC")):
        amps = np.asarray(amps)
        a_phys = amps * spread
        lim = [fracs[exc[:, j]].min() if exc[:, j].any() else np.nan for j in range(len(amps))]
        ax.fill_between(a_phys, lim, 1.0, where=np.isfinite(lim), color=BLUE, alpha=0.25, lw=0, step="mid", label="Excluded at 95%")
        ax.plot(a_phys, lim, color=BLUE, drawstyle="steps-mid")
        ax.set_ylim(0, 1.0); ax.set_xlim(0, a_phys.max())
        ax.set_xlabel(f"3-day anomaly amplitude ({unit}; {spread:.2f} {unit} per sigma)")
        ax.set_ylabel("Fraction of earthquakes with anomaly"); ax.set_title(title, loc="left", fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_literature(lp, li, path):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(2)
    ax.bar(x - 0.18, [lp["event_rate"], li["event_rate"]], 0.34, color=BLUE, label="10 d before mainshock")
    ax.bar(x + 0.18, [lp["quiet_rate"], li["quiet_rate"]], 0.34, color=GREY, label="Random quiet windows")
    for xi, v in zip(list(x - 0.18) + list(x + 0.18), [lp["event_rate"], li["event_rate"], lp["quiet_rate"], li["quiet_rate"]]):
        ax.text(xi, v + 0.01, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, ["GNSS PWV", "GIM VTEC"]); ax.set_ylabel("Windows flagged by mu +/- 2 sigma rule")
    ax.set_ylim(0, max(lp["event_rate"], li["event_rate"], lp["quiet_rate"], li["quiet_rate"]) * 1.3)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def macros(rp, ri):
    def pct(x):
        return f"{100 * x:.1f}\\%"
    m = {
        "CenNevPWV": rp["P1"]["n"], "CenPairsPWV": rp["P1"]["n_station_pairs"],
        "CenHitsPWV": rp["P1"]["k"], "CenExpPWV": f"{rp['P1']['expected']:.1f}", "CenPPWV": f"{rp['P1']['p_one_sided']:.2f}",
        "CenRatePWV": pct(rp["P1"]["rate"]), "CenCIhiPWV": pct(rp["P1"]["cp_hi"]), "CenExcessPWV": pct(max(rp["P1"]["excess_upper"], 0)),
        "CenRho": f"{rp['S1']['rho']:.3f}", "CenRhoLo": f"{rp['S1']['ci'][0]:.3f}", "CenRhoHi": f"{rp['S1']['ci'][1]:.3f}",
        "CenNevIono": ri["P2"]["n"], "CenHitsIono": ri["P2"]["k"], "CenExpIono": f"{ri['P2']['expected']:.1f}",
        "CenPIono": f"{ri['P2']['p_one_sided']:.2f}", "CenRateIono": pct(ri["P2"]["rate"]), "CenCIhiIono": pct(ri["P2"]["cp_hi"]),
        "CenExcessIono": pct(max(ri["P2"]["excess_upper"], 0)),
        "LitEvPWV": pct(rp["S4"]["event_rate"]), "LitQPWV": pct(rp["S4"]["quiet_rate"]),
        "LitEvIono": pct(ri["S4"]["event_rate"]), "LitQIono": pct(ri["S4"]["quiet_rate"]),
        "SpreadMM": f"{rp['S5']['spread_mm_median']:.2f}", "SpreadTECU": f"{ri['S5']['spread_tecu_median']:.2f}",
    }
    lines = ["% Auto-generated by census/stats.py. DO NOT EDIT BY HAND."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (REPO / "census_numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    rp, ev_p, near, sc, sea_p, exc_p = arm_pwv()
    ri, ok_i, sea_i, exc_i = arm_iono()
    ev_p.to_csv(OUT / "pwv_event_level.csv")
    fig_census(near, ok_i)
    fig_arm("pwv", near.sort_values("d_km").groupby("event_id").p.first(), sea_p, "(nearest station)", OUT / "Fig_PWV_Census.png", dose=sc)
    fig_arm("iono", ok_i.primary_p, sea_i, "(epicentre dVTEC)", OUT / "Fig_Iono_Census.png")
    fig_exclusion(exc_p, exc_i, OUT / "Fig_Exclusion.png")
    fig_literature(rp["S4"], ri["S4"], OUT / "Fig_Literature_Rule.png")
    summary = dict(plan_sha256=plan_sha256(), config=CFG, pwv=rp, iono=ri)
    write_json(OUT / "census_summary.json", summary)
    macros(rp, ri)
    print(json.dumps({"P1": rp["P1"], "S1": rp["S1"], "S2": rp["S2"], "S3": rp["S3"], "S4": rp["S4"],
                      "P2": ri["P2"], "P2_night": ri["P2_night_gated"], "P2_ungated": ri["P2_ungated"],
                      "S3_iono": ri["S3"], "S4_iono": ri["S4"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
