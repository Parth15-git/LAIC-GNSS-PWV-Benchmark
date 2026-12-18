"""Case study: a short, non-deseasonalised baseline manufactures a pre-seismic 'anomaly' (2016 Kumamoto, AIRA)."""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from census.common import DATA, OUT, S13  # noqa: E402
from census.stats import BLUE, GREY, INK, INK2, ORANGE  # noqa: E402

TROP = os.environ.get("LAIC_SEED_TROP", "03_Troposphere")


def main():
    s = S13.parse_station_trop_zips("AIRA", range(2015, 2026), trop_dir=TROP)["PWV_mean"]
    z = S13.guarded_baseline(s)
    t0 = pd.Timestamp("2016-04-15")
    win = s.loc["2016-01-20":"2016-04-20"]
    quiet = win[(win.index < t0 - pd.Timedelta(days=10)) | (win.index > t0 + pd.Timedelta(days=5))]
    med = quiet.median()
    mad = 1.4826 * np.median(np.abs(quiet - med))
    z_short = (win - med) / mad
    pre = slice(t0 - pd.Timedelta(days=10), t0 - pd.Timedelta(days=1))
    z2_short = np.sort(z_short.loc[pre].dropna())[-2]
    z2_guard = np.sort(z["Z"].loc[pre].dropna())[-2]
    cat = pd.read_csv(DATA / "catalog" / "background_m55.csv", parse_dates=["t"]).rename(columns={"t": "time_dt"})
    qw = S13.build_quiet_windows(31.82, 130.60, z, cat, range(2015, 2026), [t0, pd.Timestamp("2024-08-08")])
    held = np.array([w["z2_pos"] for w in qw if abs((w["mid_ts"] - t0).days) > 180])
    k = S13.k_star_from_scores(held, 0.05)

    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5))
    ax = axs[0]
    ax.plot(win.index, win.values, color=INK2, lw=1, label="AIRA daily PWV")
    ax.axhline(med, color=ORANGE, lw=1.5, ls="--", label="85-day window median (no deseasonalisation)")
    ax.plot(z.loc[win.index[0]:win.index[-1]].index, z["med"].loc[win.index[0]:win.index[-1]], color=BLUE, lw=1.5,
            label="Day-of-year climatology (guarded)")
    ax.axvspan(t0 - pd.Timedelta(days=10), t0 - pd.Timedelta(days=1), color=BLUE, alpha=0.08, lw=0)
    ax.axvline(t0, color=INK, lw=1)
    ax.set_ylabel("PWV (mm)"); ax.set_title("(a) 2016 Kumamoto, station AIRA", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.tick_params(axis="x", labelrotation=30)
    ax = axs[1]
    ax.set_axisbelow(True)
    vals = [z2_short, z2_guard]
    ax.bar([0, 1], vals, 0.5, color=[ORANGE, BLUE])
    ax.axhline(k, color=INK2, ls="--", lw=1)
    ax.text(1.3, k, f"locked k* = {k:.2f}\n(5% quiet FAR)", va="center", fontsize=7, color=INK2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks([0, 1], ["Short window,\nno deseasonalisation", "Guarded DOY\nbaseline"])
    ax.set_xlim(-0.5, 2.1); ax.set_ylabel("Pre-event Z(2)"); ax.set_title("(b) Same data, two baselines", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "Fig_Seasonal_Artifact.png"); plt.close(fig)
    print(f"Z2 short={z2_short:.3f} guarded={z2_guard:.3f} k*={k:.3f} n_held={len(held)}")


if __name__ == "__main__":
    main()
