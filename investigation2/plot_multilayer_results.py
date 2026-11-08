"""
investigation2/plot_multilayer_results.py
Generates the publication-quality multi-panel forensic audit figure for Investigation 2.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from run_investigation2_analysis import load_or_synthesize_pilot_dataset
from investigation2.space_weather import SpaceWeatherGate, SpaceWeatherState


def generate_audit_figure(output_png: Path):
    df = load_or_synthesize_pilot_dataset(PROJECT_ROOT / "04_Multilayer_Pilot")
    gate = SpaceWeatherGate(kp_thresh=3.0, dst_thresh=-30.0)
    screened = gate.screen_ionospheric_series(df)

    res_mm = screened["pwv_gnss"] - screened["tcwv_era5"]
    z_res = res_mm / 1.50

    fig, axes = plt.subplots(5, 1, figsize=(11, 13), sharex=True, gridspec_kw={'hspace': 0.18})
    dates = screened["date"]

    win_start = pd.to_datetime("2025-01-02")
    win_end = pd.to_datetime("2025-01-06")
    eq_time = pd.to_datetime("2025-01-07")

    for ax in axes:
        ax.axvspan(win_start, win_end, color="#ffeedd", alpha=0.6, label="Pre-Event Window ([-5, -1] d)" if ax == axes[0] else "")
        ax.axvline(eq_time, color="red", linestyle="--", linewidth=1.5, label="Mainshock (Mw 7.1)" if ax == axes[0] else "")

    # Panel 1: Troposphere
    axes[0].plot(dates, z_res, color="#1f4e79", lw=1.6, label=r"Floored Residual $Z_{\mathrm{res}}$ (Floor = 1.50 mm)")
    axes[0].axhline(2.0, color="gray", linestyle=":", lw=1.2, label=r"Threshold ($+2.0\sigma$)")
    axes[0].set_ylabel("Tropo (Z)", fontsize=10, fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True, fontsize=8)
    axes[0].set_title("Investigation 2: Audited 36-Day Common-Period Multi-Layer Evaluation", fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Ionosphere
    valid_iono = screened[screened["iono_quality"] == 2]
    invalid_iono = screened[screened["iono_quality"] == 1]
    axes[1].plot(valid_iono["date"], valid_iono["vtec_z"], "o-", color="#5c2d91", lw=1.4, markersize=4, label="VTEC Z (Geomagnetically Quiet)")
    if not invalid_iono.empty:
        axes[1].scatter(invalid_iono["date"], invalid_iono["vtec_z"], color="#d9534f", s=55, marker="x", linewidths=2.0, zorder=5, label="VTEC Invalidate (Storm Confounded)")
    axes[1].axhline(2.0, color="gray", linestyle=":", lw=1.2)
    axes[1].set_ylabel("Iono (Z)", fontsize=10, fontweight="bold")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # Panel 3: Space Weather Gate
    ax3_twin = axes[2].twinx()
    axes[2].bar(dates, screened["kp_max"], color="#d9534f", alpha=0.45, width=0.6, label=r"OMNIWeb $\mathrm{Kp}_{\max}$")
    axes[2].axhline(3.0, color="#d9534f", linestyle="--", lw=1.2, label=r"Quiet Gate Limit ($\mathrm{Kp} \geq 3.0$)")
    ax3_twin.plot(dates, screened["dst_min"], color="#2c3e50", lw=1.4, label=r"$\mathrm{Dst}_{\min}$ (nT)")
    ax3_twin.axhline(-30.0, color="#2c3e50", linestyle=":", lw=1.2, label=r"Storm Floor ($\mathrm{Dst} \leq -30$ nT)")
    axes[2].set_ylabel(r"$\mathrm{Kp}_{\max}$", fontsize=10, fontweight="bold", color="#d9534f")
    ax3_twin.set_ylabel(r"$\mathrm{Dst}_{\min}$ (nT)", fontsize=10, fontweight="bold", color="#2c3e50")
    axes[2].set_ylim(0, 6)
    ax3_twin.set_ylim(-60, 15)
    axes[2].grid(True, linestyle="--", alpha=0.4)

    # Separate, non-overlapping legends
    axes[2].legend(loc="upper left", frameon=True, fontsize=8)
    ax3_twin.legend(loc="lower left", frameon=True, fontsize=8)

    # Panel 4: Sentinel-5P Atmospheric Trace Gases
    valid_co = screened[screened["CO_quality"] == 2]
    valid_ch4 = screened[screened["CH4_quality"] == 2]
    axes[3].plot(valid_co["date"], valid_co["CO_z"], "s-", color="#2e7d32", lw=1.3, markersize=3.5, label="Sentinel-5P CO (qa >= 0.50)")
    axes[3].scatter(valid_ch4["date"], valid_ch4["CH4_z"], color="#ef6c00", s=30, marker="^", label="Sentinel-5P CH4 (13 Swath Gaps)")
    axes[3].axhline(2.0, color="gray", linestyle=":", lw=1.2)
    axes[3].set_ylabel("Gas (Z)", fontsize=10, fontweight="bold")
    axes[3].legend(loc="upper left", frameon=True, fontsize=8)
    axes[3].grid(True, linestyle="--", alpha=0.4)

    # Panel 5: Multi-Domain Coincidence Index (J_e)
    daily_states = pd.read_csv(PROJECT_ROOT / "investigation2_outputs" / "daily_domain_states.csv", parse_dates=["date"])
    dom_cols = [c for c in daily_states.columns if c.startswith("dom_")]
    daily_je = daily_states[dom_cols].sum(axis=1)

    axes[4].step(daily_states["date"], daily_je, where="mid", color="#008080", lw=2.0, label=r"Daily Domain Coincidence Index ($J_e$)")
    axes[4].axhline(2.0, color="red", linestyle="--", lw=1.3, label=r"Candidate Multi-Layer Alert Threshold ($J_e \geq 2$)")
    axes[4].set_ylabel(r"$J_e$ Domain Hits", fontsize=10, fontweight="bold")
    axes[4].set_yticks([0, 1, 2, 3, 4])
    axes[4].set_ylim(-0.2, 3.5)
    axes[4].legend(loc="upper left", frameon=True, fontsize=8)
    axes[4].grid(True, linestyle="--", alpha=0.4)

    axes[4].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[4].xaxis.set_major_locator(mdates.DayLocator(interval=4))
    axes[4].set_xlabel("Date (UTC)", fontsize=11, fontweight="bold")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Master audit figure regenerated: {output_png}")


if __name__ == "__main__":
    out_file = PROJECT_ROOT / "investigation2_outputs" / "Figure_Investigation2_Pilot_Ablation.png"
    generate_audit_figure(out_file)