"""
investigation2/plot_precursors.py
Deterministic visualization without wildcard path resolution.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def generate_multilayer_candidate_plot(
    manifest_csv: Path,
    output_png: Path,
    target_window: tuple[str, str] = ("2024-12-08", "2025-01-12")
) -> None:
    if not manifest_csv.is_file():
        raise ValueError(f"Explicit manifest CSV must be provided. Found invalid path: {manifest_csv}")

    df = pd.read_csv(manifest_csv, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    
    # Clip to target window
    start_dt, end_dt = target_window
    sub = df.loc[start_dt:end_dt]
    
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    
    # Panel 1: Tropospheric PWV & ERA5 Residuals
    if "pwv_res_z" in sub.columns:
        axes[0].plot(sub.index, sub["pwv_res_z"], label="Troposphere (Floored PWV Res Z)", color="navy")
        axes[0].axhline(2.0, color="gray", linestyle="--", alpha=0.6)
        axes[0].legend(loc="upper left")
        axes[0].set_ylabel("Std Dev (Z)")

    # Panel 2: Regional Ionosphere (VTEC / ROTI) - NOT smoothed GIM
    if "roti" in sub.columns:
        axes[1].plot(sub.index, sub["roti"], label="Ionosphere (Regional ROTI)", color="purple")
        axes[1].legend(loc="upper left")
        axes[1].set_ylabel("TECU/min")

    # Panel 3: Trace Gas Columns (Plot only valid points; gaps remain unjoined)
    if "CO" in sub.columns and "CO_quality" in sub.columns:
        valid_co = sub[sub["CO_quality"] == 2]
        axes[2].scatter(valid_co.index, valid_co["CO"], label="Sentinel-5P CO (Valid)", color="forestgreen", s=25)
        axes[2].legend(loc="upper left")
        axes[2].set_ylabel("mol/m^2")

    # Panel 4: Space-Weather Gate (OMNIWeb Kp / Dst)
    if "kp" in sub.columns:
        axes[3].bar(sub.index, sub["kp"], label="OMNIWeb Kp Index", color="firebrick", alpha=0.7)
        axes[3].axhline(4.0, color="red", linestyle=":", label="Quiet Gate (Kp >= 4.0)")
        axes[3].legend(loc="upper left")
        axes[3].set_ylabel("Kp")

    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=300)
    plt.close()