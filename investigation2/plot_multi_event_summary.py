"""
investigation2/plot_multi_event_summary.py
Generates the publication-quality 5-event comparison bar chart across Models A through F
from the 100% real-data ablation matrix.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_multievent_figure(matrix_csv: Path, output_png: Path):
    df = pd.read_csv(matrix_csv)
    events = df[["Event_ID", "Event_Name", "Mw", "Station"]].drop_duplicates().reset_index(drop=True)

    model_names = [
        ("Model_A_Troposphere", "Model A (Tropo)"),
        ("Model_B_Ionosphere", "Model B (Iono)"),
        ("Model_C_Tropo_Iono", "Model C (Tropo+Iono)"),
        ("Model_D_Tropo_Iono_Composition", "Model D (+Composition)"),
        ("Model_E_Tropo_Iono_Geochemical", "Model E (+Geochem)"),
        ("Model_F_Full_Validated", "Model F (All Domains)")
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    n_events = len(events)
    n_models = len(model_names)
    bar_width = 0.13
    indices = np.arange(n_events)

    colors = ["#1f4e79", "#5c2d91", "#008080", "#2e7d32", "#d9534f", "#2c3e50"]

    for i, (m_key, m_label) in enumerate(model_names):
        sub = df[df["Ablation_Model"] == m_key]
        je_vals = [float(sub[sub["Event_ID"] == ev_id]["Max_Je"].values[0]) for ev_id in events["Event_ID"]]
        offset = (i - n_models / 2.0 + 0.5) * bar_width
        bars = ax.bar(indices + offset, je_vals, width=bar_width, label=m_label, color=colors[i], alpha=0.88)
        for bar, val in zip(bars, je_vals):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 0.06,
                    f"{int(val)}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color=colors[i]
                )

    for idx, row in events.iterrows():
        ev_sub = df[df["Event_ID"] == row["Event_ID"]]
        if ev_sub["Max_Je"].max() == 0:
            ax.text(
                idx, 0.10, "$J_e = 0$\n(All Models)",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#cccccc", lw=0.8)
            )

    ax.axhline(2.0, color="red", linestyle="--", linewidth=1.5, label=r"Candidate Multi-Layer Alert Threshold ($J_e \geq 2$)")

    event_labels = [f"{row['Event_Name']}\n($M_w {row['Mw']}$ — {row['Station']})" for _, row in events.iterrows()]
    ax.set_xticks(indices)
    ax.set_xticklabels(event_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel(r"Maximum Coincidence Index ($J_e$)", fontsize=11, fontweight="bold")
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylim(0, 3.2)
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax.set_title("Investigation 2: Real-Data Cross-Layer Coincidence Index ($J_e$) Across 5 Global Earthquakes", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=9, ncol=2)

    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=300)
    plt.close()
    print(f"[OK] Real-data multi-event figure generated: {output_png}")


if __name__ == "__main__":
    matrix_file = PROJECT_ROOT / "investigation2_outputs" / "ablation_multi_event_matrix.csv"
    out_file = PROJECT_ROOT / "investigation2_outputs" / "Figure_Investigation2_MultiEvent_Ablation.png"
    generate_multievent_figure(matrix_file, out_file)