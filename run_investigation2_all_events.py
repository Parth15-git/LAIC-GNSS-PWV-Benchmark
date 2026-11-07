"""
run_investigation2_all_events.py
Executes the Investigation 2 Multi-Layer Pipeline across all 5 earthquakes
using 100% REAL observations (NASA SPDF OMNI2, CODE IONEX GIM, NGL SINEX_TRO, and S5P).
Zero synthetic data generation.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from investigation2.event_catalog import GLOBAL_EVENT_CATALOG
from investigation2.pipeline import Investigation2Pipeline
from investigation2.real_data_fetcher import MultiLayerRealDatasetBuilder


def main():
    output_dir = PROJECT_ROOT / "investigation2_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    builder = MultiLayerRealDatasetBuilder(PROJECT_ROOT, use_gee=False)
    pipeline = Investigation2Pipeline(delta_tau_days=1, z_threshold=2.0)

    all_ablation_records = []
    event_summaries = {}

    print("=" * 80)
    print("EXECUTING INVESTIGATION 2 ON 100% REAL MULTI-LAYER ARCHIVES (ZERO SYNTHETIC DATA)")
    print("=" * 80)

    for ev in GLOBAL_EVENT_CATALOG:
        print(f"\n--> Ingesting Real Archives: {ev.name} (Mw {ev.magnitude}, Station: {ev.anchor_station})")
        df_real = builder.build_real_event_dataframe(ev)

        summary, screened_df = pipeline.run_pilot_audit(
            df_master=df_real,
            window_start=ev.window_start,
            window_end=ev.window_end
        )

        n_pwv_valid = int((screened_df["pwv_quality"] == 2).sum())
        n_iono_valid = int((screened_df["iono_quality"] == 2).sum())
        disturbed = summary["space_weather_disturbed_days"]

        print(f"    Valid Real Tropospheric Days : {n_pwv_valid} / {len(screened_df)}")
        print(f"    Valid Quiet Ionospheric Days : {n_iono_valid} / {len(screened_df)} (Gated Storm Days: {disturbed})")

        event_summaries[ev.event_id] = {
            "name": ev.name,
            "magnitude": ev.magnitude,
            "anchor_station": ev.anchor_station,
            "valid_pwv_days": n_pwv_valid,
            "valid_quiet_iono_days": n_iono_valid,
            "space_weather_disturbed_days": disturbed,
            "ablation_results": summary["ablation_models"]
        }

        for model_key, res in summary["ablation_models"].items():
            all_ablation_records.append({
                "Event_ID": ev.event_id,
                "Event_Name": ev.name,
                "Mw": ev.magnitude,
                "Station": ev.anchor_station,
                "Ablation_Model": model_key,
                "Max_Je": res["max_coincidence_Je"],
                "Max_Possible": res["max_possible_domains"],
                "Alert": res["cross_layer_coincidence"]
            })

    df_matrix = pd.DataFrame(all_ablation_records)
    matrix_csv = output_dir / "ablation_multi_event_matrix.csv"
    df_matrix.to_csv(matrix_csv, index=False)

    summary_json = output_dir / "investigation2_multievent_summary.json"
    with open(summary_json, "w") as f:
        json.dump(event_summaries, f, indent=2)

    pivot = df_matrix.pivot_table(
        index=["Event_ID", "Event_Name", "Mw", "Station"],
        columns="Ablation_Model",
        values="Max_Je"
    )

    print("\n" + "=" * 80)
    print("REAL-DATA MULTI-EVENT ABLATION MATRIX (MAX J_e)")
    print("=" * 80)
    print(pivot.to_string())
    print("=" * 80)


if __name__ == "__main__":
    main()