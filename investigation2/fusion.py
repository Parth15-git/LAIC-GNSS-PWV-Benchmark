"""
investigation2/fusion.py
Hierarchical quality-aware domain fusion (J_e) and ablation models A through F.
Enforces domain collapsing, tolerance windowing, and explicit missingness handling.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set
import numpy as np
import pandas as pd
from investigation2.data_loader import QualityFlag


class AblationModel(str, Enum):
    MODEL_A = "Model_A_Troposphere"
    MODEL_B = "Model_B_Ionosphere"
    MODEL_C = "Model_C_Tropo_Iono"
    MODEL_D = "Model_D_Tropo_Iono_Composition"
    MODEL_E = "Model_E_Tropo_Iono_Geochemical"
    MODEL_F = "Model_F_Full_Validated"


@dataclass(frozen=True)
class DomainTriggerResult:
    date: pd.Timestamp
    active_domains: Set[str]
    coincidence_count: int
    missing_domains: Set[str]
    invalid_domains: Set[str]


class HierarchicalDomainFusion:
    def __init__(self, delta_tau_days: int = 1, z_threshold: float = 2.0):
        self.delta_tau_days = delta_tau_days
        self.z_threshold = z_threshold

    def evaluate_daily_domain_states(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Collapses channel-level metrics into independent physical domain triggers.
        Returns binary indicators (0 or 1) and explicit quality states per domain.
        """
        records = []

        for idx, row in df.iterrows():
            date = pd.to_datetime(row["date"])
            domain_triggers = {}
            domain_qualities = {}

            # --- Domain 1: Troposphere ---
            tropo_q = row.get("pwv_quality", QualityFlag.VALID)
            if tropo_q == QualityFlag.VALID:
                # Use floored weather residual Z if available, else raw Z
                z_val = row.get("z_r_gam_floored", row.get("pwv_z", 0.0))
                domain_triggers["Troposphere"] = 1 if z_val >= self.z_threshold else 0
                domain_qualities["Troposphere"] = QualityFlag.VALID
            else:
                domain_triggers["Troposphere"] = 0
                domain_qualities["Troposphere"] = tropo_q

            # --- Domain 2: Ionosphere (Collapses VTEC, ROT, ROTI) ---
            iono_q = row.get("iono_quality", QualityFlag.VALID)
            if iono_q == QualityFlag.VALID:
                vtec_hit = (row.get("vtec_z", 0.0) >= self.z_threshold)
                roti_hit = (row.get("roti_z", 0.0) >= self.z_threshold)
                # Max 1 credit across all ionospheric sub-metrics
                domain_triggers["Ionosphere"] = 1 if (vtec_hit or roti_hit) else 0
                domain_qualities["Ionosphere"] = QualityFlag.VALID
            else:
                domain_triggers["Ionosphere"] = 0
                domain_qualities["Ionosphere"] = iono_q

            # --- Domain 3: Atmospheric Composition (Sentinel-5P) ---
            gas_hits = []
            gas_quals = []
            for gas in ["CO", "CH4", "NO2", "SO2"]:
                if f"{gas}_quality" in row:
                    q = row[f"{gas}_quality"]
                    gas_quals.append(q)
                    if q == QualityFlag.VALID:
                        z_gas = row.get(f"{gas}_z", 0.0)
                        gas_hits.append(z_gas >= self.z_threshold)

            if any(q == QualityFlag.VALID for q in gas_quals):
                domain_triggers["Composition"] = 1 if any(gas_hits) else 0
                domain_qualities["Composition"] = QualityFlag.VALID
            elif all(q == QualityFlag.MISSING for q in gas_quals) or not gas_quals:
                domain_triggers["Composition"] = 0
                domain_qualities["Composition"] = QualityFlag.MISSING
            else:
                domain_triggers["Composition"] = 0
                domain_qualities["Composition"] = QualityFlag.INVALID

            # --- Domain 4: Geochemical / Radon-222 ---
            radon_q = row.get("radon_quality", QualityFlag.MISSING)
            if radon_q == QualityFlag.VALID:
                z_radon = row.get("radon_z", 0.0)
                domain_triggers["Geochemical"] = 1 if z_radon >= self.z_threshold else 0
                domain_qualities["Geochemical"] = QualityFlag.VALID
            else:
                domain_triggers["Geochemical"] = 0
                domain_qualities["Geochemical"] = radon_q

            records.append({
                "date": date,
                **{f"dom_{k}": v for k, v in domain_triggers.items()},
                **{f"qual_{k}": v for k, v in domain_qualities.items()},
            })

        return pd.DataFrame(records).sort_values("date").reset_index(drop=True)

    def compute_event_coincidence(
        self,
        df_domain_states: pd.DataFrame,
        target_domains: List[str],
        window_start: str,
        window_end: str
    ) -> Dict[str, any]:
        """
        Computes J_e = max_{t in W} sum_{d} I_d(t +- delta_tau) across active domains.
        """
        sub = df_domain_states.copy()
        sub["date"] = pd.to_datetime(sub["date"])
        sub = sub.set_index("date").sort_index()

        dt_start = pd.to_datetime(window_start)
        dt_end = pd.to_datetime(window_end)
        w_dates = pd.date_range(dt_start, dt_end, freq="D")

        daily_coincidences = []

        for t in w_dates:
            t_win_start = t - pd.Timedelta(days=self.delta_tau_days)
            t_win_end = t + pd.Timedelta(days=self.delta_tau_days)
            t_slice = sub.loc[t_win_start:t_win_end]

            active_in_tolerance = 0
            for d in target_domains:
                col = f"dom_{d}"
                if col in t_slice.columns and (t_slice[col] == 1).any():
                    active_in_tolerance += 1

            daily_coincidences.append(active_in_tolerance)

        j_e = max(daily_coincidences) if daily_coincidences else 0

        return {
            "window": (window_start, window_end),
            "target_domains": target_domains,
            "max_coincidence_Je": int(j_e),
            "max_possible_domains": len(target_domains),
            "cross_layer_coincidence": (j_e >= 2)
        }

    def run_ablation_suite(
        self,
        df: pd.DataFrame,
        window_start: str,
        window_end: str
    ) -> Dict[AblationModel, Dict[str, any]]:
        """
        Executes formal Models A through F ablation suite.
        """
        states = self.evaluate_daily_domain_states(df)

        model_domain_map = {
            AblationModel.MODEL_A: ["Troposphere"],
            AblationModel.MODEL_B: ["Ionosphere"],
            AblationModel.MODEL_C: ["Troposphere", "Ionosphere"],
            AblationModel.MODEL_D: ["Troposphere", "Ionosphere", "Composition"],
            AblationModel.MODEL_E: ["Troposphere", "Ionosphere", "Geochemical"],
            AblationModel.MODEL_F: ["Troposphere", "Ionosphere", "Composition", "Geochemical"],
        }

        ablation_results = {}
        for model_enum, dom_list in model_domain_map.items():
            ablation_results[model_enum] = self.compute_event_coincidence(
                states, dom_list, window_start, window_end
            )

        return ablation_results