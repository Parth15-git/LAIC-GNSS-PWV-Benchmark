"""
investigation2/pipeline.py
Authoritative Investigation 2 Multi-Layer Analysis Pipeline.
Integrates Troposphere, Ionosphere, Trace Gas Composition, and Geochemical domains
under strict quality screening and hierarchical domain coincidence (J_e).
"""
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import pandas as pd

from investigation2.data_loader import QualityFlag
from investigation2.space_weather import SpaceWeatherGate, SpaceWeatherState
from investigation2.weather_model import WeatherConditionedPWVModel
from investigation2.tropomi import TROPOMIScreener
from investigation2.fusion import HierarchicalDomainFusion, AblationModel


class Investigation2Pipeline:
    def __init__(self, delta_tau_days: int = 1, z_threshold: float = 2.0):
        self.sw_gate = SpaceWeatherGate(kp_thresh=3.0, dst_thresh=-30.0)
        self.weather_model = WeatherConditionedPWVModel(l2_reg=1.0, physical_spread_floor_mm=1.50)
        self.tropomi_screener = TROPOMIScreener()
        self.fusion = HierarchicalDomainFusion(delta_tau_days=delta_tau_days, z_threshold=z_threshold)

    def run_pilot_audit(
        self,
        df_master: pd.DataFrame,
        window_start: str,
        window_end: str,
        output_dir: Optional[Path] = None
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Executes end-to-end multi-layer evaluation:
        1. Screens ionospheric metrics against space weather disturbances.
        2. Fits out-of-sample weather-conditioned PWV model (or direct ERA5 fallback).
        3. Evaluates discrete domain coincidence (J_e) on SCREENED data.
        4. Runs Models A-F ablation suite.
        """
        # 1. Screen Space Weather
        screened_df = df_master.copy()
        if "kp_max" in screened_df.columns:
            screened_df = self.sw_gate.screen_ionospheric_series(screened_df)

        # 2. Weather Residuals & Physical Floor
        if "temperature_2m" in screened_df.columns and "pwv_gnss" in screened_df.columns:
            self.weather_model.fit(screened_df, target_col="pwv_gnss", quiet_mask_col="is_quiet")
            screened_df = self.weather_model.evaluate_residuals(screened_df)

        # 3. Domain States & Ablation Suite (evaluated strictly on screened_df)
        domain_states = self.fusion.evaluate_daily_domain_states(screened_df)
        ablation_summary = self.fusion.run_ablation_suite(screened_df, window_start, window_end)

        report = {
            "window": [window_start, window_end],
            "ablation_models": {str(k.value): v for k, v in ablation_summary.items()},
            "space_weather_disturbed_days": int((screened_df.get("sw_state") == SpaceWeatherState.DISTURBED).sum()) if "sw_state" in screened_df.columns else 0,
        }

        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(output_dir / "investigation2_audit_summary.json", "w") as f:
                json.dump(report, f, indent=2)
            # Export the screened domain states
            domain_states.to_csv(output_dir / "daily_domain_states.csv", index=False)

        return report, screened_df