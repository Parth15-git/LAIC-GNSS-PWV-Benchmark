"""
investigation2/tropomi.py
Quality screening and daily regional aggregation for Sentinel-5P TROPOMI Level-2 products.
Enforces pixel-level qa_value screening, valid-pixel counts, and strict missingness tracking.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from investigation2.data_loader import QualityFlag


@dataclass(frozen=True)
class TROPOMIProductConfig:
    min_qa_value: float
    min_valid_pixels: int
    unphysical_negative_threshold: float  # Absolute negative retrieval floor


DEFAULT_CONFIGS: Dict[str, TROPOMIProductConfig] = {
    "CO": TROPOMIProductConfig(min_qa_value=0.50, min_valid_pixels=10, unphysical_negative_threshold=-0.005),
    "CH4": TROPOMIProductConfig(min_qa_value=0.50, min_valid_pixels=15, unphysical_negative_threshold=0.0),
    "NO2": TROPOMIProductConfig(min_qa_value=0.75, min_valid_pixels=10, unphysical_negative_threshold=-1e-5),
    "SO2": TROPOMIProductConfig(min_qa_value=0.50, min_valid_pixels=10, unphysical_negative_threshold=-0.001),
}


class TROPOMIScreener:
    """
    Screens Level-2 pixel extractions and aggregates to daily spatial summaries.
    """
    def __init__(self, configs: Optional[Dict[str, TROPOMIProductConfig]] = None):
        self.configs = configs or DEFAULT_CONFIGS

    def screen_daily_granules(self, df_pixels: pd.DataFrame, gas_name: str) -> Dict[str, any]:
        """
        Processes raw Level-2 pixel extractions for a single target day and gas channel.
        df_pixels must contain: ['column_amount', 'qa_value', 'uncertainty']
        """
        if gas_name not in self.configs:
            raise ValueError(f"Unknown gas channel: {gas_name}")

        cfg = self.configs[gas_name]

        if df_pixels.empty:
            return {
                "mean_column": np.nan,
                "uncertainty": np.nan,
                "valid_pixels": 0,
                "quality_flag": QualityFlag.MISSING,
                "flag_reason": "NO_ORBITAL_COVERAGE"
            }

        # 1. QA screening
        qa_mask = df_pixels["qa_value"] >= cfg.min_qa_value
        valid_qa = df_pixels[qa_mask].copy()

        if len(valid_qa) < cfg.min_valid_pixels:
            return {
                "mean_column": np.nan,
                "uncertainty": np.nan,
                "valid_pixels": len(valid_qa),
                "quality_flag": QualityFlag.INVALID,
                "flag_reason": f"INSUFFICIENT_VALID_PIXELS_{len(valid_qa)}_LT_{cfg.min_valid_pixels}"
            }

        # 2. Check for severe unphysical retrieval blow-ups
        median_val = float(valid_qa["column_amount"].median())
        if median_val < cfg.unphysical_negative_threshold:
            return {
                "mean_column": median_val,
                "uncertainty": float(valid_qa["uncertainty"].median()),
                "valid_pixels": len(valid_qa),
                "quality_flag": QualityFlag.INVALID,
                "flag_reason": "UNPHYSICAL_NEGATIVE_RETRIEVAL"
            }

        # 3. Variance-weighted spatial mean
        weights = 1.0 / np.maximum(valid_qa["uncertainty"].values**2, 1e-12)
        weighted_mean = float(np.sum(valid_qa["column_amount"].values * weights) / np.sum(weights))
        combined_uncertainty = float(np.sqrt(1.0 / np.sum(weights)))

        return {
            "mean_column": weighted_mean,
            "uncertainty": combined_uncertainty,
            "valid_pixels": len(valid_qa),
            "quality_flag": QualityFlag.VALID,
            "flag_reason": "NOMINAL"
        }

    def process_time_series(self, daily_records: List[Dict[str, any]], gas_name: str) -> pd.DataFrame:
        """
        Compiles a screened daily time series without performing temporal filling.
        """
        results = []
        for rec in daily_records:
            date = rec["date"]
            df_pix = rec.get("pixels", pd.DataFrame())
            agg = self.screen_daily_granules(df_pix, gas_name)
            results.append({
                "date": date,
                f"{gas_name}_column": agg["mean_column"],
                f"{gas_name}_sigma": agg["uncertainty"],
                f"{gas_name}_valid_pixels": agg["valid_pixels"],
                f"{gas_name}_quality": agg["quality_flag"],
                f"{gas_name}_reason": agg["flag_reason"]
            })

        df_out = pd.DataFrame(results)
        df_out["date"] = pd.to_datetime(df_out["date"])
        return df_out.sort_values("date").reset_index(drop=True)