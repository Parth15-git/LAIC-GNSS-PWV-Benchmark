"""
investigation2/weather_model.py
ERA5 reanalysis attribution and out-of-sample weather-conditioned PWV modeling.
"""
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd


class WeatherConditionedPWVModel:
    """
    Fits expected ground GNSS-PWV from surface meteorology and circular seasonal harmonics.
    Enforces out-of-sample parameter estimation trained strictly on quiet (non-event) days.
    If quiet sample size N < min_train_samples (e.g. isolated 36-day pilot), falls back to 
    direct physical ERA5 residual attribution with physical spread floor.
    """
    def __init__(
        self,
        l2_reg: float = 1.0,
        physical_spread_floor_mm: float = 1.50,
        min_train_samples: int = 30,
        fallback_to_era5: bool = True
    ):
        self.l2_reg = l2_reg
        self.physical_spread_floor_mm = physical_spread_floor_mm
        self.min_train_samples = min_train_samples
        self.fallback_to_era5 = fallback_to_era5
        self.weights: Optional[np.ndarray] = None
        self.feature_means: Optional[np.ndarray] = None
        self.feature_stds: Optional[np.ndarray] = None
        self.fitted_quiet_spread: float = physical_spread_floor_mm
        self.used_era5_fallback: bool = False

    def _build_design_matrix(self, df: pd.DataFrame) -> np.ndarray:
        doy = np.asarray(df["date"].dt.dayofyear.values, dtype=float)
        rad1 = 2.0 * np.pi * doy / 365.25
        rad2 = 4.0 * np.pi * doy / 365.25

        basis_cols = [
            np.sin(rad1),
            np.cos(rad1),
            np.sin(rad2),
            np.cos(rad2),
        ]

        meteo_keys = ["temperature_2m", "dewpoint_2m", "surface_pressure", "relative_humidity", "wind_speed_10m"]
        for key in meteo_keys:
            if key in df.columns:
                vals = df[key].fillna(df[key].median() if not df[key].dropna().empty else 0.0).values
                basis_cols.append(vals)
                basis_cols.append(vals**2)

        X = np.column_stack(basis_cols)
        return X

    def fit(self, df_train: pd.DataFrame, target_col: str = "pwv_gnss", quiet_mask_col: str = "is_quiet") -> "WeatherConditionedPWVModel":
        """
        Trains strictly on records where quiet_mask_col == True.
        """
        if quiet_mask_col in df_train.columns:
            train_sub = df_train[df_train[quiet_mask_col] == True].copy()
        else:
            train_sub = df_train.copy()

        train_sub = train_sub.dropna(subset=[target_col]).reset_index(drop=True)
        if len(train_sub) < self.min_train_samples:
            if self.fallback_to_era5:
                print(f"[WARNING] Insufficient quiet calibration days for 15-parameter GAM (N = {len(train_sub)} < {self.min_train_samples}).")
                print(f"          Falling back to direct physical ERA5 residual attribution with {self.physical_spread_floor_mm:.2f} mm noise floor.")
                self.weights = None
                self.used_era5_fallback = True
                self.fitted_quiet_spread = self.physical_spread_floor_mm
                return self
            raise ValueError(f"Insufficient quiet calibration days for weather model (N = {len(train_sub)} < {self.min_train_samples})")

        X_raw = self._build_design_matrix(train_sub)
        y = np.asarray(train_sub[target_col].values, dtype=float)

        self.feature_means = np.mean(X_raw, axis=0)
        self.feature_stds = np.std(X_raw, axis=0)
        self.feature_stds[self.feature_stds == 0.0] = 1.0

        X_scaled = (X_raw - self.feature_means) / self.feature_stds
        X_design = np.column_stack([np.ones(len(X_scaled)), X_scaled])

        n_features = X_design.shape[1]
        ridge_eye = self.l2_reg * np.eye(n_features)
        ridge_eye[0, 0] = 0.0

        A = X_design.T @ X_design + ridge_eye
        b = X_design.T @ y
        self.weights = np.linalg.solve(A, b)

        pred_quiet = X_design @ self.weights
        quiet_res = y - pred_quiet
        med_quiet = np.median(quiet_res)
        mad_spread = 1.4826 * np.median(np.abs(quiet_res - med_quiet))
        self.fitted_quiet_spread = float(max(mad_spread, self.physical_spread_floor_mm))
        self.used_era5_fallback = False

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("WeatherConditionedPWVModel weights not fitted (or in fallback mode).")

        X_raw = self._build_design_matrix(df)
        X_scaled = (X_raw - self.feature_means) / self.feature_stds
        X_design = np.column_stack([np.ones(len(X_scaled)), X_scaled])
        return X_design @ self.weights

    def evaluate_residuals(self, df: pd.DataFrame, pwv_col: str = "pwv_gnss", era5_col: str = "tcwv_era5") -> pd.DataFrame:
        res_df = df.copy()

        # 1. Direct ERA5 attribution residual
        if era5_col in res_df.columns and pwv_col in res_df.columns:
            res_df["r_era5"] = res_df[pwv_col] - res_df[era5_col]

        # 2. Expected PWV & Standardized Residuals
        if self.weights is not None:
            res_df["expected_pwv"] = self.predict(res_df)
            if pwv_col in res_df.columns:
                res_df["r_gam"] = res_df[pwv_col] - res_df["expected_pwv"]
                effective_spread = max(self.fitted_quiet_spread, self.physical_spread_floor_mm)
                res_df["z_r_gam_floored"] = res_df["r_gam"] / effective_spread
        else:
            # Direct ERA5 attribution fallback
            if era5_col in res_df.columns and pwv_col in res_df.columns:
                res_df["expected_pwv"] = res_df[era5_col]
                res_df["r_gam"] = res_df["r_era5"]
                effective_spread = self.physical_spread_floor_mm
                res_df["z_r_gam_floored"] = res_df["r_era5"] / effective_spread

        return res_df