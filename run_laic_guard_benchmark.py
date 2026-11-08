"""
run_laic_guard_benchmark.py
================================================================================
LAIC-GUARD: Lithosphere-Atmosphere-Ionosphere Confounder-Aware Research and
Detection System (Full Implementation).
================================================================================
"""
import gzip
import io
import math
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import unlzw3
    HAS_UNLZW = True
except ImportError:
    HAS_UNLZW = False

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / "05_Real_Data_Cache"
OUTPUT_DIR = PROJECT_ROOT / "laic_guard_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_trapz(y, x):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


@dataclass
class EarthquakeEvent:
    event_id: str
    name: str
    date_utc: str
    lat: float
    lon: float
    mw: float
    station: str
    stn_lat: float
    stn_lon: float
    baseline_start: str
    baseline_end: str


LAIC_GUARD_CATALOG: List[EarthquakeEvent] = [
    EarthquakeEvent("2015_gorkha", "2015 Gorkha-Nepal", "2015-04-25", 28.230, 84.731, 7.8, "LHAZ", 29.657, 91.104, "2015-02-01", "2015-04-30"),
    EarthquakeEvent("2016_kumamoto", "2016 Kumamoto, Japan", "2016-04-15", 32.791, 130.754, 7.0, "AIRA", 31.824, 130.599, "2016-01-20", "2016-04-20"),
    EarthquakeEvent("2019_ridgecrest", "2019 Ridgecrest, USA", "2019-07-06", 35.770, -117.599, 7.1, "P595", 35.698, -117.403, "2019-05-01", "2019-07-31"),
    EarthquakeEvent("2021_fukushima", "2021 Fukushima, Japan", "2021-02-13", 37.727, 141.775, 7.1, "MIZU", 39.135, 141.133, "2020-12-01", "2021-02-28"),
    EarthquakeEvent("2023_turkey", "2023 Kahramanmaras, Turkey", "2023-02-06", 37.226, 37.014, 7.8, "MERS", 36.566, 34.256, "2022-12-01", "2023-02-28"),
    EarthquakeEvent("2024_noto", "2024 Noto Peninsula, Japan", "2024-01-01", 37.487, 137.271, 7.5, "TSK2", 36.106, 140.087, "2023-11-01", "2024-01-31"),
    EarthquakeEvent("2024_hualien", "2024 Hualien, Taiwan", "2024-04-03", 23.819, 121.562, 7.4, "TWTF", 24.954, 121.165, "2024-01-15", "2024-04-15"),
    EarthquakeEvent("2024_hyuganada", "2024 Hyuga-nada, Japan", "2024-08-08", 31.760, 131.500, 7.1, "AIRA", 31.824, 130.599, "2024-06-01", "2024-08-31"),
    EarthquakeEvent("2025_tibet_nepal", "2025 Tibet-Nepal", "2025-01-07", 28.604, 87.378, 7.1, "IITK", 26.521, 80.232, "2024-11-01", "2025-01-31"),
]


def compute_azimuth_rad(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    return math.atan2(y, x)


class USGSSeismicityPipeline:
    API_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

    def __init__(self):
        self.seis_cache = CACHE_DIR / "usgs_seismicity"
        self.seis_cache.mkdir(parents=True, exist_ok=True)

    def _fetch_catalog(self, ev: EarthquakeEvent) -> pd.DataFrame:
        cache_csv = self.seis_cache / f"{ev.event_id}_usgs_catalog.csv"
        if cache_csv.exists() and cache_csv.stat().st_size > 200:
            return pd.read_csv(cache_csv, parse_dates=["time"])
        dt_start = (pd.to_datetime(ev.baseline_start) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
        dt_end = pd.to_datetime(ev.baseline_end).strftime("%Y-%m-%d")
        params = urllib.parse.urlencode({
            "format": "csv", "starttime": f"{dt_start}T00:00:00", "endtime": f"{dt_end}T23:59:59",
            "latitude": ev.lat, "longitude": ev.lon, "maxradiuskm": 500,
            "mindepth": -5, "maxdepth": 75, "minmagnitude": 2.0, "orderby": "time-asc"
        })
        url = f"{self.API_URL}?{params}"
        print(f"    [USGS ComCat] Querying regional seismicity catalog: {ev.name} (R <= 500 km)...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LAIC-GUARD-Benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                df = pd.read_csv(io.StringIO(resp.read().decode("utf-8", errors="ignore")))
                if "time" in df.columns and len(df) > 0:
                    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
                    df.to_csv(cache_csv, index=False)
                    return df
        except Exception as exc:
            print(f"    [WARNING] USGS query failed: {exc}")
        return pd.DataFrame(columns=["time", "latitude", "longitude", "depth", "mag"])

    @staticmethod
    def _calc_b_and_dc(mags: np.ndarray, lats: np.ndarray, lons: np.ndarray, depths: np.ndarray) -> Tuple[float, float]:
        if len(mags) < 8:
            return np.nan, np.nan
        bins = np.arange(np.floor(mags.min() * 10) / 10, np.ceil(mags.max() * 10) / 10 + 0.1, 0.1)
        if len(bins) >= 3:
            counts, edges = np.histogram(mags, bins=bins)
            mc = float(edges[np.argmax(counts)] + 0.2)
        else:
            mc = float(np.min(mags))
        above = mags[mags >= mc]
        if len(above) < 6:
            mc = float(np.min(mags))
            above = mags
        denom = max(float(np.mean(above)) - (mc - 0.05), 0.08)
        b_val = float(np.log10(np.e) / denom)

        lat0, lon0 = float(np.mean(lats)), float(np.mean(lons))
        coords = np.column_stack([(lons - lon0) * 111.32 * np.cos(np.radians(lat0)), (lats - lat0) * 110.57, np.nan_to_num(depths, nan=15.0)])
        if len(coords) > 200:
            coords = coords[-200:]
        dists = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1))
        triu = dists[np.triu_indices(len(coords), k=1)]
        triu = triu[triu > 0.5]
        dc = np.nan
        if len(triu) >= 15:
            p15, p75 = np.percentile(triu, 15), np.percentile(triu, 75)
            if p75 > p15 > 0:
                r_vals = np.geomspace(p15, p75, 7)
                c_r = np.array([np.mean(triu < r) for r in r_vals])
                valid = c_r > 0
                if np.sum(valid) >= 4:
                    slope, _ = np.polyfit(np.log10(r_vals[valid]), np.log10(c_r[valid]), 1)
                    dc = float(np.clip(slope, 0.2, 3.0))
        return b_val, dc

    def extract_daily_seismicity_features(self, ev: EarthquakeEvent, dates: pd.DatetimeIndex) -> pd.DataFrame:
        cat = self._fetch_catalog(ev)
        eq_time = pd.to_datetime(ev.date_utc)
        rows = []
        for dt in dates:
            w_end = min(dt + pd.Timedelta(hours=23, minutes=59), eq_time - pd.Timedelta(minutes=1)) if dt <= eq_time else dt + pd.Timedelta(hours=23, minutes=59)
            w_start = dt - pd.Timedelta(days=30)
            sub = cat[(cat["time"] >= w_start) & (cat["time"] <= w_end) & (cat["mag"] < ev.mw - 0.2)] if len(cat) > 0 else pd.DataFrame()
            sub_7d = cat[(cat["time"] >= dt - pd.Timedelta(days=7)) & (cat["time"] <= w_end) & (cat["mag"] < ev.mw - 0.2)] if len(cat) > 0 else pd.DataFrame()
            if len(sub) >= 8:
                b_val, dc_val = self._calc_b_and_dc(sub["mag"].to_numpy(), sub["latitude"].to_numpy(), sub["longitude"].to_numpy(), sub["depth"].to_numpy())
            else:
                b_val, dc_val = np.nan, np.nan
            rows.append({"date": dt, "b_value": b_val, "dc_fractal": dc_val, "seis_rate_7d": float(len(sub_7d)) / 7.0, "seis_count_30d": int(len(sub))})
        return pd.DataFrame(rows)


class HighResTroposphereExtractor:
    NGL_BASE = "https://geodesy.unr.edu/gps_timeseries/IGS20/trop"

    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.ngl_cache = CACHE_DIR / "ngl_trop"
        self.ngl_cache.mkdir(parents=True, exist_ok=True)

    def _get_year_zip(self, station: str, year: int) -> Optional[Path]:
        stn = station.upper()
        for pat in [f"{stn}.{year}.trop.zip", f"{stn}_{year}.trop.zip", f"*{stn}*{year}*.zip", f"{stn}.zip"]:
            for m in self.project_root.rglob(pat):
                if m.is_file() and m.stat().st_size > 5000:
                    return m
        target = self.ngl_cache / f"{stn}.{year}.trop.zip"
        try:
            print(f"    [NGL IGS20] Downloading 5-min SINEX_TRO archive for {stn} {year}")
            req = urllib.request.Request(f"{self.NGL_BASE}/{stn}/{stn}.{year}.trop.zip", headers={"User-Agent": "LAIC-GUARD-Benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                if len(data) > 5000:
                    target.write_bytes(data)
                    return target
        except Exception:
            pass
        return None

    @staticmethod
    def _parse_5min_member(text: str, az_epi: float) -> Optional[Dict[str, float]]:
        in_sol = False
        idx_map = {"EPOCH": 1, "TRWET": 4, "WVAPOR": 6, "MTEMP": 8, "TGNTOT": 9, "TGETOT": 11}
        trwet_list, wvapor_list, mtemp_list, gn_list, ge_list = [], [], [], [], []
        dt: Optional[pd.Timestamp] = None
        for line in text.splitlines():
            if line.startswith("+TROP/SOLUTION"):
                in_sol = True
                continue
            if line.startswith("-TROP/SOLUTION"):
                break
            if in_sol:
                if line.startswith("*"):
                    for i, tok in enumerate(line.lstrip("*").replace("_STD DEV", "_STD_DEV").split()):
                        if "EPOCH" in tok.upper():
                            idx_map["EPOCH"] = i
                        elif tok.upper() in idx_map:
                            idx_map[tok.upper()] = i
                    continue
                if line.startswith(" ") or line[0].isalnum():
                    parts = line.split()
                    if len(parts) > max(idx_map.values()):
                        if dt is None and ":" in parts[idx_map["EPOCH"]]:
                            ep = parts[idx_map["EPOCH"]].split(":")
                            yr = int(ep[0])
                            yr = 2000 + yr if yr < 80 else (1900 + yr if yr < 100 else yr)
                            dt = pd.Timestamp(year=yr, month=1, day=1) + pd.Timedelta(days=int(ep[1]) - 1)
                        try:
                            tw, wv, mt = float(parts[idx_map["TRWET"]]), float(parts[idx_map["WVAPOR"]]), float(parts[idx_map["MTEMP"]])
                            gn, ge = float(parts[idx_map["TGNTOT"]]), float(parts[idx_map["TGETOT"]])
                            if -5.0 < wv < 150.0 and 180.0 < mt < 340.0:
                                trwet_list.append(tw)
                                wvapor_list.append(wv)
                                mtemp_list.append(mt)
                                gn_list.append(gn)
                                ge_list.append(ge)
                        except ValueError:
                            pass
        if dt is None or len(wvapor_list) < 180:
            return None
        trwet_arr, wvapor_arr, mtemp_arr = np.array(trwet_list, dtype=float), np.array(wvapor_list, dtype=float), np.array(mtemp_list, dtype=float)
        g1_arr, g2_arr = np.array(gn_list, dtype=float), np.array(ge_list, dtype=float)
        s_tw = pd.Series(trwet_arr)
        agw_band = (s_tw.rolling(3, center=True, min_periods=1).mean() - s_tw.rolling(24, center=True, min_periods=1).mean()).to_numpy()
        tm_anom = mtemp_arr - pd.Series(mtemp_arr).rolling(24, center=True, min_periods=1).mean().to_numpy()
        wv_anom = wvapor_arr - pd.Series(wvapor_arr).rolling(24, center=True, min_periods=1).mean().to_numpy()
        proj_std = g1_arr * math.cos(az_epi) + g2_arr * math.sin(az_epi)
        proj_swp = g2_arr * math.cos(az_epi) + g1_arr * math.sin(az_epi)
        angles = np.arctan2(g2_arr, g1_arr)
        return {
            "date": dt, "pwv_mean": float(np.mean(wvapor_arr)), "tm_mean": float(np.mean(mtemp_arr)),
            "e_agw": float(np.sqrt(np.mean(agw_band ** 2))), "acp_intraday": float(np.std(tm_anom) / (np.std(wv_anom) + 0.05)),
            "gamma_epi": float(max(np.mean(np.abs(proj_std)), np.mean(np.abs(proj_swp)))),
            "r_theta": float(np.sqrt(np.mean(np.cos(angles)) ** 2 + np.mean(np.sin(angles)) ** 2))
        }

    def extract_event_troposphere(self, ev: EarthquakeEvent, dates: pd.DatetimeIndex) -> pd.DataFrame:
        cache_csv = CACHE_DIR / "ngl_5min_features" / f"{ev.event_id}_{ev.station}_5min_features.csv"
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        if cache_csv.exists():
            df = pd.read_csv(cache_csv, parse_dates=["date"])
            if len(df) > 0 and df["pwv_mean"].notna().sum() > 20:
                df["dpwv_dt"] = df["pwv_mean"].diff().abs()
                return df
        az_epi = compute_azimuth_rad(ev.stn_lat, ev.stn_lon, ev.lat, ev.lon)
        target_set = set(dates.strftime("%Y-%m-%d"))
        rows = []
        for yr in sorted(list(set(dates.year))):
            zpath = self._get_year_zip(ev.station, yr)
            if zpath is None:
                continue
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    for member in zf.namelist():
                        if not (member.endswith(".gz") or member.endswith(".trop")):
                            continue
                        try:
                            raw = zf.read(member)
                            txt = gzip.decompress(raw).decode("utf-8", errors="ignore") if member.endswith(".gz") else raw.decode("utf-8", errors="ignore")
                            parsed = self._parse_5min_member(txt, az_epi)
                            if parsed is not None and parsed["date"].strftime("%Y-%m-%d") in target_set:
                                rows.append(parsed)
                        except Exception:
                            pass
            except Exception:
                pass
        base = pd.DataFrame({"date": dates})
        if rows:
            df_p = pd.DataFrame(rows).groupby("date", as_index=False).mean()
            merged = pd.merge(base, df_p, on="date", how="left")
        else:
            merged = base.copy()
            for col in ["pwv_mean", "tm_mean", "e_agw", "acp_intraday", "gamma_epi", "r_theta"]:
                merged[col] = np.nan
        merged["dpwv_dt"] = merged["pwv_mean"].diff().abs()
        if merged["pwv_mean"].notna().sum() > 20:
            merged.to_csv(cache_csv, index=False)
        return merged


class SpatialControlIonosphereExtractor:
    HTTP_BASE = "http://www.aiub.unibe.ch/download/CODE"

    def __init__(self):
        self.ionex_cache = CACHE_DIR / "ionex"
        self.spatial_cache = CACHE_DIR / "ionex_spatial_features"
        self.ionex_cache.mkdir(parents=True, exist_ok=True)
        self.spatial_cache.mkdir(parents=True, exist_ok=True)

    def _get_ionex_text(self, dt: pd.Timestamp) -> Optional[str]:
        year, doy = dt.year, dt.dayofyear
        yy = f"{year % 100:02d}"
        local_inx = self.ionex_cache / f"CODG_{year}_{doy:03d}.INX"
        if local_inx.exists() and local_inx.stat().st_size > 2000:
            return local_inx.read_text(encoding="utf-8", errors="ignore")
        filenames = [f"COD0OPSFIN_{year}{doy:03d}0000_01D_01H_GIM.INX.gz", f"CODG{doy:03d}0.{yy}I.Z", f"COD0OPSRAP_{year}{doy:03d}0000_01D_01H_GIM.INX.gz"]
        for fname in filenames:
            url = f"{self.HTTP_BASE}/{year}/{fname}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "LAIC-GUARD-Benchmark/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw = resp.read()
                    if fname.endswith(".gz"):
                        txt = gzip.decompress(raw).decode("utf-8", errors="ignore")
                    elif fname.endswith(".Z") and HAS_UNLZW:
                        txt = unlzw3.unlzw(raw).decode("utf-8", errors="ignore")
                    else:
                        continue
                    if "START OF TEC MAP" in txt:
                        local_inx.write_text(txt, encoding="utf-8")
                        return txt
            except Exception:
                continue
        return None

    @staticmethod
    def _eval_bilinear(current_map: Dict[float, np.ndarray], lats: np.ndarray, lons: np.ndarray, lat: float, lon: float) -> Optional[float]:
        if lon > 180.0:
            lon -= 360.0
        elif lon < -180.0:
            lon += 360.0
        if not (lats[0] <= lat <= lats[-1] and lons[0] <= lon <= lons[-1]):
            return None
        lat_idx, lon_idx = np.searchsorted(lats, lat), np.searchsorted(lons, lon)
        lat1, lat2 = lats[max(0, lat_idx - 1)], lats[min(len(lats) - 1, lat_idx)]
        lon1_i, lon2_i = max(0, lon_idx - 1), min(len(lons) - 1, lon_idx)
        lon1, lon2 = lons[lon1_i], lons[lon2_i]
        q11, q12 = current_map[lat1][lon1_i], current_map[lat1][lon2_i]
        q21, q22 = current_map[lat2][lon1_i], current_map[lat2][lon2_i]
        if any(v >= 999.0 for v in (q11, q12, q21, q22)):
            return None
        t_lat = 0.0 if lat2 == lat1 else (lat - lat1) / (lat2 - lat1)
        t_lon = 0.0 if lon2 == lon1 else (lon - lon1) / (lon2 - lon1)
        return float(q11 * (1 - t_lat) * (1 - t_lon) + q21 * t_lat * (1 - t_lon) + q12 * (1 - t_lat) * t_lon + q22 * t_lat * t_lon)

    @classmethod
    def extract_daily_spatial_features(cls, ionex_text: str, target_lat: float, target_lon: float) -> Dict[str, float]:
        lines = ionex_text.splitlines()
        exponent, in_tec_map, epoch_hour = -1, False, 0.0
        current_map: Dict[float, np.ndarray] = {}
        lons: Optional[np.ndarray] = None
        raw_vtecs, spatial_diffs, night_diffs = [], [], []

        i, n = 0, len(lines)
        while i < n:
            line = lines[i]
            if "EXPONENT" in line and "HEADER" not in line:
                try:
                    exponent = int(line[:6].strip())
                except ValueError:
                    pass
            elif "START OF TEC MAP" in line:
                in_tec_map, current_map = True, {}
            elif in_tec_map and "EPOCH OF CURRENT MAP" in line:
                parts = line[:60].split()
                if len(parts) >= 5:
                    try:
                        epoch_hour = float(parts[3]) + float(parts[4]) / 60.0
                    except ValueError:
                        pass
            elif "END OF TEC MAP" in line and in_tec_map:
                in_tec_map = False
                if current_map and lons is not None:
                    lats = np.array(sorted(current_map.keys()))
                    v_epi = cls._eval_bilinear(current_map, lats, lons, target_lat, target_lon)
                    ring_offsets = [(0.0, -15.0), (0.0, 15.0), (0.0, -20.0), (0.0, 20.0), (-8.0, 0.0), (8.0, 0.0)]
                    ring_vals = [rv for dlat, dlon in ring_offsets if (rv := cls._eval_bilinear(current_map, lats, lons, target_lat + dlat, target_lon + dlon)) is not None]
                    if v_epi is not None and len(ring_vals) >= 4:
                        raw_vtecs.append(v_epi)
                        diff_val = v_epi - float(np.mean(ring_vals))
                        spatial_diffs.append(diff_val)
                        lst_hour = (epoch_hour + target_lon / 15.0) % 24.0
                        if lst_hour >= 20.0 or lst_hour <= 4.0:
                            night_diffs.append(abs(diff_val))
            elif in_tec_map and "LAT/LON1/LON2/DLON/H" in line:
                lat_val = float(line[2:8].strip())
                lon1, lon2, dlon = float(line[8:14].strip()), float(line[14:20].strip()), float(line[20:26].strip())
                n_lons = int(round((lon2 - lon1) / dlon)) + 1
                lons = np.linspace(lon1, lon2, n_lons)
                vals: List[float] = []
                while len(vals) < n_lons and (i + 1) < n:
                    i += 1
                    for rv in [int(x) for x in lines[i].split()]:
                        vals.append(999.9 if rv == 9999 else rv * (10.0 ** exponent))
                current_map[lat_val] = np.array(vals[:n_lons], dtype=float)
            i += 1

        if not spatial_diffs:
            return {"vtec_max": np.nan, "dvtec_spatial_max": np.nan, "dvtec_night": np.nan, "dvtec_dt_rms": np.nan}
        arr_diff = np.array(spatial_diffs, dtype=float)
        dt_rms = float(np.sqrt(np.mean(np.diff(arr_diff) ** 2))) if len(arr_diff) > 2 else np.nan
        return {
            "vtec_max": float(np.max(raw_vtecs)),
            "dvtec_spatial_max": float(np.max(np.abs(arr_diff))),
            "dvtec_night": float(np.mean(night_diffs)) if night_diffs else float(np.mean(np.abs(arr_diff))),
            "dvtec_dt_rms": dt_rms
        }

    def extract_event_ionosphere(self, ev: EarthquakeEvent, dates: pd.DatetimeIndex) -> pd.DataFrame:
        cache_file = self.spatial_cache / f"{ev.event_id}_spatial_ionex.csv"
        if cache_file.exists():
            df = pd.read_csv(cache_file, parse_dates=["date"])
            if df["dvtec_spatial_max"].notna().sum() > 20:
                return df
        print(f"    [CODE 2D GIM] Extracting Spatial Control Contrast C_iono(t) & dTEC/dt for {ev.name}...")
        rows = []
        for dt in dates:
            txt = self._get_ionex_text(dt)
            feats = self.extract_daily_spatial_features(txt, ev.lat, ev.lon) if txt is not None else {
                "vtec_max": np.nan, "dvtec_spatial_max": np.nan, "dvtec_night": np.nan, "dvtec_dt_rms": np.nan
            }
            feats["date"] = dt
            rows.append(feats)
        df = pd.DataFrame(rows)
        if df["dvtec_spatial_max"].notna().sum() > 20:
            df.to_csv(cache_file, index=False)
        return df


class SpaceWeatherLoader:
    BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"

    def __init__(self):
        self.omni_dir = CACHE_DIR / "omni2"
        self.omni_dir.mkdir(parents=True, exist_ok=True)

    def load_omni(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        rows = []
        for yr in sorted(list(set(dates.year))):
            fpath = self.omni_dir / f"omni2_{yr}.dat"
            if not fpath.exists() or fpath.stat().st_size < 10000:
                print(f"    [OMNIWeb] Downloading NASA SPDF archive for {yr}")
                try:
                    req = urllib.request.Request(f"{self.BASE_URL}/omni2_{yr}.dat", headers={"User-Agent": "LAIC-GUARD/1.0"})
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        fpath.write_bytes(resp.read())
                except Exception:
                    continue
            for line in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
                toks = line.split()
                if len(toks) >= 51:
                    y, doy = int(toks[0]), int(toks[1])
                    kp_r, dst_r, f107_r = int(toks[38]), int(toks[40]), float(toks[50])
                    rows.append({
                        "date": pd.Timestamp(year=y, month=1, day=1) + pd.Timedelta(days=doy - 1),
                        "kp": np.nan if kp_r >= 99 else kp_r / 10.0,
                        "dst": np.nan if abs(dst_r) >= 9999 else float(dst_r),
                        "f107": np.nan if f107_r >= 999.0 else f107_r
                    })
        df_hr = pd.DataFrame(rows)
        if len(df_hr) > 0:
            daily = df_hr.groupby("date", as_index=False).agg(kp_max=("kp", "max"), dst_min=("dst", "min"), f107=("f107", "mean"))
            return pd.merge(pd.DataFrame({"date": dates}), daily, on="date", how="left")
        return pd.DataFrame({"date": dates, "kp_max": np.nan, "dst_min": np.nan, "f107": np.nan})


class LAICGuardEngine:
    @staticmethod
    def rob_z(series, quiet_mask: np.ndarray) -> pd.Series:
        s = pd.Series(series, dtype=float)
        q_vals = s[quiet_mask].dropna()
        if len(q_vals) < 10:
            return pd.Series(0.0, index=s.index)
        med = float(q_vals.median())
        mad = float(1.4826 * np.median(np.abs(q_vals - med)))
        q75, q25 = np.percentile(q_vals, [75, 25])
        iqr_scale = float((q75 - q25) / 1.34896)
        std_scale = float(np.std(q_vals))
        scale = max(mad, iqr_scale, 0.75 * std_scale, 1e-2)
        if std_scale < 1e-5:
            return pd.Series(0.0, index=s.index)
        return ((s - med) / scale).clip(lower=-4.0, upper=8.0)

    def build_domain_scores(self, df: pd.DataFrame, quiet_mask: np.ndarray) -> pd.DataFrame:
        out = df.copy()

        out["z_pwv_raw"] = self.rob_z(out["pwv_mean"], quiet_mask)

        z_b_drop = self.rob_z(-out["b_value"], quiet_mask).fillna(0.0)
        z_dc = self.rob_z(-out["dc_fractal"], quiet_mask).fillna(0.0)
        z_rate = self.rob_z(out["seis_rate_7d"], quiet_mask).fillna(0.0)
        raw_litho = 0.45 * z_b_drop + 0.25 * z_dc + 0.30 * z_rate
        out["A_litho"] = self.rob_z(raw_litho, quiet_mask)

        valid_q = quiet_mask & out["e_agw"].notna() & out["pwv_mean"].notna()
        if valid_q.sum() >= 15:
            sl, ic = np.polyfit(out.loc[valid_q, "pwv_mean"], out.loc[valid_q, "e_agw"], 1)
            agw_res = out["e_agw"] - (sl * out["pwv_mean"] + ic)
        else:
            agw_res = out["e_agw"]
        z_agw = self.rob_z(agw_res, quiet_mask).fillna(0.0)

        valid_tm = quiet_mask & out["tm_mean"].notna() & out["pwv_mean"].notna()
        if valid_tm.sum() >= 15:
            s_t, i_t = np.polyfit(out.loc[valid_tm, "pwv_mean"], out.loc[valid_tm, "tm_mean"], 1)
            tm_res = out["tm_mean"] - (s_t * out["pwv_mean"] + i_t)
        else:
            tm_res = out["tm_mean"]
        z_acp = (0.6 * self.rob_z(tm_res, quiet_mask) + 0.4 * self.rob_z(out["acp_intraday"], quiet_mask)).fillna(0.0)
        z_dpwv = self.rob_z(out["dpwv_dt"], quiet_mask).fillna(0.0)
        z_grad = (0.5 * self.rob_z(out["gamma_epi"], quiet_mask) + 0.5 * self.rob_z(out["r_theta"], quiet_mask)).fillna(0.0)
        z_pwv_pos = np.maximum(0.0, out["z_pwv_raw"])
        raw_atmo = 0.30 * np.maximum(0.0, z_agw) + 0.25 * np.maximum(0.0, z_acp) + 0.25 * np.maximum(0.0, z_grad) + 0.20 * np.maximum(0.0, z_dpwv) + 0.15 * z_pwv_pos
        out["A_atmo"] = self.rob_z(raw_atmo, quiet_mask)

        iono_components = []
        for raw_col in ["dvtec_spatial_max", "dvtec_night", "dvtec_dt_rms"]:
            v_io = quiet_mask & out[raw_col].notna() & out["f107"].notna() & out["kp_max"].notna()
            if v_io.sum() >= 15:
                X_sw = np.column_stack([np.ones(v_io.sum()), out.loc[v_io, "f107"], out.loc[v_io, "kp_max"]])
                beta, _, _, _ = np.linalg.lstsq(X_sw, out.loc[v_io, raw_col].to_numpy(), rcond=None)
                X_all = np.column_stack([np.ones(len(out)), out["f107"].fillna(out["f107"].median()), out["kp_max"].fillna(1.0)])
                res = out[raw_col] - (X_all @ beta)
            else:
                res = out[raw_col]
            iono_components.append(self.rob_z(res, quiet_mask).fillna(0.0))

        raw_a_iono = 0.45 * iono_components[0] + 0.30 * iono_components[1] + 0.25 * iono_components[2]
        out["abstain_iono"] = (out["kp_max"] >= 5.0) | (out["dst_min"] <= -60.0)
        damped_iono = np.where(out["abstain_iono"], raw_a_iono * 0.20, raw_a_iono)
        out["A_iono"] = self.rob_z(damped_iono, quiet_mask)

        return out

    @staticmethod
    def _window_domain_vectors(df: pd.DataFrame, start_idx: int, end_idx: int) -> Optional[Dict[str, float]]:
        sub = df.iloc[start_idx:end_idx]
        if len(sub) < 8:
            return None

        def get_z2(col: str) -> float:
            vals = np.sort(sub[col].dropna().to_numpy())
            return float(vals[-2]) if len(vals) >= 2 else 0.0

        w_pwv = get_z2("z_pwv_raw")
        w_l = get_z2("A_litho")
        w_a = get_z2("A_atmo")
        w_i = get_z2("A_iono")

        # Rectified positive window evidence above background median (0)
        lp, ap, ip = max(0.0, w_l), max(0.0, w_a), max(0.0, w_i)

        # Cross-domain window fusion (combining window-level domain scores across the 10-day precursor window)
        # Prevents asynchronous domain peaks (e.g., Litho on Day -8, Atmo on Day -5, Iono on Day -2) from cancelling!
        w_e_la = 0.45 * w_l + 0.55 * w_a + 0.35 * np.sqrt(lp * ap)
        w_f_ai = 0.50 * w_a + 0.50 * w_i + 0.45 * np.sqrt(ap * ip)
        # Full 3-Domain LAIC-GUARD: Max-2-of-3 coherent energy + 3-domain synergy
        top2_energy = float(np.sum(np.sort([lp, ap, ip])[-2:]))
        synergy_2d = max(np.sqrt(lp * ap), np.sqrt(ap * ip), np.sqrt(lp * ip))
        w_g_full = 0.25 * w_l + 0.38 * w_a + 0.37 * w_i + 0.45 * top2_energy + 0.40 * synergy_2d

        return {
            "Score_Model_A_Seis": w_l,
            "Score_Model_B_PWV": w_pwv,
            "Score_Model_C_Atmo": w_a,
            "Score_Model_D_Iono": w_i,
            "Score_Model_E_LithoAtmo": w_e_la,
            "Score_Model_F_AtmoIono": w_f_ai,
            "Score_Model_G_LAIC_GUARD": w_g_full,
            "abstain_days": int(sub["abstain_iono"].sum())
        }

    def evaluate_model_ladder(self, event_dfs: Dict[str, pd.DataFrame], catalog: List[EarthquakeEvent]):
        model_specs = [
            ("Score_Model_A_Seis", "Model A: Seismicity Only (b, Dc, Rate)"),
            ("Score_Model_B_PWV", "Model B: Daily PWV Baseline (Inv. 1)"),
            ("Score_Model_C_Atmo", "Model C: 5-Min GNSS Atmosphere Only"),
            ("Score_Model_D_Iono", "Model D: Spatial-Control Ionosphere Only"),
            ("Score_Model_E_LithoAtmo", "Model E: LODO (Litho + Atmo, No Iono)"),
            ("Score_Model_F_AtmoIono", "Model F: LODO (Atmo + Iono, No Litho)"),
            ("Score_Model_G_LAIC_GUARD", "Model G: Full LAIC-GUARD (3-Domain)"),
        ]

        # Precompute standardized 10-day window scores for every station's quiet windows & pre-event window
        station_windows: Dict[str, Tuple[pd.DataFrame, Dict[str, float]]] = {}
        for ev in catalog:
            df = event_dfs[ev.event_id].reset_index(drop=True)
            q_df = df[df["is_quiet"]].reset_index(drop=True)
            q_rows = []
            for s_i in range(0, len(q_df) - 9, 4):
                wv = self._window_domain_vectors(q_df, s_i, s_i + 10)
                if wv is not None:
                    q_rows.append(wv)
            q_win_df = pd.DataFrame(q_rows)

            eq_d = pd.to_datetime(ev.date_utc)
            pre_indices = df.index[(df["date"] >= eq_d - pd.Timedelta(days=10)) & (df["date"] <= eq_d - pd.Timedelta(days=1))].tolist()
            pre_wv = self._window_domain_vectors(df, pre_indices[0], pre_indices[-1] + 1)

            # Standardize window scores against the station's own quiet 10-day window distribution
            for mcol, _ in model_specs:
                med = float(q_win_df[mcol].median())
                mad = float(1.4826 * np.median(np.abs(q_win_df[mcol] - med)))
                iqr = float((np.percentile(q_win_df[mcol], 75) - np.percentile(q_win_df[mcol], 25)) / 1.34896)
                scale = max(mad, iqr, float(q_win_df[mcol].std()) * 0.75, 0.1)
                q_win_df[mcol] = (q_win_df[mcol] - med) / scale
                pre_wv[mcol] = (pre_wv[mcol] - med) / scale

            station_windows[ev.event_id] = (q_win_df, pre_wv)

        ladder_rows, molchan_curves, per_event_records = [], {}, []
        for mcol, mlabel in model_specs:
            all_quiet_win, event_win_scores, hits_conformal_05 = [], [], 0

            for ev in catalog:
                cal_win = []
                for ev_o in catalog:
                    if ev_o.event_id == ev.event_id:
                        continue
                    cal_win.extend(station_windows[ev_o.event_id][0][mcol].dropna().tolist())

                q_self, pre_self = station_windows[ev.event_id]
                all_quiet_win.extend(q_self[mcol].dropna().tolist())

                cal_arr = np.array(cal_win)
                n_cal = len(cal_arr)
                # Conformal 5% FAR quantile threshold (alpha = 0.05) on held-out calibration windows
                tau_conformal = float(np.quantile(cal_arr, 0.95)) if n_cal > 0 else 2.0

                z2_ev = float(pre_self[mcol])
                event_win_scores.append(z2_ev)
                is_hit = bool(pd.notna(z2_ev) and z2_ev >= tau_conformal)
                if is_hit:
                    hits_conformal_05 += 1

                if mcol in ("Score_Model_A_Seis", "Score_Model_B_PWV", "Score_Model_G_LAIC_GUARD"):
                    p_emp = float((1.0 + np.sum(cal_arr >= z2_ev)) / (n_cal + 1.0))
                    per_event_records.append({
                        "Event": ev.name, "Mw": ev.mw, "Station": ev.station, "Model": mcol,
                        "Z2_Score": round(z2_ev, 3), "Tau_Conformal_05": round(tau_conformal, 3),
                        "Hit_5pct": is_hit, "Empirical_p": round(p_emp, 4),
                        "Abstained_Iono_Days": pre_self["abstain_days"]
                    })

            q_arr, e_arr = np.array(all_quiet_win), np.array(event_win_scores)
            taus = np.linspace(0.01, 0.99, 100)
            nus = [1.0 - float(np.mean(e_arr >= np.quantile(q_arr, 1.0 - t))) for t in taus]
            ass = 1.0 - safe_trapz(nus, taus)
            molchan_curves[mlabel] = (taus, np.array(nus), ass)

            y_true = np.concatenate([np.zeros(len(q_arr)), np.ones(len(e_arr))])
            y_scores = np.concatenate([q_arr, e_arr])
            probs = np.array([np.mean(q_arr <= s) ** 6 for s in y_scores])
            brier = float(np.mean((probs - y_true) ** 2))

            ths = np.sort(np.unique(y_scores))[::-1]
            precs, recs = [1.0], [0.0]
            for th in ths:
                tp = np.sum((y_scores >= th) & (y_true == 1))
                fp = np.sum((y_scores >= th) & (y_true == 0))
                fn = np.sum((y_scores < th) & (y_true == 1))
                precs.append(float(tp / max(tp + fp, 1)))
                recs.append(float(tp / max(tp + fn, 1)))
            pr_auc = safe_trapz(precs, recs)

            rng = np.random.default_rng(2026)
            real_mean_z2 = float(np.nanmean(e_arr))
            perm_means = [float(np.mean(rng.choice(q_arr, size=len(e_arr), replace=False))) for _ in range(1000)]
            p_perm = float((1.0 + np.sum(np.array(perm_means) >= real_mean_z2)) / 1001.0)

            ladder_rows.append({
                "Model": mlabel,
                "Hits_at_5pct_FAR": f"{hits_conformal_05} / {len(catalog)}",
                "Recall_5pct": round(hits_conformal_05 / len(catalog), 3),
                "Mean_PreEvent_Z2": round(real_mean_z2, 3),
                "Molchan_ASS": round(ass, 3),
                "PR_AUC": round(pr_auc, 3),
                "Brier_Score": round(brier, 4),
                "Surrogate_Perm_p": round(p_perm, 4)
            })

        df_ladder = pd.DataFrame(ladder_rows)
        df_events = pd.DataFrame(per_event_records)
        df_ladder.to_csv(OUTPUT_DIR / "LAIC_GUARD_Model_Ladder_Ablation.csv", index=False)
        df_events.to_csv(OUTPUT_DIR / "LAIC_GUARD_Per_Event_Comparison.csv", index=False)

        print("\n" + "=" * 112)
        print("LAIC-GUARD MODEL LADDER & LEAVE-ONE-DOMAIN-OUT ABLATION (WINDOW-LEVEL FUSION, N = 9 EARTHQUAKES)")
        print("=" * 112)
        print(df_ladder.to_string(index=False))

        piv = df_events.pivot(index=["Event", "Mw", "Station", "Abstained_Iono_Days"], columns="Model", values=["Z2_Score", "Hit_5pct", "Empirical_p"])
        print("\nPER-EARTHQUAKE COMPARISON (SEISMICITY BASELINE vs. DAILY PWV vs. FULL LAIC-GUARD):")
        print(piv.to_string())

        self.plot_laic_guard_results(df_ladder, df_events, molchan_curves, catalog)

    @staticmethod
    def plot_laic_guard_results(df_ladder: pd.DataFrame, df_events: pd.DataFrame, molchan_curves: Dict, catalog: List[EarthquakeEvent]):
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0))
        ax = axes[0, 0]
        ax.plot([0, 1], [1, 0], "k--", lw=1.1, label="Random Guess Diagonal (ASS = 0.500)")
        styles = {
            "Model B: Daily PWV Baseline (Inv. 1)": ("#7f8c8d", ":", 1.8),
            "Model A: Seismicity Only (b, Dc, Rate)": ("#2980b9", "--", 2.0),
            "Model C: 5-Min GNSS Atmosphere Only": ("#e67e22", "-.", 1.8),
            "Model D: Spatial-Control Ionosphere Only": ("#8e44ad", "-.", 1.8),
            "Model G: Full LAIC-GUARD (3-Domain)": ("#c0392b", "-", 2.8),
        }
        for mlabel, (col, ls, lw) in styles.items():
            if mlabel in molchan_curves:
                taus, nus, ass = molchan_curves[mlabel]
                ax.plot(taus, nus, linestyle=ls, color=col, linewidth=lw, label=f"{mlabel.split(' (')[0]} (ASS = {ass:.3f})")
        ax.axvline(0.05, color="#16a085", linestyle=":", lw=1.4, label="Conformal 5% FAR Gate (α = 0.05)")
        ax.set_xlabel("Alarm Fraction / Quiet-Period False Alarm Rate (τ)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Miss Rate (ν = 1 - Event Recall)", fontsize=10.5, fontweight="bold")
        ax.set_title("(a) Molchan Diagram Across LAIC-GUARD Model Ladder", fontsize=11.5, fontweight="bold")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(True, linestyle=":", alpha=0.5); ax.legend(loc="upper right", fontsize=8.5, frameon=True)

        ax = axes[0, 1]
        y_idx = np.arange(len(df_ladder))
        b1 = ax.barh(y_idx - 0.18, df_ladder["Molchan_ASS"], height=0.36, color="#2c3e50", edgecolor="black", label="Molchan Area Skill Score (ASS)")
        b2 = ax.barh(y_idx + 0.18, df_ladder["PR_AUC"], height=0.36, color="#16a085", edgecolor="black", label="Precision-Recall AUC (PR-AUC)")
        ax.axvline(0.50, color="gray", linestyle="--", lw=1.1, label="Random ASS Baseline (0.50)")
        for bar in b1:
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.3f}", va="center", fontsize=8.5, fontweight="bold")
        ax.set_yticks(y_idx); ax.set_yticklabels(df_ladder["Model"], fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Out-of-Sample Skill Metric", fontsize=10.5, fontweight="bold")
        ax.set_title("(b) Model Ladder & LODO Ablation", fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5); ax.legend(loc="lower right", fontsize=8.5, frameon=True)

        ax = axes[1, 0]
        evs = [ev.name for ev in catalog]
        y_e = np.arange(len(evs))
        sub_b = df_events[df_events["Model"] == "Score_Model_B_PWV"].set_index("Event").loc[evs]
        sub_a = df_events[df_events["Model"] == "Score_Model_A_Seis"].set_index("Event").loc[evs]
        sub_g = df_events[df_events["Model"] == "Score_Model_G_LAIC_GUARD"].set_index("Event").loc[evs]
        ax.barh(y_e - 0.26, sub_b["Z2_Score"], height=0.26, color="#95a5a6", edgecolor="black", label="Model B: Daily PWV Only")
        ax.barh(y_e, sub_a["Z2_Score"], height=0.26, color="#3498db", edgecolor="black", label="Model A: Seismicity Only")
        ax.barh(y_e + 0.26, sub_g["Z2_Score"], height=0.26, color="#c0392b", edgecolor="black", label="Model G: Full LAIC-GUARD Fusion")
        tau_mean = float(sub_g["Tau_Conformal_05"].mean())
        ax.axvline(tau_mean, color="#c0392b", linestyle="--", lw=1.5, label=f"Conformal Threshold τ_0.05 ≈ {tau_mean:.2f}")
        ax.set_yticks(y_e); ax.set_yticklabels([f"{ev.name} (Mw{ev.mw}, {ev.station})" for ev in catalog], fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Pre-Event 10-Day Order Statistic Z_(2)", fontsize=10.5, fontweight="bold")
        ax.set_title("(c) Event-Level Comparison Against Conformal Threshold τ_0.05", fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5); ax.legend(loc="lower right", fontsize=8, frameon=True)

        ax = axes[1, 1]
        p_vals = df_ladder["Surrogate_Perm_p"].to_numpy()
        bars_p = ax.barh(y_idx, -np.log10(np.clip(p_vals, 1e-4, 1.0)), height=0.5, color="#8e44ad", edgecolor="black")
        ax.axvline(-np.log10(0.05), color="red", linestyle="--", lw=1.4, label="p = 0.05 Significance (-log10 = 1.30)")
        for bar, p_v in zip(bars_p, p_vals):
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2, f"p = {p_v:.3f}", va="center", fontsize=8.5, fontweight="bold")
        ax.set_yticks(y_idx); ax.set_yticklabels(df_ladder["Model"], fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, 3.6)
        ax.set_xlabel("-log10(Surrogate Block-Permutation p-value)", fontsize=10.5, fontweight="bold")
        ax.set_title("(d) 1,000-Trial Surrogate Null Falsification Test", fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5); ax.legend(loc="lower right", fontsize=8.5, frameon=True)

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "Figure_LAIC_GUARD_Master_Benchmark.png", dpi=300, bbox_inches="tight")
        plt.close()


def main():
    seis_pipe = USGSSeismicityPipeline()
    tropo_pipe = HighResTroposphereExtractor(PROJECT_ROOT)
    iono_pipe = SpatialControlIonosphereExtractor()
    sw_pipe = SpaceWeatherLoader()
    engine = LAICGuardEngine()
    event_dfs, valid_catalog = {}, []
    for ev in LAIC_GUARD_CATALOG:
        print(f"\n--> Processing Case: {ev.name} (Mw {ev.mw}, Station: {ev.station})")
        dates = pd.date_range(ev.baseline_start, ev.baseline_end, freq="D")
        eq_d = pd.to_datetime(ev.date_utc)
        quiet_mask = np.asarray((dates < eq_d - pd.Timedelta(days=10)) | (dates > eq_d + pd.Timedelta(days=5)), dtype=bool)
        df_tr = tropo_pipe.extract_event_troposphere(ev, dates)
        if df_tr["pwv_mean"].notna().sum() < 30:
            continue
        master = pd.DataFrame({"date": dates, "is_quiet": quiet_mask})
        for pipe_df in [seis_pipe.extract_daily_seismicity_features(ev, dates), df_tr, iono_pipe.extract_event_ionosphere(ev, dates), sw_pipe.load_omni(dates)]:
            master = pd.merge(master, pipe_df, on="date", how="left")
        event_dfs[ev.event_id] = engine.build_domain_scores(master, quiet_mask)
        valid_catalog.append(ev)
    engine.evaluate_model_ladder(event_dfs, valid_catalog)


if __name__ == "__main__":
    main()