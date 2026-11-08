"""
investigation2/event_catalog.py
Authoritative multi-event catalog for Investigation 2.
Covers the 5 target earthquakes in the Sentinel-5P common observation era (2018-2025).
"""
from dataclasses import dataclass
from typing import List, Dict, Any
import pandas as pd


@dataclass(frozen=True)
class SeismicEventMetadata:
    event_id: str
    name: str
    date_utc: str
    magnitude: float
    anchor_station: str
    latitude: float
    longitude: float
    window_start: str
    window_end: str
    baseline_start: str
    baseline_end: str
    tectonic_regime: str


GLOBAL_EVENT_CATALOG: List[SeismicEventMetadata] = [
    SeismicEventMetadata(
        event_id="2019_ridgecrest",
        name="Ridgecrest, USA",
        date_utc="2019-07-06 03:19:53",
        magnitude=7.1,
        anchor_station="P595",
        latitude=35.7695,
        longitude=-117.5993,
        window_start="2019-07-01",
        window_end="2019-07-05",
        baseline_start="2019-05-01",
        baseline_end="2019-07-31",
        tectonic_regime="Strike-slip (Eastern California Shear Zone)"
    ),
    SeismicEventMetadata(
        event_id="2023_turkey",
        name="Kahramanmaraş, Turkey",
        date_utc="2023-02-06 01:17:35",
        magnitude=7.8,
        anchor_station="MERS",
        latitude=37.2256,
        longitude=37.0143,
        window_start="2023-02-01",
        window_end="2023-02-05",
        baseline_start="2022-12-01",
        baseline_end="2023-02-28",
        tectonic_regime="Left-lateral strike-slip (East Anatolian Fault)"
    ),
    SeismicEventMetadata(
        event_id="2024_noto",
        name="Noto Peninsula, Japan",
        date_utc="2024-01-01 07:10:07",
        magnitude=7.5,
        anchor_station="TSK2",
        latitude=37.4874,
        longitude=137.2710,
        window_start="2023-12-27",
        window_end="2023-12-31",
        baseline_start="2023-11-01",
        baseline_end="2024-01-31",
        tectonic_regime="Shallow reverse faulting (Japan Sea convergent margin)"
    ),
    SeismicEventMetadata(
        event_id="2024_hyuganada",
        name="Hyuga-nada, Japan",
        date_utc="2024-08-08 07:42:55",
        magnitude=7.1,
        anchor_station="AIRA",
        latitude=31.7599,
        longitude=131.5021,
        window_start="2024-08-03",
        window_end="2024-08-07",
        baseline_start="2024-06-01",
        baseline_end="2024-08-31",
        tectonic_regime="Subduction zone megathrust (Nankai Trough)"
    ),
    SeismicEventMetadata(
        event_id="2025_tibet_nepal",
        name="Tibet-Nepal",
        date_utc="2025-01-07 01:05:33",
        magnitude=7.1,
        anchor_station="IITK",
        latitude=28.6036,
        longitude=87.3781,
        window_start="2025-01-02",
        window_end="2025-01-06",
        baseline_start="2024-11-01",
        baseline_end="2025-01-31",
        tectonic_regime="Continental collision / normal faulting (Himalayan Arc)"
    ),
]


def get_event_by_id(event_id: str) -> SeismicEventMetadata:
    for ev in GLOBAL_EVENT_CATALOG:
        if ev.event_id == event_id:
            return ev
    raise KeyError(f"Event ID '{event_id}' not found in authoritative catalog.")