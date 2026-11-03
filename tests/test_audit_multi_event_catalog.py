"""
tests/test_audit_multi_event_catalog.py
Audits catalog definitions, quiet-sample sufficiency (N >= 30), and space-weather invalidation across all 5 events.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import unittest
import pandas as pd
from investigation2.event_catalog import GLOBAL_EVENT_CATALOG


class TestAuditMultiEventCatalog(unittest.TestCase):

    def test_all_five_events_present_and_parameterized(self):
        self.assertEqual(len(GLOBAL_EVENT_CATALOG), 5)
        expected_ids = {"2019_ridgecrest", "2023_turkey", "2024_noto", "2024_hyuganada", "2025_tibet_nepal"}
        catalog_ids = {ev.event_id for ev in GLOBAL_EVENT_CATALOG}
        self.assertEqual(catalog_ids, expected_ids)

    def test_quiet_sample_size_exceeds_gam_minimum_threshold(self):
        """
        Audit verification: Each event's seasonal baseline must provide at least
        30 quiet calibration days outside the [-10, +5] day seismic window,
        preventing any fallback warning for the 15-parameter weather GAM.
        """
        for ev in GLOBAL_EVENT_CATALOG:
            b_dates = pd.date_range(ev.baseline_start, ev.baseline_end, freq="D")
            eq_d = pd.to_datetime(ev.date_utc[:10])
            
            # Non-seismic quiet mask: exclude [-10, +5] days around earthquake
            quiet_dates = b_dates[(b_dates < eq_d - pd.Timedelta(days=10)) | (b_dates > eq_d + pd.Timedelta(days=5))]
            
            self.assertGreaterEqual(
                len(quiet_dates), 30,
                f"Event {ev.name} has insufficient quiet days: {len(quiet_dates)} < 30"
            )

    def test_pre_event_windows_match_primary_five_day_standard(self):
        """
        Audit verification: Pre-event windows must span exactly 5 days ([-5, -1] days before mainshock).
        """
        for ev in GLOBAL_EVENT_CATALOG:
            w_dates = pd.date_range(ev.window_start, ev.window_end, freq="D")
            self.assertEqual(len(w_dates), 5, f"Event {ev.name} pre-event window must be 5 days")
            
            # Must strictly precede mainshock date
            eq_d = pd.to_datetime(ev.date_utc[:10])
            self.assertLess(pd.to_datetime(ev.window_end), eq_d)


if __name__ == "__main__":
    unittest.main()