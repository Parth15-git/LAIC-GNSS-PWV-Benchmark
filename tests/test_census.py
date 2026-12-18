"""Fast offline checks for the census statistics and geometry (python -m pytest tests/test_census.py)."""
import os
import tempfile

os.environ.setdefault("LAIC_CENSUS_DATA", tempfile.mkdtemp())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from census import stats  # noqa: E402
from census.fetch_ionex import LATS, LONS  # noqa: E402
from census.score_iono import bilinear, window_z  # noqa: E402
from census.common import S13  # noqa: E402


def test_pb_cdf_matches_tail():
    ps = [0.05, 0.1, 0.2, 0.07]
    for k in range(5):
        assert abs(stats.pb_cdf(k, ps) + (S13.poisson_binomial_tail(k + 1, ps) if k < 4 else 0) - 1) < 1e-12


def test_event_test_null_is_not_significant():
    p0 = np.full(100, 0.05)
    hits = np.zeros(100, bool)
    hits[:5] = True
    r = stats.event_test(hits, p0)
    assert r["k"] == 5 and abs(r["expected"] - 5) < 1e-9 and 0.3 < r["p_one_sided"] < 0.7


def test_exclusion_perfect_detector():
    r_e = np.ones((100, 3))
    r_e[:, 0] = 0.05  # zero-amplitude column: recovery equals the false-alarm rate, nothing excluded
    ex = stats.exclusion(r_e, np.full(100, 0.05), k_obs=5, fracs=np.array([0.05, 0.2, 0.5]))
    assert not ex[:, 0].any()
    assert ex[1:, 1].all()  # 20 % prevalence of a perfectly detectable anomaly is excluded given 5 hits


def test_bilinear_exact_on_linear_field():
    lat, lon = np.meshgrid(LATS, LONS, indexing="ij")
    g = 2.0 * lat + 0.5 * lon + 10.0
    for la, lo in [(36.1, 140.09), (-33.3, -71.6), (0.0, 0.0), (51.0, 179.0)]:
        assert abs(bilinear(g, la, lo) - (2 * la + 0.5 * lo + 10)) < 1e-9


def test_window_z_uses_only_preceding_reference():
    idx = pd.date_range("2020-01-01", periods=60)
    x = pd.Series(1.0, index=idx) + np.random.default_rng(0).normal(0, 0.1, 60)
    x.iloc[40:50] += 100.0  # a huge anomaly inside the window must not leak into its own reference
    z, mad = window_z(x, idx[40], idx[49])
    assert (z > 100).all() and mad < 0.5


def test_fast_parser_identical_to_step13():
    """The vectorised NGL parser must reproduce the validated Step 13 parser exactly (needs local archives)."""
    import pathlib
    import pytest
    from census.fastparse import parse_zip
    d = pathlib.Path(os.environ.get("LAIC_SEED_TROP", "03_Troposphere"))
    files = sorted(d.glob("*.trop.zip"))[:2]
    if not files:
        pytest.skip("no local NGL archives")
    for f in files:
        stn, yr = f.name.split(".")[:2]
        a = S13.parse_station_trop_zips(stn, [int(yr)], trop_dir=str(d))
        b = parse_zip(f)
        assert a.index.equals(b.index)
        assert np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=1e-9, equal_nan=True)


def test_same_hour_z_removes_diurnal_cycle_and_excludes_self():
    from census.hourly import same_hour_z, window_stat
    idx = pd.date_range("2020-01-01", periods=24 * 40, freq="1h")
    rng = np.random.default_rng(1)
    x = pd.Series(10 + 5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 0.2, len(idx)), index=idx)
    z = same_hour_z(x, 24)
    assert z.iloc[: 24 * 10].isna().all()            # fewer than 10 reference days: no score
    assert abs(z.iloc[24 * 20:].median()) < 0.3      # diurnal cycle removed
    x.iloc[24 * 30 + 5] += 50.0                      # a spike must not enter its own reference
    z2 = same_hour_z(x, 24)
    assert z2.iloc[24 * 30 + 5] > 50
    s, v = window_stat(z2, idx[24 * 30 + 10], 24, "1h", False, 20)
    assert np.isfinite(s) and v.max() > 50
