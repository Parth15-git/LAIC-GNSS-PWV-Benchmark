# Analysis plan: global census test of GNSS water-vapour and ionospheric earthquake precursors

Status: written **before** any census outcome data were scored. The SHA-256 of this file is recorded in
every census run manifest; any change after scoring must be logged under "Deviations" below.

Prior exposure (disclosed): the authors had already seen (a) the five-event Step 13 PWV results
(0/5 hits) and (b) a re-score of the 2016 Kumamoto pre-event window at AIRA under the Step 13 baseline
(Z(2) = 2.26, below k* = 2.77). These events are in the census; no parameter below was tuned on them.
Every PWV parameter is inherited unchanged from Step 13 (`step13_final_pipeline.py` CONFIG).

## 1. Event census (complete, rule-based)
- Source: USGS ComCat. M >= 7.0, depth <= 70 km, 2008-01-01 <= origin < 2025-07-01 (UTC).
- Declustering: drop an event if an event of equal or larger magnitude occurred in the preceding 30 days
  within 300 km (aftershock / doublet rule). Foreshocks of smaller magnitude are not removed.
- Day 0 = UTC calendar date of the origin time. Pre-event window = UTC days [-10, -1].
- Dobrovolsky radius R_D = 10^(0.43 M) km.
- Every event that passes the data requirements of an arm is included in that arm. Failures are listed
  with reasons (`census_outputs/census_events.csv`).

## 2. Arm 1: tropospheric (GNSS PWV, NGL IGS20 SINEX_TRO, WVAPOR)
- Station pool: NGL DataHoldings with Dtbeg <= t0 - 3 yr, Dtend >= t0 + 30 d, NumSol >= 1500.
- Near stations: pool stations with d <= R_D are tried in order of distance (up to 8 candidates); the
  first K = 3 that meet the data-availability requirements (>= 8/10 valid pre-event days and >= 30
  held-out calibration windows; availability only, values are not inspected) are used.
- Far control: the pool station with 1.5 R_D <= d <= min(3 R_D, 6000 km) and |lat - lat_epi| <= 10 deg,
  tried in order of |d - 2 R_D| (up to 4 candidates); the first meeting the same availability
  requirements is used (at most one per event; may be absent).
- Years used per station: Y-4 .. Y+1 (Y = event year), capped at 2025.
- Scoring = Step 13 primary family, unchanged: daily mean PWV (>= 200/288 epochs); leap-safe DOY
  +/-15 d reference from days more than 45 d from t; median / 1.4826 MAD; >= 30 reference days;
  statistic Z(2) (second-largest daily Z) over [-10, -1], one-sided positive; >= 8/10 valid days.
- Quiet windows: non-overlapping 10-day windows; no M >= 5.5 within 300 km and no M >= 6.5 within
  800 km of the station in [w0 - 10 d, w1 + 10 d]; not within +/-30 d of any census event whose R_D
  contains the station.
- Calibration: held-out quiet windows with |mid - t0| > 180 d; >= 30 windows required.
  k* = smallest order statistic with quiet FAR <= 5 %. Station hit = >= 2 days > k*.
  Station p = (1 + #{quiet Z(2) >= event Z(2)}) / (N_cal + 1).

## 3. Arm 2: ionospheric (CODE final GIM, IONEX)
- VTEC bilinearly interpolated at the epicentre and at 4 control points on the same geographic latitude
  at longitude offsets -90, -45, +45, +90 deg. Primary series: daily mean of
  dVTEC = VTEC_epi - mean(VTEC_controls) (removes global solar / geomagnetic forcing to first order).
- Geomagnetic gate (OMNI2 hourly): a UTC day with Kp_max >= 4 or Dst_min <= -50 nT is set missing.
- Window scoring: every day of a 10-day window is standardised against the gated days in the 28 days
  immediately preceding the window start (median / 1.4826 MAD, >= 15 valid reference days).
  Statistic Z(2) of |Z| (two-sided; literature reports both enhancements and depletions); >= 8/10 days.
- Quiet windows and calibration: as Arm 1, with distances measured from the epicentre; years Y-4 .. Y+1.
- Secondary series: night-time dVTEC (epochs with local time 00-04 h); ungated primary series.

## 4. Event-level statistics
- Event hit = any near station (Arm 1) or the epicentre (Arm 2) is a hit.
- Event p = min(1, n_e * min station p) (Bonferroni over the event's near stations).
- Null hit probability per event p0_e = 1 - prod_s (1 - FAR_s), FAR_s = achieved held-out FAR at k*.
  (Independence across an event's stations makes p0_e an over-estimate, i.e. the test is conservative.)

## 5. Primary hypotheses (alpha = 0.025 per arm; Bonferroni over 2 arms)
- P1: number of PWV event hits exceeds the Poisson-binomial null sum(p0_e). One-sided.
- P2: number of ionospheric event hits exceeds its Poisson-binomial null. One-sided.

## 6. Secondary analyses (descriptive unless stated)
- S1 Dose-response: Spearman rho between station -log10 p and log10(d / R_D) over near + control
  stations (Arm 1). LAIC predicts rho < 0. 95 % CI by event-cluster bootstrap (2000 resamples).
- S2 Near vs far control: Wilcoxon signed-rank on (nearest-station p, control p) pairs.
- S3 Superposed epoch: mean daily Z over days [-30, +10] for the nearest station (Arm 1) and the
  epicentre (Arm 2); 95 % null band from 1000 placebo stacks (one random held-out quiet window per event).
- S4 Literature rule: trailing 30-day mu +/- 2 sigma, >= 1 anomalous day in [-10, -1]; rate before
  events vs rate in quiet windows (event-cluster bootstrap CI of the difference).
- S5 Exclusion region: for 3-day anomalies of amplitude A (in units of the baseline spread) present in a
  fraction f of events, expected hits = sum_e [f r_e(A) + (1 - f) p0_e], r_e from injection into that
  event's own quiet windows. (f, A) is excluded where P(K <= k_obs | f, A) < 0.05.
- S6 Weather attribution: every Arm 1 station with p < 0.10 is re-scored on GNSS-minus-ERA5 TCWV
  (Open-Meteo archive, models=era5) with the Step 13 1.5 mm spread floor.
- S7 Subsets: M >= 7.5; nearest station d <= 0.3 R_D; onshore-near (d_min <= 100 km).

## 7. Decision rule
"Evidence for a precursor" is claimed only if P1 or P2 is significant at alpha = 0.025 AND (Arm 1)
the S1 dose-response CI excludes zero with rho < 0, or (Arm 2) the S3 stack exceeds its null band on
>= 2 consecutive pre-event days. Otherwise the result is reported as upper bounds (Clopper-Pearson on
the excess hit rate and the S5 exclusion region).

## 8. Deviations (logged after scoring; the plan text above Section 8 is unchanged from commit 88581f8)
- D1 (error correction, both versions reported). Section 4 set the null hit probability from the achieved
  calibration FAR m/n. For the order-statistic threshold k* = q[m] a new exchangeable window exceeds k*
  with probability (m+1)/(n+1), not m/n (about 6.0 % vs 4.8 % at n = 83). Empirically, placebo-epicentre
  windows hit at 6.6 % and far-control stations at 8.1 %. Headline tests use (m+1)/(n+1); the
  pre-registered m/n version is reported alongside. Station p-values were already exact and are unchanged.
- D2 (exploratory, post hoc). After the `night_gated` secondary variant showed 12 vs 5.1 hits, a
  placebo-epicentre test (longitude +120 / 180 / -120 deg, same dates) was added
  (`census/explore_placebo_epicentre.py`). It is labelled exploratory in the paper.
- D3 (confirmatory addendum). Addendum A (Section 9) was specified and its SHA-256 recorded
  (`census_outputs/replication_preregistration_stamp.json`) before any replication event was scored; it was
  committed to git afterwards, so its timing rests on that stamp, not on a commit.
- D4 (implementation, no effect on results). NGL archives were parsed with a vectorised parser tested to
  be identical to the Step 13 parser; placebo and replication runs use a vectorised GIM extractor, whose
  shift-0 run reproduces 11 of the 12 discovery night-time hits (the difference is one event's quiet-window
  exclusion list).
- D5 (replication null). Replication scores store the achieved FAR but not n_cal, so R1 uses the m/n null;
  this favours replication (smaller expected count) and R1 is still not significant.
- Note: 61 of 176 events were excluded from the primary ionospheric test because the geomagnetic gate left
  fewer than 8/10 valid pre-event days. This follows Section 3 as written; the ungated variant covers all 176.

## 9. Addendum A: confirmatory replication of the night-time ionospheric excess
Written after scoring the census (Section 8 deviations notwithstanding) and BEFORE scoring any event
listed below. Motivation: secondary variant `night_gated` gave 12 event hits vs 5.1 expected
(Poisson-binomial p = 0.0048, n = 115) while the primary P2 was null (5 vs 5.1). An exploratory
placebo-epicentre check (same dates, longitude shifted by +120 / 180 / -120 deg) gave 6 / 9 / 4 hits
(expected ~5.3). This is a discovery result and is treated as a hypothesis to be tested on new events.

- Replication sample: USGS ComCat 6.5 <= M < 7.0, depth <= 70 km, 2008-01-01 <= origin < 2025-07-01.
  Declustering as Section 1, applied within the M >= 6.5 catalogue. Independence from the discovery
  sample: drop an event if any discovery (M >= 7.0) event lies within 1000 km and within 30 days
  (before or after).
- Scoring: identical to the `night_gated` secondary variant of Section 3 (same code, no parameter change),
  plus the primary daily dVTEC for completeness.
- R1 (confirmatory, one-sided, alpha = 0.05): night_gated event hits exceed the Poisson-binomial null.
- R2 (descriptive): the same placebo-epicentre shifts (+120 / 180 / -120 deg) on the replication sample.
- Interpretation: replication = R1 significant AND real-epicentre hit rate above every placebo shift.
  A non-replication is reported as such; magnitude-dependence (smaller R_D) is stated as a caveat, not
  used to rescue the hypothesis.

## 10. Addendum B: hours-before-rupture test (final 24 h)
Written after the daily census and Addendum A were scored and BEFORE any sub-daily value was computed.
Motivation: daily means cannot see hour-scale effects. CODE GIMs (2-hourly maps as stored) and NGL
5-minute PWV allow a test of the final 24 h before origin. Effects on minute scales (e.g. tens of minutes
before Tohoku) need 30-s receiver TEC and are out of scope.

- Window: the 24 h before the origin time t_o. Ionosphere: the 12 stored map epochs (00, 02, ..., 22 UTC)
  with t_o - 24 h <= epoch < t_o. PWV: the 24 whole UTC hours ending at or before t_o, hourly means of
  5-minute PWV (>= 9 of 12 epochs per hour).
- Reference (per epoch / hour): the same UTC epoch / hour on the 15 preceding days (median and 1.4826 MAD,
  >= 10 valid). Ionosphere uses days not flagged by the OMNI gate.
- Statistic: second-largest score over the window, |Z| for dVTEC (two-sided), +Z for PWV (one-sided);
  >= 10/12 epochs (ionosphere) or >= 20/24 hours (PWV) valid.
- Quiet windows: 24-h windows ending at the same UTC time of day as t_o, on every day of the station or
  epicentre record that is catalogue-quiet (Section 2 rule, distances from the site), more than 180 d from
  t_o, and (ionosphere) not touching a gated day. Records: ionosphere Y-4 .. Y+1; PWV Y-1 .. Y (re-fetched).
- Sites: Arm 1 = nearest accepted near station of each census event; Arm 2 = every census epicentre whose
  pre-event window passes the gate (primary) and all epicentres ungated (secondary). dVTEC as Section 3.
- Calibration: k* = 5 % order statistic of held-out quiet windows; hit = >= 2 epochs/hours beyond k*;
  null hit probability (m+1)/(n+1) (Deviation D1 applied from the start); empirical p as Section 2.
- H1 (PWV) and H2 (dVTEC, gated): event hits vs Poisson-binomial null, one-sided, alpha = 0.025 each.
- Secondary: superposed-epoch mean Z over the final 48 h with 95 % placebo band (1000 stacks drawing one
  quiet window per site); ungated dVTEC.
- Decision rule: evidence only if H1 or H2 is significant AND the corresponding stack leaves its band in
  the final 24 h. Otherwise report upper bounds.
