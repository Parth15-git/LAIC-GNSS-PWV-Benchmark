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

## 8. Deviations
(none yet)
