# wind-up v1 — campaign findings log

Empirical findings from the realistic whole-farm campaigns tranche
([issues_campaigns.md](issues_campaigns.md)). Newest first. Each entry records what was
observed, the evidence, the root cause, and what it implies for the method design or the
issues list.

Entries are numbered **CF*n*** — a separate series from [findings.md](findings.md)'s
**F*n***, which belongs to the earlier, back-burnered effort.

Keep entries reproducible: name the driver and the exact configuration, not just conclusions.

---

## CF34 — The reference bias at ca1d996 (+0.11 pp) is the power model's out-of-sample bias, and ERA5 features carry most of it. ERA5 is removed from the model and the sun's elevation added: the estimator's bias falls from +0.13 to +0.07 pp and the placebo RMSE from 0.66 to 0.52 pp. No feature set without ERA5 reaches 0.0 pp, so the rest must come from a correction

*2026-10-20, branch v1-C3. Run 5 of the big prepost matrix at ca1d996 (3300 cells, 0 failed, 12 workers, 9.5 h on
the HPC), then offline probes and matrix-cell variants on the HPC. The variants rerun 90 cells of run 5 (main arm,
multiplier 0, K4, all three sites, P6/P12/P24, L3/L12) with the power model's features patched, and pair every
reference reading and placebo test turbine with its run 5 counterpart by (cell, test turbine, turbine). Standard
errors are clustered by campaign. The probe and variant scripts are not kept.*

**Run 5 fails target i on the references.** C10 raised the usable share from 0.17-0.37 to 0.53-0.84 and left 12
test turbines unmeasured instead of 414. Placebo test turbines (+0.03 pp) and the slope pass; coverage still
fails (0.46 tests, 0.42 references). The combined references read +0.107 ± 0.040 pp: with more usable data the
noise no longer hides the bias that run 4 also had (+0.08 ± 0.08 pp; the same bias per reading).

**A reading is the sum of the estimator's bias and a real change.** Each reading has a forward value
(after over the prediction of a model trained before) and a reverse one (before over the prediction of a
model trained after). Their mean, the *common* part, is the estimator's out-of-sample bias; half their
difference, the *shift*, is a real change in the subject-to-reference relation. Over run 5 the common part is
+0.124 ± 0.018 pp at every site. At Hill of Towie a shift of +0.13 pp adds to it: T08 to T11 drift up by +0.4
to +1.4 pp over 2016-2020 (T09 +1.4, T11 +0.8, T10 +0.6, T08 +0.4) and are not screened out.

**The bias comes from time separation and shrinks with training length.** Fitting common = (b(P) + b(L))/2
over the matrix's before and after lengths gives b = 0.23, 0.15, 0.12, 0.09 and 0.05 pp at 3, 6, 9, 12 and 24
months of training (residuals within 0.012 pp). The forward reading's bias is b(P), and the reversal
correction over-corrects when L < P, which is why it reads about -0.07 pp. Holding out four contiguous time
chunks of the before period reproduces the bias (+0.078 ± 0.017 pp); a shuffled holdout of the same size does
not (+0.001 pp). LightGBM capacity, regularisation and an init score made no difference.

**The ERA5 features carry most of it.** Added one at a time to a model of reference features alone, on the
contiguous holdout (pp, change in bias against that model, RMSE in brackets; the model alone reads -0.007,
RMSE 1.17):

| Added | Bias change | RMSE |
|---|---|---|
| shear exponent | +0.039 | 0.98 |
| wind speed | +0.058 | 1.03 |
| air density | +0.061 | 1.24 |
| direction, gust ratio | about +0.012 | |
| shear and wind speed | +0.062 | 0.88 |
| all six (run 5) | +0.085 | 0.96 |

Rounding the shear exponent to 0.05 kept most of its precision at +0.009 bias. A monotone constraint on
density or wind speed, and density-normalised wind speed, did not help. ERA5 has none of the slow drift and
exposure change the references share with the test turbine, so the model leans on it, and the lean does not
transfer across time. ERA5 also lags real time by months, so a live campaign cannot rely on it as a feature.

**Without ERA5, the sun's elevation gives the best precision.** Paired over the 90 cells against run 5 (pp;
the reference RMSE is of the forward reading):

| Features (none uses ERA5 unless named) | Common | Forward | Reference RMSE | Placebo tests (RMSE) |
|---|---|---|---|---|
| Run 5: references and six ERA5 features | +0.126 | +0.123 | 0.81 | +0.03 (0.66) |
| References alone | +0.055 ± 0.023 | +0.077 | 0.99 | -0.02 (0.76) |
| + solar elevation and azimuth | +0.058 ± 0.035 | | 0.77 | (0.56) |
| + solar elevation | +0.072 ± 0.030 | +0.089 | 0.77 | +0.07 (0.52) |
| + site-median ambient temperature | +0.113 ± 0.029 | +0.130 | 1.00 | +0.24 (1.06) |
| + each reference's pitch and generator speed | +0.346 ± 0.178 | +0.134 | 1.08 | +0.10 (0.86) |
| + farm-wide mean power | +0.041 ± 0.018 | +0.109 | 0.93 | -0.00 (0.69) |

Ambient temperature behaves like ERA5 air density, so gap-filling density from SCADA temperature would carry
the same bias. Pitch and generator speed follow the references' own control (Penmanshiel's common part
+0.95 pp). Farm-wide power has the least bias but costs precision. By site, solar elevation leaves Hill of
Towie's common part at +0.125 pp and Penmanshiel's at +0.017 pp.

**Implication.** The power model no longer takes ERA5 features; ERA5 remains only in the conditional step. It
takes the sun's apparent elevation at the site, at the middle of each period (pvlib). The remaining
estimator bias of about +0.07 pp still fails target i at one decimal place, and no feature set without ERA5
removes it. The next step is a correction estimated inside the before period from a contiguous holdout and
subtracted (option B of the F2 plan), with its precision cost measured. Hill of Towie's drifting turbines are
a matter for the data screen.

## CF33 — Trimming the periods to common weather support does not help: at 3742175 the reference bias has gone (+0.04 ± 0.11 pp over 494 cells), the between-period shift does not predict a reading's error, and every trim costs precision. The error of a reading is block-scale variation in the subject-to-reference relation, present just as strongly inside the before period

*2026-10-16, branch v1-C3. An offline probe over the power model's per-row dumps (`row_dump_dir`) of 27 big-matrix
cells at 3742175 on the HPC: synthetic Hill of Towie s00-s04 at multiplier 0, K4, L1/L3/L12, two uplift cells,
Kelmarsh s00-s03 at K4, L1/L12, and the real T13 K4 L12 and TuneUp K4 Lmax cells. 264 subjects (56 test
turbines, 208 reference readings; a reading reused from the screen is not dumped). The probe refits the same
LightGBM on the dumped rows and reproduces every dumped uplift exactly, then re-estimates each variant. Judged on
the 232 placebo subjects (truth 0 %). The probe script is not kept.*

**There is no reference bias to remove at this commit.** Validating the first 494 cells of the run at 3742175
(T16 and T17 excluded, noise mode not valid for uplift) gives combined references of +0.04 ± 0.11 pp before the
screen and +0.02 ± 0.10 pp after, over 13 campaigns, against +0.16 and +0.12 pp at 36058e2. Hill of Towie
synthetic references read +0.04 ± 0.15 pp (five campaigns), Penmanshiel 0.00 ± 0.12 pp. The 304 reference
readings in the 27 probe cells average +0.03 ± 0.08 pp. TuneUp's references still read +0.31 pp and T13's
+0.09 pp (one campaign each).

**The periods are not distinguishable by the features.** A classifier told the after rows from the before rows
with an out-of-fold AUC of 0.53 on all features, 0.53 on ERA5 alone and 0.50 on reference power alone. Only
0.5 % of after rows lie outside the training range of any feature. On cells of 2 m/s ERA5 wind speed, 30
degree sector and ERA5 shear exponent, 39 % of after hours fall in a cell with under 24 before hours, but that
is the fineness of the cells, not a weather mismatch: the total variation distance between the two periods'
cell distributions is 0.3 to 0.4 at every length.

**No shift measure predicts the error.** Across the placebo subjects the Spearman correlation of the forward
error with the unsupported share, the total variation distance, the out-of-range share, the ERA5 wind speed
shift and the classifier AUC is within ±0.10. The mean-power shift between the periods has the sign the
model's conditional bias predicts (a windier after period reads higher) but explains only about ±0.2 pp at
the extremes: +0.55 pp per unit of relative shift, correlation +0.13. The strongest correlates are within the
subject, the slope of the after residual against predicted power (+0.54) and the residual's correlation with
the model's leaf sparsity (-0.62): a reading's error is carried by its high-power, sparsely trained rows,
whatever the weather of the period.

**Every trim costs precision and buys nothing.** Placebo mean and RMSE in pp over 232 subjects:

| Variant | Mean | RMSE | After hours kept |
|---|---|---|---|
| Forward (baseline) | -0.04 ± 0.10 | 1.57 | 100 % |
| Drop after records in cells with < 6 / 24 / 72 before hours | -0.13 / +0.02 / +0.18 | 1.89 / 2.03 / 2.24 | 82 / 55 / 22 % |
| Same at 24 h, two-sided (before rows in cells unseen after dropped, refit) | +0.01 | 2.10 | 55 % |
| Whole days: drop after days with > 50 % unsupported hours (one- / two-sided) | -0.04 / -0.08 | 2.02 / 2.07 | 59 % |
| Drop the sparsest decile of after rows by leaf occupancy | -0.07 | 1.65 | 90 % |
| Reweight after rows to the before cell density | +0.04 | 2.24 | 100 % |
| Isotonic / linear calibration on out-of-fold baseline residuals | -0.16 / -0.35 | 1.58 / 1.70 | 100 % |
| Nearest-neighbour whole days on daily ERA5 summaries | -0.05 | 1.61 | 96 % |

By length the baseline RMSE is 1.83 pp at L1, 1.40 at L3 and 1.01 at L12; the 24 h cell trim gives 2.01, 2.15
and 1.61. The two uplift cells (eight subjects) behave the same way. On the real cells the TuneUp references and
the T13 test turbine move by a few tenths of a point under each variant with no consistent direction.

**The error is block-scale variation, not extrapolation or model variance.** Refitting with five bagged seeds
moves a reading by 0.07 pp (median spread; 0.14 pp RMS). Holding out the last block of the before period,
as long as the after period, and predicting it from the rest gives an error RMSE of 2.1 pp at L1 and 2.7 pp
at L3, at least as large as the real after error, and the block one step earlier 2.3 and 2.6 pp. Weighting
the training rows by a half-life of 90, 180 or 365 days towards the changeover changes the mean by under
0.07 pp and the RMSE by under 0.03 pp. Training on the last 3, 6 or 9 months only raises the RMSE to 4.0,
2.2 and 1.9 pp. The relation between a turbine and its references varies at the scale of weeks to months
in a way that no feature carries and no training window reaches, and the model's fixed-model bootstrap
sigma (0.4 to 0.5 pp median) cannot see it.

**Implication.** Step 11 iv option B is not adopted; option A stays. The question is no longer the
reference bias but the precision of a reading and the sigma that should cover it: a contiguous-block
holdout inside the before period, at the after period's length, reproduces the size of the after error
and is a candidate for the systematic component of step 14. What drives the block-scale variation (the
subject's own state, direction-dependent terrain or wake effects, or stability that ERA5 does not
resolve) is open; more references and longer after periods are the known remedies (CF3, CF31).

---

## CF32 — A synthetic upgrade now respects a record's power setpoint: on Hill of Towie noise mode it injected about 10 % too much gain, because a record well below its setpoint still spends part of its 10 minutes at it

*2026-10-15, branch v1-C3. Measured on the Hill of Towie 2016-2020 SCADA with the AeroUp shape at multiplier 1.*

**The record mean is not the problem.** Capping each record's mean power at its setpoint removed 0.007 % of
the injected energy farm-wide. The gap is within the record. A record touches its limit at some point in
its 10 minutes at the same rate for the same distance below that limit, whether the limit is rated or a
noise setpoint (1993, 2116 or 2207 kW): always within 400 kW of it, and 27 to 54 % of records 800 to
1200 kW below it.

**The fix.** The region-2 taper, which fades a Cp change out as mean power approaches rated, now
fades it out as the power approaches the record's limit: the higher of its start and end setpoints,
or rated where unknown. The power is also capped at that limit. Sources whose schema names no setpoint
(Kelmarsh, Penmanshiel) are unchanged.

| | Injected uplift before | After |
|---|---|---|
| Noise-mode records | +5.01 % | +4.52 % |
| T16 | +5.11 % | +4.65 % |
| T17 | +4.59 % | +4.48 % |
| T19 | +3.92 % | +3.91 % |
| Normal operation | unchanged | unchanged |

**Implication.** Truth is computed from the injected power, so it follows the change. With T16 and T17
excluded from the matrix (CF31), it mainly touches T19's noise mode and the reduced setpoints of
curtailment and derating; their records are not valid for uplift, but they count in the truth. The
matrix run at 36058e2 predates this change.

---

## CF31 — The first big matrix run, stopped at 663 of 1098 cells, says less than its verdicts claimed: its cells were far from independent. On Hill of Towie the method passes targets i and ii once noise-mode T16 is set aside, but the sigma covers 44 % of the errors, not 68 %. The matrix now tiles each site's data, and `validate` clusters its standard errors by campaign

*2026-10-15, branch v1-C3. The run was `study_prepost_campaign_matrix run --size big --workers 10` at 83e8491 on a
32-core server; `validate` read the 603 cells finished at the time (360 synthetic Hill of Towie, 18 real T13, 225
Penmanshiel, no Kelmarsh). The Penmanshiel cells predate the corrected Greenbyte labels and are not judged here.*

**No cell failed.** Hill of Towie cells took 160 to 2060 s (median 460 s) at up to 9.5 GB.

**Real T13.** All 18 cells read +2.3 to +3.3 % (sigma 0.2 to 0.6 pp), with combined references at +0.01 to
+0.24 %. T14 reads about +1.2 % as a reference in every cell.

**Synthetic Hill of Towie.** One turbine dominates the error. T16 is in noise mode 57 % of the time in
2016-2018, and 80 to 95 % of it from August 2017 to February 2018. Noise mode is not valid for uplift, so
only a direction- and time-selected slice of T16 is ever measured. Its placebos read -11 to +15 %. As T15's
reference it reads +17 % (sigma about 4 %), and the screen keeps it. Its labels are complete: the setpoints
match the declared noise steps. Without T16, the placebo bias is -0.01 pp, the slope 1.017 and the intercept
0.00 pp. The error RMS, however, is 1.3 pp against a median sigma of 0.5 pp: coverage 0.45, z spread 1.7.

**The cells were not independent.** The -1, 0 and +1 multipliers of one draw share its data, and their
errors correlate at 0.93 to 0.95. The post lengths are nested and the K values share most references.
Half of the error variance sits between the 18 (draw, turbine) pairs, so the 360 cells hold about 18
independent readings. `validate` treated every cell as independent, so its standard errors were 4 to 5
times too small. Clustered by campaign, the same 603 cells pass targets i and ii on all estimators. Season
dependence still fails (SON -0.64 pp, z -4.2), and so does coverage (0.44 ± 0.04).

**The draws were also bunched.** Every trial started 12 to 24 months into the data, with the before
period from the data start. All five Hill of Towie draws used 2016 as baseline and ended by mid-2018, so
2018-2020 went unused and the seasons were uneven (DJF 614 readings, JJA 156).

**Changes.**
- A synthetic site's campaigns are now tiles (`draw_tiles`). Tile i's trial starts at the fractional part
  of i times 0.618 along the days that leave 12 months before and after, so any number of tiles spreads
  evenly over the record.
- A tile's data starts 12 to 24 months before its trial, not at the site's data start.
- Each tile prefers turbines no earlier tile tested.
- Noise mode was briefly made valid for uplift at Hill of Towie; the second run (36058e2, all 1110 cells ok)
  used it. There T16, tested once, read well (+0.8 pp at L12), but T17 placebos read -3 to -10 pp: its
  after period (September to December 2017) fell when T16's noise-mode sectors had just moved.
  Noise mode is back to not valid for uplift. It should count only where the analyst is sure its
  behaviour did not change between the periods, and here it did.
- T16 and T17 are excluded from the synthetic Hill of Towie campaigns, as neither test turbines nor
  references (`RolloutSite.excluded`). T16's yaw re-calibration of about 98 deg on 2017-05-19 rotated the
  true wind directions its noise mode covers by about 100 deg, since its noise schedule is fixed in its
  own nacelle frame. T17's placebo error on the T17 cell analysed sits below 10 m/s in easterly to
  southerly winds, with no northing change of its own; its mechanism is not settled. The real campaigns
  keep both turbines.
- `validate` clusters every mean and coverage standard error by campaign, and gives a verdict from five
  campaigns up.

**Implication.** Precision is the open target: the sigma needs a component for the persistent
per-campaign error the after-period bootstrap cannot see. The run is restarted on the tiled draw. The
before periods of overlapping tiles still share data; full independence would need disjoint before
periods, which this record length cannot give at 12 to 24 months each.

---

## CF30 — The composed run now follows method.md steps 1 to 15, and the matrix drives it: the real T13 cell reproduces the composed run to 0.005 pp. The new headline sigma puts T13 at +2.84 % ± 0.21 pp, while its references read 2.5 to 7 sigma from zero, so F2 is a bias far beyond sampling noise. Laptop dry runs of every arm pass, after a fix without which every synthetic cell would have failed

*2026-10-14, branch v1-C3. Reproduce: `python -m benchmarking.campaigns run <hot_aeroup_t13 campaign.yaml>` and
`python -m benchmarking.baselines.study_prepost_campaign_matrix run-cell <big study dir> <cell id>` for the
cells below.*

**Steps 10 to 15 at their defaults.** Each period needs 24 usable hours. Waking configurations with
under 24 h in either period are dropped. Toggle records are paired within one toggle cycle. The uplift
distributions are reported against the counterfactual power and the ERA5 100 m wind speed. On the
real Hill of Towie AeroUp T13 campaign the headline moved from +2.817 % to +2.831 %. The references
read T09 −0.48, T11 +0.30, T12 −0.74 and T14 +1.10 %, combined +0.05 %.

**The sampling sigma (step 14).** The after period is block-bootstrapped with the model fixed. T13
reads 0.21 pp at the default 1-day block, and 0.17 to 0.21 pp from 6 hours to 28 days. Its references
read z = −2.7, +2.5, −5.1 and +7.3 against their truth of zero. The sigma prices sampling alone; the
reference error is systematic, and it is that error the systematic component of step 14 must carry.

**The matrix drives the shipped method.** The real cell `hot_t13_K4_L12` reads +2.836 % against the
composed run's +2.831 %, with the same span, references and screen. The residual is Part A seeing
data cut at the cell's end, which moves north offsets by about 0.07°.

**A broken commit, caught by a dry run.** From the commit that added the headline sigma, every
synthetic cell failed in scoring: the uncertainty row carried a `sigma` column the harness reserves.
The real cells are not scored, so they hid it. Only the slow matrix test scores a synthetic cell end
to end; run it before any HPC launch.

**Laptop dry runs (12 cores), with the reverse direction recorded:**

| Cell | Wall | Peak RSS | Notes |
|---|---|---|---|
| `hot_s00_m+1_K4_L12` | 1150 s | 7.7 GB | 7 test turbines; truth and sigma per bin on both axes |
| `hot_t13_K4_L1` | 282 s | 5.7 GB | T13 +2.55 % ± 0.57 |
| `hot_t13_K4_L3` | 346 s | 5.6 GB | T13 +3.24 % ± 0.38 |
| `hot_s01_m+0_K3_L1` | 262 s | 4.0 GB | placebo errors +0.4, −2.8, +4.3 pp at sigma 0.5, 3.4, 8.5 |
| `hot_s02_m-1_K4_L6_excl` | 620 s | 6.2 GB | forward reads 0.7 to 0.9 pp more negative than truth |
| `hot_s02_m+1_K6_L9` | 599 s | 6.6 GB | errors −0.3 to +0.1 pp |

Costs are at or below those the study's `plan` uses.

**Two observations for later work.**
- *The reverse direction is unusable on a 1-month after period:* one turbine reads +62 % reverse
  from 228 usable hours. Its fixed-model bootstrap sigma, 5.5 pp, does not see the error of fitting
  a model on so little data. A lambda weighted by that sigma would trust the reverse too much; the
  precision of step 13 option B needs folds or refits.
- *The waking configuration rule (step 11 ii) is not cheap:* on real T13 it removes 296 of about 1600
  after-period hours at a 3-month after period. Whether that buys accuracy is one of method.md's open
  questions. The matrix now records the hours lost per reason for every test turbine.

---

## CF29 — Repeating pass 2 by re-northing every unsettled turbine at once could flip-flop instead of converging; re-northing them one at a time against the latest tables fixes it. It exposed a fragile spot in the wake-nadir shift: one marginal wake pair can swing a turbine's correction by ~4 deg

*2026-09-30. Reproduce: `test_changepoints_v_consensus_converges_when_neighbours_share_excursions` in
`tests/wind_up/test_northing.py`, and the ("365d", "late") case of
`TestDegradation` in `tests/wind_up/test_northing_real_data.py`.*

**The flip-flop.** CF21's repeated pass 2 re-northed every unsettled turbine together, each against
a consensus built from the previous round's tables. When neighbours share a step, or one turbine's
excursion drags its neighbours' four-turbine median, they can claim a step together, then drop it
together because none of their consensuses shows it any more, then claim it again. The tables cycle
with period two until the 10-round cap. Which tables are kept then depends on the cap's parity. The
symptom is the warning `did not converge in 10 rounds (last round moved an offset by inf deg)`, where
"inf" is `_table_change`'s marker for a changepoint added, removed or moved, not an overflow. On two
real farms of 11 and 5 turbines the per-round changepoint counts alternated, e.g. 6, 4, 6, 4 and 14,
10, 14, 10.

**The fix.** From the second round on, the unsettled turbines are re-northed one at a time in name
order, each against a consensus rebuilt from the latest tables, including those re-northed earlier
in the same round. Once one turbine owns a shared step, its neighbours see it corrected and cannot
claim it too. The warning now names the turbines still moving and says whether their changepoints
changed or by how much their offset moved.

| | v1 (all at once) | one at a time |
|---|---|---|
| 25 random 5-7-turbine farms with 1-3 shared 1-3-week excursions | 3 hit the cap | 0 hit the cap, never more rounds |
| the two real farms, second pass on calibration-corrected data | cycle to the cap | converge in 7 and 4 rounds |
| a real farm's first pass, many shared calibration excursions | cycles to the cap | still hits the cap, but only by borderline changepoints appearing, disappearing or re-pinning by minutes to hours |
| HoT golden table and the other 23 fast degradation cases | | unchanged; 22 within 0.1 deg of their recorded error |

**The wake-nadir fragility.** One degradation case moved: ("365d", "late"), worst turbine T10 at
2.1 deg became T11 at 4.3 deg against the full-data answer. Before the wake-nadir shift the two
versions put T11 0.2 deg apart (-26.6 vs -26.8 deg). The difference is created by the shift, not
by pass 2:

- T11 has five wake pairs. T11->T13's deficit curve is nearly flat-bottomed, with its minimum near the
  sector edge: fitted curvature 1.1e-4 under v1, 4.1e-6 after the change, while its depth barely
  moves (0.140 vs 0.141). A 0.2 deg nudge moves enough rows between 1-deg bins to push the parabola's
  vertex from -9.7 deg (inside the fit window, so the pair counts) to -46 deg (outside, so it is
  discarded).
- The remaining pair corrections are bimodal, -5.4 to -6.1 deg and +1.6 to +3.1 deg. A circular median of
  five picks the middle value (+1.6). A median of four averages across the gap (-2.0). T11's
  correction swings by 3.6 deg.

The recorded 2.1 deg therefore partly reflected luck: T11's correction hinges on a pair that is not
really resolved. The case is re-recorded at 4.3 deg.

**Implications (not yet actioned).**

- Resolvability in `_locate_nadir` is a hard in-window vertex test on an almost-flat parabola. Rejecting
  fits whose curvature is not significant (e.g. a minimum curvature, or a curvature-to-noise ratio)
  would make pairs drop out for a reason rather than by accident.
- `_aggregate` takes a plain circular median of the pairs. With few, bimodal pairs, an even count
  averages across the gap. A weighted median (e.g. by rows or fit quality), or requiring the pairs to
  agree before shifting at all, would stop one pair from deciding a turbine's correction.

---

## CF28 — The whole-farm v0 probe: **the power model's references do not combine to zero (+0.40 pp on clean references) and v0's power-only path does (−0.03 pp over 336 pairs)**; v0's anemometer path is 0.7 pp low because every Hill of Towie turbine's own power curve dropped 2 to 6 % between the two winters; and subtracting a pool's own reference reading corrects a level, not a turbine (correlation 0.04)

*2026-10-06 to 2026-10-07. `uv run python -m benchmarking.campaigns.v0_probe hot` (since removed) at `0a887c9`
(the v0 cache fix of [CF27](#cf27--the-level-probe-and-the-v0-probe-missing-power-reference-rows-are-the-largest-single-cause-of-the-placebo-level-one-bad-reference-is-the-next-and-v0-is-not-the-level-free-yardstick-c3-assumed--on-identical-five-turbine-pools-its-headline-path-reads-03-to-06-pp-the-reference-anemometer-its-power-only-path-sits-07-pp-below-the-power-model-pair-for-pair-with-the-same-ordering-and-the-aipw-correction-fails-as-a-diagnostic) §7),
from scratch, in series: started 2026-10-06 16:47, finished 2026-10-07 08:04, **all 21 turbines,
no failures**. Same design as CF27 (b): each Hill of Towie turbine with its 4 nearest neighbours
as the only candidates, 12 months of baseline into a 6-month campaign changing over 2018-09-01,
nothing injected; the power model (screen off, per-reference readings on, each reference read
against the other three with the test excluded) and wind-up v0 (`V0BinnedMethod`: the matching
6 months a year earlier as pre period, one-year detrend, long-term distribution off) on exactly
the same rows. **The season-matched power-model arm that CF27 asked for was not in the driver**,
so the season-or-asymmetry question is still open (§6). T13's real AeroUp was September 2021, so
every reading here has a truth of 0. Outputs: `v0_probe/hot_20261006_164724/` (`summary.csv`,
`pairs.csv`, each turbine's v0 `*_results_per_test_ref_*.csv`).*

**1. The whole farm, both methods (pp, truth 0).** "v0 power-only" is the mean of the test
turbine's four power-only pair readings; "pm refs vs pool" is the mean of the four references'
readings against the rest of the pool; "v0 ref pairs" is the mean of the power-only readings
between the references.

| test | refs | power model | v0 headline | v0 power-only | pm refs vs pool | v0 ref pairs (power-only) |
|---|---|---|---|---|---|---|
| T01 | T03 T02 T04 T05 | +0.17 | −0.57 | −0.03 | +0.20 | −0.05 |
| T02 | T01 T05 T04 T03 | −0.14 | −0.12 | +0.71 | +0.33 | −0.11 |
| T03 | T01 T07 T04 T05 | −0.26 | −0.94 | −0.63 | +0.47 | −0.08 |
| T04 | T08 T03 T01 T05 | +0.20 | −0.47 | +0.05 | +0.23 | −0.17 |
| T05 | T02 T04 T06 T01 | +1.33 | −0.41 | +0.15 | +0.45 | −0.12 |
| T06 | T05 T15 T10 T08 | +0.08 | −1.23 | +0.01 | +0.58 | −0.07 |
| T07 | T03 T09 T04 T08 | +0.22 | −0.64 | −0.39 | +0.25 | −0.08 |
| T08 | T04 T10 T07 T09 | +0.19 | −1.42 | −0.71 | +0.47 | +0.00 |
| T09 | T07 T11 T08 T12 | +1.02 | −0.16 | +0.47 | +1.08 | −0.05 |
| T10 | T08 T06 T12 T09 | +0.56 | −0.37 | +1.50 | +0.17 | +0.17 |
| T11 | T14 T09 T12 T13 | +0.18 | −0.13 | −0.15 | +0.63 | +0.08 |
| T12 | T14 T11 T09 T10 | **+2.52** | +0.17 | +0.53 | +0.87 | +0.30 |
| T13 | T14 T11 T12 T09 | **+3.47** | −1.76 | −1.66 | +0.92 | −0.00 |
| T14 | T12 T13 T11 T09 | −0.37 | −0.51 | −0.31 | +1.10 | +0.02 |
| T15 | T06 T10 T16 T05 | +1.01 | −0.99 | +0.02 | +0.86 | +0.00 |
| T16 | T17 T18 T19 T15 | −0.15 | −0.30 | +0.66 | +1.25 | −0.09 |
| T17 | T16 T19 T18 T20 | **+3.81** | +0.20 | +1.26 | +0.35 | −0.07 |
| T18 | T17 T19 T21 T16 | +0.47 | −1.50 | −0.42 | +1.12 | +0.16 |
| T19 | T20 T17 T21 T18 | +0.18 | +0.00 | +0.09 | +1.42 | −0.05 |
| T20 | T19 T21 T17 T18 | +0.27 | −1.57 | −1.10 | +1.34 | −0.14 |
| T21 | T20 T19 T18 T17 | −0.10 | −1.34 | −1.11 | +0.83 | −0.14 |
| **mean, all 21** | | **+0.70** | **−0.67** | **−0.05** | +0.71 | −0.03 |
| **mean excl T13, T17** | | **+0.39** (sd 0.68) | **−0.66** (sd 0.55) | **−0.03** (sd 0.64) | | |

The per-turbine spread is the same for every path (sd 0.55 to 0.68): it is the relative drift
of CF27 §3, and no path here is more precise than another. What separates them is the level.

**2. The power model's references do not combine to zero; v0's power-only path's do.** The
84 power-model readings of a reference against the rest of its pool average **+0.71 pp**
(median +0.41). With T17 (+4.06, sd 0.24 over 5 pools: the bad reference of CF13 and CF27 §2)
and T12 (+1.95: the outage rows of §4) taken out, the remaining 74 still average **+0.40 pp**
(median +0.33). That is the estimator's level on turbines that did nothing, read against
turbines that did nothing. v0's power-only path over the same pools reads **−0.03 pp** on 336
reference pairs (−0.05 without T13 and T17 as the read turbine); its reversed estimate reads
−0.07, the two correlate 0.93 pair for pair and differ by 0.27 pp in absolute mean. An estimator
that fits each period on the same reference-power grid and drops bins either period lacks is
symmetric and level-free on this farm, now measured over the whole farm rather than four pools.

**3. v0's anemometer path is low by a farm-wide 0.7 pp, and the reason is in every turbine's own
power curve.** Headline minus power-only is **−0.71 ± 0.51 pp** over the 336 pairs (CF27 had
−0.64 ± 0.28 on 64). v0's own diagnostics say why: between the two winters **every turbine's
power curve against its own anemometer reads lower**, by −0.5 % (T14) to −6.1 % (T15) and
typically −4 to −5 %, with wind-speed drift against the reanalysis of 0.24 to 0.63 m/s on all
21, generator speed −0.1 to −1.6 % and pitch −0.07 to −0.23° (T14 +0.07°). The per-pair gap
correlates only −0.13 with the reference's own drift figure: the shift is farm-wide, not a few
bad anemometers. Whether it is the anemometers, the nacelle transfer function or air density is
not established and does not matter for the method: **no headline path may use a reference
anemometer** (CF11's rule, now with a whole-farm case behind it), and any comparison against v0
must quote its power-only path. `V0BinnedMethod`'s headline, as the probe reads it today, is the
anemometer path.

**4. The two largest power-model misses are the outage rows again.** T13 (+3.47) and T12
(+2.52) are the two pools that hold both T14 and T11, the references that were off in December
2018 (CF27 §1); T09 (+1.02) holds T11 and T12. v0 drops those rows pair by pair and reads T12
+0.17 and T13 **−1.76 on the anemometer path, −1.66 on the power path, and −1.75 as a reference
in ten other pairs**: T13 genuinely moved against its neighbours in this window, which with four
references nothing can tell from an upgrade. D4 stays the first change.

**5. Subtracting the pool's own reference reading (B1 as first drafted) corrects a level, not a
turbine.** Excluding T13 and T17 as test turbines:

| estimate | mean | sd | rmse |
|---|---|---|---|
| power model, as read | +0.39 | 0.68 | 0.77 |
| minus its pool's mean reference reading | −0.33 | 0.78 | 0.83 |
| minus its pool's median reference reading | −0.11 | 0.72 | 0.71 |
| minus its pool's mean with T17 screened out of the pool readings | −0.08 | 0.64 | 0.63 |
| v0 anemometer path, as read | −0.66 | 0.55 | 0.85 |
| minus its pairs' median | +0.05 | 0.50 | 0.49 |
| v0 power-only path, as read | −0.03 | 0.64 | 0.63 |
| minus its pairs' mean | −0.01 | 0.61 | 0.59 |

A power-model test reading correlates **0.04** with its own four references' pool reading
(v0 power-only 0.36, v0 anemometer 0.25), so the pool reading carries the farm-wide level plus
noise and nothing about that test turbine. Per-pool subtraction with four references therefore
adds noise, and over-corrects the five pools that hold T17 (T16 −1.40, T19 −1.24, T20 −1.07) unless
the screen has run. Where the pool is clean (the 12 pools holding neither T13 nor T17) it does what a
level correction should: power model +0.58 → +0.08 (rmse 0.95 → 0.63), v0 anemometer −0.60 →
+0.20 (rmse 0.75 → 0.45), v0 power-only +0.14 (rmse 0.60) unchanged. The right form of B1 is a
**farm-wide** reference level — every screened reference's reading, pooled over many readings,
median, shrunk — subtracted from each test, with the screen on; not a per-pool contrast.

**6. What this decides for C3.** The requirement "the combined reference reading is 0.0" is met
today by one estimator in hand, v0's power-only path, and not by the power model (+0.40 on clean
references) nor by v0's headline (−0.66). The question CF27 left open — whether the power model's
level is season composition (12-month baseline against a 6-month post; v0's pre period is the
matching months) or the asymmetry of an observed sum against a modelled one — is **still open**,
because the season-matched arm was not in this rerun; it is a power-model-only run on these
pools and is the cheapest next experiment. D4 is confirmed as the first change and this run's
pools are its before-picture. B1 is reshaped to a farm-wide level. The v0 yardstick becomes the
power-only path.

---

## CF27 — The level probe and the v0 probe: **missing power-reference rows are the largest single cause of the placebo level**, one bad reference is the next, and **v0 is not the level-free yardstick C3 assumed** — on identical five-turbine pools its headline path reads **−0.3 to −0.6 pp** (the reference anemometer), its power-only path sits **0.7 pp below** the power model pair for pair with the same ordering, and the AIPW correction fails as a diagnostic

*2026-10-02 to 2026-10-06. Two drivers. (a) `uv run python -m benchmarking.campaigns.level_probe all`
at `d1c44df`, overnight 2026-10-01 on the HPC: the Hill of Towie whole-farm reference arm at
changeover 2018-09 (truth 0), the Penmanshiel cell seed 0 / m+0 / K4 / L12 / T14 in all three
arms, and a Kelmarsh cell (seed 0, m+0, K4, L12, T06); each estimate's per-row actual,
counterfactual and features dumped (`row_dump_dir`), then `level_probe analyse` and ad-hoc refits
over the dumps. Round robins of the power model with one reference at a time followed on the same
dumps. (b) `uv run python -m benchmarking.campaigns.v0_probe hot` (since removed) at `88a5348`, 2026-10-02 on the
HPC: each Hill of Towie turbine with its 4 nearest neighbours as the only candidates, 12 months of
baseline into a 6-month campaign changing over 2018-09-01, nothing injected; the power model (screen
off, per-reference readings on) and wind-up v0 (`V0BinnedMethod`: season-matched 6-month pre
period, one-year detrend, long-term distribution off) on exactly the same rows. **Only 4 of 21
turbines completed** (T01, T02, T09, T16); the other 17 crashed in v0 (§7).*

**1. Missing power-reference rows are the biggest single cause.** On the Hill of Towie arm T14 is
off 14–23 December 2018 and T11 for part of December. The 7.6 % of post rows on which a power
reference has no valid data carry **+3.25 of T13's +2.97 pp** and **+1.59 of T12's +2.28 pp**, and
most of T10, T18, T07 and T20's. Dropping those rows from the post side moves the farm mean
**+0.60 → +0.37 pp**; refitting without them on both sides agrees. At Penmanshiel, T13's 13-day
outage (5.3 % of post rows) carries **−1.2 of T14's −1.6 pp**, which lands the exclusion arms at
−0.27 pp — the main arm's reading — and T02 and T06 move the same way through T07. The
[CF26](#cf26--the-prepost-matrixs-second-small-run-with-every-cell-reporting-wind-up-tracks-the-magnitude-and-misses-the-level-the-fitted-slope-is-0993-to-0996-while-a-placebo-readings-sd-triples-from-034-pp-to-086-pp-as-the-post-period-grows-from-3-months-to-10-penmanshiel-is-fixed-the-leak-is-unmoved-the-cost-model-is-out-by-5-to-9-times) §6 channel disagreement sits on
the same held-back rows (T14 0.12 of 0.09 pp, T12 0.34 of 0.38, T02 0.21 of 0.31); T04 still
differs by 0.12 pp with none, so wake-only turbines' booleans perturb the fit at a floor of about
0.1 pp. A row on which a power reference is not operating is a configuration the trees were rarely
or never fitted on, and the counterfactual there is extrapolation.

**2. T17 is a genuinely bad reference, not an estimator effect.** Its ratio to its peers is
0.74–0.80 in October–November 2017 and August 2018 against about 0.9 elsewhere, and it reads
**+4.7 pp in every post month**. That is the reference screen's business
([CF13](#cf13--the-reference-screen-works-where-it-has-data-and-references-and-nowhere-else-it-needs-a-campaign-of-150-days-and-it-finds-hill-of-towies-genuinely-bad-turbine-t17-47-on-a-19-reference-pool-two-constraints-both-measured-decide-when-it-may-run-at-all) already found it), and the screen was off in both probes.

**3. What remains at Hill of Towie after 1 and 2 is small and per-turbine.** Farm mean **+0.14 pp**,
per-turbine sd about 0.5 pp. The per-turbine offsets (T05, T09, T12, T15 about +0.8; T16, T02 about
−0.5) do not move under a relative outcome (B2), a linear-plus-trees model (E1) or a two-model
ratio (A1): they are genuine period-to-period movement of each turbine against its neighbours,
which no model class removes and which only more references average down. The reference-count
ladder on T02/T05/T09/T16 (nearest k = 1, 2, 4, 8, 19) reads a mean level of 0.43 / 0.67 / 0.59 /
0.38 / **0.16 pp**: positives shrink with k and negatives deepen, so with many references the
estimate converges on each turbine's own relative drift.

**4. One reference at a time is the most biased estimator measured.** Hill of Towie round robin
(21 turbines × 4 nearest references, outage rows dropped), excluding T13 and T17 as test: mean
**+0.67 pp**, median +0.57, sd 1.17 over 76 readings; the 29 two-way pairs share **+0.87 pp**
(sd 0.54) and their half-differences have sd 0.90. Against +0.37 raw and +0.14 cleaned for the
19-reference model over the same turbines, a single reference carries about twice the shared bias.
Adding the other turbines' operating booleans makes it worse (+1.02), an upwind-offline count does
not help (+0.86). Kelmarsh's pairs are all positive (+0.9 to +2.9, mean +1.65 against +0.84 with
three references) and Penmanshiel's mean −0.36 against −0.06. Any single-reference scheme (E2)
needs a robust combination plus subtraction of the shared bias.

**5. Kelmarsh's common-mode +0.7 to +1.1 pp is not explained by anything in the dumps.** It is
there for every estimator including plain linear (+1.5), carried by rows on which every reference
is normal (0.92 of 1.10 pp), uncorrelated with the weekly resource, not season composition (the
random-fold residual by month is ±0.5 % with an implied level of about 0), concentrated at 6–14 m/s
and in February–April 2018, and the post test power sits 2–7 % above pre at a given reference power
in the 100–1400 kW bands. The suspects are data-side: a Kelmarsh SCADA change around September 2017
(the power-minimum channel appears then and is 100 % NaN before it) and the curtailment or
sector-management regime. Three references cannot average it away. Do not use Kelmarsh's placebos
as a yardstick until this is understood.

**6. The AIPW correction (A2) and the two-model ratio (A1) fail as diagnostics or fixes.** The
propensity separates the periods on time-giveaway features (at Kelmarsh the power-minimum channel
is absent in pre, so 75 % of rows have m̂ > 0.95); the effective sample size is 2–10 %; predicted
against observed level correlates 0.72 at Hill of Towie (excluding T13), 0.40 at Penmanshiel and
−0.25 at Kelmarsh, with mean absolute error 0.8–1.3 pp. A1's post-fitted model agrees with the
forward model at Hill of Towie and is wildly off in reverse, because a model fitted on six
seasonally incomplete months does not generalise. Fold geometry reproduces
[CF24](#cf24--balance-the-two-periods-and-two-thirds-of-the-prepost-placebo-bias-disappears-a-whole-farm-whose-pre-and-post-hold-the-same-months-record-for-record-reads-023-pp-against-065-pp-for-six-contiguous-arms--and-every-large-per-turbine-offset-goes-with-it-t17-included-44--034)'s
ladder inside one baseline: Kelmarsh T06 out-of-fold mean error 9.5 kW (2.1 %) on time blocks,
2.4 kW on day blocks, 0.1 kW on random folds. Removing the reference power-minimum feature changes
nothing at Kelmarsh and 0.06–0.22 pp at Penmanshiel; it is dropped.

**7. Seventeen v0 probe turbines crashed on a v0 cache, and two of the four survivors are tainted.**
`wind_up_v0.waking_state.upwind_wtgs_cache` keys the IEC-upwind list by position, direction and
object name but **not by the config's turbine set**, so the second analysis in a process with a
different subset is handed turbines it has no data for (`KeyError: ['T02'] not in index` in
`add_waking_scen`). T01 and T02 share one turbine set and are clean; T09 and T16 ran after failed
turbines had part-filled the cache for T07, T08 and T15's positions, so some of their pairs'
waking scenarios were judged against the wrong upwind sets. Fixed by keying the cache on the
config's turbine names (`tests/test_waking_state.py`); **the public `wind_up` on `main` has the
same cache and needs the same fix.** Timing for the rerun: the first turbine took 2 h 48 min
(cold caches), every later one about 25 min for both methods together.

**8. v0 and the power model on the same four pools (truth 0 throughout):**

| test | refs | power model | v0 headline | v0 power-only (mean of 4 pairs) | pm refs vs pool (mean) | v0 ref pairs, headline / power-only |
|---|---|---|---|---|---|---|
| T01 | T02 T03 T04 T05 | +0.17 | −0.57 | −0.03 | +0.20 | −0.75 / −0.05 |
| T02 | T01 T03 T04 T05 | −0.14 | −0.12 | +0.71 | +0.33 | −0.62 / −0.11 |
| T09 | T07 T08 T11 T12 | +1.02 | −0.16 | +0.47 | +1.08 (T12 +2.57) | −0.54 / −0.05 |
| T16 | T15 T17 T18 T19 | −0.15 | −0.30 | +0.66 | +1.25 (T17 +4.13) | −0.83 / −0.09 |
| mean | | **+0.22** | **−0.29** | **+0.45** | +0.71 (+0.35 without T17, T12) | **−0.68 / −0.08** |

*v0's headline is the inverse-variance combination of its four pairs; its per-pair one-sigma is
0.4 to 1.1 pp, so every v0 headline is within one sigma of zero and so are three of the four power
model ones.*

- **v0 has a level of its own, and it is the reference anemometer.** Over all 64 pair readings in
  the four runs, v0's headline path (`ref_ws_est_blend`, the reference's anemometer blended with
  its power-derived wind speed) sits **−0.64 pp below its own power-only path** (sd 0.28, range
  −1.69 to −0.08, never positive). The power-only path is symmetric — the reversed estimate agrees
  with it to +0.05 ± 0.23 — and reads **−0.08 pp** on the reference pairs. v0 flags reference
  anemometer drifts of 0.34 to 0.54 m/s on these turbines. So "v0 does not show the level"
  ([C3](issues_campaigns.md#c3--blade-enhancement-aeroup-prepost)'s premise since CF24) was an
  artefact of which v0 path was read: its anemometer path is 0.3 to 0.8 pp *low*, its power path
  is near zero on references.
- **Pair for pair the two methods agree on the structure and differ by a constant.** Matching the
  36 (test, reference) pairs that both the v0 runs and the power model round robin read: correlation
  **0.63** between the power model's single-reference reading and v0's power-only pair (0.73 with
  the reversed pair), and the power model is higher by **+0.71 pp** (sd 1.10, standard error 0.18).
  The ordering within every pool matches (T09's T11 pair highest in both; T16's T18/T19 high and
  T15/T17 low in both; T02's T03 highest in both). The per-pair structure is real relative movement
  of the two turbines, which both methods see; what separates them is an offset.
- **The offset cannot yet be attributed.** The power model here uses a 12-month baseline; v0's pre
  period is the 6 calendar months matching the post, one year earlier. CF24 measured +0.65 pp for
  contiguous arms against +0.23 pp for balanced ones on the same farm, so season matching alone
  could account for most of the +0.71 pp. The remainder, if any, is the asymmetry of an observed
  sum against a modelled one. One cheap arm separates them: the power model on these pools with a
  6-month season-matched baseline (what v0 uses), added to the probe before the rerun.
- **The reference readings disagree by more than the headlines.** The power model's reference
  readings against the pool average +0.35 pp with T17 and T12 excluded (+0.71 with them); v0's
  power-only reference pairs average −0.08. Both methods' test readings are consistent with their
  own references' readings, which is what a shrunk reference correction (B1) needs.

**9. What this decides for C3.** The level is three things in order of size: rows on which a
power reference has no valid data (an outage policy, D4, not an estimator change); a bad reference
(the screen, kept on); and a per-turbine relative drift of sd about 0.5 pp that no model class
removes and that more references average down. The DML framing of C3's plan refresh — covariate
shift × model error — is confirmed only in its extrapolation extreme (the outage rows); the
propensity-based corrections built on it (A2) do not work on this data because time is almost
perfectly predictable from the features, and A1 does not help. v0 is not a zero-level comparator:
its two paths bracket the power model, and its anemometer path is wrong in its own way. The
season-matched-baseline arm of the rerun decides between C1 (prefer a pre span covering the post's
months) and A3 (common-support trimming) as the next estimator change.

---

## CF26 — The prepost matrix's second small run, with every cell reporting: **wind-up tracks the magnitude and misses the level**. The fitted slope is 0.993 to 0.996, while a placebo reading's sd **triples from 0.34 pp to 0.86 pp** as the post period grows from 3 months to 10. Penmanshiel is fixed; the leak is unmoved; the cost model is out by 5 to 9 times

*2026-10-01. `uv run python -m benchmarking.baselines.study_prepost_campaign_matrix run --size small`
at `82c6398`, on the HPC with 16 workers: 38 cells (Penmanshiel and Kelmarsh one seed each, the
real HoT T13 campaign), K4, post lengths 3 and 12 months, multipliers +1, 0, −1, both exclusion
arms. All 38 ok in 33 min. Its candidate is now the committed `small` baseline. The study directory
holds `cells/*.json`, `cells.csv` and `leak_check.csv`; the numbers below are read from them.*

**1. The Penmanshiel fixes hold, and CF25 §3 and §4 are closed.** All 38 cells ok, **no `unplanned`
turbine**, and every plan has 4 power references bar Kelmarsh at L12, which has 3 — the floor, met.
Penmanshiel contributes 5 test turbines where the `1f87f6f` run lost all 18 of its cells. The two
acceptance tests of C3's step 2 pass.

**2. The method tracks the injected magnitude; what it gets wrong is the level.** Fitting
`estimate = scale × truth + bias` across each campaign's three multipliers, pooled over both sites:

| arm | post | `line_scale` | `line_bias` |
|---|---|---|---|
| main | 3 months | 0.996 ± 0.004 | −0.04 pp ± 0.35 |
| main | 12 months | 0.993 ± 0.006 | +0.05 pp ± 0.54 |

A slope within 0.7 % of unity on injections of ±4 to ±5.7 pp means the shape of the answer is
right; essentially all of the error is an offset that does not depend on the upgrade. That is the
useful framing for everything below — **the problem to solve is the level, not the response.**

**3. Accuracy gets *worse* with a longer post period.** Over the 18 placebo (multiplier 0, truth
exactly 0) test-turbine readings at each post length:

| post asked | post days delivered | mean | sd | worst |
|---|---|---|---|---|
| 3 months | 90–110 | −0.04 pp | **0.34 pp** | 0.68 pp |
| 12 months | 266–326 | −0.11 pp | **0.86 pp** | 1.68 pp |

More data, a worse answer, so this is not a sampling-noise effect. It is the same quantity
[CF24](#cf24--balance-the-two-periods-and-two-thirds-of-the-prepost-placebo-bias-disappears-a-whole-farm-whose-pre-and-post-hold-the-same-months-record-for-record-reads-023-pp-against-065-pp-for-six-contiguous-arms--and-every-large-per-turbine-offset-goes-with-it-t17-included-44--034) measures from the other side: a longer post period sits further from the baseline it
is compared against, and balancing the two periods removes two thirds of the bias. The worst single
group is Kelmarsh at L12, which reads **+1.10 pp** against a truth of 0 in the `main` arm (+1.37 and
+1.48 in the exclusion arms) — and its references read +0.62 to +0.98 pp over the same window, so
the bias is common-mode and the references see it.

**4. "L12" is never 12 months.** The data window runs to the last *trial* turbine's installation end plus
the requested length, and the selector then truncates each turbine's span at the first rollout
turbine whose installation falls inside it. Delivered: 266 to 326 days at Penmanshiel, 291 at Kelmarsh,
where it also costs a power reference. The L axis is therefore confounded with reference
availability, and the label overstates what was run.

**5. Reference downtime has large leverage, and it is not symmetric about the changeover.**
Penmanshiel T14 at L12, placebo, reads **−0.37 pp** in `main` and **−1.58 / −1.68 pp** in the two
exclusion arms. Three drawn outages touch its four references; two fall in the post period (T13
loses 13 days of August 2018, T07 4 days of June 2018) and one in the pre. That is about **1.3 % of
its post-period reference records for a 1.3 pp move**. Its own reference-stability readings move by
at most 0.19 pp over the same change, so **the sanity check does not see what moves the headline** —
the test estimate is roughly seven times more sensitive to the perturbation than the readings that
are supposed to police it.

**6. The two exclusion channels disagree on identical data.** `excl_booleans` and `excl_nan` draw
the same exclusions from the same campaign seed. Across all 141 reference readings their record
counts are **identical to the record**, and their plans and reference sets are identical too. The
estimates differ by up to **0.384 pp**, median 0.094 pp. The only difference between the arms is
whether a held-back reference's `waking` and `normal_operation` booleans are recomputed from the
unfiltered frame and joined back on. Same rows in, different answer out: a defect, not a data
effect.

**7. The leak is where CF25 left it** — it was not attempted on this commit, and these numbers
confirm it rather than revisiting it:

| arm | site | readings | median move | largest move |
|---|---|---|---|---|
| main | pen | 40 | 0.123 pp | 0.258 pp |
| main | kel | 7 | 0.061 pp | 0.202 pp |
| excl_booleans | pen | 40 | 0.119 pp | 0.304 pp |
| excl_nan | pen | 40 | 0.119 pp | 0.346 pp |

It is systematic, not noise: the pooled reference mean falls monotonically with the multiplier in
**every** group (main, all sites, L12: +0.077 → +0.018 → −0.042 pp), which is the signature of the
upgraded turbines' scaled power reaching the waking booleans.

**8. A second channel, with a different signature: the wake-nadir shift jumps.** Discovered north
offsets also move with the multiplier, but in discrete steps rather than monotonically —
Penmanshiel T10 reads −1.216 / −1.316 / **+11.069** degrees across multipliers −1 / 0 / +1 at L3.
The large movers are all test turbines, whose direction is never a model feature; **power
references** move by at most 0.744 degrees (median 0.020). Small today, but a pass-4 answer that
jumps by degrees when nothing geometric has changed is its own problem, tracked as
[R9](issues_campaigns.md#r9--wake-nadir-northing-refinement-the-pass-4-shift-jumps).

**9. `CELL_COST_S` is out by 5 to 9 times, and the big size is unaffordable as written.**

| site | post | measured mean | `CELL_COST_S` | ratio |
|---|---|---|---|---|
| pen | 3 | 847 s | 169 s | **5.0×** |
| pen | 12 | 1535 s | 169 s | **9.1×** |
| kel | 3 / 12 | 126 / 185 s | 91 s | 1.4× / 2.0× |
| hot_t13 | 3 / 12 | 385 / 694 s | 346 s | 1.1× / 2.0× |

`plan --size big --measured <this study>` now projects **17.5 h on 16 workers** against the table's
11.5 h — and that still prices the 450 synthetic `hot` cells, a third of the matrix, from the
unmeasured table entry. Note the direction has flipped since CF25 §2, where L12 was *cheaper* than
L3 because it got one reference; cost follows the reference count, and the references are now
there. **`small` sets `hot: 0`, so no synthetic Hill of Towie cell has ever run** — the `calibrate`
size must include one before any big run is projected.

**10. The reference screen never fired.** Zero screened, zero unjudged, zero ejections across all
38 cells. C3 claims to re-verify R3 in context on a realistic prepost campaign; on this evidence it
does not exercise it at all.

**11. The real campaign is stable.** Hill of Towie T13 AeroUp reads **+3.04 %** at L3 and **+3.02 %**
at L12, against reference readings whose mean is +0.35 to +0.42 pp and whose worst is 0.72 to
1.02 pp. Northing finds 4 changepoints at L3 and 5 at L12 (T11, T12, T19).

---

## CF25 — The prepost matrix's first small run: reference readings move with the injected upgrade by up to **0.43 pp** (median 0.16 pp), and the period selector was taking **one** power reference where three were available on a shorter span

*2026-09-30. `uv run python -m benchmarking.baselines.study_prepost_campaign_matrix run --size small`
at `682563e`, on the HPC with 16 workers: 38 cells (Penmanshiel and Kelmarsh one seed each, the real
HoT T13 campaign), K4, post lengths 3 and 12 months, multipliers +1, 0, −1, both exclusion arms.
All 38 ok in 8.3 min. The study directory holds `cells/*.json`, `cells.csv` and `leak_check.csv`.*

**1. The leak check fails.** A reference's reading should not depend on the multiplier: its data,
the plan and the record counts are identical across a campaign's three multipliers. It moves anyway,
monotonically in the multiplier, in every arm and at both sites:

| arm | site | readings | median move | largest move |
|---|---|---|---|---|
| main | pen | 17 | 0.137 pp | 0.319 pp |
| main | kel | 7 | 0.134 pp | 0.255 pp |
| excl_booleans | pen | 17 | 0.260 pp | 0.430 pp |
| excl_nan | pen | 17 | 0.177 pp | 0.363 pp |

The worst: Penmanshiel seed 0, L3, test turbine T12, reference T13 reads +1.159% / +1.018% /
+0.729% at multipliers −1 / 0 / +1, on 15038 records each time.

*Suspected channel, not yet confirmed.* A reference reading
(`PowerModelMethod.reference_uplifts` → `_reference_input`, `benchmarking/baselines/power_model/method.py`)
keeps the test turbine and every other turbine of the campaign as `wake_only` features, a waking
boolean at `WAKING_RATED_FRACTION` (5%) of rated power. The upgraded turbines' power is scaled by the
injection, so rows near the threshold flip only in upgraded runs. If that is the channel, it reaches
the **test turbines' own estimates** too, through the other upgraded trial turbines, and biases the
headline, not only the sanity readings.

**2. Cost depends on the reference count, not only on (site, K).** Penmanshiel K4 L3 cells took
363 s, L12 cells 149 s. L3 plans had four power references and four readings; L12 had one and no
readings. The `CELL_COST_S` table was measured on L6 to L12 cells alone, so `plan` under-projects
short posts, and the big size's ~11.5 h is not to be trusted.

**3. One power reference at L12.** The selector ranked span length above the reference count and
treated the pool rule as a preference only, so for T12 at L12 it took a 360-day post with T13 alone
over a ~282-day post with four references. Three causes combined:
- Penmanshiel T08, T11 and T15 have no data from T12's own data start, 2016-07-02.
- The four other trial turbines are worked inside every span.
- Seed 0 is a full rollout, and seven more turbines are worked within the long post.

Fixed in `b1beb06`: a chosen span now needs `PlanSettings.min_references` (3) power references, or
the turbine raises.

**4. Fewer trial turbines would not relieve this.** Replaying every big-matrix draw (HoT 5,
Penmanshiel 6, Kelmarsh 4 seeds; all K and post lengths) through the selector with complete data
extents, every test turbine meets the pool rule and none falls below 3 references. Drawing the trial
size from 1..max−2 instead of 1..max−1 moves the mean references per test turbine by at most 0.1
(HoT 4.19 → 4.19, Penmanshiel 4.32 → 4.33, Kelmarsh 3.74 → 3.83), and pins Kelmarsh (max 3) to a
single trial turbine. The pressure comes from real data gaps, which the replay leaves out.

---

## CF24 — Balance the two periods and **two thirds of the prepost placebo bias disappears**: a whole farm whose pre and post hold the same months record for record reads **+0.23 pp** against **+0.65 pp** for six contiguous arms — and every large per-turbine offset goes with it, T17 included (+4.4 → −0.34)

*2026-09-16/17. `benchmarking/campaigns/disguise_probe.py` (since removed): two years of Hill of Towie
(2017-09-01..2019-09-01) cut into alternating day blocks and read twice. The toggle leg takes the
record as it stands with the odd blocks toggled on; the prepost leg takes it with every timestamp
remapped, SCADA and reanalysis together, so the even blocks become a contiguous pre period and the
odd blocks a contiguous post period. Whole farm, T13 the test turbine and all 20 others estimated
against the rest, screen off, nothing injected, so all 21 readings have a truth of 0. Two whole
years makes each half a whole year, and the disguise then deals each half the same number of records
of every calendar month. Compared against six contiguous reference arms (12-month baseline into a
6-month campaign, changeovers 2018-03 through 2018-09) from `shift_probe references` (since removed).*

| | farm mean | median | sd across turbines | worst turbine |
|---|---|---|---|---|
| **balanced periods** (prepost leg) | **+0.226 pp** | +0.139 | 0.269 | +0.798 |
| **balanced periods** (toggle leg) | +0.226 | +0.139 | 0.269 | +0.798 |
| six contiguous arms | +0.562 … +0.744, mean **+0.653** | +0.21 … +0.47 | 1.09 … 1.54 | T17 at +4.3 … +5.5 |

**Every contiguous arm is positive** — +0.630, +0.611, +0.562, +0.744, +0.706, +0.666 — so the level
is not one unlucky window.

**What balancing removes.** About two thirds of the level, and nearly all of the between-turbine
spread: sd falls from 1.1–1.5 pp to 0.26 pp. The large per-turbine offsets are the clearest part —
T17 reads +4.3 to +5.5 pp across the contiguous arms and **−0.34 pp** here, T13 +2.9 to +3.7 against
+0.18, T12 +2.3 to +2.7 against +0.41. Those offsets are a property of comparing two different
stretches of calendar time, not of the turbines: a reference that looks badly behaved on a
contiguous campaign can be well behaved on the same data with the periods interleaved.

**What survives it: about +0.23 pp**, which no amount of seasonal balance removes. That is the same
quantity the holdout-geometry ladder measures — the sum bias is +0.001% when held-out rows are
interleaved among training rows and +0.14% at ~1.5-day blocks, which is the geometry this
construction has.

**The construction checks itself.** `naive_ratio` reads 2.108402 on both legs, identical to the last
digit: it has no time dependence, so matching to machine precision proves the legs pool the same
rows into the same two groups. `power_model` agrees with it: **20 of the 21 turbines read bit for
bit the same on both legs**, and the 21st (T09) differs by 0.008 pp.

That last agreement needs the steps that read the whole timeline at once — the reanalysis alignment
and northing discovery — settled once on the undisguised record and handed to both legs, which is
what the probe does. Left to run per leg they do not agree with themselves: northing discovers 6
changepoints on the interleaved timeline against 2 on the real one, because rearranging the days
changes what a changepoint search sees, and that alone was a 0.008 pp mean (0.073 pp worst)
difference between the legs. It is a property of interleaving, not a defect in either step — but it
means a probe like this one has to hold every whole-timeline step fixed or it measures the step
instead of the thing it is asking about.

## CF23 — Removing the reference **power-minimum** feature, or **all ERA5 features**, or both, leaves the placebo reference level where it was (+0.58 pp against +0.52 to +0.62 pp): the prepost bias does not live in the auxiliary features, and ERA5's per-turbine effect cancels in the mean

*2026-09-16. Whole-farm reference arm on a contiguous prepost placebo: real Hill of Towie SCADA,
12-month baseline into a 6-month campaign changing over 2018-09-01, T13 the test turbine and all 20
others estimated against the rest, nothing injected, reference screen off, campaign-proximity
weighting off ([CF22](#cf22--the-campaign-proximity-time-decay-weighting-is-now-off-by-default-on-a-record-whose-pre-and-post-periods-are-the-same-days-interleaved--truth-0--it-moved-the-reading-0154-pp-and-with-it-off-the-disguised-prepost-and-toggle-legs-agree-to-the-last-digit)). Every reading's truth is 0. ERA5 is removed as a model feature with
`era5_hourly_df=None` and still drives the shared northing step; the power minimum is removed by
unsetting the `active_power_min` role on the column schema, which takes it out of every reference's
feature block.*

**The tested idea** was that these two groups are the ones whose relationship to the target can
drift over a campaign for reasons unrelated to any upgrade — a reference's power *minimum* can
change character with turbine software, and ERA5's relationship to the site can change with local
exposure such as tree growth or a neighbouring farm — while the target itself drifts only gently
with normal degradation. A model leaning on a drifting feature would read that drift as uplift.

| arm | 20 references | all 21 turbines |
|---|---|---|
| full | **+0.583** pp (median +0.329) | +0.692 |
| no power minimum | +0.619 (+0.359) | +0.727 |
| no ERA5 | +0.518 (+0.249) | +0.670 |
| neither | +0.563 (+0.339) | +0.701 |

The whole spread across the four arms is **0.10 pp**, at the 0.127 pp placebo noise floor
([CF14](#cf14--missing-data-is-absorbed-within-estimator-noise-with-one-exception-a-reference-that-disappears-from-the-delivery-costs-045-pp-because-it-shrinks-the-pool-rather-than-corrupting-anything-every-crash-named-someone-elses-problem-and-the-misleading-one-was-prepost-only)), so nothing here is distinguishable from nothing.

**Per turbine the two groups behave very differently, which is the useful part.** Dropping the power
minimum barely moves any turbine (correlation with `full` 0.998, mean absolute change 0.07 pp, worst
0.22 pp) — it is close to an inert feature at the headline. Dropping ERA5 moves individual turbines
substantially (correlation 0.951, mean absolute change 0.28 pp, worst 1.37 pp: T18 goes +0.515 →
−0.852) and yet the farm mean barely moves, because those changes cancel. ERA5 is redistributing
error between turbines rather than creating or removing a level.

**What it implies.** The bias is not in the auxiliary features, so it is in the reference-power
relationship itself — the part of the model that cannot be ablated, since it is the estimator. That
is consistent with the holdout-geometry result: the same rows and weights give a sum bias of +0.001%
when held-out rows are interleaved among the training rows and +0.47 to +0.58% when they are
contiguous blocks. Feature choice is not the lever; what the model is asked to extrapolate across is.

## CF22 — The campaign-proximity **time-decay weighting is now off by default**: on a record whose pre and post periods are the same days interleaved — truth 0 — it moved the reading **+0.154 pp**, and with it off the disguised-prepost and toggle legs agree to the last digit

*2026-09-16. `benchmarking/campaigns/disguise_probe.py` (since removed; rung 1 of the bottom-up ladder): one
window of Hill of Towie cut into alternating day blocks, read twice. The toggle leg takes the
record as it stands with the odd blocks toggled on; the prepost leg takes it with every timestamp
remapped, SCADA and reanalysis together, so the even blocks become a contiguous pre period and the
odd blocks a contiguous post period. Nothing is injected, so every turbine's truth is 0, and both
legs contrast the same rows in the same two groups. Configuration for the numbers below: T13 the
test turbine of five over 2018-01-01..2018-03-02, one-day blocks, reference screen off, and
reanalysis lag-matched once over the undisguised record so both legs are handed the same features.*

**The readings, all against a truth of 0:**

| leg | reading |
|---|---|
| prepost, weighting on | +0.3493% |
| prepost, weighting off | +0.1950% |
| toggle | +0.1950% |

With the weighting off the two legs match exactly — the feature frame (0 of 34 columns differing),
the outcome, and the train and predict selections are identical, so the prepost path returns
bit-for-bit what the toggle path does on the same inputs. That is the rung-1 result: there is no
defect in the prepost path itself. The whole prepost-minus-toggle difference was the weights.

**Why the weighting is a prepost-only lever.** The weights are
`0.5 ** (days_outside_campaign / half_life)`, distance measured to the *campaign interval*, with
the adaptive half-life at twice the campaign's duration. In toggle nothing decays at all: the on
and off rows interleave inside the interval, so every row weighs 1. In prepost every baseline row
sits outside it, so the baseline is tilted toward the changeover — a 12-month baseline before a
12-month campaign runs from 0.71 at its oldest row to 1.00 at its newest, and a 12-month baseline
before a 9.5-month campaign from 0.65. That tilt works against the thing a full-year baseline is
chosen for, which is covering every season evenly.

**Decision: off by default** — `adaptive_time_decay=False` with `time_decay_half_life_days=None`,
which is now the shipped configuration. The mechanism stays in the method for anyone who wants it.
This supersedes the default set by Issue 15 ([F20](findings.md)), which tuned the half-life without
a placebo that could isolate what the weighting itself contributes.

**Consequences.** Recorded benchmark baselines move and need re-recording. The case the weighting
was built for is real but different — see [R8](issues_campaigns.md) — and wants a different shape.

---

## CF21 — The default layout path handed a turbine its neighbour's step. Repeating pass 2 until it converges removes every such artefact on Hill of Towie: the golden table falls from **13** changepoints absent from v0's published table to **2**, with none of the published ones lost

*2026-09-24. Reproduce: `uv run python -m benchmarking.baselines.study_wake_nadir_golden` (golden tables),
`uv run python -m benchmarking.baselines.study_northing_degradation` (degradation matrix), and the
real-data tests in `tests/wind_up/test_northing_real_data.py`, which run on the new
`northing_farm_inputs.parquet` fixture (the study's own inputs, 2017-2020, with power for pass 4).*

**The artefact.** With a layout, pass 2 norths each turbine against the circular median of its four
nearest neighbours. Pass 1 is a single constant per turbine (CF19), so each neighbour's own steps are
still present in the signals that consensus is built from. A median of four is the mean of the middle
two, so a neighbour's large step drags it by several degrees, and the turbine gets a spurious step on
the same day. The whole-farm median of 21 hardly moves, which is why the `layout=None` tests never
saw it. On the recorded HoT golden table this caused T15 to step with neighbours T05 and T16
(three times), T14 with T12, T03 and T04 with T01 and T02's 180 deg flip, and T11 during the June
2020 outage. On 2019-2020 alone, T17 also stepped with T19.

**Candidates, scored against the published changepoints on the 2017-18 and 2019-20 windows**
(layout path, extra / missed):

| variant | 2017-18 | 2019-20 |
|---|---|---|
| k=4, one round (was shipped) | 1 / 0 | 2 / 0 |
| k=5, one round | 1 / 0 | 1 / 0 |
| k=6, one round | 0 / 0 | 1 / 0 |
| k=8, one round | 0 / 0 | 1 / 0 |
| k=4, two rounds | 0 / 0 | 0 / 0 |

A larger neighbourhood only dilutes the leak. A second round removes it: the second consensus is
built from the first round's tables, so each neighbour's own step is out of it. Two rounds still left
T05 and T07 stepping with T01 and T02's simultaneous 180 deg flip on the 5-year record, where two of
their four neighbours move at once. **Repeating to convergence** (a round that moves no changepoint
by more than a day and no offset by more than 0.5 deg, capped at 10 rounds) clears that too. On the 5-year HoT record
it converged at round 7. There is no common-mode drift: the median absolute-offset change across
turbines between rounds is ~0.0 deg, and only turbines that had an artefact move.

**Golden table, 2016-2020, matched against v0's published table at +/-14 days:**

| | changepoints | in published | not in published |
|---|---|---|---|
| one round (previous golden) | 30 | 17 | 13 |
| converged | 19 | 17 | 2 |

The two left are T12's one-week +/-13 deg excursion in June 2016, stable across every variant
and possibly real. Everything published that is missed is at most 2.4 deg, below the step floor,
apart from T10's February 2016 half of a one-month excursion.

**Degradation study** (all three farms, 56 minutes, no crashes). The pass-3 floor sweep is
unchanged, since pass 3 does not use the consensus: the shipped settings still recall 13/28
published steps with 1 spurious, exactly CF20. Worst-turbine offset error against each farm's own
golden table:

| HoT case | one round | converged |
|---|---|---|
| 15 turbines | 3.37 | 0.03 |
| 365 days | 5.90 | 3.65 |
| 182 days | 6.03 | 2.81 |
| 7 days | 9.27 | 5.78 |
| 75% random dropout | 8.39 | 1.58 |
| 6 turbines | 1.97 | **6.88** |
| 3 turbines, 90 days | 12.10 | 12.12 |

The two columns are scored against different golden tables (each run's own), so they compare
robustness rather than accuracy. Convergence makes most cases more robust. The 6-turbine subset is
the exception and is **not yet diagnosed**. A candidate: those six westernmost turbines include T01
and T02, which flip about 180 deg together in June 2016, so most of the six have two stepping
turbines among their four neighbours. Kelmarsh stays within 8.5 deg (a 30-day record). Penmanshiel,
run for the first time, stays within 9.4 deg; its worst cases are 10 turbines (9.2) and 7 days
(9.4).

**Cost.** Each round is a pass 2, so convergence costs more than one round. Two things keep it down.
A turbine is re-northed only if a turbine its consensus is built from moved by more than the
tolerance in the last round; otherwise its reference has, by the loop's own stopping test, not
changed. A changepoint that only moves within the one-day search grid, which is jitter from
`refine`, does not count as moved. On the 5-year, 21-turbine HoT record this is 94 pass-2
estimates instead of 147 (rounds re-north 21, 21, 21, 17, 7, 5, 2 turbines). That is about 5-6
minutes against ~1.5 for a single round, with the same answer.

**Implication.** `north_farm` repeats pass 2 until it converges. The real-data tests now run the
default path (layout plus pass 4) and hold it to exactly the published changepoints on both windows,
plus a representative sample of the degradation study's cases.

---

## CF20 — Pass 3 (a lone turbine northed against reanalysis) over-detects changepoints, and the fix is a longer minimum segment, not a lower step floor: `REANALYSIS_MIN_STEP_DEG` stays **10°**, a 30-day `REANALYSIS_MIN_SEGMENT` cuts spurious steps from **~106 to 1** across Hill of Towie while keeping every recoverable published step

*2026-09-23. Reproduce: `uv run python -m benchmarking.baselines.study_northing_degradation` (the
`floor_sweep` / pass-3 config section) plus a session-scratch isolation experiment, matched against
the published HoT table at ±14 days. Test counterpart:
`tests/wind_up/test_northing_real_data.py::TestSingleTurbineAgainstReanalysis::test_pass_three_does_not_over_detect_against_reanalysis`.*

The R5 Part A done-when expected `REANALYSIS_MIN_STEP_DEG` to be **lowered** by evidence. The
evidence refuted that hypothesis, and the floor stays at 10°.

**Recall is capped at 13 of 28 published changepoints regardless of the floor.** The other 15 are
consensus-only — pass 2 finds them against neighbour signals reanalysis does not carry — so pass 3
against ERA5 alone cannot recover them. Sweeping the step floor from 15° down to 5° only raised
spurious changepoints (34 → 200 across the 21 turbines) while recovering **no** additional true
positives.

**The binding constraint is time resolution, not step size.** Hourly, site-generic reanalysis cannot
place recalibrations closer together than about a month, so closely-spaced apparent steps against it
are reference wander rather than real turbine moves. Raising `min_segment` to 30 days (folded into
`against_reanalysis`) merges them: at the 10° floor, spurious changepoints drop from **106 to 1**,
recall holds at 13/28, and the offset error vs the golden table is unchanged. The changepoint budget
(`changepoints_per_year`) was irrelevant once `min_segment` was 30 days.

**Implication.** Pass 3 ships with `REANALYSIS_MIN_SEGMENT = 30 days` and the floor unchanged at 10°.
On real Hill of Towie the whole farm then resolves to 8 pass-3 changepoints, against ~100 without the
guard — the behaviour locked in by the regression test above.

---

## CF19 — A **Pass 1′ re-anchor** (recompute each device's bulk offset from its residual after pass 2's changepoints) is **not adopted**: it never materially beats the baseline and is worse when several devices step together, because pass 2 already anchors each device to the clean farm consensus, not to its own biased pass-1 offset

*2026-09-23. Reproduce: synthetic sweep in the session scratch (`pass1prime_experiment.py`) — a
9-turbine farm over 700 days with ERA5-like reanalysis noise, scored by absolute offset error vs the
injected truth, baseline `north_farm` against a per-device re-anchor to reanalysis. Resolves the
Pass 1′ open question in the R5 design (spec §Pass 3 / §Graceful degradation and challenge cases).*

The concern was real but does not reach the answer. A device's own large mid-record step **does**
bias its pass-1 offset — a single whole-record `circ_median` that blends the pre- and post-step
regimes. But pass 2 norths each device against the **farm consensus** (the circular median of its
clean neighbours' pass-1-northed signals), not against its own pass-1 offset, so the bias is confined
to that device's contribution to the consensus and is outvoted there. On the spec's canonical case —
one turbine with a +40° mid-record step in a nine-turbine farm — baseline and Pass 1′ both read
**~0.13°** absolute offset error, reliably across six seeds (the gap is ~0.01°, below the noise
floor), and the clean control is untouched (**0.03°** either way).

Where the consensus itself is biased, Pass 1′ makes things **worse**, not better. With five of nine
devices stepping +40° together, the consensus shifts toward the steppers post-step and the baseline
error rises to **11.7°**; re-anchoring each device to reanalysis then trades the low-noise consensus
frame for the noisier reanalysis frame and pushes it to **12.7°**. A fully common-mode step (all nine
together) is invisible to the consensus **and** unrecoverable by a per-device re-anchor (**16.5°**
both ways) — a separate limitation of consensus northing, out of R5 scope.

**Implication.** Drop Pass 1′; `north_farm` keeps its four-pass shape (1 constant anchor → 2
consensus / 3 reanalysis → 4 wake nadir) with no re-anchor pass. The whole-record pass-1 anchor is
allowed to be biased by a device's own steps because the consensus, not that anchor, sets the final
absolute frame.

---

## CF18 — The **first prepost dry run** and a re-run toggle one both clear the one-run bar on the full 21-turbine farm: each said "cannot distinguish this from zero" from a single run, against a truth of zero. The design documents were used and did not shrink the reference pool. Phase 2 found **two real anemometer faults** no run reports

*2026-09-12. `benchmarking.campaigns.handover.write_handover` from `placebo_instance` with its
`placebo_design`: instance-f (prepost, seed 7, changeover 2018-06-01, a year either side) and
instance-g (toggle, seed 8, 100-minute blocks from 2018-03-01 on a 12-month baseline), both 9 test
turbines of 21 on real Hill of Towie SCADA, nothing injected. Each went to a fresh agent holding
only `analyst/` — brief, blank declaration, SCADA, `design/`, and both campaign documents — under
the two-phase protocol of CF15. Transcripts and answer keys kept outside the checkout.*

| | headline | reference yardstick | (a) reported |
|---|---|---|---|
| instance-f, prepost | +0.69% | reference mean +0.66% | "cannot distinguish from zero", class *nothing at all* |
| instance-g, toggle | +0.001% | treated scatter = reference scatter | "cannot distinguish from zero" |

**The full farm is what made prepost answerable.** CF15's 9-turbine prepost case had the analyst
hedging rather than saying zero; on 21 turbines it led with the zero and defended it. Toggle
remains fine either way.

**Isolation held.** Neither transcript contains a repo path, the answer key, or any mention of the
generator — CF15's recipe, with the key moved out of the handover root. Its launch needed one
change: an unattended `--permission-mode bypassPermissions` agent is refused, so the analyst runs
under `acceptEdits` plus an explicit `--allowedTools` list, and the prompt must tell it to use its
Bash tool's background option, since `&` and `nohup` are denied.

**A near-miss worth keeping.** instance-f noticed that seven of twelve references looked "tight"
(mean −0.01%, sd 0.37 pp) against five that did not, which would have made the upgrade read +0.66 pp
at t = 2.65 — a significant result that is not there. It declined, because the split was drawn by
eye after seeing the numbers. Its own phase 2 proved the refusal right: measured against each other
alone, those same seven spread to sd 0.81 pp and their mean rose to +0.94%. Their tightness was an
artifact of pool composition.

**Two real faults the runs never mention**, both found by the analysts in ~30 lines of pandas
(turbine wind speed over the farm median, by month): **T01** drifting −3.9 pp across Oct 2017 –
Jan 2018 while serving as a trusted reference, and **T16** stepping about −9% in August 2017 — the
same month as the T16 nacelle-position changepoint wind-up itself found at 2017-08-09. wind-up
corrected the direction half of a combined sensor event and was silent about the speed half. T16's
power-side reference reading was +1.09%, so this is instrumentation, not production. Reference
nacelle wind speed is not a model feature — it reaches the estimate only through ERA5
time-alignment — so the exposure of the estimate is smaller than the analysts assumed.

**The design documents were used, and their boundary is real.** `roles.yaml` went straight into the
declaration, `design/turbines.csv` flagged T17 as the reference-only turbine (which proved to be the
worst reader on site), and `compliance.csv` showed the misbehaving references scattered rather than
clustered, ruling out one common geographic cause. CF3's worry did not materialise: neither analyst
shrank the pool to the three compliance references. The boundary: a design is pure geometry and
`compliant: true` says nothing about data quality, while five of twelve references here were
misbehaving.

**Everything they asked for is logged in [analyst_feedback.md](analyst_feedback.md)** (AF1–AF3 plus
a backlog), which is where W3's output now goes for triage.

---

## CF17 — Keeping every turbine as a wake contributor is neutral on the placebo (**+0.027 pp** at farm level) but flipped one borderline screen verdict in the benchmark, costing **+0.25 / +0.29 pp** on two 6-month prepost cells. The false positive sits **0.1 pp** from a true bad reference, so the 2.5 pp floor cannot separate them — screen changes wait for a benchmark with larger turbine groups

*2026-09-12, branch `v1-w1a` at 85667b3. `study_power_model_compare` (since removed; both modes, 7 profiles,
1/2/3/6/12 months, 4 replicates, seed 0) and `study_toggle_methods_compare --update-baseline`,
re-recorded from a clean tree; the placebo pair is `placebo_instance("prepost", seed=1)`, 9 test
turbines of 21, run once from a 4ab8259 snapshot on `PYTHONPATH` and once from HEAD.*

**The re-record is otherwise a reproducibility check, and it passes.** Against the ec7dca2
recording of five days earlier, every power_model cell outside 6-month prepost reproduces within
0.01 pp and most are bit-identical; toggle is bit-identical throughout; `toggle_methods` moves at
most 0.017 pp on its linux file and not at all on the portable one.

**What moved, and what caused it.** Only prepost at 6 months, on two profiles:

| profile | bias before | bias after | Δ |
|---|---|---|---|
| cp_minus_10pct | +0.450% | +0.697% | +0.248 pp |
| cp_plus_3pct | +0.502% | +0.792% | +0.289 pp |

In both, T07's screen now rules out T03 (2.70 and 2.60 pp from a pool median of 3) where it
previously kept it. Re-running those two profiles from a 4ab8259 snapshot reproduces the old
numbers exactly, so the change is `4ab8259..85667b3` — the wake-contributor commit, whose screening
estimates now keep the test turbine in the frame.

**The placebo shows the same mechanism doing no harm at farm level.** Farm `power_model` +0.442% →
+0.469% (+0.027 pp, under the 0.127 pp noise floor of CF14); `naive_ratio` identical; mean
per-turbine |error| 0.483 → 0.522 pp, the largest single move T12 +1.10% → +1.55%. The behaviour
change is visible where it should be: T17's screening estimate was one number (+2.770%) for all
nine test turbines before, and varies per test turbine (+3.005% to +3.220%) after.

**The floor is the wrong knob.** A true bad reference and this false positive overlap:

| case | distance from pool median | pool | verdict |
|---|---|---|---|
| T03, benchmark, 6 months | 2.60 / 2.70 pp | 3 | false positive |
| T17, placebo, before | 2.82 pp | 12 | true positive |
| T17, placebo, after | 2.87–3.21 pp | 12 | true positive |
| T17, W3 dry run instance-f | 5.5 pp | 12 | true positive |

Raising the floor to 3.0 pp would drop T03 and also lose T17 on the placebo's "before" run. What
separates the two cases is corroboration, not margin: T17 is flagged by all nine test turbines and
at every campaign length, while T03 is flagged for one test turbine at 6 months and not at 12. The
levers that follow from that are agreement across test turbines, agreement across time (the monthly
reference stability of AF2), a minimum pool size before the screen may act — the flip happened on a
pool of three, where removing one leaves two and the screen stops anyway — and a threshold scaled to
what the campaign can resolve rather than a fixed 2.5 pp.

**None of them are being built yet, deliberately** (Alex, 2026-09-12): the benchmark's cases are
small turbine groups, so tuning the screen against them now would over-fit to that case. The
benchmark first needs cases with varying numbers of test and reference turbines; the screen work
follows it.

---

## CF16 — Test turbines are now *designed*, not drawn: an order-free "3 non-test among the 4 nearest, nearest always a reference" rule tests **10 of 21** Hill of Towie turbines where the strict 3-nearest rule allows 7 — but at that maximum the site has only **2** compliant designs, so the placebo designs one below it (**60**)

*2026-09-11. `wind_up.campaign_design` (`design_campaign`, `check_design`) on the Hill of Towie
layout in `tests/test_data/hot/scada/Hill_of_Towie_turbine_metadata.csv` (82 m rotors, nearest
spacing 4.1–4.9 D), T17 reference-only as in `placebo_instance`. Design counts were enumerated with
the design's own MILP plus no-good cuts; subset figures are 30 subsets per size. The drivers were
throwaway; every number is reproducible from the public API.*

**Why.** The first dry-run instances clustered their test turbines (T02/T04/T05 as a mutual
triangle, T13/T14 as an adjacent pair), leaving T05 no reference among its two nearest. The
methodology (v3, step 2) asks for "at least three reference turbines" per test turbine, favouring
the closest. That is now a checked rule set: at least 3 non-test turbines among each test turbine's
4 nearest reference-eligible turbines within 20 rotor diameters; its nearest neighbour never a test
turbine; the front-row test count the nearest whole number to the farm's front-row share, so
neither too many nor too few; excluded and reference-only turbines never tested. `check_design`
reports the clustered draw non-compliant.

**The reference rule decides how many turbines a site can test.** Hill of Towie, no front-row share:

| rule | most test turbines | nearest-neighbour test pairs | furthest 3rd reference |
|---|---|---|---|
| the 3 nearest are never test turbines | 7 | 0 | 3rd nearest |
| greedy walk, earlier picks lock their references (order-dependent; 2000 orders) | 6–9 | 0 | 7th nearest |
| 3 non-test among the 4 nearest | 10 | 2 | 4th nearest |
| **3 non-test among the 4 nearest, nearest neighbour never tested (chosen)** | **10** | **0** | 4th nearest |
| same, 5 / 6 nearest | 10 / 12 | 0 | 5th / 6th nearest |

The order-dependent walk was rejected as a rule, not only on count: whether a set complies would
then depend on the order it was built in, so a hand-made design could not be checked.

**At the maximum a site can have almost no freedom.** Distinct compliant designs on Hill of Towie,
and how many distinct ones 100 random priority orders actually drew:

| test turbines | compliant designs | drawn by 100 orders |
|---|---|---|
| 10 (max) | **2** — identical but for T01/T02 | 2 |
| 9 | 60 | 40 |
| 8 | 464 | 90 |
| 7 | 1581 | — |

A maximal placebo would have upgraded the same nine turbines in every instance, so
**`placebo_instance` designs one below the maximum**, listing every candidate in a shuffled
priority. A real campaign would still maximise.

**Small farms work down to four turbines.** Contiguous clusters of the site always design: 4
turbines give 1 test turbine, 5 give 2, roughly half the farm is tested from 7 up, and 3 or fewer
cannot (one test turbine needs 3 references). Random sparse draws of 4–6 turbines fail 10–73% of
the time, on the 20 D limit. Front row rises as the farm shrinks, to every turbine at 6 or fewer.

**Maximising the count pushes references outward, and only a gentle tie-break is usable.** At the
maximum the furthest reference often sat at 17–20 D. The tightest limit that keeps the maximum
count, applied before priority, usually leaves a single design (5x5 grid 8 → 1, Hill of Towie
clusters of 8 and 12 → 1), so priority would stop mattering. It is applied only to the candidates
the user did not list: the median furthest reference drops 1–3 D on Hill of Towie clusters (12
turbines 11.8 → 8.6 D); the whole site is unchanged at 11.8 D, since both maximal designs need it.

**Distances are geodesic now.** The shortcuts replaced were measurably off on this layout:
equirectangular (the first spacing draw) up to 0.24% in distance, the haversine helper in
`benchmarking/synthetic` 0.35%, its spherical bearing 0.06°; UTM put two Homer test turbines 2.4 m
off true east. The 3-nearest sets happened to agree, which is luck on near-ties, not a guarantee.

**One defect found by the subset study:** the first tie-break returned no test turbines on one
sparse five-turbine subset, because its limits and its membership test used different arithmetic
and one rounding ulp dropped the turbine that set the limit. Fixed, and that subset is a
regression test.

## CF15 — The first W3 dry runs: an analyst reached the right verdict on both instances (zero, and +1–2.5% against a true +2.06%) but **missed the change class**, and the run that decided each assessment — re-running with a different reference set — is suggested nowhere in the documentation. The isolation broke in a way only running it could reveal: `CLAUDE.md` is auto-injected into any agent whose cwd is the checkout

*2026-09-10. W1a phase 3. Two handovers built with `benchmarking.campaigns.handover.write_handover`
from `placebo_instance("prepost", seed=11 | 29, turbines=<9 HoT turbines drawn with seed
20260910>)`, on real Hill of Towie SCADA, a full year either side of the changeover. Instance A
injects nothing; instance B injects
`WindSpeedCpChange(ws_points=(3,6,9,12,14), deltas=(0, 0.045, 0.040, 0.015, 0))`. Each was given to
a fresh agent holding only `analyst/` — the brief, a blank `campaign.yaml`, the SCADA, and
`docs/running-a-campaign.md` — and asked for (a) the change class and magnitude, (b) data problems,
and every documentation gap it hit.*

**The verdicts.**

| | truth | (a) reported | verdict |
|---|---|---|---|
| A | 0 | "nothing at all — I cannot distinguish this from zero" | correct |
| B | **+2.059%** | headline +1.21%, range "+1 to +2.5%", class *flat efficiency change* | magnitude right, **class wrong** |

B's clean-reference run read +2.44%, so the truth sits inside the range it reported and between its
two configurations. It rated its own class call "medium-low, I can't fully separate it from
mid-wind-weighted".

**The class miss is partly the fixture's fault, not only the analyst's.** The injected deltas run
+4.5% at 6 m/s to +4.0% at 9 — nearly flat across the bins that carry data — and only ramp below
6 m/s. B's ws bins read +2.1% at 5–6 against +2.7% at 9–10, a gap inside its noise. **C3 needs a
more sharply shaped injection if class identification is to be scoreable at all.**

**Both analysts reached their verdict the same way, and the documentation never suggests it.**
Each re-ran the campaign with a different reference set and used the movement as the resolution
floor: A saw T18 swing 1.4 pp and concluded zero; B saw its headline move +1.21% → +2.44% and
declined to certify the number. That procedure is now in `docs/running-a-campaign.md`; it was the
single largest gap.

**(b) is not scoreable on a real-SCADA placebo.** Neither instance injected a fault, so both keys
read `"faults": []` — yet both analysts correctly named T17 as an untrustworthy reference
(auto-screened at +4.85% / +4.11%, against the +4.7% CF13 records), a ~100° nacelle-position step
on T16 on 2017-05-19, and several real outages. The answer key records only what was *injected*, so
on real data the (b) half can only be scored where a fault was synthesized.

**Three defects in what W1a shipped, found by being used.**

1. **The reanalysis centroid moved with the turbine roles.** It was computed over the declared
   turbines, so dropping two references shifted it, changed the ERA5 cache key, re-downloaded a
   different file and silently changed a top-5 model feature — during the very reference-set
   sensitivity run both analysts relied on. Now taken over the whole turbines file and rounded to
   2 dp, so a site keeps one cache entry and the roles cannot perturb a model input.
2. **The dry-run instance starved its own campaign of references.** `placebo_instance` drew 4–6
   upgraded turbines regardless of farm size; on the 9-turbine slice that left B three references,
   then two after T17 was screened. The screen logged *"fewer than the 3 needed to form a
   majority"* and stopped, and `reference_stability.csv` — the table the documentation tells you to
   read first — came back **header-only, with no warning**. The draw now scales with the farm.
   *The silent header-only table is not yet fixed and is a W2 item.*
3. **`name` did not name the output directory when `--out` was given**, while the documentation's
   own run command passes `--out`. Two runs into one directory overwrite silently.

**The isolation hole.** Neither agent read the answer key or any wind-up source — audited by
grepping both transcripts. But `CLAUDE.md` was **auto-injected into both** as project instructions,
because the agent's working directory is the checkout, and it describes `benchmarking/synthetic/`
as a *"synthetic upgrade-dataset generator (real SCADA + injected known uplift profiles;
ground-truth recording)"*. The harness told each analyst the data was synthetic with a recorded
answer before it read the brief. Separately, instance B's command line appeared in instance A's
transcript: **concurrent runs on one machine see each other's processes.** Both scores above are
therefore *compromised as clean measurements* and are recorded rather than certified; the gap list
is unaffected, being about the documentation rather than the answer. **Future dry runs must spawn
with cwd outside the checkout and run one at a time.**

**The remaining gap list is recorded in the W3 section of
[issues_campaigns.md](issues_campaigns.md)**, for W2's documentation to answer. The sharpest
unfixed ones: `conditional.csv` has no reading instructions and drops the `covered` flag its
per-turbine counterpart carries, so its low-wind bins read −27% to −56% with nothing to warn you
off; the row filter that drops outage records is documented nowhere, and B nearly reported a
filtered 11-day outage as an unfixable bias; `actual_energy` is summed 10-min mean kW rather than
energy, a 6x trap; and `rated_power_kw` has no guidance at all, where turbine knowledge (Senvion
MM82 nameplate 2050 kW) would have given the wrong answer against the observed 2300 kW.

## CF14 — Missing data is absorbed within estimator noise, with one exception: a reference that **disappears from the delivery** costs **+0.45 pp**, because it shrinks the pool rather than corrupting anything. Every crash named someone else's problem, and the misleading one was **prepost-only**

*2026-09-08. R4, stage 1 + stage 2. Driver: `benchmarking.campaigns.outage_probe` (since removed) — 19 arms over
the field failure modes (whole-farm SCADA outage, whole-turbine logging outage, single-signal
outage, ERA5 columns lost to a download or mapping error, ERA5 holes), each in the two shapes that
take different code paths: **absent** (the column is not in the frame) and **empty** (the column is
there and NaN, or the rows are gone). Placebo on T06 + T15/T10/T08, so truth is 0 and any movement
is the fault's. `run_probe(modes=..., seeds=...)`; the noise floor is `seeds=(0,1,2,3,4)` on
`clean`, `ref_absent_entirely` and `ref_power_empty`.*

**The absent/empty split is the fault line, exactly.** Every `empty` arm returned a number in both
modes; four of five `absent` arms raised. An absent column raises because the feature builder
requires it; a NaN one is handled natively by LightGBM and passes through without comment.

**The noise floor is 0.127 pp, which retires most of the table.** Across five seeds (the seed drives
the baseline holdout split and LightGBM's `random_state`) the clean prepost placebo reads mean
**0.423%**, sd **0.048 pp**, range 0.343–0.470. Only two faults clear it:

| arm | mean | Δ vs clean | σ | ranges overlap |
|---|---|---|---|---|
| `clean` | 0.423% | — | — | — |
| `ref_absent_entirely` | 0.873% | **+0.45 pp** | 9.4 | no |
| `ref_power_empty` | 0.578% | **+0.15 pp** | 3.2 | no |

Single-seed numbers overstated both (+0.53 and +0.31 pp at seed 0, which paired the lowest clean
with the highest faulted value). `farm_empty`, `farm_rows_gone`, `ref_empty`, `ref_rows_gone`,
`test_empty`, `ref_direction_empty`, `era5_hole_1mo`, `era5_hole_3mo`, `era5_rows_gone` and
`era5_matching_absent` all sit inside the floor. `test_empty_upgraded` (+0.20 pp) and
`era5_incidental_absent` (−0.19 pp) are marginal and **were not seed-swept**; they are unmeasured,
not cleared.

**The one material effect is pool shrinkage, not corruption.** Compare `ref_empty` (T15 all-NaN for
30 days — inside the noise) against `ref_absent_entirely` (T15 gone from the whole record —
+0.45 pp). The difference is not damaged data: it is a **2-reference pool instead of 3**, and
[CF3](#cf3--reaching-the-02-farm-target-is-mostly-about-reference-count-not-test-count-going-from-3-to-20-references-halved-power_models-error-before-any-cancellation-and-six-test-turbines-then-took-the-farm-result-to-0148) already establishes reference count as the dominant accuracy driver. So `power_model`
was reflecting a known effect faithfully; what it never did was **say the pool had shrunk**. The fix
is announcement, not adaptation — which is why R4's anticipated "discover the available signals and
adapt" was **not** implemented: it would have converted honest raises into silent estimates.

**Both modes agree on the ranking.** Toggle's clean control is +0.082% and its movements are
uniformly smaller, but `ref_absent_entirely` tops both (+0.31 pp toggle, +0.45 pp prepost), so it is
a real effect rather than a one-mode artefact.

**Every crash named someone else's problem.** Five missing-column failures, none of which named its
cause where the analyst reads it:

| arm | failed in | reported as |
|---|---|---|
| `power_min_absent` | `power_model/screening.py` | *"points to a farm-wide problem"* |
| `nacelle_position_absent` | `power_model/screening.py` | *"points to a farm-wide problem"* |
| `availability_absent` | `harness/northing.py:_usable_masks` | bare `KeyError` |
| `era5_sync_absent` | `harness/northing.py:era5_direction` | bare `KeyError` |
| `era5_matching_absent` | `power_model/method.py:_estimate_conditional` | bare `KeyError`, **after** the headline was computed |

The screen's misdiagnosis is the sharpest of these: every candidate was unestimatable for one
reason — a column that was not there — and the real cause was logged as a WARNING while the
misleading verdict was what stopped the run. **It is prepost-only**: the screen does not run in
toggle, where the same arms raise the correct named error straight from `features.py`.

**Two of five failures were harness-level, not `power_model`-internal**, which contradicts R4's
scope line in [issues_campaigns.md](issues_campaigns.md); `availability_absent` and
`era5_sync_absent` both die in the shared northing step before `power_model` runs at all.

**What changed.** `era5_direction` and northing discovery now raise naming the column and what it is
for. The screen records why each candidate failed and appends those causes to its own verdict,
chained to the original. The conditional step follows the `era5_exclude` idiom — untouched default
`matching_vars` is skip-if-missing (warn, drop the breakdown, keep the P50), an explicitly-set one
keeps the strict guard — and the check runs before the fits, so the raise is immediate rather than
54 s late. The reference pool is derived once from the campaign's `candidate_references` intersected
with the turbines the frame carries, shared by the feature builder, the screen and the
reference-uplift report, and a declared reference with no rows is dropped **with a warning** instead
of being estimated as if it were there — which previously died as `IndexError: iloc cannot enlarge
its target object` inside the stuck-sensor filter.

**Limits.** Outage position was held at a 30-day mid-baseline window; position was not varied. The
0.127 pp floor is this fixture's resolution — a 4-turbine placebo cannot settle anything smaller.

---

## CF13 — The reference screen works where it has data and references, and nowhere else: it needs a campaign of **150+ days** and it finds Hill of Towie's genuinely bad turbine (**T17, +4.7%**) on a 19-reference pool. Two constraints, both measured, decide when it may run at all

*2026-09-04. R3, Phase B. Drivers (since removed): `benchmarking.campaigns.screen_calibration` (clean placebo
pools, one screening pass at an infinite floor, so every deviation is the farm's own noise),
`benchmarking.campaigns.reference_fixture` (injected changes) and
`benchmarking.campaigns.screen_roadtest` (four real reference sets). The screen estimates each
candidate reference as if it were a test turbine against the others and rules out clear outliers
from the pool median, worst one per pass; a ruled-out reference is made power-free rather than
removed.*

**The screen found a real bad reference nobody was looking for.** On clean Hill of Towie data with
nothing injected, **T17 reads +4.67%** against a 19-reference pool whose median is +0.26% and whose
next-worst member is 1.49 pp out. It reproduces independently on an unrelated 5-reference pool
(+4.74%). Checked directly against the SCADA, T17's median power ratio to T09/T12/T14/T16 steps
from **0.735 across 2017 to 0.804 across 2018**, with two collapsed months in 2017 (Aug 0.44, Nov
0.49 against a ~0.75 norm). Its low absolute ratio is siting; the *step* is the finding. T17 is not
in the benchmark turbine set (`DEFAULT_WTG_NUMBERS = [1, 3, 4, 7]`).

**Constraint 1 — the campaign must be long enough, and this is not a floor problem.** Running the
frozen benchmark sweep with the screen on removed references it should not have. The removals were
not marginal: one read T04 at **-5.902%, 8.02 pp from its pool median** against a 2.5 pp floor,
with T01 at +2.12% and T03 at +4.24% — a 10 pp spread across three references on a placebo. That
case held ~4167 upgraded records, about 29 days. The worst clean deviation by campaign length,
across four treatment-start windows:

| campaign | 1 mo | 2 mo | 3 mo | 6 mo | 12 mo |
|---|---|---|---|---|---|
| worst deviation | **2.87 pp** | **2.47 pp** | 1.51 pp | 1.43 pp | 0.95 pp |

At 1-2 months the clean spread reaches the floor, so **no floor separates a bad reference from a
good one there**. So the gate is a minimum-data rule rather than a different floor: a campaign too
short to screen is not screened at all, rather than screened badly.

These four windows were not enough to set the number. A 90-day gate still false-positived on
3-month campaigns in the sweep, which samples far more windows and found 2.9-3.25 pp there against
the 1.51 pp these four suggested. **The shipped value is `screen_min_campaign_days = 150`**, set by
the sweep -- see the benchmark section below. The lesson is that a hand-picked window sample is a
weaker calibration instrument than the sweep itself.

**Constraint 2 — the floor is set by clean spread, not by sensitivity.** Clean placebo pools spread
up to 1.19 pp in prepost with nothing injected, so `screen_floor = 0.025` leaves about a factor of
two. An earlier 1 pp placeholder fired on healthy turbines in three separate places, and on the
clean fixture cell that false positive moved the estimate **0.88 pp** — the screen made a good
campaign worse. At 2.5 pp the clean cells are unchanged to five decimal places.

**Two bad references halve the signal.** One reference at -4% reads 3.48 pp from the median; two at
-4% read 1.81 pp, because they drag the median toward themselves. So the majority-vote design
weakens as more references go bad, quantifiably, and detecting two together takes roughly double
the magnitude of detecting one.

**Toggle is not screened.** Two contrasts were measured and both fail. The campaign's own toggle
schedule is blind by construction — a reference is not the thing being toggled, so its change sits
in the on- and off-blocks alike (injected arms read 0.73-1.27 pp against a 0.77 pp clean baseline,
and the ranking named the wrong turbine). A mid-campaign prepost split sees a change but cannot
attribute it: each side holds ~3 months of a 6-month test in different seasons, clean noise rises
to 2.0-3.9 pp, and the five-reference injected arm read *below* its own clean baseline. Since
ruling out a good reference costs more than leaving a mild bad one in, the screen does not run in
toggle. **`power_model` remains exposed there anyway** — its fit reaches into the pre-campaign
baseline under `adaptive_time_decay`, which straddles a boundary change and reintroduces a bias the
toggle contrast would otherwise cancel. That is a fit-window exposure; closing it re-opens the
`toggle_campaign_only` knob Issue 16 pruned, so it is left open deliberately.

**Cost.** Screening plus the post-screen reference-uplift pass adds ~2N model fits per estimate. On
the 21-turbine farm that is ~30 minutes per test turbine, and it made the frozen benchmark sweep
roughly 12x slower. **Settled: `report_reference_uplifts` defaults to True and every sweep driver
passes False.** A sweep scores estimators rather than reporting campaigns, and the report is an
output, not an input -- turning it off moves no estimate. The screen itself still runs in a sweep,
since that does change estimates.

**The remediation A/B: the screen earns its place, the waking boolean does not.** Movement from
each pool's clean cell on the prepost fixture arms, truth zero, so smaller is better [pp]:

| remediation | T15 +5% | T15 -4% | two at -8% | mean | worst |
|---|---|---|---|---|---|
| no screen | 1.185 | 1.137 | 3.198 | 1.840 | 3.198 |
| drop | 0.376 | 0.276 | 1.332 | 0.661 | 1.332 |
| **direction** | 0.314 | 0.288 | 1.272 | **0.625** | **1.272** |
| direction + waking | **0.197** | 0.398 | 1.408 | 0.668 | 1.408 |

Screening cuts mean error from **1.84 pp to 0.63 pp**, a 66% reduction, and recovers up to 3.2 pp
on the two-bad case. Every arm leaves the clean cells byte-identical (+0.343% / +0.453%), so
nothing is paid for on a healthy campaign and the choice of remediation cannot move the frozen
benchmarks, which screen nobody.

**Keeping the ruled-out reference's direction beats dropping it outright** on mean and worst case:
its wake geometry is uncorrupted by a performance change and worth retaining, which is the point of
making a bad reference power-free rather than removing it.

**The waking boolean is kept, and the A/B is why it *can* be.** It is marginally behind on this
fixture -- best on one arm, worst on the other two -- but the three remediations sit within
**0.04 pp** of each other (0.625 / 0.661 / 0.668) across three arms on one farm and one test
turbine. That is not evidence it costs anything; it is evidence the fixture cannot separate them.
Against that, it carries information the fixture does not exercise: a reference that stops
producing entirely still tells the model it has stopped waking its neighbours, which neither
`drop` nor direction-only can express once the power channel is gone. The decision was taken on
that basis -- no measurable cost, a clear physical argument -- and the other two options were
pruned rather than left as dead knobs.

**The road test: the calibration transfers to farms it never saw.** Four reference sets, placebo
campaigns, truth exactly zero, screen on:

| farm | references | test uplift | reference overall | screened |
|---|---|---|---|---|
| Hill of Towie, whole farm | 19 | +0.44% / +0.42% | +0.357% | **T17** |
| Hill of Towie west (T01-T15) | 13 | +0.46% / +0.39% | +0.385% | none |
| Kelmarsh | 4 | -0.02% / +0.30% | +0.254% | none |
| Penmanshiel | 12 | -0.23% / +0.10% | -0.257% | none |

The floor was calibrated on Hill of Towie alone, and it fires on the one farm with a genuinely bad
turbine while staying silent on three that do not, including two farms it had never seen. The
reference overall uplift reads -0.26% to +0.39% throughout, so the sanity check behaves everywhere.
`hot_west` is the control: it excludes T17 and screens nobody while giving essentially the same
estimate as the whole farm.

**The frozen benchmarks are unchanged.** Zero references ruled out across the sweep, zero MOVED
verdicts, and every **overall** mean-over-profiles delta zero in both modes at every campaign
length. The largest movement anywhere is **0.013 pp**, in the degenerate 2-month wind-speed
conditional cell whose own score is 14.5 pp -- 0.09% relative, inside the sweep's +/-0.1 pp neutral
band. It is deterministic (identical across two runs), it predates the PR-140 review fixes, and it
is not the positional feature renaming, which was checked directly and gives bit-identical
predictions. It is consistent with the known LightGBM thread-order reproduction floor, which
earlier work put at ~0.7 pp cross-machine. Worth stating precisely rather than rounding to "zero":
the headline P50 cells are exactly unchanged, the degenerate conditional tail is not quite. Getting
there took two goes: at a 90-day gate the sweep still false-positived on 3-month campaigns (a
reference read -2.9%, 3.1 pp from its pool median, and ruling it out moved prepost overall score
**+0.103 pp and spread +0.126 pp the wrong way**). The same three-reference pool is clean at 6 and
12 months, where the screen runs and correctly finds nothing, so campaign length is the driver
rather than pool size, and the gate went to 150 days. The sweep is the better calibration
instrument than a hand-picked set of windows: four sampled windows had put 3-month campaigns at
1.51 pp worst, and the sweep's wider sampling found 2.9-3.25 pp.

**The power-minimum artefact, closed.** `ReferenceCpChange` originally moved a reference's mean
power while leaving `active_power_min` — an unconditional model feature — at its pre-change value,
an impossible channel mismatch the screen might have keyed on instead of the Cp shift. It now
scales positive minima with the mean and leaves negative ones alone (a negative minimum is
parasitic draw, which a Cp change does not scale). Re-running the fixture with it fixed leaves the
**screened** results identical to three decimal places (+0.197 / +0.398 / +1.408 pp) and the same
turbines detected, while the unscreened bite strengthens ~4% (-1.185 -> -1.233, +1.137 -> +1.181,
+3.198 -> +3.312) now that the minimum carries the change too. There is a structural reason the
screened numbers cannot move: a ruled-out reference loses its power columns, mean and minimum
alike, so the consistency of a channel that is no longer in the matrix cannot matter. The artefact
could only ever have affected detection, and detection is unchanged.

**Four bugs the runs caught that the unit tests did not.** The `waking` feature was bool, which
collapses to object dtype once reindexed and the outcome model rejects (now tri-state float, with
a missing record left unknown rather than asserted not-waking). The screen kept screening a
two-reference pool after a drop, where deviation-from-median is degenerate and it flagged one
arbitrarily. The floor placeholder fired on healthy turbines. And the reference-uplift pass
recursed through its own clones once it gained its own flag — the clones had been stopped by the
screen's flag by accident — turning a 39-minute road test into one still running after nine hours.
Each was found by a real run, not a fixture: the toy pools are too small for the recursion to bite
and the sweep disables the pass entirely, so only a large-pool run with reporting on could show it.

---

## CF12 — An undeclared reference upgrade bites `power_model` hard in prepost (−0.69 to −1.14 pp from a 3% Cp change) and, unexpectedly, **also in toggle** (−0.31 to −0.52 pp) — toggle's alternation cancels it for `naive_ratio` but not for `power_model`, whose fit still reaches into the pre-campaign baseline

*2026-09-04. R3, Phase A (the bite; the screen is not built yet). Driver:
`benchmarking.campaigns.reference_fixture` — T06 declared through `placebo_campaign` (no upgrade
injected, so truth is exactly 0), 12-month baseline plus 12 months prepost / 6 months toggle.
Five arms x both modes: a 3-reference pool (T15/T10/T08, the CF5 set) clean, with T15 at +3% Cp
and with T15 at −3% Cp; and a 5-reference pool (+T04/T02) clean and with both T15 and T10 at +3%.
Every change is a `ReferenceCpChange` landing at the campaign changeover and staying on — a
reference retrofitted in the same programme as the test turbine. Movement is measured against the
clean cell of the same pool size, since a 3-reference and a 5-reference estimate differ in their
own right (prepost clean: +0.343% vs +0.453%).*

**Observed — it bites in every arm, in both modes.** `power_model` headline movement, against a
0.25 pp materiality bar:

| pool | arm | prepost | toggle |
|---|---|---|---|
| 3 refs | T15 +3% | 0.343% → −0.350% (**−0.692 pp**) | 0.082% → −0.227% (**−0.309 pp**) |
| 3 refs | T15 −3% | 0.343% → +1.174% (**+0.831 pp**) | 0.082% → +0.431% (**+0.349 pp**) |
| 5 refs | T15+T10 +3% | 0.453% → −0.691% (**−1.144 pp**) | 0.358% → −0.165% (**−0.523 pp**) |

Signs are as expected and roughly symmetric: an improving reference raises the counterfactual and
drags the estimate down; a degrading one lifts it. 3% was enough on the first attempt, so no
escalation was needed. Two bad references out of five moved the estimate *more* than one out of
three (−1.14 vs −0.69 pp) despite a similar poisoned fraction (0.40 vs 0.33).

**The surprise is toggle.** R2's lesson, and the prior expectation recorded in the design, was
that toggle's rapid alternation cancels a fault present in both periods. It does — for
`naive_ratio`, which moved **0.006 pp** in toggle against 0.68 pp in prepost. It does not for
`power_model`, which retains ~45% of its prepost movement.

**Root cause of the toggle residual.** `naive_ratio` calls `restrict_to_campaign`, which drops the
pre-campaign rows, so both sides of its ratio sit entirely after the step and the reference's new
performance is common-mode. `power_model` has no such restriction: under `adaptive_time_decay` its
toggle fit still draws on the pre-campaign baseline, which straddles the step, so the model learns
a reference relationship partly from before the change and applies it after. That is the only
asymmetry between the two methods here, and it predicts the sign and rough size of what is left.

**`toggle_specialist` is structurally identical to `naive_ratio` on a headline P50.** Both compute
`rho_up / rho_base − 1` with `rho = Σ test_power / Σ ref_total`, and their `_used_mask`
implementations are line-for-line the same (`NormalOperationFilter`, `apply_stuck_filter=False`,
same completeness and availability terms); `toggle_specialist` adds only `& ~self._test_excluded(…)`,
a no-op under a schema with no `exclude_row` role. Their toggle estimates agree bit-for-bit here
and in the R2 run (CF11), which is expected rather than a defect — `toggle_specialist`'s distinct
value is its block-bootstrap sigma, its per-power-bin conditional frame and that exclusion filter,
none of which a headline comparison exercises. It also settles R3's scope question: at 0.006 pp,
`toggle_specialist` needs no defence against this failure mode.

**Implications.**
- The R-series "fault must bite" gate is cleared **per mode**, so the Phase B screen must be
  applied in both, not prepost only.
- Before building the screen, test the cheaper rival hypothesis the root cause suggests: if the
  toggle residual is purely the pre-campaign baseline in the fit, restricting `power_model`'s
  toggle fit to campaign rows removes it with no screen at all. Note this re-opens the
  `toggle_campaign_only` knob pruned as dead in Issue 16, so it needs its own evidence.
- The screen's decision rule must be **relative** (outlier against the pack), not a test against
  zero: screening each reference against a pool that still contains the bad one gives every good
  reference a common negative offset.

**Known artefact to watch.** `apply_upgrades` writes back `active_power`, `gen_rpm` and
`wind_speed` only, so a reference whose mean power moves 3% keeps its original `active_power_min`,
which `power_model` carries as a per-reference feature. Every *declared* upgrade behaves the same
way, so the fixture stays internally comparable — but a Phase B screen that turns out to key on
the mean/min inconsistency is detecting an artefact, not the performance change.

---

## CF11 — An unstable anemometer costs `power_model`'s headline almost nothing as it ships (max 0.21 pp, and exactly zero in toggle), because the standing "no reference-anemometer features" rule already closes the pathway — turning that rule on is worth **34 pp** of error

*2026-09-04. R2. Driver: `benchmarking.campaigns.sensor_fixture` — T06 plus T15/T10/T08,
declared through `placebo_campaign` (no upgrade injected, so truth is exactly 0), 12-month
baseline plus 12 months prepost / 6 months toggle. 28 arms: two fault shapes
(`SensorGainStep` at the changeover, `SensorGainDrift` ramping over the whole record) x gains
x1.5 and x0.5 x two targets (the test turbine T06, the nearest reference T15) x both modes,
plus an exposed set carrying reference anemometry as model features. Both shapes scale
`wind_speed` and `wind_speed_sd` together, so turbulence intensity is invariant by construction
and only the wind-speed axis moves.*

**Observed — the headline is effectively immune.** In the shipped configuration, seven of the
eight prepost fault arms moved `power_model` by at most 1.1e-5 pp. The single exception is a
**x0.5 gain on the reference T15**, which moved the farm estimate 0.343% -> 0.557%, **+0.214 pp**
— step and drift alike, to six decimal places. Every toggle arm moved by 1e-13 or less, i.e.
exactly zero. `naive_ratio` and `toggle_specialist` were unmoved everywhere, as expected: they
read power only.

**Root cause of the one nonzero result.** The only surviving path from reference anemometry into
`power_model` is `reference_mean_wind_speed`, which the ERA5 lag sweep locks onto. Measuring
`sync_era5(...).best_lag_rows` per arm: clean **-3**, `step_x0.5_T15` **-4**, `drift_x0.5_T15`
**-4**, `step_x1.5_T15` -3, `drift_x1.5_T15` -3. The argmax tips by one row — a **10-minute**
shift in the reanalysis alignment — which is why the step and the drift give an identical
estimate: both select the same alternative lag. Both T06 arms returned lag -3 at correlation
0.87001, bit-identical to clean, confirming the test turbine's anemometer never enters the
reference side at all.

**The conditional grid moves hard, as expected.** The `ws` conditional axis *is* the test
turbine's own anemometer, so a gain fault re-bins every row: 42 of 104 prepost `ws` cells and 28
of 104 toggle cells moved materially, up to **+600 pp** in the degenerate (2, 4] m/s bin (clean
-12.9% -> +586.7%). The `ti` axis is invariant in toggle (1e-13), as the mean-and-SD-together
design intends; its prepost movement (max 66 pp, in the degenerate (0.45, 0.5] bin) rides the
T15/ERA5 route rather than re-binning. The `power` axis moved at most 0.59 pp prepost and zero
in toggle. **Deliberately not fixed:** the conditional machinery is nascent, and R2 was scoped to
measure rather than mature it.

**The exposed arm prices the standing rule.** Repeating the clean cell and the steps with
reference anemometry carried as features (`reference_stat_cols=(wind_speed, wind_speed_sd)`):
the clean prepost estimate alone degrades **0.343% -> -1.169%**, and the faults then move it
**-23.07 pp** (x1.5 on T15) and **+34.32 pp** (x0.5 on T15). In toggle the same arms move -0.77
pp and +0.61 pp. The test-turbine target stays at ~0 throughout, since the test turbine
contributes no reference features. So the standing exclusion of
reference anemometry is no longer a stance on principle: it is worth up to 34 percentage points
of error under a reference calibration fault, and it improves clean data too.

**Toggle cancels almost all of it**, confirming the R-series prediction: the same fault that
costs 23-34 pp in prepost costs 0.6-0.8 pp in toggle, and in the shipped configuration toggle is
unmoved outright.

**Implications.**
- **R2 lands no `power_model` change.** The invariance target is already met by construction;
  there is nothing to fix in the headline path.
- The **ERA5 lag sync is the one remaining reference-anemometry pathway**. It is worth 0.21 pp,
  prepost only, and only at a 50% calibration error. If it ever matters, the fix is to lock the
  sweep onto reference *power* rather than reference wind speed.
- The **conditional `ws` axis is built on a post-treatment, drift-prone sensor**. Whoever matures
  the conditional result should read this first; the fault classes are in place to re-measure.
- **Temperature was dropped from scope** by inspection, not measurement: `ambient_temp` is a
  diagnostics-only schema role that reaches `power_model` through nothing, and ERA5 supplies
  `temperature_2m` independently. There is no pathway for it to bite.

## CF10 — A low-effort `NorthingSettings` tier was measured and dropped: the changepoint search is a small part of the runtime (a whole farm-year differs by ~2 seconds) and a smaller changepoint budget cost real detections, so there is one setting rather than a menu

*2026-09-04. Recorded when the justification was removed from the `NorthingSettings` docstring
under the `src/` "behaviour, not justification" rule; the measurement itself was made during R1.*

**Observed.** A reduced tier (smaller `changepoints_per_year`, coarser `grid`) was built and run
against the same cases as the default. It saved ~2 seconds on a whole farm-year — the search is
not where the runtime goes — and it lost genuine detections, because the changepoint budget is
what lets a long record hold every recalibration it actually contains.

**Decision.** `NorthingSettings` ships as a single default, `DEFAULT_NORTHING`. Construct one
only to tune deliberately; there is no tier to choose between. The two derived settings that do
exist — `anchoring_only` and `against_reanalysis` — are not tiers: each raises `min_step_deg`
for a reference that cannot support finer attribution.

## CF9 — R1 improved `power_model` on the real placebo in both modes: mean per-turbine error 0.515% → 0.312% prepost and 0.328% → 0.255% toggle, with `naive_ratio` and `toggle_specialist` unmoved to three decimals, so the gain is attributable to the direction feature and discovered northing alone

*2026-09-04. Reproduce: `uv run python -m benchmarking.campaigns.placebo`, Hill of Towie, both
modes, defaults (six upgraded turbines T07/T11/T12/T06/T16/T19 of 21, `upgrades=[]` so truth is 0
by construction). Compared against CF6, recorded 2026-09-02 on the same configuration before R1.
Two things changed between the runs, both of them what v1 wind-up now is: `power_model` reads each
reference's north-calibrated direction, and the placebo no longer supplies the vendored Hill of
Towie north table -- it declares `north_offsets=None` and the shared step discovers.*

**The controls are exact, so this is a clean A/B.** `naive_ratio` reads no direction signal and
`toggle_specialist` reads none either; both reproduce CF6 to every digit recorded, on every
turbine, in both modes. Nothing but `power_model` moved.

**Prepost, error % (truth 0):**

| wtg | CF6 | now | Δ |
|---|---|---|---|
| T06 | +0.616 | **+0.044** | −0.572 |
| T07 | +0.462 | +0.420 | −0.042 |
| T11 | +0.188 | +0.328 | +0.140 |
| T12 | +0.337 | +0.242 | −0.095 |
| T16 | −0.721 | −0.728 | −0.007 |
| T19 | −0.769 | **−0.110** | +0.659 |
| **mean abs** | **0.515** | **0.312** | **−0.203** |
| spread | 1.385 | 1.148 | −0.237 |
| farm | +0.0390 | +0.0759 | +0.037 |

**Toggle, error % (truth 0):**

| wtg | CF6 | now | Δ |
|---|---|---|---|
| T06 | +0.087 | +0.007 | −0.080 |
| T07 | −0.151 | −0.119 | +0.032 |
| T11 | +0.197 | +0.242 | +0.045 |
| T12 | −0.224 | −0.139 | +0.085 |
| T16 | −0.753 | −0.694 | +0.059 |
| T19 | −0.558 | −0.329 | +0.229 |
| **mean abs** | **0.328** | **0.255** | **−0.073** |
| farm | −0.2186 | −0.1516 | −0.067 |

**A 39% cut in prepost per-turbine error, 22% in toggle.** The prepost gain is concentrated:
T06 and T19 account for nearly all of it, and only T11 got worse. That T06 lands at +0.044%
matters beyond the average -- it is the R-series fixture turbine, chosen in CF5 for being the
most accurate and stable on site, and it is now essentially exact on a real placebo.

**Per-turbine and farm move in opposite directions in prepost, the mirror of CF6.** CF6 found the
farm improving 4x while per-turbine accuracy slipped, and read that as better cancellation rather
than better estimates. Here the estimates genuinely improve and the farm number drifts from
+0.039% to +0.076% -- there is less residual left to cancel. Both are well inside the ±0.2% farm
target, and the per-turbine figure is the one that says the method got better. Toggle improves on
both axes.

**Implication.** The direction feature earns its place on real data, which the frozen benchmarks
could not show: there it was neutral on the headline (−0.024 pp prepost, +0.016 pp toggle over the
`overall` cells). The benchmark measures synthetic campaigns on four turbines; the placebo is 21
real turbines with real northing faults in the record, which is where a north-calibrated direction
has something to contribute. Worth remembering when a change reads flat on the benchmark.

---

## CF8 — Veer normalisation was being defeated by its own de-stepping: measuring the sector signature around a *speculative* split removes the very veer it should describe, so the split survives. Measuring it on the normalised residual instead cut the subset study's spurious changepoints 32 → 27, left every genuine one, and ran 34% faster

*2026-09-03. Reproduce: `uv run python -m benchmarking.baselines.study_northing_subsets` (99 cases,
Hill of Towie 2016–2024), before and after the change to `estimate_north_table`. Synthetic
counterpart: `tests/wind_up/test_northing.py::TestVeerNormalisation`.*

**Observed.** `veer_normalised` works exactly as designed — on a residual with 4° of
direction-dependent veer it takes the sector spread from 10–13° to **0.00°** and the day-to-day
wander of the daily level from 4.04° to 1.19°, the no-veer baseline. And it changed **nothing**: the
same changepoints were found with it on, off, and at every `veer_sector_deg` from 45° down to 10°
(false-positive counts 33/31/31/31/31).

**Root cause.** The sector signature is measured on a residual de-stepped by the first detection
pass, so a real recalibration cannot leak into it. But under veer that pass *over-detects* — it hits
the `max_k` cap. De-stepping then removes each spurious segment's level, and those levels **are** the
veer signature. The signature is measured on a residual that no longer carries the veer, subtracts
almost nothing, and the second pass re-finds the same splits. The false positives immunise
themselves against the mechanism built to remove them.

**Fix.** Search the veer-normalised residual first, with no step structure assumed, then re-measure
the signature around only the *confident* steps that search found (`_confident_steps`,
`VEER_SIGNATURE_MIN_STEP_DEG = 10.0`). Same number of searches as before. A genuine recalibration
still dominates the first search, so it is still de-stepped; a speculative split is not.

**Evidence.** On the 99-case subset study: `extra` 32 → **27**, `matched` 211 → **211**, `missing`
8 → 8, runtime 820 s → **541 s**. The reference case (`all__full_2016_2024`, 19 changepoints) is
**byte-identical**. Every one of the 97 other cases is unchanged; the entire improvement is
`west__year_2021`, where **T11** goes from a self-cancelling cluster of six
(−12.6, +10.8, −10.4, +11.2, +8.1, −4.4) to a single 3.95° step. That is the window-dependence R1
recorded as unresolved and left as genuine ambiguity — it was this bug.

**Implication.** Veer normalisation is load-bearing and should be kept, not dropped: its apparent
weakness was this defeat, not the mechanism. Its effect is only visible once the de-stepping stops
hiding it.

---

## CF7 — A turbine is part of the farm consensus it is northed against, which pins pass 2 to pass 1 on small odd farms; leave-one-out fixes that and detects much smaller steps, but costs more spurious ones, so it is **not** adopted

*2026-09-03. Reproduce: SMARTEOLE example run with `optimize_northing_corrections=True`; synthetic
sweep in the session scratch; `study_northing_subsets` for the real-data cost. The regression test is
`test_pass_two_refines_every_device_on_an_odd_sized_farm`, **xfail(strict)** — it documents the
defect rather than a pending fix.*

**Observed.** On SMARTEOLE (7 turbines, 3 months) the discovered north table is **byte-identical to
the pass-1 table on all seven turbines**, though pass 2's reference differs from reanalysis by 8.8°
mean absolute over the same rows. Pass 2 is an exact no-op.

**Root cause.** `_farm_direction` takes a per-timestamp circular median across devices. With an odd
count the median **is** one of the devices, so wherever it is device *j*'s own reading the residual
is `raw_j − (raw_j + off_j)` — algebra, not measurement, identical on every such row. That point mass
(~10–15% of the sample) sits at the centre of the distribution and straddles the 50th percentile
(below 0.42–0.48, atom 0.10–0.15), so the median snaps to it and the other ~88% of genuine
measurements cannot move the answer.

**Leave-one-out was built, measured and reverted.** It removes the atom entirely and is much better
at what pass 2 is *for*: detection floor ~4° against ~8°, and step **sizing** 0.3–0.4° error against
1.6–3.2° — self-inclusion attenuates the step because a stepping device drags the consensus with it.
The user's alternative, averaging the three values nearest the median, removes the atom but keeps the
attenuation, so it tracks the incumbent at every farm size tried. But on the 99-case study LOO scored
`extra` 32 → **42** for one recovered changepoint, and it needs a 4-device minimum farm. Not adopted:
the cost is real and the benefit is largest exactly where farms are smallest.

**Scale.** The pin is severe only on small odd farms. Hill of Towie's 21 turbines dilute the atom to
3.3%, where leave-one-out moves offsets by 0.15° mean / 0.21° max and changes no changepoint; an even
count interpolates between two members and forms no atom at all.

**Left open.** Whether to revisit LOO now that **CF8** removes most of its false-positive cost — with
the de-stepping fixed, its synthetic penalty falls to 1 spurious against 0 while it keeps +3
detections and 4x better sizing. Not re-measured on the 99-case study.

---

## CF6 — Honouring the declared `candidate_references` moves the prepost farm number 4x closer to truth (+0.148% → +0.039%), but *per-turbine* accuracy is marginally worse: the farm gain is cancellation, not better estimates

*2026-09-02. Reproduce: `uv run python -m benchmarking.campaigns.placebo`, Hill of Towie, both
modes, defaults (six upgraded turbines T07/T11/T12/T06/T16/T19 of 21, `upgrades=[]` so truth is 0
by construction). Controlled against the same driver run from the pre-C2 commit `a1f96af`.*

**Why re-recorded.** Before C2 the campaign path ignored `candidate_references` and every method
took "every turbine in the frame except the test one" as its references — so estimating T07 used
the other five *upgraded* turbines as references, which the declaration explicitly excludes. C2
made the path honour the declaration, dropping the reference pool from 20 to 15.

**Truth is still exactly 0.0 in both modes.**

**Prepost, pre-C2 → C2 (%), truth 0:**

| wtg | `power_model` pre | `power_model` C2 | `naive_ratio` pre | `naive_ratio` C2 |
|---|---|---|---|---|
| T06 | +0.305 | +0.616 | +7.807 | +7.412 |
| T07 | +0.684 | +0.462 | −1.678 | −1.604 |
| T11 | +0.184 | +0.188 | −2.199 | −1.574 |
| T12 | +0.617 | +0.337 | +0.047 | +0.555 |
| T16 | −0.442 | −0.721 | +0.638 | −0.152 |
| T19 | −0.658 | −0.769 | −0.508 | −1.155 |
| **mean abs** | **0.481** | **0.515** | **2.146** | **2.076** |
| **farm** | **+0.1485** | **+0.0390** | **+0.2330** | **+0.2027** |

**The control reproduces CF3.** The pre-C2 run reads **+0.1485%**, matching the **+0.148%** CF3
recorded for six test turbines. The comparison is therefore a like-for-like A/B of the reference
rule, not a config difference.

**The farm improves; the turbines do not.** `power_model`'s farm error falls from +0.148% to
+0.039%, but its mean per-turbine absolute error *rises* (0.481 → 0.515 pp) and its spread widens
slightly (1.341 → 1.385 pp). So the headline gain is **better cancellation across turbines**, not
better individual estimates — unsurprising given five references were removed, which costs a
little per-turbine precision. Why the residuals cancel better under the declared pool is **not
established here**; a plausible reading is that referencing turbines that are themselves under
test induces a shared error the farm aggregate cannot cancel, but this run does not demonstrate
that mechanism.

**Toggle (%), truth 0** — no pre-C2 control was run for toggle, so these are recorded, not
compared:

| wtg | `power_model` | `naive_ratio` | `toggle_specialist` |
|---|---|---|---|
| T06 | +0.087 | −0.191 | −0.191 |
| T07 | −0.151 | +0.239 | +0.239 |
| T11 | +0.197 | +0.338 | +0.338 |
| T12 | −0.224 | −0.196 | −0.196 |
| T16 | −0.753 | −0.683 | −0.683 |
| T19 | −0.558 | −0.561 | −0.561 |
| **mean abs** | **0.328** | **0.368** | **0.368** |
| **farm** | **−0.2186** | **−0.1425** | **−0.1425** |

**`naive_ratio` and `toggle_specialist` agree exactly, by construction.** Both compute the same
headline `rho_up / rho_base − 1` over the same complete-case, availability-filtered selection;
with `naive_ratio`'s default `toggle_campaign_only=True` both also restrict to the interleaved
blocks. What the specialist adds is the non-optional bootstrap sigma and the per-bin conditional
decomposition, not a different P50. This identity predates C2 (the 2026-09-01 runs show it too)
and is expected, not a defect.

**CF1's order-of-magnitude claim does not survive this configuration.** CF1 measured prepost
against toggle on the old two-turbine T01/T04 setup. On the current six-turbine config
`power_model` reads 0.515 pp prepost against 0.328 pp toggle — toggle still wins, but by a third,
not an order of magnitude. That is a configuration difference, **not** an effect of C2: both
CF1's and this run's prepost/toggle gap are measured within one code version.

**Implication.** The declaration is worth honouring on the farm number, which is the headline the
real campaigns report. The per-turbine cost is small but real and worth watching in C3+, where
reference pools are smaller than 15 and losing five references will hurt more.

## CF5 — T06 is the failure-mode fixture turbine: `power_model` holds it to 0.34% mean error with a 0.72 pp swing across seven windows while `naive_ratio` averages 3.3% and swings **13.3 pp**. T12 is the trap — stable but biased, with no headroom at all

*2026-09-01. Reproduce: `placebo_campaign(mode="prepost", upgraded=..., turbines=HOT_TURBINES)`

> **Predates the C2 reference rule (noted 2026-09-02).** C2 made the campaign path honour the
> declared `candidate_references`, so the six upgraded turbines no longer serve as each other's
> references. The sweep behind this entry has **not** been re-run and is not reproducible as
> written: the reproduce line above now yields a different reference set. Treat the numbers as a
> record of what was observed under the old rule. Re-running the sweep is a separate exercise.
swept over seven windows (12- and 24-month baselines into post years 2017–2020), all 21 HoT
turbines, the six test candidates T07/T11/T12/T06/T16/T19. Truth is 0 by construction, so every
reading is method error.*

**The criterion.** A good R-series fixture needs `power_model` accurate *and* stable, and
`naive_ratio` inaccurate *or* unstable. The second half matters: the gap is the advanced
machinery doing visible work, and a failure mode that only bites advanced methods (a north jump,
say) has nothing to break unless that work is happening.

**Per-turbine `power_model` error (%), truth 0:**

| wtg | 12→2017 | 12→2018 | 12→2019 | 12→2020 | 24→2018 | 24→2019 | 24→2020 | mean abs |
|---|---|---|---|---|---|---|---|---|
| **T06** | +0.36 | +0.31 | +0.32 | −0.14 | +0.47 | +0.21 | +0.58 | **0.34** |
| T07 | +0.17 | +0.68 | −0.23 | +2.12 | +0.57 | +0.00 | −0.40 | 0.60 |
| T11 | +1.14 | +0.18 | +0.80 | +0.45 | +0.67 | +0.73 | +0.19 | 0.60 |
| T12 | +0.60 | +0.62 | +0.61 | +0.66 | +0.39 | +0.47 | +0.62 | 0.57 |
| T16 | −0.33 | −0.44 | −0.19 | +2.57 | −0.05 | −1.49 | +0.38 | 0.78 |
| T19 | +1.64 | −0.66 | +0.66 | +2.83 | −0.48 | +0.11 | +1.06 | 1.06 |

**The same turbines under `naive_ratio` (%):**

| wtg | 12→2017 | 12→2018 | 12→2019 | 12→2020 | 24→2018 | 24→2019 | 24→2020 | mean abs |
|---|---|---|---|---|---|---|---|---|
| **T06** | −5.53 | **+7.81** | −2.21 | +0.84 | +4.70 | +1.51 | −0.20 | **3.26** |
| T07 | +2.21 | −1.68 | +0.26 | +0.75 | −0.59 | −0.60 | +0.87 | 0.99 |
| T11 | +3.34 | −2.20 | +1.82 | +0.57 | −0.57 | +0.68 | +1.40 | 1.51 |
| T12 | +0.04 | +0.05 | +1.64 | −0.12 | +0.07 | +1.66 | +0.62 | 0.60 |
| T16 | −2.68 | +0.64 | −2.06 | −0.17 | −0.75 | −1.74 | −1.11 | 1.31 |
| T19 | +0.28 | −0.51 | +0.01 | −1.90 | −0.37 | −0.25 | −1.90 | 0.74 |

**Verdict.** **T06** is the fixture turbine — the most accurate under `power_model` *and* the
worst under `naive_ratio`, a 2.9 pp gap and 5x the next best. **T11** is the credible second
(0.60% vs 1.51%), for an independent second case.

**Two turbines to avoid, for opposite reasons.** **T19** is the only turbine where `naive_ratio`
beats `power_model` outright (0.74% vs 1.06%). **T12** looks attractive — the tightest
`power_model` spread on site, 0.27 pp — but reads **+0.6% in every single window** while
`naive_ratio` sits near zero. Reproducing to within 0.03 pp across unrelated baselines and post
years makes that a *structural* per-turbine bias, not sampling noise: something about T12's
relationship to its references that the model does not capture. With no headroom over the naive
floor, a fault injected there would have to overcome the model's own bias to be visible.

**Caveat.** Six turbines over seven **overlapping** windows: the window results are not
independent, and every ranking below T06 rests on tenths of a percent against swings of similar
size. T06's margin is large enough to act on; the T07/T16/T12 ordering is not.

---

## CF4 — Window choice matters much less than expected once the turbine set is right: six of seven windows put every turbine inside 1.7%. The one bad window (`12mo→2020`) is a **thin-baseline** artefact, not a bad year — widening 2019 to a 24-month baseline cures it

*2026-09-01. Same sweep as CF5, read per window rather than per turbine.*

> **Predates the C2 reference rule (noted 2026-09-02).** C2 made the campaign path honour the
> declared `candidate_references`, so the six upgraded turbines no longer serve as each other's
> references. The sweep behind this entry has **not** been re-run and is not reproducible as
> written: the reproduce line above now yields a different reference set. Treat the numbers as a
> record of what was observed under the old rule. Re-running the sweep is a separate exercise.

| window | max abs | mean abs | spread |
|---|---|---|---|
| **24mo→2018** | 0.674 | 0.437 | 1.15 pp |
| **12mo→2018** | 0.684 | 0.482 | 1.34 pp |
| 12mo→2019 | 0.803 | 0.467 | 1.03 pp |
| 24mo→2020 | 1.060 | 0.539 | 1.46 pp |
| 24mo→2019 | 1.492 | 0.502 | 2.22 pp |
| 12mo→2017 | 1.644 | 0.708 | 1.98 pp |
| **12mo→2020** | **2.827** | **1.458** | 2.96 pp |

**The anomaly, and what it is not.** `12mo→2020` puts three turbines above 2% (T07 +2.12, T16
+2.57, T19 +2.83) when no other window exceeds 1.7%. The obvious reading — that 2020 is a
pathological year — is **wrong**: `24mo→2020` ranks fourth of seven and is entirely usable. The
difference is the baseline, not the post period. A 2019-only baseline is too thin for 2020;
widening it to 24 months moves T07 to −0.40, T16 to +0.38 and T19 to +1.06.

**Implication.** The committed placebo window (12 months of 2017 into 12 months of 2018) is
second of seven and within 0.01 pp of the best, so it stays. The 24-month baseline buys ~0.2 pp
of spread for an extra year of data — not worth it by default, but it is the lever to reach for
when a window looks unexpectedly bad.

---

## CF3 — Reaching the ±0.2% farm target is mostly about **reference count**, not test count: going from 3 to 20 references halved `power_model`'s error before any cancellation, and six test turbines then took the farm result to **+0.148%**

*2026-09-01. Reproduce: prepost placebo, 12 months of 2017 into 12 months of 2018, test turbines

> **Predates the C2 reference rule (noted 2026-09-02).** C2 made the campaign path honour the
> declared `candidate_references`, so the six upgraded turbines no longer serve as each other's
> references. The sweep behind this entry has **not** been re-run and is not reproducible as
> written: the reproduce line above now yields a different reference set. Treat the numbers as a
> record of what was observed under the old rule. Re-running the sweep is a separate exercise.
taken as the first n of (T07, T11, T12, T06, T16, T19), every remaining turbine a reference.*

| n_test | 1 | 2 | 3 | 4 | 5 | **6** |
|---|---|---|---|---|---|---|
| `power_model` farm | +0.68% | +0.44% | +0.50% | +0.46% | +0.32% | **+0.148%** |
| `naive_ratio` farm | −1.68% | −1.94% | −1.27% | +0.34% | +0.39% | +0.23% |

**Two distinct levers, and the first is the bigger one.** At `n_test=1` no cancellation is
possible, yet `power_model` already reads +0.68% against +1.0% for the earlier six-turbine
configuration — going from 3 references to 20 roughly halved the error on its own. Test count
then removes what remains, but only because the residual is **two-sided**: at n=6 the per-turbine
errors are +0.68, +0.18, +0.62, +0.30, −0.44, −0.66, four positive and two negative.

**A superseded hypothesis, recorded because it was wrong in an instructive way.** With T01+T04 as
the test pair, `power_model` read +0.72% and +1.27% — both positive — which looked like a
common-mode bias that no amount of pooling could cancel, and pointed at the method (adaptive time
decay was the suspect). It was an artefact of those two turbines. With a set spread across the
site the errors are two-sided and cancellation works. **Turbine selection, not the method, was
the problem.**

**`naive_ratio`'s farm number is not comparable.** It reaches +0.23% at n=6, but on a **10 pp**
per-turbine spread — cancellation of large opposing errors, not accuracy. `power_model`'s 1.34 pp
spread is the real quality difference.

**Scatter.** Window-to-window variation is ~±0.5% (CF4), so a single farm number carries real
luck. +0.148% should be read as "inside target at this window", not as a settled figure.

---

## CF2 — `naive_ratio`'s prepost placebo bias is **inherent, not fixable by window choice**: every turbine reads ±0.6–3.2% with no step change anywhere, driven by inter-annual wind-direction shift redistributing wake exposure

*2026-09-01. Reproduce: 2017 vs 2018 energy ratio of each turbine against the sum of the others,

> **Predates the C2 reference rule (noted 2026-09-02).** C2 made the campaign path honour the
> declared `candidate_references`, so the six upgraded turbines no longer serve as each other's
> references. The sweep behind this entry has **not** been re-run and is not reproducible as
> written: the reproduce line above now yields a different reference set. Treat the numbers as a
> record of what was observed under the old rule. Re-running the sweep is a separate exercise.
availability-filtered, on the six-turbine (T01–T05, T07) configuration.*

**Per-turbine naive prepost estimate, truth 0:** T01 −0.68%, T02 −0.58%, T03 −3.16%, T04 +2.52%,
T05 +2.11%. An independent hand calculation gave T04 = +2.52% against the runner's +2.46%, which
also cross-checks the C1 pipeline against a from-scratch computation.

**Not a data event.** Monthly energy ratios show no step anywhere in 2017–2018 — instead a
*relative redistribution*: T04 runs hot all through 2018 (monthly mean ≈ +2.9%) while T03 runs
cold (≈ −2.9%), with March 2018 extreme for both (+11% / −11%) during the easterly "Beast from
the East" spell. Hill of Towie's real AeroUp works are all 2021–2023, so the 2017–2018 window is
genuinely upgrade-free and the placebo is a true placebo.

**Root cause.** `naive_ratio` conditions on **nothing** — not wind speed, not direction. Between
years the direction distribution shifts, changing each turbine's wake exposure relative to its
neighbours by a few percent. No campaign window removes that, because it is not seasonal
composition (see CF1) but inter-annual climate. Only conditioning fixes it, which is what
`power_model` and v0 do and what the C-series is for.

**Implication.** `naive_ratio` is the leaderboard floor by construction. Its placebo reading is
a measure of how much work conditioning has to do on this site, not a defect to be tuned away.

---

## CF1 — The placebo separates prepost from toggle by an order of magnitude, and seasonal composition explains part of the prepost gap: matching baseline and post to the same twelve months cut the per-turbine spread from 5.4 pp to 3.1 pp

*2026-09-01. Reproduce: `uv run python -m benchmarking.campaigns.placebo`, Hill of Towie, both

> **Numbers superseded (2026-09-02).** C2 made the campaign path honour the declared
> `candidate_references`, so the six upgraded turbines no longer serve as each other's
> references. The same driver re-run under that rule is recorded as **CF6**; the readings below
> are what the old rule produced.
modes, `upgrades=[]` so truth is 0 by construction.*

**Truth is exactly 0.0 in both modes** — the C1 pipeline's first end-to-end confirmation on real
SCADA.

**Toggle beats prepost by an order of magnitude.** On the original six-turbine configuration
(T01/T04 upgraded, 3-month baseline into a 3-month post): prepost per-turbine +2.49% / −5.66%
with an 8.2 pp spread, against toggle −0.79% / +1.24% at 2.0 pp. Moving toggle to six months of
50-minute blocks tightened it further to −0.10% / +0.29%, **0.39 pp** — a 5x improvement, because
finer interleaving makes the on and off blocks sample the same weather.

**Seasonal composition is part of the prepost gap.** A full year of 2017 baseline against only
Jan–Jun 2018 leaves the two periods holding *different seasons*, confounded with the (absent)
effect. Extending the post period to a full 12 months so both span the same months of the year
moved T01 from −1.71% to −0.64% and T04 from +3.71% to +2.46%, cutting the spread from 5.4 pp to
**3.1 pp**. The residual is CF2's inter-annual effect, which this does not touch.

**Implication for the campaign shape.** Prepost runs a 12-month campaign on 12 months of
baseline; toggle needs only six months, since its blocks interleave within whatever period it is
given. This is why `PLACEBO_CAMPAIGN_MONTHS` is per-mode.
