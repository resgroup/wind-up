# Design: per-turbine change timelines (C8) and analysis periods planned from them

**Status:** agreed design, 2026-12-02. Not yet built. Implements [C8](issues_campaigns.md#c8--per-turbine-change-histories-generalize-the-campaign-declaration)
for the facts API, the binned power curve method and the toggle energy ratio method.

## Why

Running the binned power curve method (`BinnedPowerCurveMethod`) on a real TuneUp campaign
reproduced wind-up 0.5.1's pairwise uplifts to 0.01 pp, but only with hand-made workarounds:

- **Staggered changeovers are refused** ("v0 runs one changeover"). The workaround was one shared date and
  `upgrade_state_overrides` putting each later turbine in neither state until its own date.
- **The analysis period's start is ignored.** The before period had to be passed as the `prepost` option,
  after which `AnalysisSpec.period`'s start is used for nothing and the records are not cut to it. Passing
  all the data, as the docs advise, would have put records from before the references' own earlier upgrade
  into the before period, with no error. The facts API docs promise that no record outside the period is
  compared.
- **There is no reference (placebo) group figure for prepost.** `combine_placebos` needs placebo rows,
  which only toggle analyses produce, though v0 computes reference-against-reference results anyway.
- Smaller: a missing availability counter counts as fully available; every per-turbine sigma is the
  group sigma; valid hours are often one record short of 0.5.1's.

The root cause of the first two is that an analyst cannot say what happened to each turbine and when, so
the analysis periods cannot be worked out from it. The facts already hold several `Upgrade`s with
per-turbine dates, and `wind_up.analysis_period.plan_analysis` already plans a span and references from
works windows, but only the YAML campaign runner uses the planner, the test turbine may have just one
works window, and the methods never see a plan.

A survey of 68 wind-up 0.x assessment configs shows what real campaigns need to describe:

- **Hardware and control changes**, the thing measured or a confounder: vortex generators, Gurney flaps,
  tip boosters, blade works and cleaning, gearbox replacement, a rating change; pitch, yaw activity and yaw
  alignment TuneUps, power performance upgrades, a vendor power optimiser activated then disabled, a pitch
  optimiser turned off, software updates, wake steering in phases, TSR and yaw dynamics tests of a few
  days. Their lifecycles vary: toggled as a trial then rolled out, disabled and re-enabled, staged
  (VGs one year, Gurney flaps the next), with uncertain installation ends ("identified by plotting data").
  A reference's later change limits the analysis period.
- **Valid data in abnormal operation:** curtailment, derating while waiting for a repair, icing, low
  availability, steering on neighbouring turbines.
- **Wrong data:** northing errors and jumps, wind sensor errors, missing or spiking yaw data, often
  affecting only some signals (22 configs exclude yaw data alone).

## 1. Declaration: `Change` and the per-turbine timeline

`WindFarmFacts.changes: Sequence[Change]` replaces `upgrades`, `exclusions` and
`operating_state_overrides`. This is a clean break before 1.0: `Upgrade` and the replaced fields are
removed, not deprecated. `labels`, `north_offsets` and the rest are unchanged.

### Kinds

> A **modification** redefines what "normal" means for the turbine. An **operating condition** is an
> abnormal operating state. A **data issue** means the data is wrong.

| Kind | Examples | Effect on records |
|---|---|---|
| `modification` | TuneUp, AeroUp, power performance upgrade, optimiser off, rating change, component replacement, a short controller test | Its state (`on`, `off`, `neither`) per record; analyses measure it, and its switches bound analysis spans |
| `operating_condition` | curtailment, derating, icing, steering on a neighbour | The records take its `operating_state`, whose `StateValidity` decides their uses |
| `data_issue` | sensor error, northing jumps, spiking yaw data | The records are withheld from the uses in `withholds` |

There is no permanent versus temporary distinction: any modification can be rolled back or superseded,
and a toggle trial that becomes a rollout is one modification with two phases. A short test is either a
modification (to measure it, or to have it bound spans) or an operating condition (to keep it out of the
comparison without ending a span).

### Fields

| Field | Kinds | Meaning |
|---|---|---|
| `name` | all | Unique; analyses, warnings and report titles use it |
| `kind` | all | `"modification"`, `"operating_condition"` or `"data_issue"` |
| `turbines` | all | The turbines affected, each once; `None` for every turbine (operating condition and data issue only) |
| `timing` | all | See below |
| `installation_windows` | modification | Per turbine, `[start, end)` windows of fitting: `neither` over each; a date inside one widens it to the window |
| `operating_state` | operating_condition | A state of the facts' `OperatingStateConfig` |
| `withholds` | data_issue | `"all"` (the records read as missing), or a subset of `{"northing", "uplift"}`, as `Label.withholds` |
| `settling_time`, `toggle_cycle`, `toggle_datum`, `expected_uplift` or `wake_reach_d` | modification | As on today's `Upgrade` |

**`timing` of a modification**, every form per turbine or shared:

| Form | Meaning |
|---|---|
| a `Timestamp` | `off` before, `on` from it |
| a mapping of turbine to `Timestamp` | A date per turbine (a staggered rollout) |
| `None` | Installation windows only: `off` before the first, `neither` until the end of the last, `on` after |
| a `ToggleSchedule` or toggle frame, or a mapping of turbine to frame | A toggle, as today |
| phases: a sequence of `(from, state)`, or a mapping of turbine to one | `state` is `"on"`, `"off"`, `"neither"`, a `ToggleSchedule` or a toggle frame; the turbine is `off` before its first phase |

Phases express every observed lifecycle: a toggle trial then rollout (`[(a, schedule), (b, "on")]`), a
rollback (`[(a, "on"), (b, "off")]`), a three-day test (`[(a, "on"), (a + 3 days, "off")]`).

**`timing` of an operating condition or data issue:** one `[start, end)` window or a sequence of them,
shared by its turbines, or a mapping of turbine to windows.

### Derived views

- `facts.timeline(turbine)`: the turbine's entries in date order, each a modification's phase switch
  (with its installation window) or an operating condition's or data issue's window, as
  `(change, kind, start, end, state)`.
- Record labels: a `change_state: <name>` column per modification (`on`, `off` or `neither`), replacing
  `upgrade_state: <name>`. Operating conditions set the operating state; data issues set validity, with the
  change's name in `not_valid_*_because`.

### Checks when the facts are built

Known turbines; unique names; fields matching the kind and a timing form matching the kind; each
turbine's phases in date order with no state repeated consecutively; one turbine's installation windows
not overlapping; a known `operating_state`.

## 2. Planning: `facts.plan(analysis)`

`facts.plan(analysis) -> dict[str, AnalysisPlan]` plans every subject of an analysis from the timelines,
with the existing search and ranking of `wind_up.analysis_period` (`_Timeline`, `AnalysisPlan`,
`PlanSettings`). Every method calls it; the YAML campaign runner (`benchmarking/campaigns/plans.py`)
calls it instead of building works windows itself.

**What is measured.** An analysis measures the modifications `C` it names (one or more). For each
subject, the **before** side is where every modification in `C` is `off`, the **after** side where every
one is `on`, and the **changeover** runs from the last record with all of `C` off to the first with all
of `C` on. A subject without that transition raises; so does one with more than one (enabled, disabled,
re-enabled), with a message asking for an `AnalysisSpec.period` that holds one.

**What bounds a subject's span:**

- every switch of state of the subject's other modifications, on either side (so a subject's earlier
  change bounds the start of an analysis of its later one, and the later change bounds the end of an
  analysis of the earlier one);
- `AnalysisSpec.period`: no record outside it is compared, by any method.

**What only removes records:** operating conditions and data issues (by validity), the analyst's labels,
and `neither` phases inside the changeover.

**Reference eligibility** (rules unchanged): none of the candidate's modifications switches state inside
the span, so a reference changed before the span starts is eligible; valid for uplift over at least
`reference_share` of the span; within `max_reference_distance_d`.

**Search and ranking:** unchanged (`min_side`, the pool rule, the caps), from
`AnalysisSpec.plan_settings`. The planner generalises `_Timeline` from one works window on the test
turbine to the changeover plus bounds.

**Toggle plans.** When the analysis's mode is toggle (section 3), a subject's span is its toggle phase of
the measured modification, clipped by `period` and the bounds above, with no search. If another
modification of the subject switches inside the phase, the span is the longest stretch between switches
and a medium warning names what was left out. The plan's power references are **every** eligible
candidate, with no `k` cut and no pool rule, since toggle methods choose among references themselves
(the toggle energy ratio's reference subsets); `min_side` does not apply. A toggle analysis measures one
modification. A reference with `placebo_timing` stays eligible: a placebo toggle switches between
identical settings, so it is not a modification and is declared on the analysis, not in the facts.
The prepost rules above are unchanged for a modification with a toggle phase: in a prepost analysis the
toggle phase is part of the changeover, so the trial's records are on neither side of the rollout's
comparison.

**Unplannable subject:** the method returns its row as NaN with a high warning carrying the planner's
reason, and answers the others.

## 3. Analysis and output

`AnalysisSpec`:

| Field | Change |
|---|---|
| `changes` | Replaces `upgrade`: one modification's name or several |
| `mode` | New: `"toggle"`, `"prepost"` or `None` (default). `None` infers toggle when a measured modification has a toggle phase within `period` on any subject, otherwise prepost. A modification trialled as a toggle and then rolled out is measured either way: the trial with `"toggle"`, the rollout with `"prepost"` |
| `subjects` | Default: every turbine whose timeline has the measured transition |
| `references` | Candidate references; default every other turbine and declared measurement |
| `period` | Outer bound of every subject's span |
| `plan_settings` | New; default `DEFAULT_PLAN_SETTINGS`. A campaign whose before period is shorter than three months needs a lower `min_side` |
| `placebo_timing`, `include_labels`, `exclude_labels`, `report`, `combination` | Unchanged |

There is no per-subject span field: `period` bounds all subjects, and an analyst who wants a different
span per subject runs one analysis per subject.

`AnalysisOutput`:

- `plans`: new, `{subject: AnalysisPlan}`.
- `per_turbine`: subject rows, then placebo rows; a new `placebo_for` column names the subject (or
  subjects) whose changeover a placebo row used. Each subject's sigma is its own.
- Prepost outputs of a method that can measure placebos at no extra cost carry them always;
  `combine_placebos` then works for prepost as for toggles.

**Vocabulary:** `upgrade_state` → `change_state`, `UpgradeEffect` → `ChangeEffect`, the synthetic
campaign's `upgrades` → `changes`; warnings and titles name the change. `aep_uplift` and
`campaign_uplift` keep their names: an uplift is signed. The harness's "treated" and "window" sweep (C8)
is left for later; it is not public API.

## 4. The binned power curve method on plans

wind-up 0.x splits into **preprocessing** (`AssessmentInputs.from_cfg` → `preprocess`, cached): the
pitch and rpm filter thresholds, the site power curve, the power-based wind speed, northing and the
reanalysis node; and the **comparison** (`run_wind_up_analysis`): the before/after split by
`PrePostSplitter`, bounded by `analysis_first_dt_utc_start` and `prepost`, with per-test-turbine
`comparison_exclusions`. Preprocessing benefits from as much data as possible.

**Preprocessing runs once per analysis, over every turbine and every record**, less data issues
withholding `"all"` and operating conditions not valid for uplift (as `exclude_row`). Records out of the
span, `neither` phases, other modifications' states and the analysis's labels stay in.

**The comparison runs once per group of subjects with the same plan** (span, changeover, power
references), on the preprocessed frame with the group's configuration and its own `PrePostSplitter`:

| v0 setting | From |
|---|---|
| `prepost`, `analysis_first_dt_utc_start` | The plan: before from the span start to the changeover, after from the changeover end to the span end |
| `upgrade_first_dt_utc_start` | The changeover end |
| `test_wtgs`, `ref_wtgs` | The group's subjects; the plan's power references (`auto_choose_refs` off) |
| `comparison_exclusions` | Per subject and placebo, the records the plan leaves out inside the span |
| `lt_first/last` | `years_for_lt_distribution` back from the end of the before period, as 0.x |
| `detrend_first/last` | `years_for_detrend` back from the end of the before period, as 0.x: detrending applies equally before and after, so crossing a change does not bias the uplift, and more data resolves wake and terrain effects across seasons and years |

A staggered rollout costs one preprocessing and one comparison per group.

**Options:** `prepost` and `years_offset_for_pre_period` raise for a prepost analysis, pointing to
`AnalysisSpec.period` and `plan_settings`. `years_for_lt_distribution`, `years_for_detrend` and the
toggle options stay. With `optimize_northing_corrections`, records a data issue withholds from northing
are withheld from v0's northing if v0 can separate it from uplift, otherwise the method warns and
suggests declaring north offsets.

**Output:** a row per subject from its group's comparison, with its own sigma (v0's `sigma_test`);
placebo rows from v0's reference-against-reference results with `placebo_for`; `per_reference` from all
groups with a `plan` column; the headline by `combine` over the subjects with `AnalysisSpec.combination`.

**Smaller fixes in the same change:** a missing availability counter gives a missing
`ShutdownDuration`; find and fix the one-record shortfall of valid hours against 0.5.1; the migration
note states that the bundled 0.x bootstrap (#176) differs from 0.5.x and by how much (a few tenths of a
point per turbine, under 0.1 pp on the headline, in the campaign above).

## 4b. The toggle energy ratio method on plans

`ToggleEnergyRatioMethod` keeps its estimate (two legs, reference subsets, block bootstrap) and changes
only where its inputs come from:

| Today | On plans |
|---|---|
| `facts.upgrade(analysis.upgrade)`, refusing a non-toggle upgrade | The analysis's modification; refuses an analysis whose mode is not toggle |
| One span for all subjects: the first compared record to `period`'s end | Each subject's plan span, so subjects whose toggles start or stop on different dates, or that another modification interrupts, are each measured over their own toggle phase |
| References: `facts.turbine_references(analysis)` | Each subject's plan power references (every eligible candidate) |
| `comparison_sides` from `upgrade_state` | From `change_state` of the measured modification |
| `settling_time`, `toggle_cycle`, `toggle_datum` from the `Upgrade` | From the `Change`, unchanged |
| `facts.placebo_upgrade(analysis, turbine=...)` | `facts.placebo_change(...)`, unchanged otherwise |
| Exclusions | Data issues and operating conditions, through validity as today |

A toggle campaign's declaration changes shape only: the upgrade with a toggle frame per test turbine
becomes a modification with those frames as its timing (or as phases, if the trial was followed by a
rollout or stopped); `exclusions` become data issues or operating conditions; analyst labels such as a
noise and icing filter, and `placebo_timing`, are unchanged. On such a campaign the method's results
must not move.

The binned power curve method's toggle path follows the same plans: its v0 toggle configuration takes
the subject's toggle phase as the analysis span and the plan's power references; preprocessing is
shared as in section 4.

## 5. Delivery and testing

Four PRs into `v1`, each green:

1. **`Change` model.** `Change`, kinds, phased timing, `facts.timeline`, `change_state` labels, data
   issues and operating conditions; `Upgrade`, `exclusions`, `operating_state_overrides` removed; renames
   through facts, labels, toggle, the YAML campaign loader, the synthetic benchmarks and the examples.
   Methods follow mechanically (the binned method still one changeover). The power model's numbers do not
   move.
2. **Planner.** `facts.plan`, several measured changes, `plan_settings`, `AnalysisOutput.plans`, the YAML
   runner on `facts.plan`.
3. **Methods on plans.** The binned method: shared preprocessing, comparison per group, placebo rows,
   own sigma, the option refusals, the smaller fixes. The toggle energy ratio: per-subject spans and
   references from the plans, `mode`.
4. **Docs.** `facts-api.md` (with the kinds sentence), `analysis-period-and-reference-selection.md`,
   `migrating-from-0.x.md`, C8's status in `issues_campaigns.md`, and the anonymised entries in
   `analyst_feedback.md`.

**Out of scope:** the power model reading plans (C9's time-ranged wake-only role); the "treated" and
"window" sweep; a table (CSV) loader for timelines.

**Tests:**

- Declaration: each kind and timing form; phases for a toggle trial then rollout, a rollback and a short
  test; the build-time checks; a data issue withholding northing only; an operating condition's validity.
- Planner, on synthetic timelines: staggered subjects; a reference changed before the span (eligible) and
  inside it (not); a later change ending a span; two measured changes; more than one transition (raises);
  operating conditions and data issues removing time without ending a span; `period` bounding every span;
  toggle plans (span is the toggle phase, every eligible reference kept, a placebo-toggling reference
  eligible, an interrupting modification leaving the longest stretch); `mode` inferred and explicit for a
  trial-then-rollout modification.
- Toggle energy ratio: its existing tests pass with the declaration migrated and unchanged numbers;
  subjects with different toggle phases are measured over their own spans.
- Binned method: one shared changeover gives today's results on the Smarteole fixture; staggered subjects
  give one comparison per group and one preprocessing; records outside the span reach preprocessing and
  not the comparison; placebo rows with `placebo_for`; a NaN availability counter gives a NaN
  `ShutdownDuration`; valid hours equal 0.5.1's on a small fixture.
- Acceptance on the real campaign (privately): its history declared as a timeline; its analyses run
  with no hand-set `prepost` or period, only `plan_settings`; the plans reproduce the analyst's matched
  window and after-period ends; differences from 0.5.1 (per-turbine changeovers, preprocessing over the
  whole record) reported and explained, not required to vanish.
- Acceptance on a real toggle campaign (privately): its declaration migrated to a modification with a
  toggle frame per test turbine, placebo toggles on the references, exclusions as data issues or
  operating conditions; the toggle energy ratio's per-turbine and placebo results equal those before the
  change.
