# The facts API

This page is the reference for the objects of wind-up's Python interface: `WindFarmFacts`,
`Change`, `Label`, `AnalysisSpec` and what a method returns. For a worked example on open data see
[`examples/smarteole_example.ipynb`](../examples/smarteole_example.ipynb). For the other way to run
wind-up, one YAML file from the command line, see [running a campaign](running-a-campaign.md).

An analysis is described in three layers:

1. **Facts** (`WindFarmFacts`) say what is true of the wind farm and what happened to it: the
   records, what their columns mean, the turbines, the changes and the analyst's declarations.
   Facts do not depend on the question asked or on the method.
2. **An analysis** (`AnalysisSpec`) is one question asked of the facts: the uplift of one
   modification on a group of turbines, from a choice of records.
3. **A method** answers analyses: `method.estimate(facts, analyses)` returns one `AnalysisOutput`
   per analysis, in order. Every method takes the same facts and analyses, and has its own options.

```python
from wind_up import AnalysisSpec, Change, Label, WindFarmFacts, combine, combine_placebos, combine_subjects
from wind_up import NonTurbineMeasurement, Reanalysis
from wind_up.schema import ColumnSchema
from wind_up.toggle import ToggleSchedule
from wind_up.operating_state import OperatingStateConfig, StateValidity
from wind_up.methods import BinnedPowerCurveMethod, ToggleEnergyRatioMethod
```

The declarations (`WindFarmFacts`, `Change`, `Label`, `AnalysisSpec`) are frozen dataclasses that
check themselves when they are built, so a declaration that contradicts itself fails at once with a
message naming the change, analysis or label. To change one field of an existing declaration use
`dataclasses.replace`. `ColumnSchema` is frozen too but is checked later: the facts require its
turbine and active power roles, and each method the roles it reads. `AnalysisOutput` is an ordinary
dataclass.

Contents: [WindFarmFacts](#windfarmfacts) · [ColumnSchema](#columnschema) · [Change](#change) ·
[Label](#label) · [Record labels](#record-labels) ·
[Leaving records out](#leaving-records-out) · [AnalysisSpec](#analysisspec) ·
[Methods and their output](#methods-and-their-output) · [Combining](#combining) ·
[Warnings](#warnings) · [A minimal run](#a-minimal-run)

## WindFarmFacts

| Field | Type | Meaning |
|---|---|---|
| `records` | `DataFrame` on a time index | Long-format SCADA as measured: one row per turbine and timestamp, every year supplied, nothing dropped |
| `columns` | `ColumnSchema` | Which column of `records` holds each signal ([below](#columnschema)) |
| `timebase` | `Timedelta` | The records' period, for example 10 minutes |
| `turbines` | `DataFrame` | One row per turbine: `name`, `latitude`, `longitude`, `rated_power_kw`; `rotor_diameter_m` to plan an analysis (every method that plans needs it) and `hub_height_m` when a method needs it |
| `changes` | sequence of `Change` | What happened to the turbines ([below](#change)): at least one modification, and any operating conditions and data issues; each change has its own name |
| `operating_states` | `OperatingStateConfig` | The site's own operating states; wind-up's generic rules alone when omitted |
| `labels` | sequence of `Label` | The analyst's own labels ([below](#label)) |
| `north_offsets` | `(turbine, from, offset in degrees)` | The declared northing: the offset to add to the turbine's nacelle position from that time on |
| `non_turbine_measurements` | sequence of `NonTurbineMeasurement` | Masts and LiDARs: `name`, `latitude`, `longitude`, `records` on a time index, and `columns` mapping a role to a column |
| `reanalysis` | sequence of `Reanalysis` | Reanalysis nodes: `name`, `latitude`, `longitude`, `records` on a time index |

**The records.** Only the turbine and active power columns are required. Building the facts sets a
value outside its signal's plausible range to NaN and logs a warning per column; the ranges are
`wind_up.schema.ROLE_RANGES` and `ROLE_RANGES_RATED`. The records must not hold a turbine the
turbine table lacks.

**Checks when the facts are built.** The records have a time index and every named column; the
turbine table has its required columns, each name once and a positive rated power; every change
and north offset names known turbines; an operating condition's state is one the facts define; a
mast or LiDAR does not share a turbine's name; each label column is true or false on every record.

**Reanalysis.** `wind_up.era5.get_era5_hourly_df(lat=..., lon=..., start_date=..., end_date=...)`
fetches hourly ERA5 from the Open-Meteo archive and caches it; pass the result as a `Reanalysis`
node's `records`.

**Northing.** `wind_up.run` finds the north offsets once when the facts declare none
([below](#methods-and-their-output)). To find them yourself,
`wind_up.northing_step.discover_north_offsets(facts)` returns north offsets found
from the records valid for northing, against the reanalysis direction and the farm's own consensus.
Declare them with `dataclasses.replace(facts, north_offsets=...)` so that every method reads the same
northing. `wind_up.northing_step.northed_records(facts)` returns the records with the declared
offsets applied, in a column named by `columns.northed("nacelle_position")`. See
[how northing works](northing.md).

Useful members:

| Member | Returns |
|---|---|
| `record_labels()` | The labels of every record ([below](#record-labels)). Computed on each call; keep the frame if you need it twice |
| `warnings()` | What the facts cannot support, as analysis warnings ([below](#warnings)) |
| `turbine_names` | Every turbine's name, in the turbine table's order |
| `change(name)`, `modification(name)` | The change of that name; `modification` raises unless it is a modification |
| `modifications` | The modifications, in declaration order |
| `timeline(turbine)` | Every change's entries on the turbine, by start: `(change, kind, start, end, state)` |
| `timeline_table()`, `write_timeline(out_dir)` | Every turbine's timeline as one table, and that table written to `timeline.csv` |
| `validity_table()`, `write_validity(out_dir)` | Every operating state's and label's validity for northing and uplift, and a state's waking state; written to `validity.csv` |
| `measured(analysis)` | The modification an analysis measures |
| `plan(analysis)` | Each subject's span and power references ([below](#planning-an-analysis)) |
| `subjects_of(analysis)`, `references_of(analysis)` | The turbines an analysis measures and its candidate references, with the defaults resolved |
| `check(analysis)` | Raises when the analysis names a change, turbine, measurement or label the facts do not hold |
| `comparison_sides(analysis, record_labels=...)` | The side of the analysis's comparison each record is on: `on`, `off` or `neither` |
| `rated_power_kw(turbine)`, `layout` | A turbine's rated power; the farm layout (needs `rotor_diameter_m`) |

## ColumnSchema

wind-up assumes no column names. `ColumnSchema` names the column of the records for each role; a
role left `None` is a signal the records lack. Each method checks the roles it reads.

| Role | Unit | Notes |
|---|---|---|
| `turbine` | | Required. The turbine identifier of the long-format records |
| `active_power` | kW | Required. Mean active power |
| `wind_speed`, `wind_speed_sd` | m/s | Nacelle wind speed, mean and standard deviation |
| `gen_rpm` | rpm | Mean generator speed |
| `availability` | s | Seconds of the record the turbine was ready to operate. Without it downtime cannot be labelled, and the facts say so in `warnings()` |
| `active_power_min` | kW | Minimum active power in the record |
| `pitch` | deg | Blade pitch angle; one blade is enough |
| `reactive_power` | kvar | Mean reactive power |
| `nacelle_position`, `nacelle_position_min`, `nacelle_position_max` | deg | Nacelle position, cumulative or not; northing calibrates it to a wind direction |
| `ambient_temp` | degC | Ambient temperature |
| `power_setpoint` | kW | The power setpoint at the end of each record |

## Change

What happened to some turbines over some time. A change is one of three kinds:

> A **modification** redefines what "normal" means for the turbine. An **operating condition** is
> an abnormal operating state. A **data issue** means the data is wrong.

| Kind | Examples | Effect on records |
|---|---|---|
| `"modification"` | TuneUp, AeroUp, power performance upgrade, optimiser off, rating change, component replacement, a short controller test | Its state, `on`, `off` or `neither`, at each record; analyses measure it |
| `"operating_condition"` | Curtailment, derating, icing, steering on a neighbour | The records take its `operating_state`, whose validity decides their uses |
| `"data_issue"` | A sensor error, northing jumps, spiking yaw data | The records are withheld from the uses in `withholds` |

There is no permanent or temporary modification: any can be rolled back or superseded, and a toggle
trial that becomes a rollout is one modification with two phases. A short test is a modification
when it is to be measured, otherwise an operating condition.

### What to declare

The changes describe what the records cannot show; they are not a copy of the site's event log.

- **Declare** every modification; every operating condition in which the turbine looks normal in its
  data but is not (a controller test, a parameter trial, a curtailment that reads as ordinary
  operation); and every period whose data is wrong.
- **Leave to the operating-state labels** what they see in the records: stops and outages the
  availability column records, and a parked rotor once its pitch is declared. The labels already
  mark those records, so a declaration adds nothing, and a window wider than the event withholds
  records that were valid. An operating condition never shapes a plan's span
  ([below](#planning-an-analysis)); it only removes records.

Describing a new wind farm is iterative. Build the facts, look at `facts.record_labels()` and the
operating-state plots (`wind_up.diagnostics.operating_states.write_operating_state_plots`), and find
records whose state is wrong; a rotor idling in generating wind while its availability counter
reads available is a common one. Fix each by improving the labelling (the `availability` column,
`OperatingStateConfig`'s site states and parked pitch) where the records hold the evidence, or by
declaring a change where they do not. Repeat until every abnormal period is described well
enough for each analysis step to use the right records. Event logs are a guide to where to look,
not a source of exact windows: their dates are often a day or more out.

| Field | Kinds | Meaning |
|---|---|---|
| `name` | all | Unique among the facts' changes; analyses, warnings and titles use it |
| `kind` | all | `"modification"`, `"operating_condition"` or `"data_issue"` |
| `turbines` | all | The turbines affected, each named once. `None` for every turbine, for an operating condition or a data issue only |
| `timing` | all | When; the forms are below |
| `installation_windows` | modification | Per turbine, the windows `[start, end)` of fitting. Their records are in neither state, and a date inside one widens the switch to the window. One turbine's windows do not overlap |
| `operating_state` | operating condition | A state of the facts' `operating_states`, generic or the site's own |
| `withholds` | data issue | `"all"`: the records read as missing. Or `"uplift"`, `"northing"` or both: the records are not valid for those uses |
| `settling_time` | modification | Toggle only. A record that starts within this long after a switch between on and off keeps its state, and is not valid for uplift or northing |
| `toggle_cycle`, `toggle_datum` | modification | Toggle only: the controller's cycle and a boundary of its grid ([below](#the-toggle-cycle-and-its-datum)) |
| `expected_uplift` or `wake_reach_d` | modification | The uplift expected, as a fraction, from which the reach of the wake change follows, or that reach in rotor diameters. At most one of the two |

A field another kind does not take raises.

### The timing of a modification

Every form is shared by the turbines, or given per turbine as a mapping of turbine to that form;
a mapping names every turbine of the modification.

| `timing` | Meaning |
|---|---|
| a `Timestamp` | Off before the date, on from it |
| `None` | Installation windows only: off before the first, in neither state until the end of the last, on from then |
| a `ToggleSchedule` | A regular toggle: `period` is one full cycle, half off then half on (`start_on=True` for on first), from `start` |
| a `DataFrame` | A toggle frame: boolean `toggle_on` and `toggle_off` columns on a time index, one row per timestamp |
| phases: a sequence of `(from, state)` | `state` is `"on"`, `"off"`, `"neither"`, a `ToggleSchedule` or a toggle frame; the turbine is off before its first phase and each phase lasts until the next |

Phases express every lifecycle:

```python
trial_then_rollout = [(trial_start, schedule), (rollout, "on")]
rollback = [(installed, "on"), (removed, "off")]
three_day_test = [(test_start, "on"), (test_start + pd.Timedelta(days=3), "off")]
```

Phases are in date order and never repeat the state before them, off before the first included.
A schedule in a phase without a `start` starts with the phase.

`change.mode` is `"toggle"` for a modification with a toggle phase and `"prepost"` otherwise.
`change.per_turbine` says whether a toggle's timing was given per turbine.

### The timing of an operating condition or a data issue

One `(start, end)` window, a sequence of them, or a mapping of turbine to either, end exclusive.

### Modification states

`change.states(index, turbine=...)` gives a turbine's state at each timestamp:

1. A turbine the modification leaves alone is off.
2. Each phase gives its state from its start to the next phase's start; a date is a phase of `on`.
3. A toggle phase is off before its signal starts and then follows the signal. A record of a
   toggle frame that is neither `toggle_on` nor `toggle_off`, or that the frame lacks, is in
   neither state.
4. Installation windows are in neither state.

A switch from one of on and off to the other is a change of the turbine; a spell in neither state
that returns the turbine to the state before it is not, and the turbine counts as changed only
while it lasts.

### The toggle cycle and its datum

Methods that work in blocks of whole cycles read `change.cycle` and `change.datum(...)`.

- **`toggle_cycle`** is one on and off cycle of the controller, an equal time in each state. A
  declared cycle is used as given. For a schedule it must equal the schedule's period. When
  omitted, a schedule's period is used, or for frames the median gap between the starts of their
  on runs, pooled over the frames.
- **`toggle_datum`** is any boundary of the controller's cycle grid. When omitted it is a
  schedule's start, or for frames the Unix epoch in the frame's time zone.

A frame is checked against the cycle and datum, not rejected by them: when more than 1 % of a
frame's switches between on and off fall away from the datum plus a whole number of half cycles,
`change.warnings()` gives a medium warning against the frame's turbine (`"all"` for a shared
frame). The answer is to declare `toggle_cycle` and `toggle_datum`.

## Label

An analyst's label is a named true or false on every record.

| Field | Meaning |
|---|---|
| `name` | The label's name, as analyses and reports refer to it |
| `column` | The boolean column of the records holding it: False where unknown, never NaN |
| `withholds` | The uses that the label's records are withheld from: `"uplift"`, `"northing"`, an iterable of both, or `"all"`. By default no use is withheld. Stored as a frozen set |

A label on its own changes nothing; it is a column the analyses can select by. It acts in two
ways:

- **`withholds`** makes the label's records not valid for a use, on every turbine that holds the
  label, references included, in every analysis. The record keeps its operating state and its
  waking state, so the turbine still counts in its neighbours' wake exposure.
- **An analysis's `include_labels` and `exclude_labels`** select the records of that analysis's
  subjects only ([below](#analysisspec)).

A label that is true for the whole farm at a timestamp, such as a wind direction sector, repeats
its value on every turbine's record of that timestamp.
`wind_up.labels.direction_sector(direction, sector=(from, to))` makes such a label from a wind
direction series. The direction must not come from a turbine whose records the label will select
as a subject.

## Record labels

`facts.record_labels()` returns one row per turbine and timestamp of the full grid, ordered by
timestamp then turbine. A record never supplied reads as missing.

| Column | Meaning |
|---|---|
| the turbine column | The turbine's name. The column has the same name as in the records (`columns.turbine`) |
| `operating_state` | `missing`, `full downtime`, `partial downtime`, `normal operation`, or one of the site's own states |
| `valid_northing`, `valid_uplift` | Whether the record is valid for each use |
| `waking_state` | `waking`, `part waking`, `not waking` or `missing` |
| `change_state: <modification name>` | `on`, `off` or `neither`, one column per modification (`wind_up.labels.change_state_column`) |
| each label's name | The label, true or false |
| `not_valid_uplift_because`, `not_valid_northing_because` | Why a record is not valid for the use: its operating state and the labels and data issues that withhold it, joined by `; `. Empty where it is valid |

A record is valid for a use when its operating state allows the use, no label or data issue on it
withholds the use, and it is not settling after a toggle switch.

**Operating states.** The generic rules label a record missing, full downtime (no availability),
partial downtime (less than full availability) or normal operation. `OperatingStateConfig` adds a
site's own states from a column of the records: `site_state_column` names it and `site_states`
maps each state to a `StateValidity(northing=..., waking=..., uplift=...)`. Site states that only
operating conditions take need no column.
`parked_pitch_above_deg` or `parked_pitch_below_deg` declares the pitch of a parked rotor.

## Leaving records out

There are six ways, and they differ in what they say about the data.

| Declaration | Says | Effect |
|---|---|---|
| A data issue withholding `"all"` | The data is wrong | The records read as missing: not valid for any use, and their waking state is missing too |
| A data issue withholding some uses | The data is wrong for these uses | Not valid for those uses; the operating state and waking state are kept |
| An operating condition | The data is right, the turbine was in this state, and the labels cannot see it | The records take the state and its validity. A missing record stays missing |
| `Label.withholds` | These records are real but not fit for this use | Not valid for the use on every turbine holding the label, in every analysis; the waking state is kept |
| `AnalysisSpec.include_labels`, `exclude_labels` | This question is about these records | Selects the subjects' records of that one analysis; references keep theirs |
| `AnalysisSpec.period` | This question is about this time | No record outside `[start, end)` is compared; earlier records stay available as history |

A modification's installation windows and phases in neither state do not leave records out by
themselves. They put records in neither state, so that they are on neither side of a comparison.

## AnalysisSpec

One question asked of the facts.

| Field | Default | Meaning |
|---|---|---|
| `name` | | The analysis's name, for output folders and warnings |
| `changes` | | The name of the modification measured, or several names, stored as a tuple. The planner measures several together; a method measures one |
| `subjects` | every turbine the modification affects | The turbines measured, together |
| `references` | every turbine unchanged over the period | The candidate references: turbines, and masts or LiDARs by name |
| `period` | `(None, None)` | `(start, end)`, either side `None` for open |
| `include_labels` | none | Only a subject's records holding all of these labels are compared |
| `exclude_labels` | none | No subject's record holding any of these labels is compared |
| `report` | both | The uplifts wanted: `"aep"`, `"campaign"` or both |
| `combination` | `"inverse_variance"` | How a group of subjects' uplifts combine into the analysis's |
| `placebo_timing` | none | Toggle only: a toggle that a reference turbine never applied, to measure it as a placebo |
| `mode` | `None` | `"prepost"` or `"toggle"`; `None` is toggle when a measured modification toggles a subject within the period, prepost otherwise. A trial followed by a rollout is measured either way: the trial with `"toggle"`, the rollout with `"prepost"` |
| `plan_settings` | `DEFAULT_PLAN_SETTINGS` | How each subject's span and power references are chosen (`wind_up.analysis_period.PlanSettings`). A campaign with less than three months before its changeover needs a lower `min_side` |

**Subjects and references.** A subject must be a turbine the analysis's modification affects, and
no turbine is both subject and reference. A default reference is a turbine that holds one constant
on or off state under every modification over the period, so a turbine modified before the period
starts can serve. A method may screen the candidates further.

**The two uplifts.** The AEP uplift is the uplift in annual energy. The campaign uplift is the
uplift over the records compared. A campaign much shorter than a year, or records selected by a
label, usually support only the campaign uplift; a method that cannot give a figure returns NaN
and a warning that says why.

**Combination.** `"inverse_variance"` weights each subject's uplift by the inverse of its
variance. It suits one modification on turbines that do not interact. `"net"` is the uplift of the
subjects' energy together. It suits turbines that interact, such as a wake-steering pair, where one
turbine gives up energy for another to gain more.

**Placebo toggles.** `placebo_timing` maps a turbine to a `ToggleSchedule` or toggle frame it
never applied. The turbine must be one of the analysis's turbine references and must not be
affected by the modification. It is measured as a subject against that timing, with the analysis's other
references as its references, and it stays a reference of the real subjects. Its row of
`per_turbine` is marked `placebo` and is left out of the analysis's uplift, of `actual_energy`
and of `combine_subjects`. A placebo that reads far from zero, against its sigma, questions the
analysis; `combine_placebos` gives the placebo turbines' uplift together.

### Planning an analysis

`facts.plan(analysis)` gives each subject its span and power references from the change timelines,
and returns a `Plans`: `plans` (subject to `AnalysisPlan`), `unplanned` (subject to the reason) and
`warnings`. In a prepost analysis, subjects that share a changeover and power references are given
one span where that adds no valid record to any of them, so a method compares them together.

To inspect how an analysis is set up, read three files. `facts.write_timeline(out_dir)` writes
`timeline.csv`, every turbine's changes as wind-up resolved them. `facts.write_validity(out_dir)`
writes `validity.csv`, what each operating state and label in the timeline withholds: whether its
records are valid for northing and for uplift, and a state's waking state. `plans.write(out_dir)` writes
`plans.csv`, a row per subject with its before and after periods, the valid days in each and its
power references, or the reason it is unplanned. A method given an `out_dir` writes all three there itself,
the plans as `<analysis name>_plans.csv`.

- **Prepost.** A subject's changeover runs from its last record with every measured modification
  off to its first with all of them on, within `period`; a toggle phase counts as part of the
  changeover. A subject with no such switch, or more than one, is unplanned with a high warning
  that asks for a `period` holding one switch. The span is searched for around the changeover by
  `plan_settings`: inside `period`, and between the nearest switches of the subject's other
  modifications, so an earlier change bounds its start and a later change its end.
- **Toggle.** A subject's span is its toggle phase within `period`. A switch of another
  modification inside it cuts the span to the longest stretch between switches, with a medium
  warning. The power references are chosen as for prepost: the best-ranked `k` eligible candidates, with the pool rule reported.
  A toggle analysis measures one modification.
- **Candidates and eligibility.** The candidates are the analysis's turbine references, or every
  other turbine. A candidate is eligible when no modification switches it inside the span, so one
  changed before the span can serve, when it is valid for uplift over `reference_share` of the
  subject's valid records in the span, and when it is within `max_reference_distance_d`.
- **What only removes records.** Operating conditions, data issues and the analyst's labels make
  records not valid for uplift, which shortens a side without ending the span.

`plan(analysis, spans={subject: (start, end)})` uses a span as given instead of searching for one;
with `force_references=True` the candidates with a change overlapping the span, and valid for
uplift over enough of it, are added to the best-ranked `k` as power references (the plan's
`forced`).

## Methods and their output

A method is anything with a `name` and `estimate(facts, analyses) -> list[AnalysisOutput]`
(`wind_up.method.Method`). A configuration or facts a method refuses for every subject raises
`wind_up.MethodConfigurationError`. One subject that cannot be measured is left unmeasured, with a
warning, and the others are answered.

**One run of a wind farm.** `wind_up.run(facts, analyses, methods=[...])` is the recommended way to
call methods. It finds the north offsets once when the facts declare none (naming the reanalysis
node to anchor to with `reanalysis=` when the facts hold several), gives every method the same facts,
and returns a `FarmRun`:

| Field | Holds |
|---|---|
| `facts` | The facts every method received, with the north offsets found |
| `outputs` | Per method name, its `AnalysisOutput` per analysis, in order |
| `failures` | Per method that failed for a reason other than its configuration, the error; the other methods still answer |
| `warnings` | The run's own warnings: the northing found or why none was, and each failure |

With `out_dir=`, the northing found is written with its plots under `northing/`. Declared north
offsets are used as given. A method called on its own, on facts without north offsets, reads the
nacelle positions as they are.

| Method | Import | Modifications | Status |
|---|---|---|---|
| Toggle energy ratio | `wind_up.methods.ToggleEnergyRatioMethod` | toggle | In the installed package |
| Binned power curve (the wind-up 0.x method) | `wind_up.methods.BinnedPowerCurveMethod` | prepost and toggle | In the installed package |
| Power model (the v1 method, [described here](v1/method.md)) | `benchmarking.baselines.power_model.PowerModelMethod` | prepost and toggle | In the repository only; moves to `wind_up.methods` before 1.0. The [YAML campaign run](running-a-campaign.md) uses it |

Not every method reads every part of an analysis. The toggle energy ratio and the binned power
curve read `include_labels`, `exclude_labels` and `placebo_timing`; the power model raises when an
analysis gives any of them. Nothing imported from `benchmarking` is part of the product: those
imports change when the methods move.

The toggle energy ratio and the binned power curve plan each analysis (`facts.plan`), so they need
the turbine table's `rotor_diameter_m`, and a subject that cannot be planned is a row of NaN with the
planner's reason as a high warning.

- **Toggle energy ratio.** It measures toggle analyses only. Each subject is measured over its own
  toggle phase against its plan's power references, so subjects whose toggles start, stop or are
  interrupted on different dates are each measured over their own.
- **Binned power curve.** Subjects that share a plan are compared together, with the plan's power
  references, after one v0 preprocessing of the facts' whole record, shared by every analysis and
  report of the call and independent of them. A prepost before period runs
  from the plan's start to the changeover and the after period from the changeover's end to the
  plan's end; the option `years_offset_for_pre_period` keeps wind-up 0.x's dates instead
  ([migrating from 0.x](migrating-from-0.x.md)). Each subject's sigma is its own. In a prepost
  analysis each reference v0 tests against the group's other references is a placebo row. One group
  of several subjects gives v0's total uplift of the group; several groups give `combine_subjects`
  by the analysis's `combination`.

`AnalysisOutput`:

| Field | Meaning |
|---|---|
| `analysis` | The analysis answered |
| `aep_uplift`, `aep_sigma` | The subjects' uplift in annual energy, together, as a fraction, and its 1-sigma |
| `campaign_uplift`, `campaign_sigma` | The subjects' uplift over the records compared, and its 1-sigma |
| `per_turbine` | One row per subject, then per placebo turbine: `turbine`, the four figures, `actual_energy`, `hours_on`, `hours_off`, `placebo`, and `placebo_for`, the subjects whose plan a placebo row used. A turbine that could not be measured is a row of NaN. `BinnedPowerCurveMethod` adds what it made each sigma from: `aep_sigma_test`, the turbine's own, and `aep_sigma_ref`, the reference-vs-reference floor of its group, with the `campaign_` ones; the sigma is the larger |
| `per_reference` | One row per subject and reference, from a method that works pairwise |
| `by_condition` | Per-condition estimates: `condition`, `condition_bin`, `p50_uplift` and optionally `sigma_uplift` |
| `labeled_rows` | Every subject's records with the method's selection |
| `reference_uplifts`, `screen_passes`, `selection_accounting`, `uncertainty_diagnostics` | A method's own diagnostics; `None` from a method that has none |
| `warnings` | The analysis warnings the estimate raised |
| `plans` | Each subject's plan, from a method that plans; `None` otherwise |
| `actual_energy` | The energy the subjects produced with the modification on |

A figure is NaN when it was not asked for or the method cannot give it; `warnings` says which.

## Combining

`wind_up.combine(outputs)` combines several analyses' outputs,
`wind_up.combine_subjects(output)` the subjects of one output, and
`wind_up.combine_placebos(output)` its placebo turbines, to check that together they read zero
within their sigma. All three take
`combination="net"` (the default) or `"inverse_variance"` and return a `CombinedUplift`.

- `net` weights by energy: the total actual energy over the total energy without the modification,
  less one. Each output or subject needs an `actual_energy`.
- `inverse_variance` weights each uplift by the inverse of its variance. Each needs a positive
  sigma.

Each sigma is given twice, as `aep_sigma_independent` and `aep_sigma_correlated` (and the same
for `campaign`): with the errors of the parts independent, and with them fully correlated, as when
they share a reference. For an `inverse_variance` combination `aep_sigma` and `campaign_sigma` give
the mean of the two; for `net` they are NaN and the two ends are the range. `outputs` is the table
of what was combined, and `warnings` holds the parts' warnings and the combination's own.

## Warnings

Facts, methods and combinations report through `AnalysisWarning(severity, step, turbine,
message)`. High questions the headline, medium changed the inputs of a measurement without
questioning its result, and low is for the analyst's attention only. `step` is the step of
[the method](v1/method.md) that raised it and `turbine` is `"all"` when it is against the farm.

`facts.warnings()` holds the facts' own, such as records without an availability counter or a
toggle frame that does not fit its cycle. `output.warnings` holds those of one estimate.
`wind_up.analysis_warnings.ranked` sorts warnings by severity and `warnings_frame` tabulates them.

## A minimal run

A toggle on one turbine of three, on made-up records, to show the shape of a run. The records are
long-format SCADA on a time index with `turbine`, `power_kw` and `ready_s` columns.

```python
import numpy as np
import pandas as pd

from wind_up import AnalysisSpec, Change, WindFarmFacts
from wind_up.methods import ToggleEnergyRatioMethod
from wind_up.schema import ColumnSchema
from wind_up.toggle import ToggleSchedule

timebase = pd.Timedelta(minutes=10)
index = pd.date_range("2024-01-01", "2024-03-01", freq=timebase, tz="UTC", inclusive="left", name="timestamp")
rng = np.random.default_rng(0)
farm_power = 600 + 300 * np.sin(np.arange(len(index)) / 500) + rng.normal(0, 30, len(index))
records = pd.concat(
    [
        pd.DataFrame(
            {"turbine": name, "power_kw": farm_power + rng.normal(0, 20, len(index)), "ready_s": 600.0}, index=index
        )
        for name in ["T1", "T2", "T3"]
    ]
)
turbines = pd.DataFrame(
    {
        "name": ["T1", "T2", "T3"],
        "latitude": [55.0, 55.0, 55.0],
        "longitude": [-3.0, -2.995, -2.99],
        "rated_power_kw": 2000.0,
        "rotor_diameter_m": 90.0,
    }
)
controller = Change(
    name="controller",
    kind="modification",
    turbines=["T1"],
    timing=ToggleSchedule(period=pd.Timedelta(hours=2), start=pd.Timestamp("2024-01-08", tz="UTC")),
    settling_time=timebase,
)
facts = WindFarmFacts(
    records=records,
    columns=ColumnSchema(turbine="turbine", active_power="power_kw", availability="ready_s"),
    timebase=timebase,
    turbines=turbines,
    changes=[controller],
)
analysis = AnalysisSpec(name="controller on T1", changes="controller", report="campaign")

(output,) = ToggleEnergyRatioMethod().estimate(facts, [analysis])
print(f"{output.campaign_uplift:+.2%} ± {output.campaign_sigma:.2%}")
for warning in [*facts.warnings(), *output.warnings]:
    print(warning.severity, warning.message)
```

`subjects` and `references` are left to their defaults here: T1 is measured against T2 and T3.
