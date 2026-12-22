# Migrating from wind-up 0.x

From 1.0 the `res-wind-up` distribution holds two packages:

- `wind_up` is the v1 interface: facts, analyses and methods ([the facts API](facts-api.md)).
- `wind_up_v0` is the 0.x code. Everything that 0.x called `wind_up` is here.

## What breaks, and the fix

**Almost every 0.x import path changes.** Replace `wind_up` with `wind_up_v0`; the three modules
that are exceptions are listed below. `wind_up_v0` holds every 0.x module, so replacing the name
everywhere is always right:

```python
# 0.x
from wind_up.interface import AssessmentInputs
from wind_up.main_analysis import run_wind_up_analysis
from wind_up.models import PlotConfig, WindUpConfig

# 1.0
from wind_up_v0.interface import AssessmentInputs
from wind_up_v0.main_analysis import run_wind_up_analysis
from wind_up_v0.models import PlotConfig, WindUpConfig
```

The configuration and the YAML files are the same. Numerical results are unchanged unless the
analysis sets `optimize_northing_corrections`.

**The per-test/per-reference results CSVs name their first column.** Both `results_interim.csv` and
the timestamped results file label the pair processing order `pair_index`. Read 0.x and 1.0 files
with `pd.read_csv(path, index_col=0)` to use the first column as an index in both versions.

**An old path fails on import, with the new path in the message.** Importing a 0.x module path
such as `wind_up.models` or `wind_up.plots.detrend_plots` raises an `ImportError`:

```
ImportError: wind_up.models is a res-wind-up 0.x path. From 1.0 the 0.x code is the wind_up_v0 package: use wind_up_v0.models.
```

Three modules exist in both packages: `wind_up.circular_math`, `wind_up.era5` and
`wind_up.northing`. The first two hold every 0.x name, so imports from them keep working. A 0.x
name of `wind_up.northing` raises the same `ImportError`, naming `wind_up_v0.northing`.

### The northing optimiser gives different corrections

**`optimize_northing_corrections: true` finds a different northing table from 0.7.** The 0.x
optimiser is replaced by the estimator of [the v1 northing method](northing.md): each turbine is
anchored to reanalysis and then northed against the wind farm's direction, as before, but the
changepoints and offsets come from the new search. On the same data the table can differ in the
number of changepoints, their dates and their offsets, and the uplift moves with it, usually
slightly.

To keep the northing of an existing 0.7 analysis, give its corrections instead of optimising
again: a 0.7 run writes them to `optimized_northing_corrections.yaml` in its output folder, in the
form `northing_corrections_utc` reads. Set `northing_corrections_utc` to that list (or `!include`
the file) and remove `optimize_northing_corrections`. Either way, look at the northing plots of
the first 1.0 run; a short segment far from its neighbours deserves a second look.

**A package that depends on 0.x without an upper bound installs 1.0.** A requirement such as
`res-wind-up>=0.7` picks up 1.0 on a fresh install, and the package then fails at its first
`wind_up` import. Until the package is migrated, pin it:

```
res-wind-up<1
```

**Type checking sees the real annotations.** 1.0 ships a `py.typed` marker, so mypy and other type
checkers no longer treat the package as untyped. A downstream type check can report mismatches in
code that has not changed. They were there before; they were not checked.

## Running the 0.x method from the v1 interface

The 0.x method, the binned power curve, also runs from v1 facts and analyses as
`wind_up.methods.BinnedPowerCurveMethod`,
so one declaration of a wind farm can be answered by it and by the v1 methods. The
[SMARTEOLE notebook](../examples/smarteole_example.ipynb) and
[`examples/wedowind_example.py`](../examples/wedowind_example.py) do this.

On this route some things that were configuration in 0.x come from the facts instead:

- **Downtime.** v0 filters downtime by a `ShutdownDuration` column. When the records have none,
  it is derived as the record's period less the availability counter, and is missing where the
  counter is. To keep a downtime definition of your own, give the records a
  `ShutdownDuration` column before building the facts; it is then used as given.
- **Northing.** The facts' declared `north_offsets` are used, not v0's own northing corrections,
  and the option `optimize_northing_corrections` is refused. With no declared offsets,
  `wind_up.run` finds them once before the methods run; a method called on its own reads the
  nacelle positions as they are and says so in a warning.
- **Preprocessing.** v0 preprocesses the facts' whole record once, whatever the analyses. To
  reproduce a 0.x result, give records that start at its long-term period and end with its analysis.
- **Dates and references** come from each subject's plan (`facts.plan`): the before period runs
  from the plan's start to the changeover, the after period from the changeover's end to the plan's
  end, and the references are the plan's power references. The options `years_offset_for_pre_period`
  and `prepost` keep 0.x's dates: the after period ends with the analysis's `period`, and the
  before period is the after period that many years earlier, or `prepost` as given. The before
  period must not start before the analysis's `period` (or the plan, when the period is open).
- **Staggered subjects** are compared in groups that share a plan, after one preprocessing over every
  group's records. Each subject's sigma is v0's `sigma`: its own `sigma_test`, no less than its
  group's `sigma_ref`. Both are beside it (`aep_sigma_test`, `aep_sigma_ref` and the `campaign_`
  ones), and the analysis's sigma is the same however the subjects are grouped. In a prepost analysis, each
  reference v0 tests against the group's other references is a placebo row, so `combine_placebos`
  works for prepost analyses too.
- **Test turbines, toggle signal and settling time** come from the modification (a `Change` of kind
  `"modification"`) and the analysis.
- **Exclusion periods** are data issues withholding `"all"` (`Change(kind="data_issue", ...)`), and
  each modification's installation windows.

The method's own options are the remaining fields of v0's `WindUpConfig` and `TurbineType`. Results
can differ a little from a 0.x run of the same data for these reasons; the notebook states the
differences it sees. The bundled method reproduces wind-up 0.7.1. Its bootstrap uncertainty differs
from 0.5.x's, so against 0.5.x each turbine's uplift can differ by a few tenths of a percentage
point and a campaign's headline by under 0.1 pp.