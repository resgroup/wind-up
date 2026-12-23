"""wind-up v1 package.

The v1 uplift tool. Under construction: the composed method and public API land in a
later workstream. For now this package exposes the distribution version and the farm-level
aggregation of per-turbine uplift estimates.
"""

from importlib.metadata import version

from wind_up import _v0_paths
from wind_up.analysis import (
    AnalysisOutput,
    AnalysisSpec,
    CombinedUplift,
    combine,
    combine_placebos,
    combine_subjects,
)
from wind_up.change import Change
from wind_up.facts import NonTurbineMeasurement, Reanalysis, WindFarmFacts
from wind_up.farm import FarmUplift, TurbineUplift, farm_uplift
from wind_up.farm_run import FarmRun, run
from wind_up.labels import Label
from wind_up.method import MethodConfigurationError

__version__ = version("res-wind-up")

_v0_paths.install()

__all__ = [
    "AnalysisOutput",
    "AnalysisSpec",
    "Change",
    "CombinedUplift",
    "FarmRun",
    "FarmUplift",
    "Label",
    "MethodConfigurationError",
    "NonTurbineMeasurement",
    "Reanalysis",
    "TurbineUplift",
    "WindFarmFacts",
    "__version__",
    "combine",
    "combine_placebos",
    "combine_subjects",
    "farm_uplift",
    "run",
]
