"""One run of a wind farm's facts: northing once, then every method on the same facts and analyses."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from wind_up.analysis_warnings import AnalysisWarning
from wind_up.method import MethodConfigurationError
from wind_up.northing_step import discover_north_offsets

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from wind_up.analysis import AnalysisOutput, AnalysisSpec
    from wind_up.facts import WindFarmFacts
    from wind_up.method import Method

logger = logging.getLogger(__name__)

NORTHING_STEP = 4
MEASURE_STEP = 10
NORTHING_DIR = "northing"


@dataclass
class FarmRun:
    """What :func:`run` gives.

    :param facts: the facts every method received, with the north offsets found when none were declared
    :param outputs: per method name, its output per analysis, in the analyses' order; a method that
        failed has no entry
    :param failures: per method name that failed, the error
    :param warnings: the run's own warnings; each method's are in its outputs
    """

    facts: WindFarmFacts
    outputs: dict[str, list[AnalysisOutput]] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    warnings: list[AnalysisWarning] = field(default_factory=list)


def run(
    facts: WindFarmFacts,
    analyses: Sequence[AnalysisSpec],
    *,
    methods: Sequence[Method],
    reanalysis: str | None = None,
    out_dir: Path | None = None,
) -> FarmRun:
    """Answer ``analyses`` of ``facts`` with each of ``methods``, on one northing.

    Facts declaring no north offsets get those found by
    :func:`~wind_up.northing_step.discover_north_offsets`, once, before any method runs; without a
    nacelle position or a reanalysis node to anchor to, the methods run without northing and a
    warning says so. Declared offsets are used as given.

    A method raising :class:`~wind_up.method.MethodConfigurationError` fails the run. A method
    failing otherwise is recorded in ``failures`` and the others still answer.

    :param methods: the methods, each with its own name
    :param reanalysis: the reanalysis node northing anchors to; may be left out when the facts hold one
    :param out_dir: when given, the northing found is written with its plots under ``northing``
    """
    names = [method.name for method in methods]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        msg = f"each method needs its own name; {repeated} are repeated"
        raise ValueError(msg)
    for analysis in analyses:
        facts.check(analysis)
    result = FarmRun(facts=facts)
    if not facts.north_offsets:
        result.facts = _with_northing(facts, reanalysis=reanalysis, out_dir=out_dir, warnings=result.warnings)
    for method in methods:
        answer = _answer(method, result.facts, analyses)
        if isinstance(answer, str):
            result.failures[method.name] = answer
            message = f"{method.name} failed: {answer}"
            result.warnings.append(AnalysisWarning(severity="high", step=MEASURE_STEP, turbine="all", message=message))
        else:
            result.outputs[method.name] = answer
    return result


def _answer(method: Method, facts: WindFarmFacts, analyses: Sequence[AnalysisSpec]) -> list[AnalysisOutput] | str:
    """Return the method's outputs, or the error when it fails for a reason other than its configuration."""
    try:
        return method.estimate(facts, analyses)
    except MethodConfigurationError:
        raise
    except Exception as error:
        logger.exception("%s failed", method.name)
        return f"{type(error).__name__}: {error}"


def _with_northing(
    facts: WindFarmFacts, *, reanalysis: str | None, out_dir: Path | None, warnings: list[AnalysisWarning]
) -> WindFarmFacts:
    """Return ``facts`` declaring the north offsets found, or unchanged with a warning when none can be."""
    reason = None
    if facts.columns.nacelle_position is None:
        reason = "the records have no nacelle position"
    elif not facts.reanalysis:
        reason = "the facts hold no reanalysis"
    elif reanalysis is None and len(facts.reanalysis) > 1:
        reason = f"the facts hold several reanalysis nodes; name one of {sorted(n.name for n in facts.reanalysis)}"
    if reason is not None:
        message = f"no north offsets are declared and none were found: {reason}; the methods run without northing"
        warnings.append(AnalysisWarning(severity="medium", step=NORTHING_STEP, turbine="all", message=message))
        return facts
    offsets = discover_north_offsets(
        facts,
        reanalysis=reanalysis,
        out_dir=None if out_dir is None else out_dir / NORTHING_DIR,
        plots=out_dir is not None,
    )
    message = f"no north offsets were declared; {len(offsets)} found from the records are used by every method"
    warnings.append(AnalysisWarning(severity="low", step=NORTHING_STEP, turbine="all", message=message))
    return replace(facts, north_offsets=offsets)
