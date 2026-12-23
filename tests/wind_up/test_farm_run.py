"""Tests for the farm run: northing once, then every method on the same facts and analyses."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd
import pytest

import wind_up
from tests.wind_up import facts_fixtures as fx
from wind_up import farm_run
from wind_up.analysis import AnalysisOutput, AnalysisSpec
from wind_up.facts import Reanalysis, WindFarmFacts
from wind_up.method import MethodConfigurationError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

COLS = dataclasses.replace(fx.COLS, nacelle_position="yaw")
FOUND = [("T1", fx.START, 12.0), ("T2", fx.START, -3.0)]
ANALYSIS = AnalysisSpec(name="blades", changes="blades")


@dataclass
class Recorder:
    """A method that records the facts it was given and answers each analysis with an uplift."""

    name: str = "recorder"
    uplift: float = 0.01
    seen: list[WindFarmFacts] = field(default_factory=list)

    def estimate(self, facts: WindFarmFacts, analyses: Sequence[AnalysisSpec]) -> list[AnalysisOutput]:
        self.seen.append(facts)
        return [AnalysisOutput(analysis=a, campaign_uplift=self.uplift) for a in analyses]


@dataclass
class Failing:
    name: str = "failing"
    error: Exception = field(default_factory=lambda: RuntimeError("no data"))

    def estimate(self, facts: WindFarmFacts, analyses: Sequence[AnalysisSpec]) -> list[AnalysisOutput]:  # noqa: ARG002
        raise self.error


def _reanalysis(name: str = "ERA5") -> Reanalysis:
    index = pd.date_range(fx.START, periods=6, freq="1h", tz="UTC")
    return Reanalysis(name=name, latitude=57.5, longitude=-3.0, records=pd.DataFrame({"wd": 180.0}, index=index))


def _facts(**fields: object) -> WindFarmFacts:
    """Facts with a nacelle position and one reanalysis node, declaring no north offsets."""
    given: dict[str, object] = {"columns": COLS, "reanalysis": [_reanalysis()], **fields}
    return fx.facts(fx.records().assign(yaw=200.0), **given)


@pytest.fixture
def discovery(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace the discovery with one returning ``FOUND``; return the keyword arguments of each call."""
    calls: list[dict] = []

    def fake(facts: WindFarmFacts, **kwargs: object) -> list:  # noqa: ARG001
        calls.append(kwargs)
        return list(FOUND)

    monkeypatch.setattr(farm_run, "discover_north_offsets", fake)
    return calls


class TestNorthing:
    def test_offsets_are_found_once_and_given_to_every_method(self, discovery: list[dict]) -> None:
        first, second = Recorder(name="a"), Recorder(name="b")

        result = wind_up.run(_facts(), [ANALYSIS], methods=[first, second])

        assert len(discovery) == 1
        assert list(first.seen[0].north_offsets) == FOUND
        assert second.seen[0] is first.seen[0]
        assert result.facts is first.seen[0]
        assert [(w.severity, w.step) for w in result.warnings] == [("low", farm_run.NORTHING_STEP)]

    def test_declared_offsets_are_used_as_given(self, discovery: list[dict]) -> None:
        declared = [("T1", fx.START, 5.0)]
        facts = _facts(north_offsets=declared)
        method = Recorder()

        result = wind_up.run(facts, [ANALYSIS], methods=[method])

        assert discovery == []
        assert method.seen[0] is facts
        assert result.warnings == []

    def test_without_a_nacelle_position_the_methods_run_and_a_warning_says_so(self, discovery: list[dict]) -> None:
        method = Recorder()

        result = wind_up.run(fx.facts(reanalysis=[_reanalysis()]), [ANALYSIS], methods=[method])

        assert discovery == []
        assert list(method.seen[0].north_offsets) == []
        assert [w.severity for w in result.warnings] == ["medium"]
        assert "nacelle position" in result.warnings[0].message

    def test_without_reanalysis_the_methods_run_and_a_warning_says_so(self, discovery: list[dict]) -> None:
        result = wind_up.run(_facts(reanalysis=[]), [ANALYSIS], methods=[Recorder()])

        assert discovery == []
        assert "no reanalysis" in result.warnings[0].message

    def test_several_nodes_need_one_named(self, discovery: list[dict]) -> None:
        facts = _facts(reanalysis=[_reanalysis("a"), _reanalysis("b")])

        unnamed = wind_up.run(facts, [ANALYSIS], methods=[Recorder()])
        named = wind_up.run(facts, [ANALYSIS], methods=[Recorder()], reanalysis="b")

        assert "['a', 'b']" in unnamed.warnings[0].message
        assert [call["reanalysis"] for call in discovery] == ["b"]
        assert list(named.facts.north_offsets) == FOUND

    def test_the_northing_found_is_written_under_the_out_dir(self, discovery: list[dict], tmp_path: Path) -> None:
        wind_up.run(_facts(), [ANALYSIS], methods=[Recorder()], out_dir=tmp_path)
        wind_up.run(_facts(), [ANALYSIS], methods=[Recorder()])

        assert (discovery[0]["out_dir"], discovery[0]["plots"]) == (tmp_path / farm_run.NORTHING_DIR, True)
        assert (discovery[1]["out_dir"], discovery[1]["plots"]) == (None, False)


class TestMethods:
    def test_each_method_answers_every_analysis_in_order(self, discovery: list[dict]) -> None:  # noqa: ARG002
        other = AnalysisSpec(name="again", changes="blades")

        result = wind_up.run(
            _facts(), [ANALYSIS, other], methods=[Recorder(name="a", uplift=0.01), Recorder(name="b", uplift=0.02)]
        )

        assert list(result.outputs) == ["a", "b"]
        assert [o.analysis.name for o in result.outputs["b"]] == ["blades", "again"]
        assert [o.campaign_uplift for o in result.outputs["b"]] == [0.02, 0.02]
        assert result.failures == {}

    def test_a_failing_method_is_recorded_and_the_others_answer(self, discovery: list[dict]) -> None:  # noqa: ARG002
        result = wind_up.run(_facts(), [ANALYSIS], methods=[Failing(), Recorder()])

        assert list(result.outputs) == ["recorder"]
        assert result.failures == {"failing": "RuntimeError: no data"}
        assert [(w.severity, w.message) for w in result.warnings if w.step == farm_run.MEASURE_STEP] == [
            ("high", "failing failed: RuntimeError: no data")
        ]

    def test_a_configuration_error_fails_the_run(self, discovery: list[dict]) -> None:  # noqa: ARG002
        method = Failing(error=MethodConfigurationError("needs a rotor diameter"))

        with pytest.raises(MethodConfigurationError, match="rotor diameter"):
            wind_up.run(_facts(), [ANALYSIS], methods=[method, Recorder()])

    def test_repeated_method_names_are_refused(self) -> None:
        with pytest.raises(ValueError, match="'recorder'"):
            wind_up.run(_facts(), [ANALYSIS], methods=[Recorder(), Recorder()])

    def test_an_analysis_of_an_unknown_change_is_refused_before_northing(self, discovery: list[dict]) -> None:
        with pytest.raises(KeyError, match="paint"):
            wind_up.run(_facts(), [AnalysisSpec(name="x", changes="paint")], methods=[Recorder()])

        assert discovery == []
