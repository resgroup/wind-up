"""Tests for the toggle energy ratio method answering analyses of wind farm facts."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from tests.wind_up.record_states import generic_states
from wind_up.analysis import AEP, CAMPAIGN, NET, PER_TURBINE_COLUMNS, AnalysisSpec
from wind_up.analysis_period import PlanSettings
from wind_up.change import Change
from wind_up.facts import WindFarmFacts
from wind_up.labels import Label
from wind_up.method import MethodConfigurationError
from wind_up.methods.toggle_energy_ratio import ToggleEnergyRatioMethod
from wind_up.subject import COMBINE_STEP, MEASURE_STEP, SubjectMeasurement, SubjectRecords
from wind_up.toggle import build_toggle_df

if TYPE_CHECKING:
    from pathlib import Path

    from wind_up.schema import ColumnSchema

from .test_toggle_energy_ratio import _COLUMNS, _CYCLE, _DATUM, _RATED_KW, _TURBINE_COL, _noisy_toggle_case

_POWER = _COLUMNS.active_power


def _turbines(names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": names,
            "latitude": [57.5 + 0.005 * i for i in range(len(names))],
            "longitude": -3.0,
            "rated_power_kw": _RATED_KW,
            "rotor_diameter_m": 100.0,
        }
    )


def _facts(scada: pd.DataFrame, *, subjects: tuple[str, ...] = ("T1",), **fields: object) -> WindFarmFacts:
    _, schedule = _noisy_toggle_case()
    names = list(pd.unique(scada[_TURBINE_COL]))
    fields.setdefault("changes", [Change(name="control", kind="modification", turbines=subjects, timing=schedule)])
    return WindFarmFacts(
        records=scada,
        columns=_COLUMNS,
        timebase=pd.Timedelta(minutes=10),
        turbines=_turbines(names),
        **fields,  # type: ignore[arg-type]
    )


def _old(
    scada: pd.DataFrame,
    *,
    test: str = "T1",
    references: list[str] | None = None,
    columns: ColumnSchema = _COLUMNS,
    left_out_column: str | None = None,
    **context: object,
) -> SubjectMeasurement:
    """The subject measured on its own records, every other turbine a reference and every record valid by default."""
    _, schedule = _noisy_toggle_case()
    base = SubjectRecords.from_frame(scada, subject=test, timing=schedule, turbine_col=_TURBINE_COL)
    refs = base.candidate_references if references is None else references
    records = SubjectRecords(
        records=generic_states(scada, columns=columns, rated_power_kw=_RATED_KW, timebase=pd.Timedelta(minutes=10)),
        subject=test,
        timing=schedule,
        turbine_col=_TURBINE_COL,
        candidate_references=refs,
        wake_contributors=[t for t in base.valid_for_uplift.columns if t != test and t not in refs],
        valid_for_uplift=context.get("valid_for_uplift", base.valid_for_uplift),  # type: ignore[arg-type]
    )
    return ToggleEnergyRatioMethod(conditions=("power",)).measure(
        records,
        columns=columns,
        toggle_cycle=_CYCLE,
        toggle_datum=_DATUM,
        rated_power_kw=_RATED_KW,
        left_out_column=left_out_column,
    )


def _new(facts: WindFarmFacts, *analyses: AnalysisSpec) -> list:
    return ToggleEnergyRatioMethod(conditions=("power",)).estimate(facts, analyses)  # type: ignore[return-value]


def _second_subject(scada: pd.DataFrame, *, scale: float = 0.9) -> pd.DataFrame:
    """The fixture with a second upgraded turbine T2, T1's records scaled."""
    t2 = scada[scada[_TURBINE_COL] == "T1"].assign(**{_TURBINE_COL: "T2"})
    t2[_POWER] = t2[_POWER] * scale
    return pd.concat([scada, t2]).sort_index(kind="stable")


def test_one_subject_reads_what_the_method_input_reads() -> None:
    scada, _ = _noisy_toggle_case()
    old = _old(scada)
    (out,) = _new(_facts(scada), AnalysisSpec(name="control", changes="control"))
    assert out.campaign_uplift == old.p50_overall
    assert out.campaign_sigma == old.sigma_overall
    by_condition = out.by_condition.drop(columns="turbine").reset_index(drop=True)
    pd.testing.assert_frame_equal(by_condition, old.p50_by_condition.reset_index(drop=True))
    row = out.per_turbine.iloc[0]
    assert list(out.per_turbine.columns) == list(PER_TURBINE_COLUMNS)
    assert row["turbine"] == "T1"
    assert row["campaign_uplift"] == old.p50_overall
    used = old.labeled_rows[old.labeled_rows["used"].astype(bool)]
    assert row["actual_energy"] == pytest.approx(float(used.loc[used["segment"] == "upgraded", _POWER].sum()))
    assert row["hours_on"] == pytest.approx((used["segment"] == "upgraded").sum() / 6)
    assert row["hours_off"] == pytest.approx((used["segment"] == "baseline").sum() / 6)
    assert math.isnan(out.aep_uplift)


def test_an_out_dir_gets_the_timeline_and_the_analysis_plans(tmp_path: Path) -> None:
    scada, _ = _noisy_toggle_case()
    analysis = AnalysisSpec(name="control", changes="control")
    ToggleEnergyRatioMethod(out_dir=tmp_path).estimate(_facts(scada), [analysis])
    assert list(pd.read_csv(tmp_path / "timeline.csv")["turbine"]) == ["T1"]
    assert list(pd.read_csv(tmp_path / "control_plans.csv")["turbine"]) == ["T1"]
    assert "normal operation" in set(pd.read_csv(tmp_path / "validity.csv")["name"])


def test_the_named_references_are_the_ones_used() -> None:
    scada, _ = _noisy_toggle_case()
    old = _old(scada, references=["R2"])
    (out,) = _new(_facts(scada), AnalysisSpec(name="control", changes="control", references=["R2"]))
    assert out.campaign_uplift == old.p50_overall
    assert out.campaign_sigma == old.sigma_overall


def test_a_declared_exclusion_leaves_out_the_turbines_records() -> None:
    scada, schedule = _noisy_toggle_case()
    start, end = pd.Timestamp("2020-01-03", tz="UTC"), pd.Timestamp("2020-01-06", tz="UTC")
    index = pd.DatetimeIndex(pd.unique(scada.index))
    valid = pd.DataFrame(data=True, index=index, columns=["R1", "R2", "T1"])
    valid.loc[(index >= start) & (index < end), "T1"] = False
    old = _old(scada, valid_for_uplift=valid)
    changes = [
        Change(name="control", kind="modification", turbines=["T1"], timing=schedule),
        Change(name="bad data", kind="data_issue", turbines=["T1"], timing=(start, end), withholds="all"),
    ]
    (out,) = _new(_facts(scada, changes=changes), AnalysisSpec(name="control", changes="control"))
    assert out.campaign_uplift == old.p50_overall
    assert out.campaign_sigma == old.sigma_overall
    assert out.campaign_uplift != _old(scada).p50_overall


def test_a_period_restricts_the_records_compared() -> None:
    scada, _ = _noisy_toggle_case()
    start = pd.Timestamp("2020-01-05", tz="UTC")
    old = _old(scada[scada.index >= start])
    (out,) = _new(_facts(scada), AnalysisSpec(name="later", changes="control", period=(start, None)))
    assert out.campaign_uplift == pytest.approx(old.p50_overall, rel=1e-12)
    end = pd.Timestamp("2020-01-10", tz="UTC")
    (cut,) = _new(_facts(scada), AnalysisSpec(name="cut", changes="control", period=(start, end)))
    old_cut = _old(scada[(scada.index >= start) & (scada.index < end)])
    assert cut.campaign_uplift == pytest.approx(old_cut.p50_overall, rel=1e-12)


def test_a_group_is_weighted_by_the_energy_with_the_upgrade_on_and_has_no_group_sigma() -> None:
    scada = _second_subject(_noisy_toggle_case()[0])
    facts = _facts(scada, subjects=("T1", "T2"))
    (out,) = _new(facts, AnalysisSpec(name="both", changes="control", references=["R1", "R2"], combination=NET))
    rows = out.per_turbine.set_index("turbine")
    assert list(rows.index) == ["T1", "T2"]
    assert rows.loc["T1", "campaign_uplift"] == _old(scada, references=["R1", "R2"]).p50_overall
    energy = rows["actual_energy"]
    without = energy / (1 + rows["campaign_uplift"])
    assert out.campaign_uplift == pytest.approx(energy.sum() / without.sum() - 1)
    assert math.isnan(out.campaign_sigma)
    assert any(w.severity == "low" and "no sigma for a group" in w.message for w in out.warnings)
    assert set(out.labeled_rows["turbine"]) == {"T1", "T2"}
    assert set(out.selection_accounting["turbine"]) == {"T1", "T2"}
    assert out.uncertainty_diagnostics.columns[0] == "turbine"


def test_a_group_defaults_to_inverse_variance_without_weighting_placebos() -> None:
    scada, schedule = _noisy_toggle_case()
    other, _ = _noisy_toggle_case(uplift=0.12, noise_frac=0.10)
    t2 = other.loc[other[_TURBINE_COL] == "T1"].assign(**{_TURBINE_COL: "T2"})
    facts = _facts(pd.concat([scada, t2]).sort_index(kind="stable"), subjects=("T1", "T2"))
    analysis = AnalysisSpec(name="both", changes="control", placebo_timing={"R1": schedule}, report=CAMPAIGN)
    (out,) = _new(facts, analysis)
    rows = out.per_turbine.set_index("turbine")
    subjects = rows.loc[["T1", "T2"]]
    uplifts = subjects["campaign_uplift"].to_numpy()
    sigmas = subjects["campaign_sigma"].to_numpy()
    assert uplifts[0] != pytest.approx(uplifts[1])
    assert sigmas[0] != pytest.approx(sigmas[1])
    weights = 1 / sigmas**2
    weighted_sigmas = weights * sigmas / weights.sum()
    assert out.campaign_uplift == pytest.approx(np.average(uplifts, weights=weights))
    assert out.campaign_sigma == pytest.approx((np.linalg.norm(weighted_sigmas) + weighted_sigmas.sum()) / 2)
    assert rows.loc["R1", "placebo"]
    assert not any(w.step == COMBINE_STEP for w in out.warnings)


def test_a_group_with_one_measured_subject_keeps_its_campaign_result(monkeypatch: pytest.MonkeyPatch) -> None:
    scada = _second_subject(_noisy_toggle_case()[0])
    facts = _facts(scada, subjects=("T1", "T2"))
    estimate_one = ToggleEnergyRatioMethod._estimate_one  # noqa: SLF001

    def estimate_with_failure(method: ToggleEnergyRatioMethod, mi: SubjectRecords) -> SubjectMeasurement:
        if mi.subject == "T2":
            msg = "T2 references would need too many subset estimates"
            raise ValueError(msg)
        return estimate_one(method, mi)

    monkeypatch.setattr(ToggleEnergyRatioMethod, "_estimate_one", estimate_with_failure)
    (campaign,) = _new(facts, AnalysisSpec(name="campaign", changes="control", report=CAMPAIGN))
    rows = campaign.per_turbine.set_index("turbine")

    assert rows.loc["T1", "campaign_sigma"] > 0
    assert rows.loc["T2"].drop(labels=["placebo", "placebo_for"]).isna().all()
    assert any(
        w.severity == "high" and w.step == MEASURE_STEP and w.turbine == "T2" and "subset estimates" in w.message
        for w in campaign.warnings
    )
    assert campaign.campaign_uplift == rows.loc["T1", "campaign_uplift"]
    assert campaign.campaign_sigma == rows.loc["T1", "campaign_sigma"]
    assert not any(w.step == COMBINE_STEP for w in campaign.warnings)


def test_a_group_without_every_subjects_sigma_has_no_inverse_variance_headline() -> None:
    scada, schedule = _noisy_toggle_case()
    scada = _second_subject(scada)
    index = pd.DatetimeIndex(scada.index.unique()).sort_values()
    timing = build_toggle_df(index, schedule)
    baseline = timing.index[timing["toggle_off"]]
    scada.loc[(scada[_TURBINE_COL] == "T2") & scada.index.isin(baseline), _POWER] = np.nan
    facts = _facts(scada, subjects=("T1", "T2"))
    campaign, aep = _new(
        facts,
        AnalysisSpec(name="campaign", changes="control", report=CAMPAIGN),
        AnalysisSpec(name="aep", changes="control", report=AEP),
    )
    rows = campaign.per_turbine.set_index("turbine")
    assert rows.loc["T1", "campaign_sigma"] > 0
    assert rows.loc["T2", "actual_energy"] > 0
    assert math.isnan(rows.loc["T2", "campaign_sigma"])
    assert math.isnan(campaign.campaign_uplift)
    assert math.isnan(campaign.campaign_sigma)
    assert any(w.severity == "medium" and "positive sigma" in w.message for w in campaign.warnings)
    assert not any("positive sigma" in w.message for w in aep.warnings)


def test_each_analysis_is_answered_in_order() -> None:
    scada = _second_subject(_noisy_toggle_case()[0])
    facts = _facts(scada, subjects=("T1", "T2"))
    analyses = [AnalysisSpec(name=n, changes="control", subjects=[n], references=["R1", "R2"]) for n in ("T2", "T1")]
    outs = _new(facts, *analyses)
    assert [o.analysis.name for o in outs] == ["T2", "T1"]
    assert [o.per_turbine["turbine"].tolist() for o in outs] == [["T2"], ["T1"]]


def test_no_aep_uplift_is_given_and_a_warning_says_so_when_asked_for() -> None:
    scada, _ = _noisy_toggle_case()
    facts = _facts(scada)
    (both,) = _new(facts, AnalysisSpec(name="x", changes="control"))
    assert any(w.severity == "medium" and "no AEP uplift" in w.message for w in both.warnings)
    (campaign,) = _new(facts, AnalysisSpec(name="x", changes="control", report=CAMPAIGN))
    assert not any("no AEP uplift" in w.message for w in campaign.warnings)
    assert math.isfinite(campaign.campaign_uplift)
    (aep,) = _new(facts, AnalysisSpec(name="x", changes="control", report="aep"))
    assert math.isnan(aep.campaign_uplift)
    assert math.isnan(aep.campaign_sigma)


def test_the_no_aep_uplift_warning_is_raised_once_per_call() -> None:
    scada = _second_subject(_noisy_toggle_case()[0])
    facts = _facts(scada, subjects=("T1", "T2"))
    first = AnalysisSpec(name="first", changes="control", subjects=["T1"], report=CAMPAIGN)
    outs = _new(facts, first, *(AnalysisSpec(name=n, changes="control", subjects=[n]) for n in ("T1", "T2")))
    warned = [sum("no AEP uplift" in w.message for w in out.warnings) for out in outs]
    assert warned == [0, 1, 0]


def test_a_subject_that_cannot_be_measured_is_a_row_of_nan_and_a_warning() -> None:
    scada, _ = _noisy_toggle_case()
    r1 = scada[scada[_TURBINE_COL] == "R1"]
    extra = pd.concat([r1.assign(**{_TURBINE_COL: f"R{i}"}) for i in range(3, 10)])
    facts = _facts(pd.concat([scada, extra]).sort_index(kind="stable"))
    wide = PlanSettings(max_reference_distance_d=100.0)
    (out,) = _new(facts, AnalysisSpec(name="x", changes="control", plan_settings=wide))
    assert math.isnan(out.campaign_uplift)
    assert out.per_turbine["turbine"].tolist() == ["T1"]
    assert out.per_turbine.drop(columns=["turbine", "placebo"]).isna().all(axis=None)
    assert out.by_condition is None
    high = [w for w in out.warnings if w.severity == "high"]
    assert any("subset estimates" in w.message for w in high)
    assert any("measured none of the subjects" in w.message for w in high)


def test_a_configuration_error_fails_the_analysis() -> None:
    scada, _ = _noisy_toggle_case()
    method = ToggleEnergyRatioMethod(pairing_max_gap=pd.Timedelta(minutes=15))
    with pytest.raises(MethodConfigurationError, match="pairing_max_gap"):
        method.estimate(_facts(scada), [AnalysisSpec(name="x", changes="control")])


def test_kept_resamples_are_refused_as_an_analysis_output_does_not_carry_them() -> None:
    scada, _ = _noisy_toggle_case()
    method = ToggleEnergyRatioMethod(keep_resamples=True)
    with pytest.raises(MethodConfigurationError, match="keep_resamples"):
        method.estimate(_facts(scada), [AnalysisSpec(name="x", changes="control")])


def test_a_permanent_upgrade_is_refused() -> None:
    scada, _ = _noisy_toggle_case()
    facts = _facts(scada)
    permanent = Change(name="blades", kind="modification", turbines=["T1"], timing=pd.Timestamp("2020-01-07", tz="UTC"))
    facts = WindFarmFacts(
        records=facts.records,
        columns=facts.columns,
        timebase=facts.timebase,
        turbines=facts.turbines,
        changes=[permanent],
    )
    with pytest.raises(MethodConfigurationError, match="toggle tests only"):
        _new(facts, AnalysisSpec(name="x", changes="blades"))


def test_without_an_availability_role_the_analysis_is_answered_and_warns_of_unlabelled_downtime() -> None:
    scada, _ = _noisy_toggle_case()
    facts = _facts(scada)
    without = WindFarmFacts(
        records=facts.records,
        columns=facts.columns.__class__(turbine=_TURBINE_COL, active_power=_POWER),
        timebase=facts.timebase,
        turbines=facts.turbines,
        changes=facts.modifications,
    )
    (output,) = ToggleEnergyRatioMethod().estimate(
        without, [AnalysisSpec(name="x", changes="control", subjects=["T1"])]
    )
    assert np.isfinite(output.campaign_uplift)
    assert any("downtime could not be labelled" in w.message and w.severity == "medium" for w in output.warnings)


def test_records_left_out_by_a_label_are_filtered_like_excluded_rows() -> None:
    scada, _ = _noisy_toggle_case()
    left_out = (scada.index >= pd.Timestamp("2020-01-03", tz="UTC")) & (
        scada.index < pd.Timestamp("2020-01-05", tz="UTC")
    )
    flagged = scada.assign(flag=left_out & (scada[_TURBINE_COL] == "T1").to_numpy())
    old = _old(flagged, left_out_column="flag")
    facts = _facts(scada.assign(flag=left_out), labels=[Label(name="flag", column="flag")])
    (out,) = _new(facts, AnalysisSpec(name="x", changes="control", exclude_labels=["flag"]))
    assert out.campaign_uplift == old.p50_overall
    assert out.campaign_sigma == old.sigma_overall
    (kept,) = _new(facts, AnalysisSpec(name="x", changes="control", include_labels=["flag"]))
    assert kept.per_turbine["hours_on"].iloc[0] < out.per_turbine["hours_on"].iloc[0]


def test_each_subject_is_measured_by_its_own_toggle_frame() -> None:
    scada = _second_subject(_noisy_toggle_case()[0])
    _, schedule = _noisy_toggle_case()
    index = pd.DatetimeIndex(pd.unique(scada.index)).sort_values()
    own = build_toggle_df(index, schedule)
    reversed_order = own.rename(columns={"toggle_on": "toggle_off", "toggle_off": "toggle_on"})
    frames = {"T1": own, "T2": reversed_order}
    upgrade = Change(name="control", kind="modification", turbines=("T1", "T2"), timing=frames)
    together = AnalysisSpec(name="both", changes="control", references=["R1", "R2"], combination="net")
    (out,) = _new(_facts(scada, changes=[upgrade]), together)
    rows = out.per_turbine.set_index("turbine")
    for subject, frame in frames.items():
        alone = Change(name="control", kind="modification", turbines=(subject,), timing=frame)
        analysis = AnalysisSpec(name=subject, changes="control", references=["R1", "R2"])
        (single,) = _new(_facts(scada, changes=[alone]), analysis)
        assert rows.loc[subject, "campaign_uplift"] == single.campaign_uplift
    assert rows.loc["T1", "campaign_uplift"] > 0
    assert rows.loc["T2", "campaign_uplift"] < 0


def test_a_placebo_turbine_is_measured_against_its_timing_and_left_out_of_the_uplift() -> None:
    scada, schedule = _noisy_toggle_case()
    index = pd.DatetimeIndex(pd.unique(scada.index)).sort_values()
    facts = _facts(scada)
    plain = AnalysisSpec(name="control", changes="control", references=["R1", "R2"])
    (without,) = _new(facts, plain)
    placebo = AnalysisSpec(
        name="control",
        changes="control",
        references=["R1", "R2"],
        placebo_timing={"R1": build_toggle_df(index, schedule)},
    )
    (out,) = _new(facts, placebo)
    rows = out.per_turbine.set_index("turbine")
    assert list(rows.index) == ["T1", "R1"]
    assert rows["placebo"].tolist() == [False, True]
    assert out.campaign_uplift == without.campaign_uplift
    assert rows.loc["T1", "campaign_uplift"] == without.campaign_uplift
    assert rows.loc["R1", "campaign_uplift"] == pytest.approx(0.0, abs=1e-9)


def test_subjects_with_different_toggle_phases_are_each_measured_over_their_own() -> None:
    scada, schedule = _noisy_toggle_case()
    scada = _second_subject(scada)
    index = pd.DatetimeIndex(scada.index.unique()).sort_values()
    rollout = index[len(index) // 2]
    control = Change(
        name="control",
        kind="modification",
        turbines=["T1", "T2"],
        timing={"T1": schedule, "T2": [(index[0], schedule), (rollout, "on")]},
    )
    facts = _facts(scada, subjects=("T1", "T2"), changes=[control])
    (out,) = _new(facts, AnalysisSpec(name="both", changes="control", references=["R1", "R2"]))
    assert out.plans["T1"].end > rollout
    assert out.plans["T2"].end == rollout
    measured = out.labeled_rows[out.labeled_rows["used"]]
    assert measured.loc[measured["turbine"] == "T2"].index.max() < rollout
    assert measured.loc[measured["turbine"] == "T1"].index.max() > rollout
