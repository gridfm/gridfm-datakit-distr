"""Temporal state-estimation evaluation: trajectories of the hand-built four-wire feeder solved
exactly, scored step by step through the snapshot evaluator; staleness bins, key validation and
the rolling-against-snapshot comparison."""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.state_estimation import EstimateStatus
from gridfm_datakit_distr.evaluation.temporal_state_estimation import (
    TemporalComparisonReport,
    TemporalDSSEEvaluationReport,
    TemporalEstimateInput,
    TemporalReferenceStep,
    compare_temporal_estimators,
    evaluate_temporal_dsse,
)
from gridfm_datakit_distr.measurements.temporal_types import TemporalKey
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.pairs import pair_nominal_v
from tests.test_evaluation_state_estimation import CHANNELS, PAIR, PRESENT, feeder, stretched
from tests.test_measurement_operators import layout_of

STUDY = "study"
STEPS = 10  # output steps per trajectory: scenario index s = trajectory * STEPS + step
DT = 900  # s between steps
MODEL, V = feeder()
# PRESENT: the meter of phase a delivers, that of b is out, c reads power only
UNMETERED = np.array([PAIR["b"], PAIR["c"]])
NOMINAL = float(pair_nominal_v(MODEL, UNMETERED)[0])
TOL = 1e-12


def tkey(trajectory: int, step: int, study: str = STUDY, placement: int = 0) -> TemporalKey:
    return TemporalKey("feeder", 0, trajectory, step, study, placement, 0)


def ref(
    k: TemporalKey,
    *,
    s: int | None = None,
    t: int | None = None,
    present: NDArray[np.bool_] = PRESENT,
    model: ElectricalModel = MODEL,
    **kwargs: object,
) -> TemporalReferenceStep:
    return TemporalReferenceStep(
        k,
        k.trajectory_id * STEPS + k.step_idx if s is None else s,
        (k.step_idx + 1) * DT if t is None else t,
        model,
        V,
        layout_of(model, CHANNELS),
        present,
        **kwargs,  # type: ignore[arg-type]
    )


def est(
    k: TemporalKey,
    v: NDArray[np.complex128] | None = V,
    age: float = 0.0,
    status: EstimateStatus = "ok",
    **kwargs: object,
) -> TemporalEstimateInput:
    return TemporalEstimateInput(
        k,
        status,
        v,
        max_reading_age_s=age,
        mean_reading_age_s=age,
        **kwargs,  # type: ignore[arg-type]
    )


def off(dv: float) -> NDArray[np.complex128]:
    """The truth with both unmetered pairs ``dv`` volts longer: their magnitude error is
    ``dv / NOMINAL`` pu, the metered pair's zero."""
    return stretched(stretched(V, *PAIR["b"], dv), *PAIR["c"], dv)


def grid(trajectories: int, steps: int) -> list[TemporalKey]:
    return [tkey(r, j) for r in range(trajectories) for j in range(steps)]


def assert_json(report: TemporalDSSEEvaluationReport | TemporalComparisonReport) -> dict[str, Any]:
    out = report.to_dict()
    json.dumps(out, allow_nan=False)
    return out


# ---------------------------------------------------------------- truth round trip


def test_the_truth_scores_zero_on_every_trajectory_and_staleness_bin() -> None:
    keys = grid(2, 3)
    ages = [0.0, 120.0, 600.0, 1200.0, math.nan, 0.0]
    report = evaluate_temporal_dsse(
        [ref(k) for k in keys],
        [est(k, V * np.exp(0.3j), age) for k, age in zip(keys, ages, strict=True)],
        expected_study_id=STUDY,
    )
    assert report.study_id == STUDY
    assert report.overall.counts.n_ok == 6
    for subset in report.overall.pooled.subsets.values():
        assert subset.mag_pu.max <= TOL
        assert subset.complex_pu.max <= TOL
    assert report.overall.pooled.neutral_mag_v.max <= TOL
    assert sorted(report.by_trajectory) == [("feeder", 0, 0), ("feeder", 0, 1)]
    for t, summary in report.by_trajectory.items():
        assert (summary.network_id, summary.variant_idx, summary.trajectory_id) == t
        assert summary.counts.n_ok == summary.counts.n_eligible == 3
        assert summary.unmetered_mag_mae_pu <= TOL
        assert summary.all_customer_mag_mae_pu <= TOL
        assert summary.neutral_mag_mae_v <= TOL
    assert report.by_trajectory[("feeder", 0, 0)].mean_reading_age_s == pytest.approx(240.0)
    assert report.by_trajectory[("feeder", 0, 0)].max_reading_age_s == 600.0
    assert report.by_trajectory[("feeder", 0, 1)].mean_reading_age_s == 600.0  # NaN age left out
    assert report.macro_trajectory_unmetered_mae_pu <= TOL
    assert [b.n_ok for b in report.by_staleness] == [2, 1, 1, 1, 1]
    for b in report.by_staleness:
        assert b.unmetered_mag_mae_pu <= TOL
        assert b.all_customer_mag_mae_pu <= TOL
    assert report.partial_window_ok == report.late_packet_ok == 0


def test_steps_map_to_their_scenario_index_and_arrived_voltages() -> None:
    late = PRESENT.copy()
    late[3] = False  # the phase-a meter reading has not arrived at step 1
    refs = [ref(tkey(2, 0)), ref(tkey(2, 1), present=late)]
    report = evaluate_temporal_dsse(refs, [est(r.key) for r in refs])
    assert [s.key.s for s in report.overall.per_scenario] == [20, 21]
    counts = [s.subsets["unmetered_customer"].mag_pu.count for s in report.overall.per_scenario]
    assert counts == [2, 3]
    outage = [s.subsets["outage_only_customer"].mag_pu.count for s in report.overall.per_scenario]
    assert outage == [1, 2]


def test_trajectory_and_bin_maes_pool_like_the_snapshot_report() -> None:
    keys = grid(1, 4)
    dvs = [1.0, 2.0, 3.0, 6.0]
    report = evaluate_temporal_dsse(
        [ref(k) for k in keys], [est(k, off(dv), 10.0) for k, dv in zip(keys, dvs, strict=True)]
    )
    pooled = report.overall.pooled.subsets
    (summary,) = report.by_trajectory.values()
    expected = sum(dvs) / len(dvs) / NOMINAL
    assert summary.unmetered_mag_mae_pu == pytest.approx(expected, rel=1e-9)
    assert summary.unmetered_mag_mae_pu == pytest.approx(pooled["unmetered_customer"].mag_pu.mae)
    assert summary.all_customer_mag_mae_pu == pytest.approx(pooled["all_customer"].mag_pu.mae)
    assert summary.all_customer_mag_mae_pu == pytest.approx(2 / 3 * expected, rel=1e-9)
    assert summary.neutral_mag_mae_v == pytest.approx(report.overall.pooled.neutral_mag_v.mae)
    assert report.macro_trajectory_unmetered_mae_pu == summary.unmetered_mag_mae_pu
    (bin_,) = [b for b in report.by_staleness if b.n_ok]
    assert bin_.unmetered_mag_mae_pu == summary.unmetered_mag_mae_pu


def test_the_macro_mean_weighs_trajectories_equally() -> None:
    keys = [tkey(0, 0), tkey(1, 0), tkey(1, 1), tkey(1, 2)]
    dvs = [4.0, 1.0, 1.0, 1.0]
    report = evaluate_temporal_dsse(
        [ref(k) for k in keys], [est(k, off(dv)) for k, dv in zip(keys, dvs, strict=True)]
    )
    assert report.macro_trajectory_unmetered_mae_pu == pytest.approx(2.5 / NOMINAL, rel=1e-9)
    pooled = report.overall.pooled.subsets["unmetered_customer"].mag_pu.mae
    assert pooled == pytest.approx(7 / 4 / NOMINAL, rel=1e-9)


# ---------------------------------------------------------------- validation


def test_a_repeated_trajectory_step_is_rejected() -> None:
    with pytest.raises(ValueError, match="repeated trajectory step"):
        evaluate_temporal_dsse([ref(tkey(0, 0)), ref(tkey(0, 0), s=5)], [])
    with pytest.raises(ValueError, match="repeated trajectory step"):  # another placement too
        evaluate_temporal_dsse([ref(tkey(0, 0)), ref(tkey(0, 0, placement=1), s=5)], [])


def test_two_steps_sharing_a_scenario_index_are_rejected() -> None:
    with pytest.raises(ValueError, match="share the sample key"):
        evaluate_temporal_dsse([ref(tkey(0, 0)), ref(tkey(0, 1), s=0)], [])


def test_query_times_must_increase_along_a_trajectory() -> None:
    refs = [ref(tkey(0, 1), t=900), ref(tkey(0, 0), t=1800)]
    with pytest.raises(ValueError, match="not after"):
        evaluate_temporal_dsse(refs, [])
    refs = [ref(tkey(0, 0), t=900), ref(tkey(0, 1), t=900)]
    with pytest.raises(ValueError, match="not after"):
        evaluate_temporal_dsse(refs, [])
    refs = [ref(tkey(0, 0), t=900), ref(tkey(1, 0), t=900)]  # other trajectories are free
    assert evaluate_temporal_dsse(refs, []).overall.counts.n_missing == 2


def test_study_ids_must_agree() -> None:
    refs = [ref(tkey(0, 0))]
    with pytest.raises(ValueError, match="study ids"):
        evaluate_temporal_dsse(refs, [est(tkey(0, 0, study="other"))])
    with pytest.raises(ValueError, match="study ids"):
        evaluate_temporal_dsse(refs, [est(tkey(0, 0))], expected_study_id="other")


def test_estimates_must_be_unique_and_have_a_reference() -> None:
    refs = [ref(tkey(0, 0))]
    with pytest.raises(ValueError, match="repeated estimate keys"):
        evaluate_temporal_dsse(refs, [est(tkey(0, 0)), est(tkey(0, 0))])
    with pytest.raises(ValueError, match="without reference"):
        evaluate_temporal_dsse(refs, [est(tkey(0, 0)), est(tkey(0, 1))])


def test_a_missing_step_is_counted_or_rejected_with_strict_keys() -> None:
    refs = [ref(k) for k in grid(1, 3)]
    estimates = [est(tkey(0, 0)), est(tkey(0, 2))]
    report = evaluate_temporal_dsse(refs, estimates)
    (summary,) = report.by_trajectory.values()
    assert (summary.counts.n_ok, summary.counts.n_missing, summary.counts.n_eligible) == (2, 1, 3)
    assert report.overall.counts.n_missing == 1
    with pytest.raises(ValueError, match="no estimate"):
        evaluate_temporal_dsse(refs, estimates, strict_keys=True)


def test_a_step_without_converged_power_flow_is_counted_not_scored() -> None:
    refs = [ref(tkey(0, 0)), ref(tkey(0, 1), pf_status="not_converged")]
    report = evaluate_temporal_dsse(refs, [est(tkey(0, 0))], strict_keys=True)
    (summary,) = report.by_trajectory.values()
    assert (summary.counts.n_eligible, summary.counts.n_ineligible) == (1, 1)
    assert report.overall.counts.n_ineligible == 1


def test_failed_estimates_are_counted_by_trajectory() -> None:
    keys = grid(1, 3)
    estimates = [est(keys[0]), est(keys[1], None, status="rank_deficient"), est(keys[2], V[:3])]
    report = evaluate_temporal_dsse([ref(k) for k in keys], estimates)
    (summary,) = report.by_trajectory.values()
    assert summary.counts.n_ok == 1
    assert summary.counts.n_unobservable == 1
    assert summary.counts.by_status["invalid_result"] == 1


@pytest.mark.parametrize("edges", [(), (300.0, 0.0), (0.0, 0.0), (-1.0,), (math.nan,), (math.inf,)])
def test_bad_staleness_edges_are_rejected(edges: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="staleness edges"):
        evaluate_temporal_dsse([ref(tkey(0, 0))], [], staleness_edges_s=edges)


def test_bad_temporal_fields_are_rejected() -> None:
    with pytest.raises(ValueError, match="query_time_s"):
        ref(tkey(0, 0), t=-1)
    with pytest.raises(ValueError, match="scenario_s"):
        ref(tkey(0, 0), s=-1)
    with pytest.raises(ValueError, match="mean_reading_age_s"):
        TemporalEstimateInput(tkey(0, 0), "ok", V, mean_reading_age_s=-1.0)
    with pytest.raises(ValueError, match="max_reading_age_s"):
        est(tkey(0, 0), age=math.inf)
    with pytest.raises(ValueError, match="exceeds"):
        TemporalEstimateInput(tkey(0, 0), "ok", V, max_reading_age_s=1.0, mean_reading_age_s=2.0)
    with pytest.raises(ValueError, match="n_used_readings"):
        est(tkey(0, 0), n_used_readings=-1)


# ---------------------------------------------------------------- staleness


def test_staleness_bins_bucket_ages_on_their_edges_and_stale_steps_err_more() -> None:
    ages = [0.0, 1.0, 300.0, 301.0, 900.0, 901.0, 3600.0, math.nan]
    dvs = [0.0, 1.0, 1.0, 3.0, 3.0, 8.0, 8.0, 2.0]
    keys = grid(1, len(ages))
    flags = [{}, {"has_late_packet": True}, {}, {"has_partial_window": True}, {}, {}, {}, {}]
    report = evaluate_temporal_dsse(
        [ref(k) for k in keys],
        [est(k, off(dv), age, **f) for k, dv, age, f in zip(keys, dvs, ages, flags, strict=True)],
    )
    labels = [b.label for b in report.by_staleness]
    assert labels == ["age_le_0s", "age_0_300s", "age_300_900s", "age_gt_900s", "age_unknown"]
    assert [b.n_ok for b in report.by_staleness] == [1, 2, 2, 2, 1]
    assert sum(b.n_ok for b in report.by_staleness) == report.overall.counts.n_ok
    maes = [b.unmetered_mag_mae_pu * NOMINAL for b in report.by_staleness]
    assert maes == pytest.approx([0.0, 1.0, 3.0, 8.0, 2.0], abs=1e-9)
    for b in report.by_staleness:
        assert b.all_customer_mag_mae_pu == pytest.approx(2 / 3 * b.unmetered_mag_mae_pu)
    assert (report.partial_window_ok, report.late_packet_ok) == (1, 1)


def test_custom_edges_and_empty_bins() -> None:
    report = evaluate_temporal_dsse(
        [ref(tkey(0, 0))], [est(tkey(0, 0), age=30.0)], staleness_edges_s=(60.0, 120.5)
    )
    assert [b.label for b in report.by_staleness] == [
        "age_le_60s", "age_60_120.5s", "age_gt_120.5s", "age_unknown",
    ]  # fmt: skip
    assert [b.n_ok for b in report.by_staleness] == [1, 0, 0, 0]
    assert math.isnan(report.by_staleness[1].unmetered_mag_mae_pu)


def test_flags_count_only_ok_steps() -> None:
    keys = grid(1, 2)
    estimates = [
        est(keys[0], has_partial_window=True, has_late_packet=True),
        est(keys[1], None, status="not_converged", has_partial_window=True, has_late_packet=True),
    ]
    report = evaluate_temporal_dsse([ref(k) for k in keys], estimates)
    assert (report.partial_window_ok, report.late_packet_ok) == (1, 1)


# ---------------------------------------------------------------- comparison


def pair_of_reports() -> tuple[TemporalDSSEEvaluationReport, TemporalDSSEEvaluationReport]:
    """Four steps: the rolling estimator solves 0..2 (2 and 4 V off on steps 1, 2) and fails 3;
    the snapshot solves 0 (1 V off) and 3, and lacks readings on the delayed steps 1, 2."""
    keys = grid(1, 4)
    refs = [ref(k) for k in keys]
    rolling = [
        est(keys[0]),
        est(keys[1], off(2.0), 300.0),
        est(keys[2], off(4.0), 600.0),
        est(keys[3], None, status="not_converged"),
    ]
    snapshot = [
        est(keys[0], off(1.0)),
        est(keys[1], None, status="no_measurements"),
        est(keys[2], None, status="rank_deficient"),
        est(keys[3]),
    ]
    return evaluate_temporal_dsse(refs, rolling), evaluate_temporal_dsse(refs, snapshot)


def test_the_comparison_counts_both_success_rates_and_the_rolling_only_error() -> None:
    rolling, snapshot = pair_of_reports()
    cmp = compare_temporal_estimators(rolling, snapshot)
    assert (cmp.rolling_success_rate, cmp.snapshot_success_rate) == (0.75, 0.5)
    assert cmp.n_total_steps == 4
    assert (cmp.n_common_ok, cmp.n_rolling_only_ok, cmp.n_snapshot_only_ok) == (1, 2, 1)
    assert cmp.rolling_only_unmetered_mae_pu == pytest.approx(3.0 / NOMINAL, rel=1e-9)
    paired = cmp.paired.mag_pu["unmetered_customer"]
    assert cmp.paired.n_common_ok == paired.n_scenarios == 1
    assert paired.mae_a <= TOL
    assert paired.mae_b == pytest.approx(1.0 / NOMINAL, rel=1e-9)
    assert (paired.n_a_better, paired.n_b_better) == (1, 0)
    assert cmp.paired.success_rate_a == cmp.rolling_success_rate
    swapped = compare_temporal_estimators(snapshot, rolling)
    assert (swapped.n_rolling_only_ok, swapped.n_snapshot_only_ok) == (1, 2)
    assert swapped.rolling_only_unmetered_mae_pu <= TOL


def test_the_comparison_needs_one_study_and_the_same_steps() -> None:
    rolling, _ = pair_of_reports()
    fewer = evaluate_temporal_dsse([ref(tkey(0, 0))], [est(tkey(0, 0))])
    with pytest.raises(ValueError, match="eligible steps"):
        compare_temporal_estimators(rolling, fewer)
    other = evaluate_temporal_dsse(
        [ref(tkey(0, 0, study="other"))], [est(tkey(0, 0, study="other"))]
    )
    with pytest.raises(ValueError, match="studies"):
        compare_temporal_estimators(fewer, other)


# ---------------------------------------------------------------- serialization


def test_reports_serialize_to_strict_json() -> None:
    rolling, snapshot = pair_of_reports()
    out = assert_json(rolling)
    assert [t["trajectory_id"] for t in out["by_trajectory"]] == [0]
    assert len(out["by_staleness"]) == 5
    cmp = assert_json(compare_temporal_estimators(rolling, snapshot))
    assert cmp["n_rolling_only_ok"] == 2


def test_reports_without_any_ok_step_serialize_with_nulls() -> None:
    keys = grid(2, 2)
    failed = evaluate_temporal_dsse(
        [ref(k) for k in keys], [est(k, None, status="not_converged") for k in keys]
    )
    out = assert_json(failed)
    assert out["macro_trajectory_unmetered_mae_pu"] is None
    assert all(b["n_ok"] == 0 for b in out["by_staleness"])
    assert all(b["unmetered_mag_mae_pu"] is None for b in out["by_staleness"])
    trajectory = out["by_trajectory"][0]
    assert trajectory["mean_reading_age_s"] is None
    assert trajectory["neutral_mag_mae_v"] is None
    cmp = compare_temporal_estimators(failed, failed)
    assert cmp.n_common_ok == 0
    assert assert_json(cmp)["rolling_only_unmetered_mae_pu"] is None


def test_a_layout_of_another_network_is_rejected_by_the_snapshot_checks() -> None:
    other, _ = feeder("other")
    bad = dataclasses.replace(ref(tkey(0, 0)), layout=layout_of(other, CHANNELS))
    with pytest.raises(ValueError, match="layout of"):
        evaluate_temporal_dsse([bad], [])
