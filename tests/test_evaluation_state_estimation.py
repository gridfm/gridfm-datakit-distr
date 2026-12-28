"""State-estimation evaluation: reference frames, customer subsets, statuses, aggregation and the
flat-voltage baseline, on hand-built circuits solved exactly; references streamed from a
generated LV dataset."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation import dsse_spool
from gridfm_datakit_distr.evaluation.dsse_dataset import iter_reference_samples
from gridfm_datakit_distr.evaluation.metrics import ErrorSummary, evaluate_pf_scenario
from gridfm_datakit_distr.evaluation.state_estimation import (
    DSSEEvaluationReport,
    EstimateRecord,
    EstimateStatus,
    ReferenceSample,
    align_reference_frame,
    compare_dsse_reports,
    evaluate_dsse,
    evaluate_flat_baseline,
    nominal_flat_voltage,
)
from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.types import ChannelSpec, SampleKey
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.ground import conventional_zones
from gridfm_datakit_distr.views.state_estimation import StateEstimationDataset
from tests.test_dsse_constraints import circuit, delta_secondary, load, node, series
from tests.test_measurement_operators import channel, layout_of, two_wire
from tests.test_measurement_placement import four_wire_feeder, solve
from tests.test_state_estimation_view import lv_dataset

STUDY = "study"
SHIFT = np.exp(0.7j)
# four-wire feeder: src a, b, c, n = 0..3; b1 a, b, c, n = 4..7; a house on each b1 phase
CHANNELS = [
    channel("head/va", "v_mag", node_p=0, node_q=3),
    channel("head/vb", "v_mag", node_p=1, node_q=3),
    channel("head/vc", "v_mag", node_p=2, node_q=3),
    channel("ma/v", "v_mag", node_p=4, node_q=7),  # present: instrumented
    channel("mb/v", "v_mag", node_p=5, node_q=7),  # absent: outage only
    channel("mc/p", "p_service", node_p=6, node_q=7),  # power only: never metered
    channel("mc/q", "q_service", node_p=6, node_q=7),
]
PRESENT = np.array([True, True, True, True, False, True, True])
PAIR = {"a": (4, 7), "b": (5, 7), "c": (6, 7)}


def key(s: int = 0, network: str = "feeder", study: str = STUDY) -> SampleKey:
    return SampleKey(network, 0, s, study, 0, 0)


def feeder(network: str = "feeder") -> tuple[ElectricalModel, NDArray[np.complex128]]:
    """The four-wire feeder (its cable rated 200 A) and its power-flow voltages."""
    model, drawn = four_wire_feeder()
    elements = list(model.elements)
    elements[1] = dataclasses.replace(elements[1], rating_a=200.0)
    model = ElectricalModel(network, f"{network}/v0000", model.nodes, elements)
    return model, solve(model, drawn)


def reference(
    model: ElectricalModel,
    v_true: NDArray[np.complex128],
    k: SampleKey,
    channels: list[ChannelSpec] = CHANNELS,
    present: NDArray[np.bool_] = PRESENT,
    sync: str = "source_phase_a",
    **kwargs: object,
) -> ReferenceSample:
    layout = dataclasses.replace(layout_of(model, channels), reference=sync)
    return ReferenceSample(k, model, v_true, layout, present, **kwargs)  # type: ignore[arg-type]


def ok(k: SampleKey, v: NDArray[np.complex128] | None, **kwargs: object) -> EstimateRecord:
    return EstimateRecord(k, "ok", v, **kwargs)  # type: ignore[arg-type]


def stretched(v: NDArray[np.complex128], p: int, q: int, dv: float) -> NDArray[np.complex128]:
    """``v`` with the pair ``(p, q)``'s voltage ``dv`` volts longer, its angle kept."""
    out = v.copy()
    u = v[p] - v[q]
    out[p] = v[q] + u * (1 + dv / abs(u))
    return out


def single(ref: ReferenceSample, est: EstimateRecord) -> DSSEEvaluationReport:
    return evaluate_dsse([ref], [est])


# ---------------------------------------------------------------- reference frame


def test_the_truth_scores_zero_even_turned_when_unsynchronized() -> None:
    model, v = feeder()
    report = single(reference(model, v, key()), ok(key(), v * SHIFT))
    (score,) = report.per_scenario
    assert score.status == "ok"
    for subset in score.subsets.values():
        assert subset.mag_pu.max <= 1e-13
        assert subset.complex_pu.max <= 1e-13
    assert score.subsets["all_pairs"].mag_pu.count == 6
    for summary in (score.neutral_mag_v, score.neutral_complex_v, score.vuf):
        assert summary is not None
        assert summary.count == 2
        assert summary.max <= 1e-13
    for counts in score.violations.values():  # the rated cable makes every category apply
        assert counts.fp == counts.fn == 0
        assert counts.tp + counts.tn == 1
    assert report.counts.n_ok == 1


def test_a_synchronized_study_keeps_a_common_rotation_as_an_error() -> None:
    model, v = feeder()
    report = single(reference(model, v, key(), sync="synchronized"), ok(key(), v * SHIFT))
    pairs = report.pooled.subsets["all_pairs"]
    assert pairs.mag_pu.max <= 1e-13
    assert pairs.complex_pu.mae > 0.5  # |1 - e^0.7j| = 0.69 of a pair near nominal
    # unsynchronized, the same estimate is exact
    report = single(reference(model, v, key()), ok(key(), v * SHIFT))
    assert report.pooled.subsets["all_pairs"].complex_pu.max <= 1e-13


def test_a_synchronized_sample_that_lost_its_phasors_is_aligned_on_a_source_phase() -> None:
    model, v = feeder()
    lost = reference(model, v, key(), sync="synchronized", effective_reference="unsynchronized")
    report = single(lost, ok(key(), v * SHIFT))
    assert report.counts.n_ok == 1  # a common rotation is no error once the phasors are gone
    assert report.pooled.subsets["all_pairs"].complex_pu.max <= 1e-13
    nodes = [dataclasses.replace(n, is_source=False) for n in model.nodes]
    blind = ElectricalModel(model.network_id, model.variant_id, nodes, model.elements)
    ref = reference(blind, v, key(), sync="synchronized", effective_reference="unsynchronized")
    (score,) = single(ref, ok(key(), v)).per_scenario  # no source phase: no frame to score in
    assert score.status == "ambiguous_reference"
    with pytest.raises(ValueError, match="unknown effective reference"):
        reference(model, v, key(), effective_reference="")


def test_alignment_puts_the_reference_source_on_the_positive_real_axis() -> None:
    model, v = feeder()
    for phase, k in (("a", 0), ("b", 1), ("c", 2)):
        out = align_reference_frame(model, v * SHIFT, f"source_phase_{phase}")
        assert out[k].imag == 0.0
        assert out[k].real > 0.0
        assert np.allclose(np.abs(out), np.abs(v), rtol=0, atol=1e-12)
    same = align_reference_frame(model, v * SHIFT, "synchronized")
    assert np.array_equal(same, v * SHIFT)


@pytest.mark.parametrize(
    ("ref_v", "match"),
    [(0.0, "undefined"), (1e-3, "undefined"), (np.nan, "undefined"), (np.inf, "undefined")],
)
def test_an_undefined_reference_angle_raises(ref_v: complex, match: str) -> None:
    model, v = feeder()
    v = v.copy()
    v[0] = ref_v
    with pytest.raises(ValueError, match=match):
        align_reference_frame(model, v, "source_phase_a")


def test_a_reference_phase_without_one_source_node_raises() -> None:
    model = two_wire()
    v = np.array([230.0, 225.0, 5.0], dtype=np.complex128)
    with pytest.raises(ValueError, match="0 source nodes on phase b"):
        align_reference_frame(model, v, "source_phase_b")
    with pytest.raises(ValueError, match="unknown reference"):
        align_reference_frame(model, v, "unsynchronized")


# ---------------------------------------------------------------- customer subsets


def test_the_subsets_partition_the_customer_pairs() -> None:
    model, v = feeder()
    (score,) = single(reference(model, v, key()), ok(key(), v)).per_scenario
    counts = {name: s.mag_pu.count for name, s in score.subsets.items()}
    assert counts == {
        "unmetered_customer": 2,  # b (outage) and c (power only)
        "instrumented_customer": 1,  # a
        "outage_only_customer": 1,  # b
        "never_metered_customer": 1,  # c: a P/Q meter reads no voltage
        "all_customer": 3,
        "all_pairs": 6,
    }


@pytest.mark.parametrize(
    ("phase", "nonzero", "zero"),
    [
        ("c", {"unmetered_customer", "never_metered_customer"},
         {"instrumented_customer", "outage_only_customer"}),
        ("b", {"unmetered_customer", "outage_only_customer"},
         {"instrumented_customer", "never_metered_customer"}),
        ("a", {"instrumented_customer"},
         {"unmetered_customer", "outage_only_customer", "never_metered_customer"}),
    ],
)  # fmt: skip
def test_an_error_on_one_pair_lands_in_its_subsets_only(
    phase: str, nonzero: set[str], zero: set[str]
) -> None:
    model, v = feeder()
    est = stretched(v, *PAIR[phase], 5.0)
    (score,) = single(reference(model, v, key()), ok(key(), est * SHIFT)).per_scenario
    for name in nonzero | {"all_customer", "all_pairs"}:
        summary = score.subsets[name].mag_pu
        assert summary.max == pytest.approx(5.0 / 230.0, rel=1e-9)
        assert summary.mae == pytest.approx(5.0 / 230.0 / summary.count, rel=1e-9)
        assert score.subsets[name].complex_pu.max == pytest.approx(5.0 / 230.0, rel=1e-9)
    for name in zero:
        assert score.subsets[name].mag_pu.max <= 1e-13
        assert score.subsets[name].complex_pu.max <= 1e-13
    assert score.neutral_mag_v is not None
    assert score.neutral_mag_v.max <= 1e-13


def test_with_every_customer_read_the_primary_endpoint_is_empty_not_zero() -> None:
    model, v = feeder()
    channels = [*CHANNELS[:3], *(channel(f"m{p}/v", "v_mag", node_p=a, node_q=b)
                                 for p, (a, b) in PAIR.items())]  # fmt: skip
    ref = reference(model, v, key(), channels, np.ones(len(channels), dtype=bool))
    report = single(ref, ok(key(), stretched(v, 4, 7, 2.0)))
    unmetered = report.pooled.subsets["unmetered_customer"].mag_pu
    assert unmetered.count == 0
    assert math.isnan(unmetered.mae)
    assert math.isnan(report.macro_unmetered_mag_mae_pu)
    assert report.pooled.subsets["instrumented_customer"].mag_pu.count == 3
    out = report.to_dict()
    assert out["pooled"]["subsets"]["unmetered_customer"]["mag_pu"]["mae"] is None
    assert out["macro_unmetered_mag_mae_pu"] is None
    json.dumps(out, allow_nan=False)


def test_a_conventional_zone_scores_phase_to_phase_differences_only() -> None:
    """Behind an ungrounded delta secondary (bus x, nodes 3..5) the voltage to ground is a
    numerical convention: a common-mode offset there is no error, a differential one is."""
    model = delta_secondary()
    v = nominal_flat_voltage(model)
    v[3:] = v[:3] * 0.97 + 40.0  # the secondary, with some common mode
    channels = [channel("head/va", "v_mag", node_p=0, node_q=GROUND)]
    ref = reference(model, v, key(network=model.network_id), channels, np.array([True]))
    est = v.copy()
    est[3:] += 55.0 - 20.0j
    (score,) = single(ref, ok(ref.key, est)).per_scenario
    assert score.subsets["all_pairs"].mag_pu.count == 6  # 3 to ground at s, 3 phase to phase
    assert score.subsets["all_customer"].mag_pu.count == 3  # the delta load's
    assert score.subsets["all_pairs"].complex_pu.max <= 1e-13
    assert score.vuf is not None
    assert score.vuf.max <= 1e-13
    est[3] += 10.0
    (score,) = single(ref, ok(ref.key, est)).per_scenario
    assert score.subsets["all_customer"].complex_pu.max == pytest.approx(
        10.0 / (230.0 * math.sqrt(3)), rel=1e-9
    )
    assert score.subsets["all_customer"].complex_pu.count == 3


def test_a_neutral_in_a_conventional_zone_has_no_error_to_ground() -> None:
    """A wye secondary whose neutral (node 6) nothing grounds: the neutral's voltage to ground
    is a convention, never scored; the phase-to-neutral pairs are."""
    nodes = [node(k, "s", c, source=True) for k, c in enumerate("abc")]
    nodes += [node(3 + k, "x", c) for k, c in enumerate("abcn")]
    xfmr = series("Transformer.t", ([0, 1, 2, GROUND], [3, 4, 5, 6]), (2.0 - 6.0j) * np.eye(4),
                  "transformer")  # fmt: skip
    model = circuit(nodes, xfmr, load("Load.y", [3, 6], 1))
    assert conventional_zones(model) == [[3, 4, 5, 6]]
    v = nominal_flat_voltage(model)
    v[3:6] *= 0.98
    v[6] = 3.0 - 1.0j
    channels = [channel("head/va", "v_mag", node_p=0, node_q=GROUND)]
    ref = reference(model, v, key(network=model.network_id), channels, np.array([True]))
    est = v.copy()
    est[3:] += 70.0 + 15.0j
    (score,) = single(ref, ok(ref.key, est)).per_scenario
    assert score.neutral_mag_v is not None
    assert score.neutral_mag_v.count == 0
    assert score.subsets["all_pairs"].mag_pu.count == 6  # 3 to ground at s, 3 to x's neutral
    assert score.subsets["all_pairs"].complex_pu.max <= 1e-13
    est[6] += 4.0  # a differential error moves every phase-to-neutral pair of x
    (score,) = single(ref, ok(ref.key, est)).per_scenario
    assert score.subsets["all_customer"].complex_pu.max == pytest.approx(4.0 / 230.0, rel=1e-9)


# ---------------------------------------------------------------- statuses and validation


def test_failed_and_invalid_estimates_are_counted_never_scored() -> None:
    model, v = feeder()
    statuses: list[EstimateStatus] = ["rank_deficient", "unsupported", "not_converged"]
    bad_v = v.copy()
    bad_v[5] = np.nan
    zero_ref = v.copy()
    zero_ref[0] = 0.0
    estimates = [EstimateRecord(key(s), status) for s, status in enumerate(statuses)]
    estimates += [
        ok(key(3), bad_v),  # not finite
        ok(key(4), None),  # no voltages
        ok(key(5), v[:-1]),  # wrong shape
        ok(key(6), zero_ref),  # the reference node at 0 V
        ok(key(7), v, flagged_bad_data=np.ones(3, dtype=bool)),  # flags of the wrong shape
        ok(key(8), v),
    ]
    refs = [reference(model, v, key(s)) for s in range(10)]
    refs.append(reference(model, v * np.nan, key(10), pf_status="not_converged"))
    report = evaluate_dsse(refs, estimates)
    status = {s.key.s: s.status for s in report.per_scenario}
    assert status == {
        0: "rank_deficient", 1: "unsupported", 2: "not_converged", 3: "invalid_result",
        4: "invalid_result", 5: "invalid_result", 6: "ambiguous_reference",
        7: "invalid_result", 8: "ok", 9: "missing",
    }  # fmt: skip
    c = report.counts
    assert (c.n_eligible, c.n_attempted, c.n_ok, c.n_missing, c.n_ineligible) == (10, 9, 1, 1, 1)
    assert (c.n_unobservable, c.n_unsupported, c.n_failed) == (1, 1, 6)
    assert c.n_ok + c.n_unobservable + c.n_unsupported + c.n_failed + c.n_missing == c.n_eligible
    assert c.by_status["invalid_result"] == 4
    assert report.pooled.n_scenarios == 1
    assert report.pooled.subsets["all_pairs"].mag_pu.count == 6  # the ok sample's alone
    assert report.per_scenario[9].subsets == {}
    with pytest.raises(ValueError, match="no estimate for eligible sample"):
        evaluate_dsse(refs, estimates, strict_keys=True)


@pytest.mark.parametrize("given", [list, iter], ids=["lists", "iterators"])
def test_keys_are_validated(given: Callable[[Iterable[Any]], Iterable[Any]]) -> None:
    model, v = feeder()
    ref = reference(model, v, key())
    with pytest.raises(ValueError, match="repeated reference keys"):
        evaluate_dsse(given([ref, ref]), given([]))
    with pytest.raises(ValueError, match="repeated estimate keys"):
        evaluate_dsse(given([ref]), given([ok(key(), v), ok(key(), v)]))
    with pytest.raises(ValueError, match="expected 'other'"):
        evaluate_dsse(given([ref]), given([ok(key(), v)]), expected_study_id="other")
    with pytest.raises(ValueError, match="study ids"):
        evaluate_dsse(given([ref]), given([ok(key(study="other"), v)]))
    with pytest.raises(ValueError, match="study ids"):
        evaluate_dsse(given([ref, reference(model, v, key(1, study="other"))]), given([]))
    with pytest.raises(ValueError, match="estimates without reference"):
        evaluate_dsse(given([ref]), given([ok(key(1), v)]))
    with pytest.raises(ValueError, match="no reference samples"):
        evaluate_dsse(given([]), given([]))
    with pytest.raises(ValueError, match="no estimate for eligible sample"):
        evaluate_dsse(given([ref]), given([]), strict_keys=True)
    report = evaluate_dsse(given([ref]), given([ok(key(), v)]), expected_study_id=STUDY)
    assert report.study_id == STUDY


def test_reference_samples_are_validated() -> None:
    model, v = feeder()
    with pytest.raises(ValueError, match="present must be a boolean array"):
        reference(model, v, key(), present=PRESENT[:-1])
    with pytest.raises(ValueError, match="v_true must have shape"):
        reference(model, v[:-1], key())
    with pytest.raises(ValueError, match="non-finite"):
        reference(model, v * np.nan, key())
    with pytest.raises(ValueError, match="unknown reference"):
        reference(model, v, key(), sync="unsynchronized")
    with pytest.raises(ValueError, match="model of network"):
        reference(model, v, key(network="elsewhere"))
    with pytest.raises(ValueError, match="trafo_thermal_mode"):
        reference(model, v, key(), trafo_thermal_mode="hot")
    with pytest.raises(ValueError, match="unknown status"):
        EstimateRecord(key(), "fine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="wall_time_s"):
        EstimateRecord(key(), "ok", v, wall_time_s=-1.0)


# ---------------------------------------------------------------- baseline and aggregation


def test_the_flat_voltage_baseline_is_finite_referenced_and_wrong() -> None:
    model, v = feeder()
    for phase, k in (("a", 0), ("b", 1)):
        flat = nominal_flat_voltage(model, f"source_phase_{phase}")
        assert np.isfinite(flat).all()
        assert flat[k].imag == 0.0
        assert flat[k].real > 0.0
    flat = nominal_flat_voltage(model)
    assert np.array_equal(flat[[3, 7]], [0, 0])
    assert np.allclose(np.abs(flat[:3]), 230.0)
    report = single(reference(model, v, key()), ok(key(), flat))
    unmetered = report.pooled.subsets["unmetered_customer"].mag_pu
    assert 1e-4 < unmetered.mae < 0.1
    assert report.pooled.neutral_mag_v.mae == pytest.approx(np.abs(v[[3, 7]]).mean())
    baseline = evaluate_flat_baseline(iter([reference(model, v, key())]), expected_study_id=STUDY)
    assert baseline.to_dict() == report.to_dict()


def test_networks_are_macro_averaged_and_reports_compared_on_common_successes() -> None:
    (m1, v1), (m2, v2) = feeder("f1"), feeder("f2")
    keys = [key(0, "f1"), key(1, "f1"), key(0, "f2")]
    refs = [reference(m1, v1, keys[0]), reference(m1, v1, keys[1]), reference(m2, v2, keys[2])]
    e1, e2 = 4.0, 8.0  # V on the never-metered pair c of each f1 sample
    report_a = evaluate_dsse(
        refs,
        [
            ok(keys[0], stretched(v1, 6, 7, e1), wall_time_s=1.0),
            ok(keys[1], stretched(v1, 6, 7, e2), wall_time_s=3.0),
            ok(keys[2], v2, wall_time_s=2.0),
        ],
    )
    pu = 1 / 230.0
    f1 = report_a.by_network["f1"].metrics.subsets["unmetered_customer"].mag_pu
    f2 = report_a.by_network["f2"].metrics.subsets["unmetered_customer"].mag_pu
    assert (f1.count, f2.count) == (4, 2)
    assert f1.mae == pytest.approx((e1 + e2) * pu / 4)
    assert f2.mae <= 1e-13
    pooled = report_a.pooled.subsets["unmetered_customer"].mag_pu
    assert pooled.mae == pytest.approx((e1 + e2) * pu / 6)
    assert report_a.macro_unmetered_mag_mae_pu == pytest.approx((e1 + e2) * pu / 8)
    assert report_a.macro_all_customer_mag_mae_pu == pytest.approx((e1 + e2) * pu / 12)
    assert report_a.by_network["f1"].counts.n_ok == 2
    assert (report_a.wall_time_mean_s, report_a.wall_time_total_s) == (2.0, 6.0)
    assert report_a.wall_time_p99_s == 3.0

    report_b = evaluate_dsse(
        refs,
        [
            ok(keys[0], stretched(v1, 6, 7, 1.0)),
            EstimateRecord(keys[1], "not_converged", wall_time_s=9.0),
            ok(keys[2], stretched(v2, 6, 7, 2.0)),
        ],
    )
    cmp = compare_dsse_reports(report_a, report_b)
    assert (cmp.success_rate_a, cmp.success_rate_b) == (1.0, pytest.approx(2 / 3))
    assert (cmp.counts_a.n_eligible, cmp.counts_b.n_ok, cmp.n_common_ok) == (3, 2, 2)
    paired = cmp.mag_pu["unmetered_customer"]
    assert paired.n_scenarios == 2
    assert paired.mae_a == pytest.approx(e1 * pu / 4)
    assert paired.mae_b == pytest.approx(3.0 * pu / 4)
    assert (paired.n_a_better, paired.n_b_better) == (1, 1)
    assert paired.n_population_mismatch == 0
    json.dumps(cmp.to_dict(), allow_nan=False)
    other = evaluate_dsse([reference(m1, v1, key(0, "f1", "s2"))], [])
    with pytest.raises(ValueError, match="reports of studies"):
        compare_dsse_reports(report_a, other)


def test_bad_data_detection_is_scored_on_present_channels() -> None:
    model, v = feeder()
    truth = np.array([False, True, False, False, False, True, False])
    flags = np.array([False, True, True, False, True, False, False])  # channel 4 is absent
    ref = reference(model, v, key(), bad_data_mask=truth)
    report = single(ref, ok(key(), v, flagged_bad_data=flags))
    counts = report.pooled.bad_data
    assert counts is not None
    assert (counts.tp, counts.fp, counts.fn, counts.tn) == (1, 1, 1, 3)
    assert (counts.precision, counts.recall, counts.f1) == (0.5, 0.5, 0.5)
    assert report.to_dict()["pooled"]["bad_data"]["precision"] == 0.5
    assert single(ref, ok(key(), v)).pooled.bad_data is None


def test_identical_estimates_never_beat_themselves_across_customer_masks() -> None:
    """One estimate scored twice, the second time with pair a's meter out: a subset that holds
    other pairs in each report is not compared; the others tie."""
    model, v = feeder()
    lost = PRESENT.copy()
    lost[3] = False  # ma/v: pair a goes from instrumented to outage only
    est = stretched(stretched(v, *PAIR["a"], 6.0), *PAIR["c"], 2.0)
    reports = [
        single(reference(model, v, key(), present=p), ok(key(), est)) for p in (PRESENT, lost)
    ]
    cmp = compare_dsse_reports(*reports)
    for name, paired in cmp.mag_pu.items():
        assert paired.n_a_better == paired.n_b_better == 0, name
        assert paired.n_scenarios + paired.n_population_mismatch == 1, name
        if paired.n_scenarios:
            assert paired.mae_a == paired.mae_b, name
    for name in ("never_metered_customer", "all_customer", "all_pairs"):
        assert cmp.mag_pu[name].n_scenarios == 1, name
    for name in ("unmetered_customer", "instrumented_customer", "outage_only_customer"):
        assert cmp.mag_pu[name].n_population_mismatch == 1, name


def same_summary(a: ErrorSummary, b: ErrorSummary) -> bool:
    """Order statistics exact, sums to round-off."""
    exact = (a.count, a.p99, a.max, a.n_nonfinite) == (b.count, b.p99, b.max, b.n_nonfinite)
    return (
        exact
        and math.isclose(a.mae, b.mae, rel_tol=1e-12)
        and math.isclose(a.rmse, b.rmse, rel_tol=1e-12)
    )


def test_streamed_unsorted_estimates_spilled_to_disk_score_as_in_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """References as a one-pass stream with the networks interleaved, estimates in reverse
    order, every error and voltage spilled to temporary files a few values at a time: the
    report of in-memory lists, per network and pooled."""
    (m1, v1), (m2, v2) = feeder("f1"), feeder("f2")
    refs = [
        reference(m, v, key(s, m.network_id)) for s in range(3) for m, v in ((m1, v1), (m2, v2))
    ]
    ests = [ok(r.key, stretched(r.v_true, 6, 7, 1.0 + r.key.s), wall_time_s=0.1) for r in refs]
    ests[2] = EstimateRecord(refs[2].key, "not_converged")
    expected = evaluate_dsse(refs, ests)
    monkeypatch.setattr(dsse_spool, "BLOCK", 2)
    streamed = evaluate_dsse(iter(refs), iter(ests[::-1]))
    assert [s.key for s in streamed.per_scenario] == [r.key for r in refs]
    assert streamed.counts == expected.counts
    for got, want in [(streamed.pooled, expected.pooled)] + [
        (streamed.by_network[n].metrics, expected.by_network[n].metrics) for n in ("f1", "f2")
    ]:
        assert got.n_scenarios == want.n_scenarios
        for name, subset in want.subsets.items():
            assert same_summary(got.subsets[name].mag_pu, subset.mag_pu), name
            assert same_summary(got.subsets[name].complex_pu, subset.complex_pu), name
        for name in ("neutral_mag_v", "neutral_complex_v", "vuf"):
            assert same_summary(getattr(got, name), getattr(want, name)), name
    assert streamed.by_network["f1"].metrics.subsets["all_pairs"].mag_pu.count == 2 * 6


# ---------------------------------------------------------------- references from a dataset


@pytest.fixture(scope="module")
def lv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return lv_dataset(tmp_path_factory.mktemp("se_eval"))


@pytest.mark.parametrize("mode", ["current", "power", "both"])
def test_thermal_violations_follow_the_dataset_mode(lv: Path, mode: str) -> None:
    """A source voltage 4 % low pushes the transformer over its rating in one mode and not the
    other: the estimate's thermal detection is the power-flow metric's in the dataset's mode."""
    data = StateEstimationDataset(lv, MeasurementConfig(study="thermal"))
    data.reader.manifest.config["networks"]["trafo_thermal_mode"] = mode  # in memory only
    record = next(r for r in data.reference_records() if r.eligible)
    ref = next(iter_reference_samples(data))
    assert (ref.key, ref.trafo_thermal_mode) == (record.key, mode)
    (scenario,) = data.reader.scenarios([record.scenario_id])
    v = ref.v_true.copy()
    v[ref.model.source_nodes()] *= 0.961
    pf = evaluate_pf_scenario(scenario, v, ref.vmin_pu, ref.vmax_pu, model_at_state=ref.model,
                              trafo_thermal_mode=mode)  # type: ignore[arg-type]  # fmt: skip
    report = evaluate_dsse([ref], [EstimateRecord(ref.key, "ok", v)])
    assert report.pooled.violations["thermal"] == pf.confusion("thermal")


def test_references_carry_the_phasor_fallback(lv: Path) -> None:
    """A synchronized study whose phasors are all lost falls back to unsynchronized angles: its
    references say so, and a common rotation of the truth is then no error."""
    config = MeasurementConfig.model_validate(
        {
            "study": "lost", "reference": "synchronized", "head": {"synchronized_phasor": True},
            "noise": {"sensor_dropout": 1.0, "phasor_loss_policy": "fallback_unsynchronized"},
        }
    )  # fmt: skip
    refs = list(iter_reference_samples(StateEstimationDataset(lv, config)))
    assert refs
    assert {r.effective_reference for r in refs} == {"unsynchronized"}
    turned = [EstimateRecord(r.key, "ok", r.v_true * np.exp(0.4j)) for r in refs]
    report = evaluate_dsse(refs, turned)
    assert report.counts.n_ok == len(refs)
    assert report.pooled.subsets["all_pairs"].complex_pu.max <= 1e-9
