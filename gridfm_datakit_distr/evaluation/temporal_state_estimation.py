"""Temporal state-estimation evaluation: an estimator's answers along QSTS trajectories, scored
against each step's power-flow truth, and a head-to-head of a causal rolling estimator against a
per-step snapshot estimator on the same steps.

Every voltage, neutral, VUF and violation metric is that of
:func:`~gridfm_datakit_distr.evaluation.state_estimation.evaluate_dsse`: each step becomes one
:class:`~gridfm_datakit_distr.evaluation.state_estimation.ReferenceSample` and its estimate one
:class:`~gridfm_datakit_distr.evaluation.state_estimation.EstimateRecord`, keyed by
``TemporalKey.to_sample_key(scenario_s)`` (``scenario_s`` the step's global output index,
unique within a variant), and the whole study is scored once
(:attr:`TemporalDSSEEvaluationReport.overall`).
A step's customer subsets follow its ``present_direct_v``: a customer whose direct voltage
reading has not arrived by the query time counts as unmetered at that step.

On top of it, from the per-step metrics of ``overall``:

- per trajectory ``(network_id, variant_idx, trajectory_id)``: status counts and magnitude MAEs
  pooled over every pair (node) of its ``ok`` steps, and the staleness of those steps' inputs;
- by staleness: the ``ok`` steps binned by their estimate's ``mean_reading_age_s`` on edges
  ``e_0 < e_1 < ... < e_k`` (s), bins ``[0, e_0]``, ``(e_0, e_1]``, ..., ``(e_k, inf)`` and one
  for an unknown (NaN) age, so the bins hold every ``ok`` step.

A trajectory holds one placement and one replicate: two steps of the same trajectory and step
index are an error, whatever their ``placement_id`` or ``replicate``.

Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.metrics import ErrorSummary
from gridfm_datakit_distr.evaluation.state_estimation import (
    DSSEEvaluationReport,
    EstimateRecord,
    EstimateStatus,
    PairedComparison,
    ReferenceSample,
    ScenarioDSSEMetrics,
    StatusCounts,
    _plain,
    compare_dsse_reports,
    evaluate_dsse,
)
from gridfm_datakit_distr.io.reader import PF_LABEL_STATUS
from gridfm_datakit_distr.measurements.temporal_types import TemporalKey
from gridfm_datakit_distr.measurements.types import MeasurementLayout, SampleKey
from gridfm_datakit_distr.model.electrical import ElectricalModel

TrajectoryId = tuple[str, int, int]
"""``(network_id, variant_idx, trajectory_id)``."""
DEFAULT_STALENESS_EDGES_S = (0.0, 300.0, 900.0)
UNKNOWN_AGE = "age_unknown"
"""The staleness bin of ``ok`` steps without a reading age (NaN)."""


@dataclass(frozen=True, slots=True, eq=False)
class TemporalReferenceStep:
    """The truth of one trajectory step at ``query_time_s`` (s from trajectory start): the model,
    the power-flow node voltages (V), the measurement layout and, per layout channel, whether a
    direct voltage reading of it has arrived by the query time (entries of other channel kinds
    are ignored). The remaining fields are those of
    :class:`~gridfm_datakit_distr.evaluation.state_estimation.ReferenceSample`, which validates
    them when the step is scored."""

    key: TemporalKey
    scenario_s: int
    query_time_s: int
    model: ElectricalModel
    v_true: NDArray[np.complex128]
    layout: MeasurementLayout
    present_direct_v: NDArray[np.bool_]
    pf_status: str = PF_LABEL_STATUS
    effective_reference: str | None = None
    vmin_pu: float = 0.90
    vmax_pu: float = 1.10

    def __post_init__(self) -> None:
        for name in ("scenario_s", "query_time_s"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"reference {self.key}: {name} must be a non-negative int")


@dataclass(frozen=True, slots=True, eq=False)
class TemporalEstimateInput:
    """An estimator's answer for one trajectory step: status and SI complex node voltages (V,
    the model's node order) as in
    :class:`~gridfm_datakit_distr.evaluation.state_estimation.EstimateRecord`, plus what it was
    built from: the readings used, their age at the query time (s; NaN when unknown or none),
    and whether any came from a partial window or arrived late."""

    key: TemporalKey
    status: EstimateStatus
    v_est: NDArray[np.complex128] | None = None
    wall_time_s: float | None = None
    n_used_readings: int = 0
    max_reading_age_s: float = math.nan
    mean_reading_age_s: float = math.nan
    has_partial_window: bool = False
    has_late_packet: bool = False

    def __post_init__(self) -> None:
        owner = f"estimate {self.key}"
        if self.n_used_readings < 0:
            raise ValueError(f"{owner}: n_used_readings must be >= 0")
        for name in ("max_reading_age_s", "mean_reading_age_s"):
            age = getattr(self, name)
            if not (math.isnan(age) or (math.isfinite(age) and age >= 0.0)):
                raise ValueError(f"{owner}: {name} must be NaN or finite and >= 0, got {age}")
        if self.mean_reading_age_s > self.max_reading_age_s:  # False when either is NaN
            raise ValueError(f"{owner}: mean_reading_age_s exceeds max_reading_age_s")


@dataclass(frozen=True, slots=True)
class TrajectorySummary:
    """One trajectory: status counts of its steps (``n_ineligible`` those without a converged
    power flow), magnitude MAEs pooled over the pairs (pu) or neutral nodes (V) of its ``ok``
    steps, and over those steps the mean of their mean reading age and the largest reading age
    (s); NaN without."""

    network_id: str
    variant_idx: int
    trajectory_id: int
    counts: StatusCounts
    unmetered_mag_mae_pu: float
    all_customer_mag_mae_pu: float
    neutral_mag_mae_v: float
    mean_reading_age_s: float
    max_reading_age_s: float


@dataclass(frozen=True, slots=True)
class StalenessBinSummary:
    """The ``ok`` steps whose mean reading age falls in one bin (module doc), and their
    magnitude MAEs pooled over their pairs (pu; NaN without)."""

    label: str
    n_ok: int
    unmetered_mag_mae_pu: float
    all_customer_mag_mae_pu: float


@dataclass(frozen=True, slots=True)
class TemporalDSSEEvaluationReport:
    """A temporal study's evaluation: the snapshot evaluation of every step (``overall``), per
    trajectory, the unweighted mean of the trajectories' unmetered MAE over those with a scored
    unmetered pair (NaN without), the bins by staleness, and the ``ok`` steps built from a
    partial window or a late packet."""

    study_id: str
    overall: DSSEEvaluationReport
    by_trajectory: dict[TrajectoryId, TrajectorySummary]
    macro_trajectory_unmetered_mae_pu: float
    by_staleness: tuple[StalenessBinSummary, ...]
    partial_window_ok: int
    late_packet_ok: int

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values, NaN (undefined) as None; ``by_trajectory`` as a list."""
        out = _plain(self)
        assert isinstance(out, dict)
        out["by_trajectory"] = _plain(list(self.by_trajectory.values()))
        return out


@dataclass(frozen=True, slots=True)
class TemporalComparisonReport:
    """A rolling and a snapshot estimator on the same eligible steps: each one's full success
    rate, the steps both, only the rolling or only the snapshot solved, the paired comparison on
    those both solved (``a`` the rolling, ``b`` the snapshot), and the rolling estimator's
    unmetered magnitude MAE pooled over the steps only it solved (pu; NaN without)."""

    snapshot_success_rate: float
    rolling_success_rate: float
    n_total_steps: int
    n_common_ok: int
    n_rolling_only_ok: int
    n_snapshot_only_ok: int
    paired: PairedComparison
    rolling_only_unmetered_mae_pu: float

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values, NaN (undefined) as None."""
        out = _plain(self)
        assert isinstance(out, dict)
        return out


_Row = tuple[TemporalReferenceStep, ScenarioDSSEMetrics | None, TemporalEstimateInput | None]
"""A step: its truth, its metrics (None if ineligible) and its estimate (None if missing)."""
_Ok = tuple[ScenarioDSSEMetrics, TemporalEstimateInput]


def evaluate_temporal_dsse(
    references: Sequence[TemporalReferenceStep],
    estimates: Sequence[TemporalEstimateInput],
    *,
    expected_study_id: str | None = None,
    strict_keys: bool = False,
    staleness_edges_s: tuple[float, ...] = DEFAULT_STALENESS_EDGES_S,
) -> TemporalDSSEEvaluationReport:
    """Score ``estimates`` against ``references`` (one study, module doc). ``ValueError`` on a
    study id other than the references' one (or ``expected_study_id``), a repeated trajectory
    step or estimate key, two steps sharing a sample key, a trajectory whose query times do not
    increase with the step index, an estimate without reference, bad staleness edges, or, with
    ``strict_keys``, an eligible step without estimate (else ``missing``)."""
    labels = _bin_labels(staleness_edges_s)
    studies = {r.key.study_id for r in references} | {e.key.study_id for e in estimates}
    if expected_study_id is not None:
        studies.add(expected_study_id)
    if len(studies) > 1:
        wanted = "one" if expected_study_id is None else repr(expected_study_id)
        raise ValueError(f"study ids {sorted(studies)}, expected {wanted}")
    sample_of = _sample_keys(references)
    given: dict[TemporalKey, TemporalEstimateInput] = {}
    for e in estimates:
        if e.key in given:
            raise ValueError(f"repeated estimate keys, e.g. {e.key}")
        if e.key not in sample_of:
            raise ValueError(f"estimate without reference: {e.key}")
        given[e.key] = e
    overall = evaluate_dsse(
        (_reference_sample(r, sample_of[r.key]) for r in references),
        (EstimateRecord(sample_of[e.key], e.status, e.v_est, e.wall_time_s) for e in estimates),
        expected_study_id=expected_study_id,
        strict_keys=strict_keys,
    )
    scored = {s.key: s for s in overall.per_scenario}
    rows: dict[TrajectoryId, list[_Row]] = defaultdict(list)
    for r in references:
        rows[_trajectory_id(r.key)].append((r, scored.get(sample_of[r.key]), given.get(r.key)))
    by_trajectory = {t: _trajectory(t, rows[t]) for t in sorted(rows)}
    ok = [step for t in sorted(rows) for step in _ok(rows[t])]
    maes = [
        m.unmetered_mag_mae_pu
        for m in by_trajectory.values()
        if not math.isnan(m.unmetered_mag_mae_pu)
    ]
    return TemporalDSSEEvaluationReport(
        study_id=overall.study_id,
        overall=overall,
        by_trajectory=by_trajectory,
        macro_trajectory_unmetered_mae_pu=math.fsum(maes) / len(maes) if maes else math.nan,
        by_staleness=_staleness(ok, staleness_edges_s, labels),
        partial_window_ok=sum(e.has_partial_window for _, e in ok),
        late_packet_ok=sum(e.has_late_packet for _, e in ok),
    )


def compare_temporal_estimators(
    rolling: TemporalDSSEEvaluationReport, snapshot: TemporalDSSEEvaluationReport
) -> TemporalComparisonReport:
    """Head-to-head of two evaluations of one study (:class:`TemporalComparisonReport`).
    ``ValueError`` across studies or when they hold different eligible steps."""
    paired = compare_dsse_reports(rolling.overall, snapshot.overall)
    mine = {s.key: s for s in rolling.overall.per_scenario}
    theirs = {s.key: s for s in snapshot.overall.per_scenario}
    if mine.keys() != theirs.keys():
        diff = len(mine.keys() ^ theirs.keys())
        raise ValueError(f"the evaluations differ by {diff} eligible steps")
    rolling_ok = {k for k, s in mine.items() if s.status == "ok"}
    snapshot_ok = {k for k, s in theirs.items() if s.status == "ok"}
    rolling_only = rolling_ok - snapshot_ok
    return TemporalComparisonReport(
        snapshot_success_rate=snapshot.overall.counts.success_rate,
        rolling_success_rate=rolling.overall.counts.success_rate,
        n_total_steps=len(mine),
        n_common_ok=paired.n_common_ok,
        n_rolling_only_ok=len(rolling_only),
        n_snapshot_only_ok=len(snapshot_ok - rolling_ok),
        paired=paired,
        rolling_only_unmetered_mae_pu=_mae(
            mine[k].subsets["unmetered_customer"].mag_pu for k in rolling_only
        ),
    )


def _trajectory_id(key: TemporalKey) -> TrajectoryId:
    return key.network_id, key.variant_idx, key.trajectory_id


def _sample_keys(references: Iterable[TemporalReferenceStep]) -> dict[TemporalKey, SampleKey]:
    """Each step's sample key; ``ValueError`` on a repeated trajectory step, a sample key shared
    by two steps, or query times that do not increase with the step index."""
    out: dict[TemporalKey, SampleKey] = {}
    owner: dict[SampleKey, TemporalKey] = {}
    times: dict[TrajectoryId, dict[int, int]] = defaultdict(dict)
    for r in references:
        steps = times[_trajectory_id(r.key)]
        if r.key.step_idx in steps:
            raise ValueError(f"repeated trajectory step {(*_trajectory_id(r.key), r.key.step_idx)}")
        steps[r.key.step_idx] = r.query_time_s
        sample = r.key.to_sample_key(r.scenario_s)
        if sample in owner:
            raise ValueError(f"steps {owner[sample]} and {r.key} share the sample key {sample}")
        owner[sample] = r.key
        out[r.key] = sample
    for t, steps in times.items():
        for (i, ti), (j, tj) in pairwise(sorted(steps.items())):
            if tj <= ti:
                raise ValueError(
                    f"trajectory {t}: step {j} at {tj} s is not after step {i} at {ti} s"
                )
    return out


def _reference_sample(r: TemporalReferenceStep, key: SampleKey) -> ReferenceSample:
    return ReferenceSample(
        key=key,
        model=r.model,
        v_true=r.v_true,
        layout=r.layout,
        present=r.present_direct_v,
        pf_status=r.pf_status,
        vmin_pu=r.vmin_pu,
        vmax_pu=r.vmax_pu,
        effective_reference=r.effective_reference,
    )


def _ok(rows: Iterable[_Row]) -> list[_Ok]:
    """The ``ok`` steps of ``rows`` (an ``ok`` step has an estimate)."""
    out: list[_Ok] = []
    for _, score, est in rows:
        if score is not None and score.status == "ok":
            assert est is not None
            out.append((score, est))
    return out


def _trajectory(t: TrajectoryId, rows: Sequence[_Row]) -> TrajectorySummary:
    statuses = [s.status for _, s, _ in rows if s is not None]
    ok = _ok(rows)
    means = [e.mean_reading_age_s for _, e in ok if not math.isnan(e.mean_reading_age_s)]
    maxima = [e.max_reading_age_s for _, e in ok if not math.isnan(e.max_reading_age_s)]
    return TrajectorySummary(
        network_id=t[0],
        variant_idx=t[1],
        trajectory_id=t[2],
        counts=StatusCounts.of(statuses, n_ineligible=len(rows) - len(statuses)),
        unmetered_mag_mae_pu=_mae(s.subsets["unmetered_customer"].mag_pu for s, _ in ok),
        all_customer_mag_mae_pu=_mae(s.subsets["all_customer"].mag_pu for s, _ in ok),
        neutral_mag_mae_v=_mae(s.neutral_mag_v for s, _ in ok),
        mean_reading_age_s=math.fsum(means) / len(means) if means else math.nan,
        max_reading_age_s=max(maxima, default=math.nan),
    )


def _bin_labels(edges: Sequence[float]) -> tuple[str, ...]:
    """The labels of the staleness bins on ``edges`` (module doc), the unknown age last."""
    if not edges or not all(math.isfinite(e) and e >= 0.0 for e in edges):
        raise ValueError(f"staleness edges must be finite, >= 0 and not none, got {edges}")
    if any(b <= a for a, b in pairwise(edges)):
        raise ValueError(f"staleness edges must increase strictly, got {edges}")
    middle = (f"age_{a:g}_{b:g}s" for a, b in pairwise(edges))
    return (f"age_le_{edges[0]:g}s", *middle, f"age_gt_{edges[-1]:g}s", UNKNOWN_AGE)


def _staleness(
    ok: Sequence[_Ok], edges: Sequence[float], labels: Sequence[str]
) -> tuple[StalenessBinSummary, ...]:
    """The ``ok`` steps binned by mean reading age (``bisect_left``: an age on an edge falls in
    the bin it closes)."""
    bins: list[list[ScenarioDSSEMetrics]] = [[] for _ in labels]
    for score, est in ok:
        age = est.mean_reading_age_s
        bins[len(labels) - 1 if math.isnan(age) else bisect_left(edges, age)].append(score)
    return tuple(
        StalenessBinSummary(
            label=label,
            n_ok=len(scores),
            unmetered_mag_mae_pu=_mae(s.subsets["unmetered_customer"].mag_pu for s in scores),
            all_customer_mag_mae_pu=_mae(s.subsets["all_customer"].mag_pu for s in scores),
        )
        for label, scores in zip(labels, bins, strict=True)
    )


def _mae(summaries: Iterable[ErrorSummary | None]) -> float:
    """The mean error pooled over every error the summaries count; NaN without."""
    held = [e for e in summaries if e is not None and e.count]
    n = sum(e.count for e in held)
    return math.fsum(e.mae * e.count for e in held) / n if n else math.nan
