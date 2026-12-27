"""Reproducible state-estimation benchmark studies over a power-flow dataset: meter coverage with
and without training priors, and the runner the studies share. A research script, not part of
the package's API: import it from the repository root
(``from scripts.benchmarks.dsse_study import run_coverage_study``).

Protocol. The evaluation scenarios are those of one split, at most ``max_scenarios_per_feeder``
labelled ones per network, the first by ``(variant_idx, s)`` (:func:`capped_split`), so a split
table gives the same scenarios on every run. Every configuration of a study is scored on them,
so the cells compare matched keys. Priors of the unmetered services are fitted on the training
split alone (:func:`~gridfm_datakit_distr.state_estimation.priors.fit_service_priors`), and
bad-data thresholds on the validation split alone; the three splits must differ. An estimator
sees what a bundle holds (:func:`~gridfm_datakit_distr.views.state_estimation.estimator_sample`),
its service points included (read off the model it can build,
:func:`~gridfm_datakit_distr.state_estimation.constraints.model_from_measurement_data`): the
truth (:func:`~gridfm_datakit_distr.evaluation.dsse_dataset.reference_sample`) goes to
:func:`~gridfm_datakit_distr.evaluation.state_estimation.evaluate_dsse` only.

Coverage (:func:`run_coverage_study`). Each ``(share, prior_policy)`` cell pools every
placement and replicate. At a share of 0 or 1 every placement meters the same services and,
the noise streams ignoring ``placement_id``, reads the same values: with
``collapse_extreme_placements`` one placement stands for all (``n_nominal_placements`` and
``n_effective_placements`` both kept). With priors, ``success_restored_fraction`` is the share
of the cell's samples that fail without priors and succeed with them, every sample of the cell
in the denominator (failed by either estimator or none); ``success_lost_fraction`` the reverse.

The robustness study (``scripts/benchmarks/dsse_robustness.py``) runs on the same runner.

Timing and memory. ``wall_time_mean_s`` is the estimators' own wall time. ``peak_memory_mb`` is
the peak of the Python and NumPy allocations traced (``tracemalloc``) in a separate solve of the
first sample of each network per cell, so tracing never slows the timed solves; allocations
outside Python's allocator (SuperLU's factors) are not seen.

Reports are evaluator-side: their ``config`` holds the seed, which regenerates every noise draw.
Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

import dataclasses
import math
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.dsse_dataset import reference_sample
from gridfm_datakit_distr.evaluation.metrics import ErrorSummary
from gridfm_datakit_distr.evaluation.state_estimation import (
    DSSEEvaluationReport,
    EstimateRecord,
    EstimateStatus,
    ReferenceSample,
    StatusCounts,
    _plain,
    alignment_reference,
    evaluate_dsse,
    nominal_flat_voltage,
)
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.splits import read_splits
from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.corruptions import simulate_corrupted_observations
from gridfm_datakit_distr.measurements.placement import enumerate_service_points
from gridfm_datakit_distr.measurements.types import (
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    ServicePoint,
)
from gridfm_datakit_distr.state_estimation.constraints import model_from_measurement_data
from gridfm_datakit_distr.state_estimation.priors import (
    PseudoMeasurementModel,
    augment_with_priors,
    fit_service_priors,
)
from gridfm_datakit_distr.state_estimation.robust import (
    flag_bad_data,
)
from gridfm_datakit_distr.state_estimation.sparse import SparseWLSConfig, solve_wls_sparse
from gridfm_datakit_distr.state_estimation.wls import WLSConfig, solve_wls_dense
from gridfm_datakit_distr.views.state_estimation import (
    StateEstimationDataset,
    StateEstimationSample,
    StudyReport,
    estimator_sample,
)

Solver = Literal["dense", "sparse", "flat"]
PriorPolicy = Literal["none", "population", "unavailable"]
Loss = Literal["linear", "huber"]
_EXTREME = (0.0, 1.0)

BadDataRun = tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]]
"""One sample's whitened residuals spread over its channels, present mask, bad-data mask."""


@dataclass(frozen=True, slots=True)
class CoverageStudyConfig:
    """The grid of :func:`run_coverage_study` (module doc)."""

    shares: tuple[float, ...] = (0.0, 0.10, 0.30, 0.60, 1.0)
    placement_ids: tuple[int, ...] = (0, 1, 2)
    replicates: tuple[int, ...] = (0, 1, 2)
    max_scenarios_per_feeder: int = 20
    collapse_extreme_placements: bool = True
    solver: Solver = "sparse"
    prior_policies: tuple[PriorPolicy, ...] = ("none", "population")

    def __post_init__(self) -> None:
        if not self.shares or not all(0.0 <= s <= 1.0 for s in self.shares):
            raise ValueError(f"shares must be in [0, 1], got {self.shares}")
        for name in ("placement_ids", "replicates"):
            ids = getattr(self, name)
            if not ids or min(ids) < 0 or len(set(ids)) != len(ids):
                raise ValueError(f"{name} must be distinct integers >= 0, got {ids}")
        if self.max_scenarios_per_feeder < 1:
            raise ValueError("max_scenarios_per_feeder must be >= 1")
        if self.solver not in get_args(Solver):
            raise ValueError(f"solver must be one of {get_args(Solver)}, not {self.solver!r}")
        policies = self.prior_policies
        if not policies or len(set(policies)) != len(policies):
            raise ValueError(f"prior_policies must be distinct and not empty, got {policies}")
        if not set(policies) <= set(get_args(PriorPolicy)):
            raise ValueError(f"prior_policies must be among {get_args(PriorPolicy)}")


@dataclass(frozen=True, slots=True)
class StudyCellResult:
    """One cell: its samples pooled over its placements and replicates. Errors are MAEs pooled
    over every pair (or neutral node) of the ``ok`` samples, NaN without; ``actual_coverage`` the
    metered share of the eligible service points; ``max_constraint_residual_a`` over the ``ok``
    estimates; the restoration fractions NaN without the ``none`` policy to pair with."""

    share: float
    prior_policy: str
    n_nominal_placements: int
    n_effective_placements: int
    n_replicates: int
    n_observations: int
    """Eligible samples scored (observation sets), every outcome included."""
    actual_coverage: float
    counts: StatusCounts
    unmetered_mag_mae_pu: float
    instrumented_mag_mae_pu: float
    all_customer_mag_mae_pu: float
    neutral_mag_mae_v: float
    success_restored_fraction: float
    success_lost_fraction: float
    wall_time_mean_s: float
    peak_memory_mb: float
    iterations_mean: float
    max_constraint_residual_a: float


@dataclass(frozen=True, slots=True)
class StudyProvenance:
    """What fixes a study's inputs (shared by both reports)."""

    study: str
    config: dict[str, Any]
    """The resolved base measurement config, seed included."""
    dataset_digest: str
    eval_split: str
    eval_split_digest: str | None
    train_split: str
    priors: dict[str, dict[str, Any]]
    """Per prior policy, the provenance of the priors (training split digest and counts)."""
    exclusions_by_reason: dict[str, int]
    skip_reasons: dict[str, int]


@dataclass(frozen=True, slots=True)
class CoverageStudyReport:
    """:func:`run_coverage_study`: provenance, the grid, a cell per ``(share, prior_policy)``."""

    provenance: StudyProvenance
    study_config: CoverageStudyConfig
    cells: tuple[StudyCellResult, ...]
    wall_time_s: float

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values, NaN (undefined) as None."""
        out = _plain(self)
        assert isinstance(out, dict)
        return out


def capped_split(
    reader: DatasetReader, splits: pa.Table | Path, split: str, max_per_network: int
) -> pa.Table:
    """The rows of ``split`` in ``splits`` (a split table or its path) with a power-flow label,
    at most ``max_per_network`` per network: the first by ``(variant_idx, s)``. ``ValueError``
    when none is left."""
    table = splits if isinstance(splits, pa.Table) else read_splits(Path(splits))
    labelled = set(reader.labelled_ids("pf").tolist())
    names = ("network_id", "variant_idx", "s", "scenario_id", "split")
    columns = (table[name].to_pylist() for name in names)
    rows = sorted(
        (str(n), int(k), int(s), i)
        for i, (n, k, s, sid, part) in enumerate(zip(*columns, strict=True))
        if part == split and int(sid) in labelled
    )
    taken: Counter[str] = Counter()
    keep = []
    for network, _, _, i in rows:
        if taken[network] < max_per_network:
            taken[network] += 1
            keep.append(i)
    if not keep:
        raise ValueError(f"no scenario with a power-flow label in split {split!r}")
    return table.take(keep)


@dataclass(frozen=True, slots=True)
class _Variant:
    """How one estimate is made of a sample: with priors or not, the loss, and the bad-data
    threshold applied to its residuals (None: no flags)."""

    priors: PseudoMeasurementModel | None = None
    loss: Loss = "linear"
    threshold: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _Solved:
    status: EstimateStatus
    v_est: NDArray[np.complex128] | None
    wall_time_s: float
    iterations: int
    constraint_residual_a: float
    residuals: NDArray[np.float64] | None
    """Whitened residuals over the present channels, in layout order."""


@dataclass(frozen=True, slots=True, eq=False)
class _Run:
    """One variant over the samples of one configuration."""

    study: StudyReport
    report: DSSEEvaluationReport | None
    """None without eligible samples."""
    solved: tuple[_Solved, ...]
    peak_mb: float
    bad_data: tuple[BadDataRun, ...]
    """Of the ``ok`` samples with a bad-data mask, for calibration."""
    layouts: dict[str, MeasurementLayout]
    """The first sample's layout of each network."""


def _solve(
    solver: Solver,
    network: NetworkMeasurementData,
    layout: MeasurementLayout,
    observation: ObservationSet,
    reference: str | None,
    loss: Loss,
) -> _Solved:
    if reference is None:
        return _Solved("ambiguous_reference", None, 0.0, 0, math.nan, None)
    if solver == "flat":
        start = time.perf_counter()
        v = nominal_flat_voltage(model_from_measurement_data(network, layout=layout), reference)
        return _Solved("ok", v, time.perf_counter() - start, 0, math.nan, None)
    r = (
        solve_wls_dense(network, layout, observation, reference=reference,
                        config=WLSConfig(loss=loss))
        if solver == "dense"
        else solve_wls_sparse(network, layout, observation, reference=reference,
                              config=SparseWLSConfig(loss=loss))
    )  # fmt: skip
    return _Solved(r.status, r.v_est, r.wall_time_s, r.iterations, r.max_constraint_residual_a,
                   r.weighted_residuals)  # fmt: skip


def _peak_mb(solve: Callable[[], object]) -> float:
    """The peak traced allocation (MiB) of ``solve`` above what was held before it."""
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    before = tracemalloc.get_traced_memory()[0]
    try:
        solve()
    finally:
        peak = tracemalloc.get_traced_memory()[1]
        if not tracing:
            tracemalloc.stop()
    return (peak - before) / 2**20


def _samples(
    data: StateEstimationDataset, config: MeasurementConfig
) -> Iterator[tuple[StateEstimationSample, ReferenceSample]]:
    """The estimator's sample and the evaluator's truth of each eligible record of ``data``
    (streamed without corruptions); with corruptions in ``config``, the readings are drawn
    again with them, on the same outages and Gaussian errors, and the truth gets their mask."""
    corrupt = config.noise != data.config.noise
    for r in data.reference_records():
        if not r.eligible:
            continue  # counted by the study report
        sample, mask = estimator_sample(r), None
        if corrupt:
            assert r.bundle is not None  # eligible
            assert r.simulation is not None
            clean = r.simulation.clean_values
            obs, meta, _ = simulate_corrupted_observations(
                r.bundle.layout, clean, config, key=r.key
            )
            sample, mask = dataclasses.replace(sample, observation=obs), meta.bad_data_mask
        present = sample.observation.present
        yield sample, reference_sample(r, data.reader, present=present, bad_data_mask=mask)


def _run(
    reader: DatasetReader,
    config: MeasurementConfig,
    table: pa.Table,
    split: str,
    solver: Solver,
    variants: Mapping[str, _Variant],
) -> dict[str, _Run]:
    """Each variant's estimates of the samples of ``config`` on the ``split`` rows of
    ``table``, scored."""
    noise = config.noise.with_updates(bias_by_sensor={}, outlier_rate=0.0, pq_correlation=0.0)
    data = StateEstimationDataset(reader.root, config.with_updates(noise=noise), table, split=split)
    truths: list[ReferenceSample] = []
    records: dict[str, list[EstimateRecord]] = {name: [] for name in variants}
    solved: dict[str, list[_Solved]] = {name: [] for name in variants}
    bad: dict[str, list[BadDataRun]] = {name: [] for name in variants}
    peak = dict.fromkeys(variants, 0.0)
    traced: set[tuple[str, str]] = set()
    services: dict[str, list[ServicePoint]] = {}
    layouts: dict[str, MeasurementLayout] = {}
    for sample, truth in _samples(data, config):
        truths.append(truth)
        network_id, n_channels = sample.key.network_id, len(sample.layout.channels)
        layouts.setdefault(network_id, sample.layout)
        if sample.layout.variant_id not in services:  # what the estimator can build
            model = model_from_measurement_data(sample.network, layout=sample.layout)
            services[sample.layout.variant_id] = enumerate_service_points(model)[0]
        sources = [sample.network.node_conductors[k] for k in sample.network.source_nodes]
        reference = alignment_reference(sample.reference, sources)
        for name, variant in variants.items():
            layout, obs = sample.layout, sample.observation
            if variant.priors is not None:
                augmented = augment_with_priors(
                    layout, obs, services[layout.variant_id], variant.priors, network_id=network_id
                )
                layout, obs = augmented.layout, augmented.observation
            args = (solver, sample.network, layout, obs, reference, variant.loss)
            out = _solve(*args)
            if (name, network_id) not in traced:
                traced.add((name, network_id))
                peak[name] = max(peak[name], _peak_mb(partial(_solve, *args)))
            solved[name].append(out)
            flags = None
            if out.status == "ok" and out.residuals is not None and truth.bad_data_mask is not None:
                spread = np.zeros(len(layout.channels))
                spread[obs.present] = out.residuals
                present = sample.observation.present
                bad[name].append((spread[:n_channels], present, truth.bad_data_mask))
                if variant.threshold is not None:
                    flags = flag_bad_data(spread[:n_channels], present, threshold=variant.threshold)
            records[name].append(
                EstimateRecord(sample.key, out.status, out.v_est, out.wall_time_s, flags)
            )
    study = data.study_report()
    return {
        name: _Run(study, evaluate_dsse(truths, records[name]) if truths else None,
                   tuple(solved[name]), peak[name], tuple(bad[name]), layouts)
        for name in variants
    }  # fmt: skip


def _pooled(summaries: Sequence[ErrorSummary]) -> float:
    """The MAE of the errors behind ``summaries``, NaN without any."""
    n = sum(s.count for s in summaries if s.count)
    return math.fsum(s.mae * s.count for s in summaries if s.count) / n if n else math.nan


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else math.nan


def _cell(
    share: float,
    policy: str,
    runs: Sequence[_Run],
    paired_with: Sequence[_Run] | None,
    placements: tuple[int, int],
    n_replicates: int,
) -> StudyCellResult:
    """``runs`` pooled; ``paired_with`` the same configurations without priors."""
    reports = [r.report for r in runs if r.report is not None]
    after = {s.key: s.status for rep in reports for s in rep.per_scenario}
    restored = lost = math.nan
    if paired_with is not None and after:
        before = {s.key: s.status for r in paired_with if r.report for s in r.report.per_scenario}
        restored = sum(before[k] != "ok" and s == "ok" for k, s in after.items()) / len(after)
        lost = sum(before[k] == "ok" and s != "ok" for k, s in after.items()) / len(after)
    installed = sum(sum(r.study.installed_services_by_network.values()) for r in runs)
    eligible = sum(sum(r.study.eligible_services_by_network.values()) for r in runs)
    solved = [s for r in runs for s in r.solved]
    residuals = [s.constraint_residual_a for s in solved if s.status == "ok"]

    def mae(subset: str) -> float:
        return _pooled([rep.pooled.subsets[subset].mag_pu for rep in reports])

    return StudyCellResult(
        share=share,
        prior_policy=policy,
        n_nominal_placements=placements[0],
        n_effective_placements=placements[1],
        n_replicates=n_replicates,
        n_observations=len(after),
        actual_coverage=installed / eligible if eligible else math.nan,
        counts=StatusCounts.of(list(after.values()), sum(r.study.n_skipped for r in runs)),
        unmetered_mag_mae_pu=mae("unmetered_customer"),
        instrumented_mag_mae_pu=mae("instrumented_customer"),
        all_customer_mag_mae_pu=mae("all_customer"),
        neutral_mag_mae_v=_pooled([rep.pooled.neutral_mag_v for rep in reports]),
        success_restored_fraction=restored,
        success_lost_fraction=lost,
        wall_time_mean_s=_mean([s.wall_time_s for s in solved]),
        peak_memory_mb=max((r.peak_mb for r in runs), default=math.nan),
        iterations_mean=_mean([float(s.iterations) for s in solved]),
        max_constraint_residual_a=max((x for x in residuals if math.isfinite(x)), default=math.nan),
    )


def _at(base: MeasurementConfig, share: float, pid: int, replicate: int) -> MeasurementConfig:
    services = base.services.with_updates(share=share)
    return base.with_updates(services=services, placement_id=pid, replicate=replicate)


def _distinct(*splits: str) -> None:
    if len(set(splits)) != len(splits):
        raise ValueError(f"the evaluation, training and validation splits must differ: {splits}")


def _provenance(
    base: MeasurementConfig,
    first: _Run,
    eval_split: str,
    train_split: str,
    priors: Mapping[str, PseudoMeasurementModel],
) -> StudyProvenance:
    study = first.study
    return StudyProvenance(
        study=base.study,
        config=base.model_dump(mode="json"),
        dataset_digest=study.dataset_manifest_digest,
        eval_split=eval_split,
        eval_split_digest=study.split_digest,
        train_split=train_split,
        priors={p: dataclasses.asdict(m.provenance) for p, m in priors.items()},
        exclusions_by_reason=study.exclusions_by_reason,
        skip_reasons=study.skip_reasons,
    )


def run_coverage_study(
    reader: DatasetReader,
    base_config: MeasurementConfig,
    splits: pa.Table | Path,
    *,
    eval_split: str = "test",
    train_split: str = "train",
    study_config: CoverageStudyConfig | None = None,
) -> CoverageStudyReport:
    """Every ``(share, prior_policy)`` cell of ``study_config`` on the capped ``eval_split``
    samples of ``base_config`` (its share, placement and replicate replaced), priors fitted on
    ``train_split`` alone (module doc). ``ValueError`` if the two splits are one."""
    cfg = CoverageStudyConfig() if study_config is None else study_config
    _distinct(eval_split, train_split)
    start = time.perf_counter()
    table = capped_split(reader, splits, eval_split, cfg.max_scenarios_per_feeder)
    priors: dict[str, PseudoMeasurementModel] = {
        p: fit_service_priors(reader, splits, train_split=train_split, fallback_policy=p)
        for p in cfg.prior_policies
        if p != "none"
    }
    variants: dict[str, _Variant] = {p: _Variant(priors.get(p)) for p in cfg.prior_policies}
    cells: list[StudyCellResult] = []
    first: _Run | None = None
    for share in cfg.shares:
        extreme = cfg.collapse_extreme_placements and share in _EXTREME
        placements = cfg.placement_ids[:1] if extreme else cfg.placement_ids
        runs = [
            _run(reader, _at(base_config, share, pid, rep), table, eval_split, cfg.solver, variants)
            for pid in placements
            for rep in cfg.replicates
        ]
        if first is None:
            first = runs[0][cfg.prior_policies[0]]
        counts = (len(cfg.placement_ids), len(placements))
        for p in cfg.prior_policies:
            paired = [r["none"] for r in runs] if "none" in variants and p != "none" else None
            cells.append(_cell(share, p, [r[p] for r in runs], paired, counts, len(cfg.replicates)))
    assert first is not None
    return CoverageStudyReport(
        provenance=_provenance(base_config, first, eval_split, train_split, priors),
        study_config=cfg,
        cells=tuple(cells),
        wall_time_s=time.perf_counter() - start,
    )
