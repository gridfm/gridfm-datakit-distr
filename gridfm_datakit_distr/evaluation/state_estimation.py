"""State-estimation evaluation: estimated node voltages against each sample's power-flow truth,
scored above all where the operator reads no voltage.

The quantities are those of :mod:`gridfm_datakit_distr.evaluation.metrics`: phase-to-neutral
pairs (:func:`~gridfm_datakit_distr.model.pairs.phase_neutral_pairs`; phase to phase in a zone
whose voltage to ground is a numerical convention, so no absolute earth potential there is
scored), errors ``||U_est| - |U_true|| / V_nom`` (magnitude) and ``|U_est - U_true| / V_nom``
(complex) per unit of each pair's nominal voltage; neutral errors in V on the neutral nodes
outside such zones; ``|VUF_est - VUF_true|``; violation detection (``voltage``, ``thermal``,
``neutral``, ``any``) at the estimated against the true voltages.

Reference frame. Without synchronized phasors the angles are known up to one common rotation:
the truth and the estimate are each turned, independently, so that the source node of the
reference phase sits at angle 0 (:func:`align_reference_frame`). A synchronized study is scored
as is, so a common rotation of the estimate is an error; a sample of it that lost every phasor
and fell back (``effective_reference`` ``unsynchronized``) is aligned on the first source phase
of ``a``, ``b``, ``c`` with one source node, and is ``ambiguous_reference`` without one.

Customer subsets. A customer pair's phase node is a node of an enabled load. A pair has a direct
voltage measurement when a ``v_mag``, ``v_re`` or ``v_im`` channel of the layout reads that pair
(either orientation); a meter of power only does not count. Per sample, with *present* the
delivered channels:

- ``unmetered_customer`` (primary endpoint): customer pairs without a present direct voltage
  reading; the disjoint union of
- ``outage_only_customer``: a direct voltage channel is installed, none is present, and
- ``never_metered_customer``: no direct voltage channel is installed;
- ``instrumented_customer``: a direct voltage reading is present;
- ``all_customer`` and ``all_pairs``.

Statuses. Each eligible sample (a converged power flow) gets one :data:`EstimateStatus`. An
``ok`` estimate that is missing, of the wrong shape or not finite is ``invalid_result``; one
whose reference node sits at about 0 V is ``ambiguous_reference``; a sample without estimate is
``missing``. Only ``ok`` samples are scored; none counts as a zero error.

Memory. References are read once, in their order, and estimates once, in any order; the
estimates' voltages and the errors pooled wait in temporary files
(:mod:`~gridfm_datakit_distr.evaluation.dsse_spool`), so that what stays in memory per sample is
its key, its summaries and any bad-data flags of its estimate.

Paired comparisons (:func:`compare_dsse_reports`) compare a subset of a sample only where it holds
the same pairs in both reports: a customer whose meter one study loses and the other keeps sits
in different subsets, and such a sample is counted apart, never compared.

Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

import hashlib
import math
import weakref
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.dsse_spool import ErrorSpool, EstimateStash
from gridfm_datakit_distr.evaluation.metrics import (
    VIOLATIONS,
    ConfusionCounts,
    ErrorSummary,
    _cached_layout,
    _violations,
    to_plain,
)
from gridfm_datakit_distr.io.reader import PF_LABEL_STATUS
from gridfm_datakit_distr.measurements.types import VOLTAGE_KINDS, MeasurementLayout, SampleKey
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.extraction import MAX_CACHED_STATES
from gridfm_datakit_distr.model.ground import conventional_zones
from gridfm_datakit_distr.model.pairs import pair_voltages
from gridfm_datakit_distr.opf.support import TrafoThermalMode
from gridfm_datakit_distr.stats.physics import vuf

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
BoolArray = NDArray[np.bool_]

EstimateStatus = Literal[
    "ok", "no_measurements", "rank_deficient", "ill_conditioned", "ambiguous_reference",
    "unsupported", "size_limit", "not_converged", "invalid_result", "missing",
]  # fmt: skip
ESTIMATE_STATUSES: tuple[str, ...] = get_args(EstimateStatus)
UNOBSERVABLE = ("rank_deficient", "ill_conditioned")
FAILED = ("not_converged", "invalid_result", "ambiguous_reference", "no_measurements", "size_limit")
REFERENCES = ("synchronized", "source_phase_a", "source_phase_b", "source_phase_c")
UNSYNCHRONIZED = "unsynchronized"
"""The effective reference of a synchronized sample whose phasors were all lost."""
SUBSETS = (
    "unmetered_customer", "instrumented_customer", "outage_only_customer",
    "never_metered_customer", "all_customer", "all_pairs",
)  # fmt: skip
"""The pair subsets scored, the primary endpoint first (see the module doc)."""
_RAW = (
    *(f"{s}.{kind}" for s in SUBSETS for kind in ("mag", "complex")),
    "neutral_mag_v", "neutral_complex_v", "vuf",
)  # fmt: skip
"""The raw error arrays of a scored sample (:func:`_errors`)."""
NOMINAL_ANGLE_DEG = {"a": 0.0, "b": -120.0, "c": 120.0, "s1": 0.0, "s2": 180.0}
"""Angle of each phase conductor in balanced nominal operation (degrees); a neutral sits at 0 V."""


@dataclass(frozen=True, slots=True, eq=False)
class EstimateRecord:
    """An estimator's answer for one sample: SI complex node voltages (V, the model's node
    order) when ``status`` is ``ok``; optionally the channels it flagged as bad data, aligned
    with the layout's channels."""

    key: SampleKey
    status: EstimateStatus
    v_est: ComplexArray | None = None
    wall_time_s: float | None = None
    flagged_bad_data: BoolArray | None = None

    def __post_init__(self) -> None:
        if self.status not in ESTIMATE_STATUSES:
            raise ValueError(f"estimate {self.key}: unknown status {self.status!r}")
        t = self.wall_time_s
        if t is not None and not (math.isfinite(t) and t >= 0.0):
            raise ValueError(f"estimate {self.key}: wall_time_s must be finite and >= 0, got {t}")


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceSample:
    """The truth of one sample: the model at the scenario's network state, its power-flow node
    voltages (V), the measurement layout and the channels delivered (``present``), optionally
    the channels corrupted as bad data, the voltage bounds (pu of nominal), the reference the
    observations carry when it is not the layout's (module doc) and the transformer loading
    the thermal violations read (``networks.trafo_thermal_mode`` of the dataset,
    :func:`~gridfm_datakit_distr.opf.support.thermal_mode_of`). Built from a dataset by
    :func:`~gridfm_datakit_distr.evaluation.dsse_dataset.iter_reference_samples`."""

    key: SampleKey
    model: ElectricalModel
    v_true: ComplexArray
    layout: MeasurementLayout
    present: BoolArray
    pf_status: str = PF_LABEL_STATUS
    bad_data_mask: BoolArray | None = None
    vmin_pu: float = 0.90
    vmax_pu: float = 1.10
    effective_reference: str | None = None
    trafo_thermal_mode: TrafoThermalMode = "current"

    def __post_init__(self) -> None:
        owner = f"reference {self.key}"
        if self.effective_reference not in (None, UNSYNCHRONIZED, *REFERENCES):
            raise ValueError(f"{owner}: unknown effective reference {self.effective_reference!r}")
        if self.trafo_thermal_mode not in get_args(TrafoThermalMode):
            raise ValueError(f"{owner}: unknown trafo_thermal_mode {self.trafo_thermal_mode!r}")
        if self.key.network_id != self.model.network_id:
            raise ValueError(f"{owner}: model of network {self.model.network_id!r}")
        self.layout.validate_against_model(self.model)
        if self.layout.reference not in REFERENCES:
            raise ValueError(f"{owner}: unknown reference {self.layout.reference!r}")
        n, m = self.model.n_nodes, len(self.layout.channels)
        if np.shape(self.v_true) != (n,):
            raise ValueError(f"{owner}: v_true must have shape ({n},)")
        if self.pf_status == PF_LABEL_STATUS and not np.isfinite(self.v_true).all():
            raise ValueError(f"{owner}: a converged power flow with non-finite voltages")
        for name in ("present", "bad_data_mask"):
            mask = getattr(self, name)
            if mask is not None and (np.asarray(mask).dtype != np.bool_ or np.shape(mask) != (m,)):
                raise ValueError(f"{owner}: {name} must be a boolean array of shape ({m},)")
        if not 0.0 < self.vmin_pu < self.vmax_pu:
            raise ValueError(f"{owner}: need 0 < vmin_pu < vmax_pu")


@dataclass(frozen=True, slots=True)
class SubsetMetrics:
    """Errors of one pair subset, per unit of each pair's nominal voltage."""

    mag_pu: ErrorSummary
    complex_pu: ErrorSummary


@dataclass(frozen=True, slots=True)
class ScenarioDSSEMetrics:
    """One eligible sample: its status and, when ``ok``, its errors (per :data:`SUBSETS`; neutral
    in V; VUF a ratio), violation counts, bad-data detection counts (present channels only;
    None unless both the truth and the estimate mark bad data) and per subset a digest of the
    pairs it holds. Empty or None otherwise."""

    key: SampleKey
    status: EstimateStatus
    wall_time_s: float | None
    subsets: dict[str, SubsetMetrics] = field(default_factory=dict)
    neutral_mag_v: ErrorSummary | None = None
    neutral_complex_v: ErrorSummary | None = None
    vuf: ErrorSummary | None = None
    violations: dict[str, ConfusionCounts] = field(default_factory=dict)
    bad_data: ConfusionCounts | None = None
    subset_digests: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AggregatedDSSEMetrics:
    """Errors pooled over every pair, node or bus of the ``ok`` samples; counts summed."""

    n_scenarios: int
    subsets: dict[str, SubsetMetrics]
    neutral_mag_v: ErrorSummary
    neutral_complex_v: ErrorSummary
    vuf: ErrorSummary
    violations: dict[str, ConfusionCounts]
    bad_data: ConfusionCounts | None


@dataclass(frozen=True, slots=True)
class StatusCounts:
    """Eligible samples by outcome: ``n_ok + n_unobservable + n_unsupported + n_failed +
    n_missing == n_eligible``. ``n_ineligible``: samples without a converged power flow."""

    n_eligible: int
    n_attempted: int
    n_ok: int
    n_unobservable: int
    n_unsupported: int
    n_failed: int
    n_missing: int
    by_status: dict[str, int]
    n_ineligible: int = 0

    @classmethod
    def of(cls, statuses: Sequence[str], n_ineligible: int = 0) -> StatusCounts:
        by = Counter(statuses)
        return cls(
            n_eligible=len(statuses),
            n_attempted=len(statuses) - by["missing"],
            n_ok=by["ok"],
            n_unobservable=sum(by[s] for s in UNOBSERVABLE),
            n_unsupported=by["unsupported"],
            n_failed=sum(by[s] for s in FAILED),
            n_missing=by["missing"],
            by_status={s: by[s] for s in ESTIMATE_STATUSES},
            n_ineligible=n_ineligible,
        )

    @property
    def success_rate(self) -> float:
        """``n_ok / n_eligible``; NaN without eligible samples."""
        return self.n_ok / self.n_eligible if self.n_eligible else math.nan


@dataclass(frozen=True, slots=True)
class FeederSummary:
    """The samples of one network."""

    network_id: str
    counts: StatusCounts
    metrics: AggregatedDSSEMetrics


@dataclass(frozen=True, slots=True)
class DSSEEvaluationReport:
    """A study's evaluation: status counts, errors pooled over every ``ok`` sample and per
    network, unweighted means over the networks with an observation (NaN without), estimator
    wall time over the samples that report one, and every sample's own metrics."""

    study_id: str
    counts: StatusCounts
    pooled: AggregatedDSSEMetrics
    by_network: dict[str, FeederSummary]
    macro_unmetered_mag_mae_pu: float
    macro_all_customer_mag_mae_pu: float
    wall_time_mean_s: float
    wall_time_p99_s: float
    wall_time_total_s: float
    per_scenario: tuple[ScenarioDSSEMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values, NaN (undefined) as None."""
        out = _plain(self)
        assert isinstance(out, dict)
        return out


@dataclass(frozen=True, slots=True)
class PairedMetric:
    """One subset's magnitude error (pu) of two reports on their common ``ok`` samples where it
    holds the same pairs, not none: the MAE pooled over those samples, and on how many each is
    lower. ``n_population_mismatch``: common ``ok`` samples where it holds other pairs in each
    report (other meters read), left out."""

    n_scenarios: int
    mae_a: float
    mae_b: float
    n_a_better: int
    n_b_better: int
    n_population_mismatch: int


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Two estimators on one study: each one's counts and full success rate, and the
    magnitude errors per :data:`SUBSETS` on the samples both solved (:class:`PairedMetric`)."""

    study_id: str
    counts_a: StatusCounts
    counts_b: StatusCounts
    success_rate_a: float
    success_rate_b: float
    n_common_ok: int
    mag_pu: dict[str, PairedMetric]

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values, NaN (undefined) as None."""
        out = _plain(self)
        assert isinstance(out, dict)
        return out


def align_reference_frame(
    model: ElectricalModel, v: ComplexArray, reference: str, *, min_ref_pu: float = 1e-4
) -> ComplexArray:
    """Node voltages ``v`` (V) turned so that the source node of phase ``x`` of
    ``reference = "source_phase_x"`` is real and positive; ``synchronized``: ``v`` as is.
    ``ValueError`` for an unknown reference, without exactly one source node on that phase, or
    when the reference voltage is not finite or below ``min_ref_pu`` of its base voltage: its
    angle is then undefined, and nothing is borrowed from elsewhere to fix it."""
    v = np.asarray(v, dtype=np.complex128)
    if reference == "synchronized":
        return v
    if reference not in REFERENCES:
        raise ValueError(f"unknown reference {reference!r}; one of {REFERENCES}")
    phase = reference.removeprefix("source_phase_")
    found = [node.idx for node in model.nodes if node.is_source and node.conductor == phase]
    if len(found) != 1:
        raise ValueError(f"{model.variant_id}: {len(found)} source nodes on phase {phase}")
    (k,) = found
    ref = complex(v[k])
    if not (np.isfinite(ref) and abs(ref) >= min_ref_pu * model.nodes[k].base_v_ln):
        raise ValueError(f"{model.variant_id}: reference voltage {ref} V, its angle is undefined")
    out = v * (ref.conjugate() / abs(ref))
    out[k] = abs(ref)  # exactly real, not to round-off
    return out


def alignment_reference(reference: str, source_conductors: Sequence[str]) -> str | None:
    """The reference a sample is aligned on: ``reference``, or for ``unsynchronized`` the first
    of ``source_phase_a``, ``_b``, ``_c`` whose phase holds exactly one of the source nodes'
    conductors ``source_conductors`` (None without one). An estimator of such a sample pins
    the same phase, so both sides read one frame."""
    if reference != UNSYNCHRONIZED:
        return reference
    found = list(source_conductors)
    return next((f"source_phase_{c}" for c in "abc" if found.count(c) == 1), None)


def nominal_flat_voltage(model: ElectricalModel, reference: str = "source_phase_a") -> ComplexArray:
    """Balanced nominal voltages (V): each phase node at its nominal line-to-neutral voltage and
    angle (:data:`NOMINAL_ANGLE_DEG`), turned so that the reference phase sits at 0 (as is when
    ``synchronized``), each neutral at 0 V. The estimate of a zero-measurement baseline; it
    ignores transformer phase shifts."""
    if reference not in REFERENCES:
        raise ValueError(f"unknown reference {reference!r}; one of {REFERENCES}")
    shift = (
        0.0
        if reference == "synchronized"
        else NOMINAL_ANGLE_DEG[reference.removeprefix("source_phase_")]
    )
    return np.array(
        [
            0.0
            if node.conductor == "n"
            else node.nominal_v_ln
            * np.exp(1j * np.deg2rad(NOMINAL_ANGLE_DEG[node.conductor] - shift))
            for node in model.nodes
        ],
        dtype=np.complex128,
    )


def evaluate_dsse(
    references: Iterable[ReferenceSample],
    estimates: Iterable[EstimateRecord],
    *,
    expected_study_id: str | None = None,
    strict_keys: bool = False,
) -> DSSEEvaluationReport:
    """Score ``estimates`` (in any order) against ``references`` (one study), each read once
    (module doc). ``ValueError`` on a repeated key, a study id other than the references' one
    (or ``expected_study_id``), an estimate without reference, or, with ``strict_keys``, an
    eligible sample without estimate (else ``missing``). Samples without a converged power
    flow are not eligible: counted, never scored."""
    with ExitStack() as stack:
        stash = EstimateStash(stack)
        studies = stash.fill(estimates)
        if expected_study_id is not None:
            studies.add(expected_study_id)
        if len(studies) > 1:
            raise ValueError(_studies(studies, expected_study_id))
        study = next(iter(studies), None)
        pairs = ((ref, stash.take(ref.key)) for ref in references)
        report = _evaluate(stack, pairs, study, expected_study_id, strict_keys)
        unknown = stash.left()
        if unknown:
            raise ValueError(f"{len(unknown)} estimates without reference, e.g. {unknown[0]}")
    return report


def evaluate_flat_baseline(
    references: Iterable[ReferenceSample], *, expected_study_id: str | None = None
) -> DSSEEvaluationReport:
    """:func:`evaluate_dsse` of the nominal flat voltages (:func:`nominal_flat_voltage`, in each
    layout's reference) of every reference, read once."""
    pairs = (
        (ref, EstimateRecord(ref.key, "ok", nominal_flat_voltage(ref.model, ref.layout.reference)))
        for ref in references
    )
    with ExitStack() as stack:
        return _evaluate(stack, pairs, expected_study_id, expected_study_id, False)


def compare_dsse_reports(
    report_a: DSSEEvaluationReport, report_b: DSSEEvaluationReport
) -> PairedComparison:
    """Paired comparison of two reports of one study on the samples ``ok`` in both, each subset
    where it holds the same pairs in both (:class:`PairedMetric`), with each report's full
    success rate (``n_ok / n_eligible``). ``ValueError`` across studies."""
    if report_a.study_id != report_b.study_id:
        raise ValueError(f"reports of studies {report_a.study_id!r} and {report_b.study_id!r}")
    ok_a = {s.key: s for s in report_a.per_scenario if s.status == "ok"}
    ok_b = {s.key: s for s in report_b.per_scenario if s.status == "ok"}
    common = [(ok_a[k], ok_b[k]) for k in ok_a if k in ok_b]
    return PairedComparison(
        study_id=report_a.study_id,
        counts_a=report_a.counts,
        counts_b=report_b.counts,
        success_rate_a=report_a.counts.success_rate,
        success_rate_b=report_b.counts.success_rate,
        n_common_ok=len(common),
        mag_pu={name: _paired(common, name) for name in SUBSETS},
    )


def _studies(found: Iterable[str], expected: str | None) -> str:
    wanted = "one" if expected is None else repr(expected)
    return f"study ids {sorted(set(found))}, expected {wanted}"


_Neutrals = BoundedCache[int, tuple[weakref.ref[ElectricalModel], NDArray[np.intp]]]
"""The neutral nodes scored of the models met most recently, by ``id`` (the weak reference tells
the model from a later one at the same address)."""


def _evaluate(
    stack: ExitStack,
    pairs: Iterable[tuple[ReferenceSample, EstimateRecord | None]],
    study: str | None,
    expected_study_id: str | None,
    strict_keys: bool,
) -> DSSEEvaluationReport:
    """Score each reference against its estimate (None: missing), one pair at a time; ``study``
    the study id they must share, the first reference's if None."""
    neutrals: _Neutrals = BoundedCache(MAX_CACHED_STATES)
    spool = ErrorSpool(stack, _RAW)
    scores: list[ScenarioDSSEMetrics] = []
    seen: set[SampleKey] = set()
    ineligible: Counter[str] = Counter()
    for ref, est in pairs:
        if ref.key in seen:
            raise ValueError(f"repeated reference keys, e.g. {ref.key}")
        seen.add(ref.key)
        study = ref.key.study_id if study is None else study
        if ref.key.study_id != study:
            raise ValueError(_studies((study, ref.key.study_id), expected_study_id))
        if ref.pf_status != PF_LABEL_STATUS:
            ineligible[ref.key.network_id] += 1
            continue
        if est is None and strict_keys:
            raise ValueError(f"no estimate for eligible sample {ref.key}")
        if est is None:
            scores.append(ScenarioDSSEMetrics(ref.key, "missing", None))
            continue
        score, raw = _score(ref, est, neutrals)
        scores.append(score)
        if raw is not None:
            spool.add(ref.key.network_id, raw)
    if not seen:
        raise ValueError("no reference samples")
    assert study is not None
    by_network: dict[str, FeederSummary] = {}
    for net in sorted({s.key.network_id for s in scores} | set(ineligible)):
        mine = [s for s in scores if s.key.network_id == net]
        counts = StatusCounts.of([s.status for s in mine], ineligible[net])
        by_network[net] = FeederSummary(net, counts, _aggregate(mine, spool.summaries(net)))
    times = [s.wall_time_s for s in scores if s.wall_time_s is not None]
    timing = ErrorSummary.of(times)
    return DSSEEvaluationReport(
        study_id=study,
        counts=StatusCounts.of([s.status for s in scores], sum(ineligible.values())),
        pooled=_aggregate(scores, spool.summaries()),
        by_network=by_network,
        macro_unmetered_mag_mae_pu=_macro(by_network, "unmetered_customer"),
        macro_all_customer_mag_mae_pu=_macro(by_network, "all_customer"),
        wall_time_mean_s=timing.mae,
        wall_time_p99_s=timing.p99,
        wall_time_total_s=math.fsum(times),
        per_scenario=tuple(scores),
    )


def _score(
    ref: ReferenceSample, est: EstimateRecord, neutrals: _Neutrals
) -> tuple[ScenarioDSSEMetrics, dict[str, FloatArray] | None]:
    """One sample's metrics and raw errors (None unless scored)."""

    def failed(status: EstimateStatus) -> tuple[ScenarioDSSEMetrics, None]:
        return ScenarioDSSEMetrics(ref.key, status, est.wall_time_s), None

    if est.status != "ok":
        return failed(est.status)
    v_est = None if est.v_est is None else np.asarray(est.v_est)
    flagged = None if est.flagged_bad_data is None else np.asarray(est.flagged_bad_data)
    if (
        v_est is None
        or v_est.shape != ref.v_true.shape
        or not np.isfinite(v_est).all()
        or (
            flagged is not None
            and (flagged.dtype != np.bool_ or flagged.shape != ref.present.shape)
        )
    ):
        return failed("invalid_result")
    sources = [node.conductor for node in ref.model.nodes if node.is_source]
    frame = alignment_reference(ref.effective_reference or ref.layout.reference, sources)
    if frame is None:
        return failed("ambiguous_reference")
    try:
        v_est = align_reference_frame(ref.model, v_est, frame)
    except ValueError:
        return failed("ambiguous_reference")
    v_true = align_reference_frame(ref.model, ref.v_true, frame)
    raw, digests = _errors(ref, v_est, v_true, neutrals)
    layout = _cached_layout(ref.model)
    mode = ref.trafo_thermal_mode
    predicted = _violations(layout, v_est, ref.vmin_pu, ref.vmax_pu, mode)
    actual = _violations(layout, v_true, ref.vmin_pu, ref.vmax_pu, mode)
    score = ScenarioDSSEMetrics(
        ref.key,
        "ok",
        est.wall_time_s,
        **_summaries(raw),
        violations={c: _confusion(predicted[c], actual[c]) for c in VIOLATIONS},
        bad_data=_bad_data(ref, flagged),
        subset_digests=digests,
    )
    return score, raw


def _errors(
    ref: ReferenceSample, v_est: ComplexArray, v_true: ComplexArray, neutrals: _Neutrals
) -> tuple[dict[str, FloatArray], dict[str, str]]:
    """Raw errors of aligned voltages: ``<subset>.mag`` and ``<subset>.complex`` per
    :data:`SUBSETS` (pu), ``neutral_mag_v``, ``neutral_complex_v`` (V) and ``vuf``; per subset,
    a digest of the pairs it holds."""
    layout = _cached_layout(ref.model)
    installed, live = _direct_voltage(ref.layout, ref.present, layout.pairs)
    customer = layout.customer
    masks = {
        "unmetered_customer": customer & ~live,
        "instrumented_customer": customer & live,
        "outage_only_customer": customer & installed & ~live,
        "never_metered_customer": customer & ~installed,
        "all_customer": customer,
        "all_pairs": np.ones_like(customer),
    }
    vp, vt = pair_voltages(v_est, layout.pairs), pair_voltages(v_true, layout.pairs)
    mag: FloatArray = np.abs(np.abs(vp) - np.abs(vt)) / layout.nominal
    cplx: FloatArray = np.abs(vp - vt) / layout.nominal
    hit = neutrals.get(id(ref.model))
    if hit is None or hit[0]() is not ref.model:  # a zone's voltage to ground by convention
        conventional = [i for zone in conventional_zones(ref.model) for i in zone]  # is no label
        hit = (weakref.ref(ref.model), layout.neutral[~np.isin(layout.neutral, conventional)])
        neutrals.set(id(ref.model), hit)
    n = hit[1]
    vuf_true = vuf(v_true[layout.abc])
    alive = np.isfinite(vuf_true)  # a bus at 0 V has no VUF
    raw = {f"{s}.mag": mag[m] for s, m in masks.items()}
    raw |= {f"{s}.complex": cplx[m] for s, m in masks.items()}
    raw["neutral_mag_v"] = np.abs(np.abs(v_est[n]) - np.abs(v_true[n]))
    raw["neutral_complex_v"] = np.abs(v_est[n] - v_true[n])
    raw["vuf"] = np.abs(vuf(v_est[layout.abc])[alive] - vuf_true[alive])
    digests = {s: hashlib.blake2b(m.tobytes(), digest_size=8).hexdigest() for s, m in masks.items()}
    return raw, digests


def _direct_voltage(
    layout: MeasurementLayout, present: BoolArray, pairs: NDArray[np.int64]
) -> tuple[BoolArray, BoolArray]:
    """Per row of ``pairs``: a voltage channel reads it (either orientation), and one present."""
    installed: set[frozenset[int | None]] = set()
    live: set[frozenset[int | None]] = set()
    for channel, on in zip(layout.channels, present, strict=True):
        if channel.kind in VOLTAGE_KINDS:
            pair = frozenset((channel.node_p, channel.node_q))
            installed.add(pair)
            if on:
                live.add(pair)
    keys = [frozenset((int(p), int(q))) for p, q in pairs]
    return (
        np.array([k in installed for k in keys], dtype=np.bool_),
        np.array([k in live for k in keys], dtype=np.bool_),
    )


def _confusion(predicted: bool | None, actual: bool | None) -> ConfusionCounts:
    """One sample's counts; all zero where the category does not apply."""
    if predicted is None or actual is None:
        return ConfusionCounts()
    return ConfusionCounts.of(predicted, actual)


def _bad_data(ref: ReferenceSample, flagged: BoolArray | None) -> ConfusionCounts | None:
    """Flagged against corrupted channels, over the present channels."""
    if flagged is None or ref.bad_data_mask is None:
        return None
    f, b = flagged[ref.present], ref.bad_data_mask[ref.present]
    return ConfusionCounts(
        int(np.sum(f & b)), int(np.sum(f & ~b)), int(np.sum(~f & b)), int(np.sum(~f & ~b))
    )


def _summaries(raw: Mapping[str, FloatArray | ErrorSummary]) -> dict[str, Any]:
    """The error fields shared by :class:`ScenarioDSSEMetrics` and
    :class:`AggregatedDSSEMetrics`: per name of :data:`_RAW`, its errors or their summary."""

    def of(name: str) -> ErrorSummary:
        x = raw[name]
        return x if isinstance(x, ErrorSummary) else ErrorSummary.of(x)

    return {
        "subsets": {s: SubsetMetrics(of(f"{s}.mag"), of(f"{s}.complex")) for s in SUBSETS},
        "neutral_mag_v": of("neutral_mag_v"),
        "neutral_complex_v": of("neutral_complex_v"),
        "vuf": of("vuf"),
    }


def _aggregate(
    scores: Sequence[ScenarioDSSEMetrics], pooled: Mapping[str, ErrorSummary]
) -> AggregatedDSSEMetrics:
    """The ``ok`` samples of ``scores`` pooled; ``pooled`` the summaries of their raw errors."""
    ok = [s for s in scores if s.status == "ok"]
    flagged = [s.bad_data for s in ok if s.bad_data is not None]
    return AggregatedDSSEMetrics(
        n_scenarios=len(ok),
        **_summaries(pooled),
        violations={c: sum((s.violations[c] for s in ok), ConfusionCounts()) for c in VIOLATIONS},
        bad_data=sum(flagged, ConfusionCounts()) if flagged else None,
    )


def _macro(by_network: Mapping[str, FeederSummary], subset: str) -> float:
    """Unweighted mean of the networks' magnitude MAE on ``subset``, over those with errors."""
    maes = [
        f.metrics.subsets[subset].mag_pu.mae
        for f in by_network.values()
        if f.metrics.subsets[subset].mag_pu.count
    ]
    return math.fsum(maes) / len(maes) if maes else math.nan


def _paired(
    common: Sequence[tuple[ScenarioDSSEMetrics, ScenarioDSSEMetrics]], subset: str
) -> PairedMetric:
    """:class:`PairedMetric` of ``subset`` over the ``ok`` samples of two reports, matched."""
    both, mismatch = [], 0
    for a, b in common:
        if a.subset_digests[subset] != b.subset_digests[subset]:
            mismatch += 1
        elif a.subsets[subset].mag_pu.count:
            both.append((a.subsets[subset].mag_pu, b.subsets[subset].mag_pu))

    def pooled(side: Sequence[ErrorSummary]) -> float:
        n = sum(e.count for e in side)
        return math.fsum(e.mae * e.count for e in side) / n if n else math.nan

    return PairedMetric(
        n_scenarios=len(both),
        mae_a=pooled([x for x, _ in both]),
        mae_b=pooled([y for _, y in both]),
        n_a_better=sum(x.mae < y.mae for x, y in both),
        n_b_better=sum(y.mae < x.mae for x, y in both),
        n_population_mismatch=mismatch,
    )


def _plain(x: Any) -> Any:
    """``x`` as plain JSON-ready values: dataclasses as dicts, sequences as lists, confusion
    counts with their precision, recall and F1, non-finite floats as None."""
    if isinstance(x, ConfusionCounts):
        return _plain(to_plain(x))
    if is_dataclass(x) and not isinstance(x, type):
        return {f.name: _plain(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
