"""Power-flow evaluation metrics: predicted node voltages against a scenario's label.

The quantities are those of :mod:`gridfm_datakit_distr.stats.physics`:

- phase-to-neutral voltages ``V_p - V_n`` of :func:`~gridfm_datakit_distr.model.pairs.
  phase_neutral_pairs` (to ground at a bus without neutral; phase-to-phase in a zone whose voltage
  to ground is a numerical convention), per unit of each pair's nominal voltage
  (:func:`~gridfm_datakit_distr.model.pairs.pair_nominal_v`). The errors are
  ``||V_pred| - |V_true|| / V_nom`` (magnitude) and ``|V_pred - V_true| / V_nom`` (complex), on
  every pair and on the customers' pairs: those whose phase node is a node of an enabled load;
- per phase (``a``, ``b``, ``c``): the magnitude error of the pairs of that phase node;
- neutral: ``||V_n_pred| - |V_n_true||`` and ``|V_n_pred - V_n_true|`` of every neutral node to
  ground, per unit of its nominal line-to-neutral voltage (none on a three-wire network);
- VUF ``|V2| / |V1|`` of every bus with phases a, b and c
  (:func:`~gridfm_datakit_distr.stats.physics.vuf`): ``|VUF_pred - VUF_true|`` (a ratio);
- violation detection, predicted against actual, per scenario: ``voltage`` (a pair the OPF
  bounds, :func:`~gridfm_datakit_distr.model.pairs.voltage_bound_pairs`, outside
  ``[vmin_pu, vmax_pu]`` of its nominal voltage: phase to phase also in a zone without a ground
  reference and across a delta or phase-to-phase unit), ``thermal`` (a rated transformer above 1,
  :func:`~gridfm_datakit_distr.opf.support.transformer_loading` in the dataset's
  ``networks.trafo_thermal_mode``, or a phase conductor of a rated
  line or switch above its ampacity), ``neutral`` (a neutral conductor of a rated line or switch
  above its ampacity) and ``any``. Currents are ``Yprim · V``. ``thermal`` and ``neutral`` are
  None where nothing is rated.

Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

import math
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from tempfile import SpooledTemporaryFile
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.io.reader import ScenarioData
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.extraction import MAX_CACHED_STATES
from gridfm_datakit_distr.model.pairs import (
    pair_nominal_v,
    pair_voltages,
    phase_neutral_pairs,
    voltage_bound_pairs,
)
from gridfm_datakit_distr.model.units import PHASE_LABELS, PHASES
from gridfm_datakit_distr.opf.support import (
    TrafoThermalMode,
    rated_lines,
    rated_transformers,
    transformer_loading,
)
from gridfm_datakit_distr.stats.physics import vuf

FloatArray = NDArray[np.float64]
VIOLATIONS = ("voltage", "thermal", "neutral", "any")
BLOCK = 1 << 17
"""Errors summarised at a time (1 MiB). :func:`aggregate_pf` keeps up to as many of each metric in
memory, and more in a temporary file."""


@dataclass(frozen=True, slots=True)
class ConfusionCounts:
    """Violation detection counts: predicted (positive) against actual."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @classmethod
    def of(cls, predicted: bool, actual: bool) -> ConfusionCounts:
        return cls(
            int(predicted and actual),
            int(predicted and not actual),
            int(actual and not predicted),
            int(not (predicted or actual)),
        )

    @property
    def precision(self) -> float:
        """``tp / (tp + fp)``; NaN without a predicted positive."""
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else math.nan

    @property
    def recall(self) -> float:
        """``tp / (tp + fn)``; NaN without an actual positive."""
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else math.nan

    @property
    def f1(self) -> float:
        """``2 tp / (2 tp + fp + fn)``; NaN without any positive."""
        den = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / den if den else math.nan

    def __add__(self, other: ConfusionCounts) -> ConfusionCounts:
        return ConfusionCounts(
            self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn
        )


@dataclass(frozen=True, slots=True)
class ErrorSummary:
    """Summary of absolute errors: count, mean, root mean square, 99th percentile (the
    smallest value with at least 99 % of the errors at or below it) and maximum; NaN without
    errors. NaN errors propagate. ``n_nonfinite`` counts the infinite errors (a zero-scale
    unit's nonzero output, :func:`~gridfm_datakit_distr.opf.support.relative_excess`): when
    any error is infinite the finite aggregates are computed over the finite errors alone and
    ``max`` is ``inf``, so one infinite excess does not collapse ``mae``, ``rmse`` and ``p99``
    to ``inf`` as well."""

    count: int
    mae: float
    rmse: float
    p99: float
    max: float
    n_nonfinite: int = 0
    """Errors that are infinite (NaN errors propagate to every aggregate instead)."""

    @classmethod
    def of(cls, errors: ArrayLike) -> ErrorSummary:
        e = np.abs(np.asarray(errors, dtype=np.float64).ravel())
        return cls._of_blocks(lambda: [e])

    @classmethod
    def _of_blocks(cls, blocks: Callable[[], Iterable[FloatArray]]) -> ErrorSummary:
        """The summary of the absolute errors that each call of ``blocks`` gives, an array at a
        time. Infinite errors are counted in ``n_nonfinite`` and excluded from the finite
        aggregates; NaN errors propagate to every aggregate."""
        count, total, squares, largest = 0, 0.0, 0.0, 0.0
        n_nonfinite = 0
        has_nan = False
        for e in blocks():
            if np.isnan(e).any():
                has_nan = True
            finite = e[np.isfinite(e)]
            n_nonfinite += int(e.size - finite.size)
            count += finite.size
            total += float(finite.sum())
            squares += float(np.sum(finite**2))
            largest = float(finite.max(initial=largest))
        if has_nan:
            total_count = count + n_nonfinite
            return cls(total_count, math.nan, math.nan, math.nan, math.nan, n_nonfinite)
        if count == 0 and n_nonfinite == 0:
            return cls(0, math.nan, math.nan, math.nan, math.nan, 0)
        if count == 0:  # every error infinite
            return cls(n_nonfinite, math.inf, math.inf, math.inf, math.inf, n_nonfinite)
        k = (99 * count - 1) // 100  # ceil(0.99 count) - 1

        def finite_blocks() -> Iterable[FloatArray]:
            for b in blocks():
                yield b[np.isfinite(b)]

        if n_nonfinite == 0:
            # no infinite errors: the original single-pass / order-statistic path
            first = next(iter(blocks()))
            if first.size == count:  # a single block, in memory
                p99 = float(np.partition(first, k)[k])
            else:
                p99 = _order_statistic(blocks, k)
            return cls(count, total / count, math.sqrt(squares / count), p99, largest, 0)
        # infinite errors present: p99 over the finite ones only
        p99 = _order_statistic(finite_blocks, k)
        return cls(
            count + n_nonfinite,
            total / count,
            math.sqrt(squares / count),
            p99,
            math.inf,
            n_nonfinite,
        )


def _order_statistic(blocks: Callable[[], Iterable[FloatArray]], k: int) -> float:
    """The ``k``-th smallest (from 0) of the values of ``blocks``, none negative or NaN: exact, one
    block in memory at a time. The bits of such floats, read as integers, sort as the floats do:
    each pass finds 16 bits of the answer, the highest first, by counting them in the values that
    share those already found."""
    found = 0
    for shift in (48, 32, 16, 0):
        counts = np.zeros(1 << 16, dtype=np.int64)
        for block in blocks():
            bits = block.view(np.int64) >> shift
            counts += np.bincount(bits[bits >> 16 == found] & 0xFFFF, minlength=1 << 16)
        up_to = np.cumsum(counts)
        digit = int(np.searchsorted(up_to, k, side="right"))
        k -= int(up_to[digit] - counts[digit])
        found = found << 16 | digit
    return float(np.int64(found).view(np.float64))


@dataclass(frozen=True, slots=True)
class ValueSummary:
    """Distribution of a signed value over scenarios: count, mean, minimum, 5th, 50th, 95th and
    99th percentiles (each the smallest value with at least that share of the values at or
    below it) and maximum; NaN without values. NaN values propagate."""

    count: int
    mean: float
    min: float
    p05: float
    p50: float
    p95: float
    p99: float
    max: float

    @classmethod
    def of(cls, values: ArrayLike) -> ValueSummary:
        x = np.asarray(values, dtype=np.float64).ravel()
        if x.size == 0:
            return cls(0, *[math.nan] * 7)
        with np.errstate(invalid="ignore"):  # -inf and inf: a NaN mean, no warning
            mean = float(x.mean())
        p05, p50, p95, p99 = np.quantile(x, [0.05, 0.5, 0.95, 0.99], method="inverted_cdf")
        return cls(
            int(x.size), mean, float(x.min()), float(p05), float(p50), float(p95), float(p99),
            float(x.max()),
        )  # fmt: skip


@dataclass(frozen=True, slots=True)
class PFScenarioEvaluation:
    """The errors of one scenario's predicted voltages (arrays per pair, node or bus, pu or a
    ratio) and its violation flags (None: nothing rated for that category)."""

    scenario_id: int
    customer_vm: FloatArray
    customer_v_complex: FloatArray
    all_vm: FloatArray
    all_v_complex: FloatArray
    phase_vm: dict[str, FloatArray]
    neutral_vm: FloatArray
    neutral_v_complex: FloatArray
    vuf: FloatArray
    predicted: dict[str, bool | None]
    """Per :data:`VIOLATIONS`: a violation at the predicted voltages."""
    actual: dict[str, bool | None]
    """Per :data:`VIOLATIONS`: a violation at the label's voltages."""

    def confusion(self, category: str) -> ConfusionCounts:
        """The scenario's counts for ``category`` (all zero where it does not apply)."""
        p, a = self.predicted[category], self.actual[category]
        return ConfusionCounts() if p is None or a is None else ConfusionCounts.of(p, a)


@dataclass(frozen=True, slots=True)
class _Layout:
    """What the metrics read of a model: index arrays and rated elements."""

    pairs: NDArray[np.int64]
    nominal: FloatArray
    customer: NDArray[np.bool_]
    phase: dict[str, NDArray[np.bool_]]
    neutral: NDArray[np.intp]
    neutral_nominal: FloatArray
    abc: NDArray[np.intp]
    transformers: list[Element]
    lines: list[tuple[Element, NDArray[np.bool_], NDArray[np.bool_]]]
    """Rated lines and switches with their phase and neutral conductor positions."""
    bound_pairs: NDArray[np.int64]
    """The pairs the voltage violations are read on (:func:`voltage_bound_pairs`)."""
    bound_nominal: FloatArray


def _layout(model: ElectricalModel) -> _Layout:
    pairs = phase_neutral_pairs(model)
    bound = voltage_bound_pairs(model)
    conductor = np.array([n.conductor for n in model.nodes])
    customers = {
        n
        for e in model.elements
        if e.enabled and e.element_class == "load"
        for n in e.local_nodes()
        if n != GROUND
    }  # fmt: skip
    by_bus: dict[str, dict[str, int]] = {}
    for node in model.nodes:
        by_bus.setdefault(node.bus, {})[node.conductor] = node.idx
    abc = [[d["a"], d["b"], d["c"]] for d in by_bus.values() if {"a", "b", "c"} <= set(d)]
    neutral = np.flatnonzero(conductor == "n")
    lines = []
    for e in rated_lines(model):
        local = np.array(e.local_nodes())
        label = np.where(local != GROUND, conductor[np.maximum(local, 0)], "0")
        lines.append((e, np.isin(label, PHASE_LABELS), label == "n"))
    return _Layout(
        pairs=pairs,
        nominal=pair_nominal_v(model, pairs),
        customer=np.isin(pairs[:, 0], list(customers)),
        phase={c: conductor[pairs[:, 0]] == c for c in PHASES},
        neutral=neutral,
        neutral_nominal=np.array([model.nodes[k].nominal_v_ln for k in neutral], dtype=float),
        abc=np.array(abc, dtype=np.intp).reshape(-1, 3),
        transformers=rated_transformers(model),
        lines=lines,
        bound_pairs=bound,
        bound_nominal=pair_nominal_v(model, bound),
    )


_LAYOUTS: BoundedCache[int, tuple[weakref.ref[ElectricalModel], _Layout]] = BoundedCache(
    MAX_CACHED_STATES
)
"""The layouts of the models met most recently, by ``id``: the weak reference tells the model from
a later one at the same address, and keeps none alive."""
_LAYOUTS_LOCK = threading.Lock()


def _cached_layout(model: ElectricalModel) -> _Layout:
    """:func:`_layout` of ``model``, computed once per model object (not changed in place)."""
    with _LAYOUTS_LOCK:
        hit = _LAYOUTS.get(id(model))
    if hit is not None and hit[0]() is model:
        return hit[1]
    layout = _layout(model)
    with _LAYOUTS_LOCK:
        _LAYOUTS.set(id(model), (weakref.ref(model), layout))
    return layout


def _violations(
    layout: _Layout,
    v: NDArray[np.complex128],
    vmin_pu: float,
    vmax_pu: float,
    mode: TrafoThermalMode,
) -> dict[str, bool | None]:
    # within: a NaN (a non-finite prediction) is within no limit and no rating
    vm = np.abs(pair_voltages(v, layout.bound_pairs)) / layout.bound_nominal
    found: dict[str, bool | None] = {"voltage": bool(np.any(~((vm >= vmin_pu) & (vm <= vmax_pu))))}
    thermal = any(not transformer_loading(e, v, mode) <= 1.0 for e in layout.transformers)
    neutral = False
    for e, phase, nn in layout.lines:
        assert e.yprim is not None
        assert e.rating_a
        local = np.array([0.0 if n == GROUND else v[n] for n in e.local_nodes()])
        amps = np.abs(e.yprim @ local) / e.rating_a
        thermal |= bool(np.any(~(amps[phase] <= 1.0)))
        neutral |= bool(np.any(~(amps[nn] <= 1.0)))
    has_phase = bool(layout.transformers) or any(p.any() for _, p, _ in layout.lines)
    found["thermal"] = thermal if has_phase else None
    found["neutral"] = neutral if any(nn.any() for _, _, nn in layout.lines) else None
    found["any"] = any(bool(found[k]) for k in ("voltage", "thermal", "neutral"))
    return found


def evaluate_pf_scenario(
    scenario: ScenarioData,
    v_pred: NDArray[np.complex128],
    vmin_pu: float,
    vmax_pu: float,
    *,
    model_at_state: ElectricalModel | None = None,
    trafo_thermal_mode: TrafoThermalMode = "current",
) -> PFScenarioEvaluation:
    """The errors of the predicted node voltages ``v_pred`` (V, the order of the variant's
    nodes) against the scenario's label, and the violations detected at each (bounds
    ``vmin_pu``, ``vmax_pu`` of the nominal voltage, as ``networks.voltage_limits``;
    transformers in ``trafo_thermal_mode``, as ``networks.trafo_thermal_mode``,
    :func:`~gridfm_datakit_distr.opf.support.thermal_mode_of`).

    The model is ``model_at_state``, else the variant's
    (:attr:`~gridfm_datakit_distr.io.reader.VariantData.model`). The variant's has no Yprim
    for the tap-dependent elements (regulated transformers): their currents and the grounding
    they provide are known only at a network state, so for such a variant pass the model at the
    scenario's state,
    :meth:`DatasetReader.state_model <gridfm_datakit_distr.io.reader.DatasetReader.state_model>`.
    ``ValueError`` if an enabled
    power-delivery element of the model has no Yprim, if the scenario has no power-flow label
    or if the shapes differ. What the metrics read of a model is computed once per model object:
    change none in place between calls."""
    if scenario.v is None:
        raise ValueError(f"scenario {scenario.scenario_id} has no power-flow label")
    v_true = scenario.v
    v_pred = np.asarray(v_pred, dtype=np.complex128)
    if v_pred.shape != v_true.shape:
        raise ValueError(f"v_pred has shape {v_pred.shape}, the label {v_true.shape}")
    model = model_at_state if model_at_state is not None else scenario.variant.model
    if model.variant_id != scenario.variant.variant_id or model.n_nodes != v_true.size:
        raise ValueError(f"model {model.variant_id} is not the model of scenario "
                         f"{scenario.scenario_id} ({scenario.variant.variant_id})")  # fmt: skip
    missing = [e.name for e in model.elements if e.enabled and e.is_pd and e.yprim is None]
    if missing:
        raise ValueError(
            f"{model.variant_id}: no Yprim for {', '.join(missing[:3])}"
            f"{' ...' if len(missing) > 3 else ''}: pass model_at_state, the model at the "
            "scenario's network state"
        )
    layout = _cached_layout(model)
    vp, vt = pair_voltages(v_pred, layout.pairs), pair_voltages(v_true, layout.pairs)
    vm = np.abs(np.abs(vp) - np.abs(vt)) / layout.nominal
    vc = np.abs(vp - vt) / layout.nominal
    n = layout.neutral
    vuf_true = vuf(v_true[layout.abc])
    alive = np.isfinite(vuf_true)  # a label bus at 0 V has no VUF; NaN predictions propagate
    return PFScenarioEvaluation(
        scenario_id=scenario.scenario_id,
        customer_vm=vm[layout.customer],
        customer_v_complex=vc[layout.customer],
        all_vm=vm,
        all_v_complex=vc,
        phase_vm={c: vm[mask] for c, mask in layout.phase.items()},
        neutral_vm=np.abs(np.abs(v_pred[n]) - np.abs(v_true[n])) / layout.neutral_nominal,
        neutral_v_complex=np.abs(v_pred[n] - v_true[n]) / layout.neutral_nominal,
        vuf=np.abs(vuf(v_pred[layout.abc])[alive] - vuf_true[alive]),
        predicted=_violations(layout, v_pred, vmin_pu, vmax_pu, trafo_thermal_mode),
        actual=_violations(layout, v_true, vmin_pu, vmax_pu, trafo_thermal_mode),
    )


@dataclass(frozen=True, slots=True)
class PFMetrics:
    """Power-flow metrics over scenarios: errors pooled over every pair, node or bus of every
    scenario; violation counts summed over the scenarios where the category applies."""

    n_scenarios: int
    customer_vm_pu: ErrorSummary
    customer_v_complex_pu: ErrorSummary
    all_vm_pu: ErrorSummary
    all_v_complex_pu: ErrorSummary
    phase_vm_pu: dict[str, ErrorSummary]
    neutral_vm_pu: ErrorSummary
    neutral_v_complex_pu: ErrorSummary
    vuf: ErrorSummary
    voltage_violations: ConfusionCounts
    thermal_violations: ConfusionCounts
    neutral_violations: ConfusionCounts
    any_violations: ConfusionCounts

    def to_dict(self) -> dict[str, Any]:
        """Plain Python values (``json.dumps`` writes them; NaN where undefined), counts with
        their precision, recall and F1."""
        out = to_plain(self)
        assert isinstance(out, dict)
        return out


def to_plain(x: Any) -> Any:
    """``x`` as plain dicts and values (JSON-ready): dataclasses as dicts of their fields, confusion
    counts with their precision, recall and F1."""
    if isinstance(x, ConfusionCounts):
        counts = {f.name: getattr(x, f.name) for f in fields(x)}
        return {**counts, "precision": x.precision, "recall": x.recall, "f1": x.f1}
    if is_dataclass(x) and not isinstance(x, type):
        return {f.name: to_plain(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, dict):
        return {k: to_plain(v) for k, v in x.items()}
    return x


_ERRORS = (
    "customer_vm", "customer_v_complex", "all_vm", "all_v_complex", "neutral_vm",
    "neutral_v_complex", "vuf",
)  # fmt: skip
"""The error arrays of :class:`PFScenarioEvaluation`, but for those per phase."""


def _read(file: SpooledTemporaryFile[bytes]) -> Iterator[FloatArray]:
    """The errors written to ``file``, :data:`BLOCK` at a time."""
    file.seek(0)
    while data := file.read(8 * BLOCK):
        yield np.frombuffer(data, dtype=np.float64)


def aggregate_pf(evaluations: Iterable[PFScenarioEvaluation]) -> PFMetrics:
    """The metrics of ``evaluations`` (:class:`PFMetrics`), each used once and not kept: given a
    generator, the memory does not grow with the scenarios. Beyond :data:`BLOCK` errors, those of
    a metric are in an unnamed temporary file (8 bytes each, in the folder of :mod:`tempfile`:
    ``TMPDIR``), deleted on return and on an error."""
    n, counts = 0, dict.fromkeys(VIOLATIONS, ConfusionCounts())
    with ExitStack() as stack:
        files = {
            name: stack.enter_context(SpooledTemporaryFile(max_size=8 * BLOCK))
            for name in (*_ERRORS, *PHASES)
        }
        for e in evaluations:
            n += 1
            for category in VIOLATIONS:
                counts[category] += e.confusion(category)
            for name, file in files.items():
                errors = e.phase_vm[name] if name in PHASES else getattr(e, name)
                file.write(np.abs(np.asarray(errors, dtype=np.float64)).tobytes())
        pooled = {
            name: ErrorSummary._of_blocks(partial(_read, file)) for name, file in files.items()
        }
    return PFMetrics(
        n_scenarios=n,
        customer_vm_pu=pooled["customer_vm"],
        customer_v_complex_pu=pooled["customer_v_complex"],
        all_vm_pu=pooled["all_vm"],
        all_v_complex_pu=pooled["all_v_complex"],
        phase_vm_pu={c: pooled[c] for c in PHASES},
        neutral_vm_pu=pooled["neutral_vm"],
        neutral_v_complex_pu=pooled["neutral_v_complex"],
        vuf=pooled["vuf"],
        voltage_violations=counts["voltage"],
        thermal_violations=counts["thermal"],
        neutral_violations=counts["neutral"],
        any_violations=counts["any"],
    )
