"""Power-flow evaluation metrics: predicted node voltages against a scenario's label.

The quantities are those of :mod:`gridfm_datakit_distr.stats.physics`:

- phase-to-neutral voltages ``V_p - V_n`` of :func:`~gridfm_datakit_distr.model.pairs.
  phase_neutral_pairs` (to ground at a bus without neutral; phase-to-phase in a zone whose voltage
  to ground is a numerical convention), per unit of each pair's nominal voltage
  (:func:`~gridfm_datakit_distr.model.pairs.pair_nominal_v`). The errors are
  ``||V_pred| - |V_true|| / V_nom`` (magnitude) and ``|V_pred - V_true| / V_nom`` (complex), on
  every pair and on the customers' pairs: those whose phase node is a node of an enabled customer
  load (every load but the substation's other feeders, ``Load.upstream_feeders_*``);
- per phase (``a``, ``b``, ``c``): the magnitude error of the pairs of that phase node;
- neutral: ``||V_n_pred| - |V_n_true||`` and ``|V_n_pred - V_n_true|`` of every neutral node to
  ground, per unit of its nominal line-to-neutral voltage (none on a three-wire network);
- VUF ``|V2| / |V1|`` of every bus with phases a, b and c
  (:func:`~gridfm_datakit_distr.stats.physics.vuf`): ``|VUF_pred - VUF_true|`` (a ratio);
- violation detection, predicted against actual, per scenario: ``voltage`` (a pair outside
  ``[vmin_pu, vmax_pu]`` of its nominal voltage), ``thermal`` (a rated transformer above 1,
  :func:`~gridfm_datakit_distr.opf.support.transformer_loading`, or a phase conductor of a rated
  line or switch above its ampacity), ``neutral`` (a neutral conductor of a rated line or switch
  above its ampacity) and ``any``. Currents are ``Yprim · V``. ``thermal`` and ``neutral`` are
  None where nothing is rated.

Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

import math
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.io.reader import ScenarioData
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.extraction import MAX_CACHED_STATES
from gridfm_datakit_distr.model.pairs import pair_nominal_v, pair_voltages, phase_neutral_pairs
from gridfm_datakit_distr.model.units import PHASE_LABELS, PHASES, UPSTREAM_PREFIX
from gridfm_datakit_distr.opf.support import rated_lines, rated_transformers, transformer_loading
from gridfm_datakit_distr.stats.physics import vuf

FloatArray = NDArray[np.float64]
VIOLATIONS = ("voltage", "thermal", "neutral", "any")
"""Loads standing for the substation's other feeders: not customers."""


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
    errors. NaN errors propagate."""

    count: int
    mae: float
    rmse: float
    p99: float
    max: float

    @classmethod
    def of(cls, errors: ArrayLike) -> ErrorSummary:
        e = np.abs(np.asarray(errors, dtype=np.float64).ravel())
        if e.size == 0:
            return cls(0, math.nan, math.nan, math.nan, math.nan)
        return cls(
            count=int(e.size),
            mae=float(e.mean()),
            rmse=float(np.sqrt(np.mean(e**2))),
            p99=float(np.quantile(e, 0.99, method="inverted_cdf")),
            max=float(e.max()),
        )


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


def _layout(model: ElectricalModel) -> _Layout:
    pairs = phase_neutral_pairs(model)
    conductor = np.array([n.conductor for n in model.nodes])
    customers = {
        n
        for e in model.elements
        if e.enabled and e.element_class == "load"
        and not e.name.lower().startswith(UPSTREAM_PREFIX.lower())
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
    layout: _Layout, v: NDArray[np.complex128], vmin_pu: float, vmax_pu: float
) -> dict[str, bool | None]:
    # within: a NaN (a non-finite prediction) is within no limit and no rating
    vm = np.abs(pair_voltages(v, layout.pairs)) / layout.nominal
    found: dict[str, bool | None] = {"voltage": bool(np.any(~((vm >= vmin_pu) & (vm <= vmax_pu))))}
    thermal = any(not transformer_loading(e, v) <= 1.0 for e in layout.transformers)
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
) -> PFScenarioEvaluation:
    """The errors of the predicted node voltages ``v_pred`` (V, the order of the variant's
    nodes) against the scenario's label, and the violations detected at each (bounds
    ``vmin_pu``, ``vmax_pu`` of the nominal voltage, as ``networks.voltage_limits``).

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
        predicted=_violations(layout, v_pred, vmin_pu, vmax_pu),
        actual=_violations(layout, v_true, vmin_pu, vmax_pu),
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


def _pooled(arrays: Sequence[FloatArray]) -> ErrorSummary:
    return ErrorSummary.of(np.concatenate(arrays) if arrays else np.zeros(0))


def aggregate_pf(evaluations: Sequence[PFScenarioEvaluation]) -> PFMetrics:
    """The metrics of ``evaluations`` (:class:`PFMetrics`)."""

    def counts(category: str) -> ConfusionCounts:
        return sum((e.confusion(category) for e in evaluations), ConfusionCounts())

    return PFMetrics(
        n_scenarios=len(evaluations),
        customer_vm_pu=_pooled([e.customer_vm for e in evaluations]),
        customer_v_complex_pu=_pooled([e.customer_v_complex for e in evaluations]),
        all_vm_pu=_pooled([e.all_vm for e in evaluations]),
        all_v_complex_pu=_pooled([e.all_v_complex for e in evaluations]),
        phase_vm_pu={c: _pooled([e.phase_vm[c] for e in evaluations]) for c in PHASES},
        neutral_vm_pu=_pooled([e.neutral_vm for e in evaluations]),
        neutral_v_complex_pu=_pooled([e.neutral_v_complex for e in evaluations]),
        vuf=_pooled([e.vuf for e in evaluations]),
        voltage_violations=counts("voltage"),
        thermal_violations=counts("thermal"),
        neutral_violations=counts("neutral"),
        any_violations=counts("any"),
    )
