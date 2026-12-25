"""OPF evaluation metrics: a predicted dispatch checked by a power flow.

The predicted set-points of the PV units, wind units, storage units and dispatchable generators
are set on a context that holds the scenario (loads and source voltage set, controls frozen, the
label tolerance) and the power flow is solved with the controls off (:func:`evaluate_opf_dispatch`),
or set on a stored scenario and solved on its tables without OpenDSS
(:func:`evaluate_opf_scenario`); the solution is measured against the OPF's bounds
(:mod:`gridfm_datakit_distr.opf.problem`), each as an excess per unit (0 within the bound):

- voltage: ``|V_p - V_n|`` outside ``[vmin_pu, vmax_pu]`` of the pair's nominal voltage
  (:func:`~gridfm_datakit_distr.opf.support.vpn_bounds`: phase to phase in a zone without a
  ground reference and across a delta or phase-to-phase unit), per unit of that voltage; with a
  neutral-to-earth cap (``networks.voltage_limits.v_nev_max_v``), a neutral's ``|V_n|`` above it,
  per unit of the neutral node's nominal line-to-neutral voltage;
- transformers: the largest loading above 1 of a coil or delta terminal of every enabled rated
  transformer, in the dataset's ``networks.trafo_thermal_mode``
  (:func:`~gridfm_datakit_distr.opf.support.transformer_loading`);
- lines: the largest conductor current above the ampacity, per unit of it
  (:func:`~gridfm_datakit_distr.opf.support.line_loading`), of every rated line and switch;
- inverters: ``|p + jq|`` of a PV or wind unit above its rating, of a dispatchable generator
  above its capability circle, per unit of it;
- control bounds: ``0 <= p <= p_avail`` and ``|q| <= q_max`` of a PV or wind unit, per unit of its
  rating; ``0 <= p <= p_max`` and ``|q| <= q_max`` of a dispatchable generator, per unit of
  ``p_max``; ``p`` at the set-point and ``|q| <= q_max`` of a storage unit, per unit of its
  inverter rating;
- a storage schedule over the periods of a horizon (:func:`storage_schedule_excess`), its
  active power free: the ratings, the reactive limit and the circle at each period's active power,
  the energy rebuilt from the delivered powers within the usable range.

A unit whose scale (rating or ``p_max``) is 0 has an infinite excess at any nonzero output beyond
``tol_pu`` of the NLP's power base (:attr:`OPFScenarioSpec.s_base_va`; any nonzero output
without it), as in the verification of the labels (:mod:`gridfm_datakit_distr.opf.verify`). The
dispatch is feasible when the power flow converges, every load and generator meets its set-point
(:func:`~gridfm_datakit_distr.engine.setpoints.setpoint_report`) and every excess is within
the tolerance. Its objective is the OPF's (:meth:`OPFScenarioSpec.objective`), ``sum c2 p^2 + c1 p``
over the source (the active power it delivers at the solved voltages, at its terminal or its ideal
voltages, :func:`~gridfm_datakit_distr.model.source.source_active_power`, export at its own price,
:func:`~gridfm_datakit_distr.opf.support.source_cost`) and the controls, plus
the reactive tie-break ``sum cq q^2`` and, with ``zip_objective`` ``loss_aware``, minus the
source's ``c1`` times the ZIP loads' deviation from their set-points
(:func:`~gridfm_datakit_distr.opf.support.zip_deviation_w`), compared with the label's: gaps are
signed, negative when the prediction is cheaper.
The dispatch error needs no power flow (:func:`dispatch_error`).

Importing this module imports neither the engine nor CasADi; :func:`evaluate_opf_dispatch`
needs an engine context, :func:`evaluate_opf_scenario` does not.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.config.schema import resolve_v_nev_max_v
from gridfm_datakit_distr.evaluation.metrics import ErrorSummary, ValueSummary, to_plain
from gridfm_datakit_distr.io.reader import ScenarioData, rows_by_key
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.source import Source, SourcePowerAt, source_active_power
from gridfm_datakit_distr.model.units import (
    DER_ORDER,
    DERControls,
    DERDispatch,
    UnitBounds,
    UnitDispatch,
)
from gridfm_datakit_distr.opf.constraints import (
    bess_box_excess,
    capability_circle_excess,
    dg_box_excess,
    inverter_box_excess,
    line_loadings,
    storage_schedule_check,
    transformer_loadings,
    voltage_excess_pu,
)
from gridfm_datakit_distr.opf.support import (
    TOLERANCE_PU,
    ObjectiveSettings,
    TrafoThermalMode,
    ZIPObjective,
    is_opf_label,
    live_source,
    model_constraints,
    source_cost,
    thermal_mode_of,
    tiebreak,
    zip_deviation_w,
)
from gridfm_datakit_distr.scenarios.storage import StorageLimits
from gridfm_datakit_distr.validate.closed_loop import fixed_point

if TYPE_CHECKING:
    from gridfm_datakit_distr.engine.context import DssContext
    from gridfm_datakit_distr.io.reader import DatasetReader

FloatArray = NDArray[np.float64]


def _empty() -> FloatArray:
    return np.zeros(0)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class OPFDispatch:
    """Set-points of the PV units, wind units, storage units and dispatchable generators (W, var),
    each kind in the order of its names in :attr:`OPFScenarioSpec` (``pv_names``, ``wind_names``,
    ``bess_names``, ``dg_names``), the kinds in :data:`DER_ORDER`. Keyword-only: with eight
    same-shaped array fields a positional construction could silently swap two kinds' arrays — the
    old field order was ``(pv, dg, wind, bess)``."""

    pv_p_w: FloatArray
    pv_q_var: FloatArray
    wind_p_w: FloatArray = field(default_factory=_empty)
    wind_q_var: FloatArray = field(default_factory=_empty)
    bess_p_w: FloatArray = field(default_factory=_empty)
    bess_q_var: FloatArray = field(default_factory=_empty)
    dg_p_w: FloatArray = field(default_factory=_empty)
    dg_q_var: FloatArray = field(default_factory=_empty)

    @property
    def der(self) -> DERDispatch:
        """The dispatch as per-kind containers, in :data:`DER_ORDER`."""
        return DERDispatch(
            pv=UnitDispatch(self.pv_p_w, self.pv_q_var),
            wind=UnitDispatch(self.wind_p_w, self.wind_q_var),
            bess=UnitDispatch(self.bess_p_w, self.bess_q_var),
            dg=UnitDispatch(self.dg_p_w, self.dg_q_var),
        )

    @property
    def p_w(self) -> FloatArray:
        """Active powers in the OPF's order (:attr:`OPFScenarioSpec.names`): PV units, wind
        units, storage units, then generators (:data:`DER_ORDER`)."""
        return self.der.p_w

    @property
    def q_var(self) -> FloatArray:
        """Reactive powers in the OPF's order (:attr:`OPFScenarioSpec.names`)."""
        return self.der.q_var

    @property
    def inverter_p_w(self) -> FloatArray:
        """Active powers of the units with an inverter rating: PV, then wind."""
        return np.concatenate([self.pv_p_w, self.wind_p_w]).astype(np.float64)

    @property
    def inverter_q_var(self) -> FloatArray:
        """Reactive powers of the units with an inverter rating: PV, then wind."""
        return np.concatenate([self.pv_q_var, self.wind_q_var]).astype(np.float64)


@dataclass(frozen=True, slots=True, kw_only=True)
class CostTerms:
    """The objective's cost terms: the source's (import and export) and the controls'."""

    source_c1: float
    """The source's ``c1`` (per W)."""
    source_c2: float
    """The source's ``c2`` (per W^2)."""
    der_c1: FloatArray
    """``c1`` of the PV units, the wind units, the storage units, then the generators (per W):
    :attr:`OPFScenarioSpec.names`' order."""
    der_c2: FloatArray
    """``c2`` of the controls (per W^2), :attr:`OPFScenarioSpec.names`' order."""
    der_cq: FloatArray | None = None
    """``cq`` of each control (per var^2), :attr:`OPFScenarioSpec.names`' order: the reactive
    tie-break; None: none."""
    source_c1_export: float | None = None
    """The source's ``c1`` of export (:func:`~gridfm_datakit_distr.opf.support.source_cost`);
    None: :attr:`source_c1`, as a dataset made before export had its own price."""
    source_c2_export: float | None = None
    """Its ``c2`` of export; None: :attr:`source_c2` (the one quadratic of such a dataset)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceSpec:
    """The scenario's source: its voltage set-point and where its power is read."""

    source_v_pu: float
    """The source's voltage set-point (pu)."""
    source_u2: float = 0.0
    """Negative-sequence ratio of the source's ideal voltage."""
    source_u2_angle_rad: float | None = None
    """Angle of its negative sequence relative to the positive one (rad); None when not drawn."""
    source_power_at: SourcePowerAt = "terminal"
    """``opf.source_power_at``: where the source's power is read
    (:func:`~gridfm_datakit_distr.model.source.source_active_power`)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    """The voltage and thermal limits a dispatch is measured against."""

    vmin_pu: float
    vmax_pu: float
    v_nev_max_v: float | None = None
    """The cap (V) on each neutral's voltage to earth, None for none
    (``networks.voltage_limits.v_nev_max_v``)."""
    trafo_thermal_mode: TrafoThermalMode = "current"
    """``networks.trafo_thermal_mode``: what holds a transformer to its ratings
    (:func:`~gridfm_datakit_distr.opf.support.thermal_mode_of`)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Label:
    """The scenario's OPF label: its objective and dispatch, and whether its controls hold."""

    label_objective: float
    """The label's objective value."""
    label_dispatch: OPFDispatch
    """The label's dispatch."""
    controls_hold: bool | None = None
    """``opf_meta.controls_hold`` of the label: whether the network's regulators and switched
    capacitors would keep the scenario's taps and steps at the label's dispatch; None without
    controls. The label, and the evaluation, are at those taps and steps either way."""


@dataclass(frozen=True, slots=True, kw_only=True)
class OpfSettings:
    """The evaluation settings stored with the label."""

    s_base_va: float | None = None
    """Power base (VA) of the label's NLP (``opf.problem.power_base`` of the customers' nominal
    ``|S|``): a unit of scale 0 passes with an output up to ``tol_pu`` times it, the round-off
    the NLP leaves there and the label's verification accepts; None: none passes."""
    zip_objective: ZIPObjective = "import_cost"
    """``opf.zip_objective``: with ``loss_aware``, the objective has minus ``source_c1`` times
    the ZIP loads' deviation (:attr:`load_names`, :attr:`load_p_w`)."""
    load_names: tuple[str, ...] = ()
    """The loads, e.g. ``Load.h2``, whose ZIP deviation enters a ``loss_aware`` objective."""
    load_p_w: FloatArray = field(default_factory=_empty)
    """Their set-points (W)."""


_GROUP_CLASSES: dict[str, Any] = {
    "controls": DERControls,
    "costs": CostTerms,
    "source": SourceSpec,
    "limits": Limits,
    "label": Label,
    "settings": OpfSettings,
}
"""The groups of :class:`OPFScenarioSpec`, in their field order, with their classes."""

_LEGACY_FIELDS: dict[str, tuple[str, str]] = {
    "pv_names": ("controls", "pv_names"),
    "wind_names": ("controls", "wind_names"),
    "bess_names": ("controls", "bess_names"),
    "dg_names": ("controls", "dg_names"),
    "pv_p_avail_w": ("controls", "pv.p_avail_w"),
    "pv_s_rated_va": ("controls", "pv.s_rated_va"),
    "pv_q_max_var": ("controls", "pv.q_max_var"),
    "wind_p_avail_w": ("controls", "wind.p_avail_w"),
    "wind_s_rated_va": ("controls", "wind.s_rated_va"),
    "wind_q_max_var": ("controls", "wind.q_max_var"),
    "bess_p_w": ("controls", "bess.p_avail_w"),
    "bess_s_rated_va": ("controls", "bess.s_rated_va"),
    "bess_q_max_var": ("controls", "bess.q_max_var"),
    "dg_p_max_w": ("controls", "dg.p_avail_w"),
    "dg_s_rated_va": ("controls", "dg.s_rated_va"),
    "dg_q_max_var": ("controls", "dg.q_max_var"),
    "source_c1": ("costs", "source_c1"),
    "source_c2": ("costs", "source_c2"),
    "der_c1": ("costs", "der_c1"),
    "der_c2": ("costs", "der_c2"),
    "der_cq": ("costs", "der_cq"),
    "source_c1_export": ("costs", "source_c1_export"),
    "source_c2_export": ("costs", "source_c2_export"),
    "source_v_pu": ("source", "source_v_pu"),
    "source_u2": ("source", "source_u2"),
    "source_u2_angle_rad": ("source", "source_u2_angle_rad"),
    "source_power_at": ("source", "source_power_at"),
    "vmin_pu": ("limits", "vmin_pu"),
    "vmax_pu": ("limits", "vmax_pu"),
    "v_nev_max_v": ("limits", "v_nev_max_v"),
    "trafo_thermal_mode": ("limits", "trafo_thermal_mode"),
    "label_objective": ("label", "label_objective"),
    "label_dispatch": ("label", "label_dispatch"),
    "controls_hold": ("label", "controls_hold"),
    "s_base_va": ("settings", "s_base_va"),
    "zip_objective": ("settings", "zip_objective"),
    "load_names": ("settings", "load_names"),
    "load_p_w": ("settings", "load_p_w"),
}
"""The flat field name of the old layout -> (group, path inside the group). The controls' bounds
map onto the per-kind :class:`UnitBounds` (a storage unit's active bound is its set-point, a
generator's its available capacity and capability circle); the other groups keep their names."""


def _build_group(cls: type[Any], sub: dict[str, Any], base: Any) -> Any:
    """The group ``cls``: ``base`` with the legacy overrides ``sub`` applied, or built from
    ``sub`` — whose missing required fields raise ``TypeError``, as the old flat constructor
    did."""
    if base is None:
        return cls(**sub)
    return replace(base, **sub) if sub else base


def _build_controls(sub: dict[str, Any], base: DERControls | None) -> DERControls:
    """The controls group from legacy flat names: the kind names and, per kind, the
    :class:`UnitBounds` fields (``pv_p_avail_w`` -> ``pv.p_avail_w`` and so on)."""
    names: dict[str, Any] = {
        key: sub.pop(key)
        for key in ("pv_names", "wind_names", "bess_names", "dg_names")
        if key in sub
    }
    bounds: dict[str, dict[str, Any]] = {}
    for path, value in sub.items():
        kind, _, bound = path.partition(".")
        bounds.setdefault(kind, {})[bound] = value
    kwargs: dict[str, Any] = dict(names)
    for kind, fields in bounds.items():
        kwargs[kind] = UnitBounds(**fields) if base is None else replace(base.of(kind), **fields)
    if base is None:
        return DERControls(**kwargs)
    return replace(base, **kwargs) if kwargs else base


@dataclass(frozen=True, slots=True, init=False)
class OPFScenarioSpec:
    """One scenario's OPF: its controls, their costs, the source, the limits, its label and the
    evaluation settings (all stored in the dataset: ``scenarios/der``, ``opf/opf_der``,
    ``opf/opf_meta``, ``scenarios/scenario_meta``), grouped into cohesive frozen dataclasses.

    The constructor takes the six groups (keyword-only) and, for backward compatibility, the flat
    field names of the old layout as keywords — mapped into their group, which also keeps
    ``dataclasses.replace(spec, <old name>=...)`` working. The old flat names remain readable as
    properties (the flat compat view below).
    """

    controls: DERControls
    """The DER controls: each kind's unit names and bounds, in :data:`DER_ORDER`."""
    costs: CostTerms
    """The objective's cost terms."""
    source: SourceSpec
    """The scenario's source."""
    limits: Limits
    """The voltage and thermal limits."""
    label: Label
    """The scenario's OPF label."""
    settings: OpfSettings
    """The evaluation settings."""

    def __init__(
        self,
        *,
        controls: DERControls | None = None,
        costs: CostTerms | None = None,
        source: SourceSpec | None = None,
        limits: Limits | None = None,
        label: Label | None = None,
        settings: OpfSettings | None = None,
        **flat: Any,
    ) -> None:
        per_group: dict[str, dict[str, Any]] = {name: {} for name in _GROUP_CLASSES}
        for key in list(flat):
            target = _LEGACY_FIELDS.get(key)
            if target is None:
                raise TypeError(f"unexpected keyword argument {key!r}")
            group, path = target
            per_group[group][path] = flat.pop(key)
        object.__setattr__(self, "controls", _build_controls(per_group["controls"], controls))
        object.__setattr__(self, "costs", _build_group(CostTerms, per_group["costs"], costs))
        object.__setattr__(self, "source", _build_group(SourceSpec, per_group["source"], source))
        object.__setattr__(self, "limits", _build_group(Limits, per_group["limits"], limits))
        object.__setattr__(self, "label", _build_group(Label, per_group["label"], label))
        object.__setattr__(
            self, "settings", _build_group(OpfSettings, per_group["settings"], settings)
        )

    # ------------------------------------------- flat compat view (the old field names)

    @property
    def pv_names(self) -> tuple[str, ...]:
        return self.controls.pv_names

    @property
    def wind_names(self) -> tuple[str, ...]:
        return self.controls.wind_names

    @property
    def bess_names(self) -> tuple[str, ...]:
        return self.controls.bess_names

    @property
    def dg_names(self) -> tuple[str, ...]:
        return self.controls.dg_names

    @property
    def pv_p_avail_w(self) -> FloatArray:
        return self.controls.pv.p_avail_w

    @property
    def pv_s_rated_va(self) -> FloatArray:
        return self.controls.pv.s_rated_va

    @property
    def pv_q_max_var(self) -> FloatArray:
        return self.controls.pv.q_max_var

    @property
    def wind_p_avail_w(self) -> FloatArray:
        return self.controls.wind.p_avail_w

    @property
    def wind_s_rated_va(self) -> FloatArray:
        return self.controls.wind.s_rated_va

    @property
    def wind_q_max_var(self) -> FloatArray:
        return self.controls.wind.q_max_var

    @property
    def bess_p_w(self) -> FloatArray:
        """Each storage unit's set-point (W): its fixed active power."""
        return self.controls.bess.p_avail_w

    @property
    def bess_s_rated_va(self) -> FloatArray:
        return self.controls.bess.s_rated_va

    @property
    def bess_q_max_var(self) -> FloatArray:
        return self.controls.bess.q_max_var

    @property
    def dg_p_max_w(self) -> FloatArray:
        """Each generator's available capacity ``a · P^max`` (W), the bound of its p."""
        return self.controls.dg.p_avail_w

    @property
    def dg_s_rated_va(self) -> FloatArray:
        """Each generator's capability circle at its availability (VA)."""
        return self.controls.dg.s_rated_va

    @property
    def dg_q_max_var(self) -> FloatArray:
        """Each generator's reactive limit (var): ``|q| <= q_max``."""
        return self.controls.dg.q_max_var

    @property
    def source_c1(self) -> float:
        return self.costs.source_c1

    @property
    def source_c2(self) -> float:
        return self.costs.source_c2

    @property
    def der_c1(self) -> FloatArray:
        return self.costs.der_c1

    @property
    def der_c2(self) -> FloatArray:
        return self.costs.der_c2

    @property
    def der_cq(self) -> FloatArray | None:
        return self.costs.der_cq

    @property
    def source_c1_export(self) -> float | None:
        return self.costs.source_c1_export

    @property
    def source_c2_export(self) -> float | None:
        return self.costs.source_c2_export

    @property
    def source_v_pu(self) -> float:
        return self.source.source_v_pu

    @property
    def source_u2(self) -> float:
        return self.source.source_u2

    @property
    def source_u2_angle_rad(self) -> float | None:
        return self.source.source_u2_angle_rad

    @property
    def source_power_at(self) -> SourcePowerAt:
        return self.source.source_power_at

    @property
    def vmin_pu(self) -> float:
        return self.limits.vmin_pu

    @property
    def vmax_pu(self) -> float:
        return self.limits.vmax_pu

    @property
    def v_nev_max_v(self) -> float | None:
        return self.limits.v_nev_max_v

    @property
    def trafo_thermal_mode(self) -> TrafoThermalMode:
        return self.limits.trafo_thermal_mode

    @property
    def label_objective(self) -> float:
        return self.label.label_objective

    @property
    def label_dispatch(self) -> OPFDispatch:
        return self.label.label_dispatch

    @property
    def controls_hold(self) -> bool | None:
        return self.label.controls_hold

    @property
    def s_base_va(self) -> float | None:
        return self.settings.s_base_va

    @property
    def zip_objective(self) -> ZIPObjective:
        return self.settings.zip_objective

    @property
    def load_names(self) -> tuple[str, ...]:
        return self.settings.load_names

    @property
    def load_p_w(self) -> FloatArray:
        return self.settings.load_p_w

    # ------------------------------------------------------------------ derived views

    @property
    def names(self) -> tuple[str, ...]:
        """Every control, in the OPF's order: PV units, wind units, storage units, then
        generators (:data:`DER_ORDER`)."""
        return self.controls.names

    @property
    def inverter_s_rated_va(self) -> FloatArray:
        """Inverter ratings (VA): PV, then wind (:attr:`OPFDispatch.inverter_p_w`)."""
        return np.concatenate([self.controls.pv.s_rated_va, self.controls.wind.s_rated_va]).astype(
            np.float64
        )

    def objective(
        self, p_source_w: float, p_w: FloatArray, q_var: FloatArray, zip_deviation_w: float = 0.0
    ) -> float:
        """The OPF's objective: ``c2 p^2 + c1 p`` summed over the source (its export at
        :attr:`source_c1_export`, :attr:`source_c2_export`) and the controls (``p_w``,
        ``q_var``: PV, wind, storage, then DG), plus ``sum cq q^2``, minus ``source_c1`` times
        ``zip_deviation_w`` (W) with ``zip_objective`` ``loss_aware``."""
        q2 = 0.0 if self.der_cq is None else float(self.der_cq @ np.asarray(q_var) ** 2)
        zip_term = self.source_c1 * zip_deviation_w if self.zip_objective == "loss_aware" else 0.0
        c1e = self.source_c1 if self.source_c1_export is None else self.source_c1_export
        c2e = self.source_c2 if self.source_c2_export is None else self.source_c2_export
        return float(
            source_cost(p_source_w, self.source_c1, self.source_c2, c1e, c2e)
            + self.der_c1 @ p_w
            + self.der_c2 @ p_w**2
            + q2
            - zip_term
        )

    @classmethod
    def from_dataset(
        cls, reader: DatasetReader, scenario_ids: Sequence[int]
    ) -> dict[int, OPFScenarioSpec]:
        """The spec of each scenario of ``scenario_ids`` with an OPF label (``opf_status``
        ``Solve_Succeeded`` or ``fixed_feasible``, ``verified``:
        :func:`~gridfm_datakit_distr.opf.support.is_opf_label`), from the dataset's tables; the
        voltage bounds are the manifest's ``networks.voltage_limits``, the terms of the objective
        beyond the stored costs its ``opf``
        (:class:`~gridfm_datakit_distr.opf.support.ObjectiveSettings`), a generator's capability
        circle ``dg.inverter_kva_per_kw`` times its available capacity (``ValueError`` for a
        dataset with generators made before the circle existed). :attr:`s_base_va` is None: the
        dataset does not store the NLP's power base, nor the nominal loads it comes from, and a
        guess too high would pass outputs the label's verification rejects. Its labels need none:
        the OPF fixes a unit of scale 0 with equal bounds, at exactly 0. ``ValueError`` for a
        scenario without a label, an unverified one included."""
        ids = [int(s) for s in scenario_ids]
        columns = ["scenario_id", "opf_status", "verified", "controls_hold", "source_c1",
                   "source_c2", "objective", "source_c1_export", "source_c2_export"]  # fmt: skip
        labels = {
            r["scenario_id"]: r for r in reader.rows("opf/opf_meta", ids, columns).to_pylist()
        }
        missing = [
            s for s in ids
            if s not in labels or not is_opf_label(labels[s]["opf_status"], labels[s]["verified"])
        ]  # fmt: skip
        if missing:
            raise ValueError(f"{reader.root}: no OPF label for scenarios {missing[:5]} (none, or "
                             "not verified)")  # fmt: skip
        columns = ["scenario_id", "element_idx", "der_type", "p_avail_w", "s_rated_va"]
        units = rows_by_key(reader.rows("scenarios/der", ids, columns), "scenario_id")
        columns = ["scenario_id", "element_idx", "p_w", "q_var", "q_max_var", "c1", "c2"]
        dispatch = rows_by_key(reader.rows("opf/opf_der", ids, columns), "scenario_id")
        wanted = pc.is_in(reader.meta["scenario_id"], pa.array(ids, pa.int64()))
        meta = {r["scenario_id"]: r for r in reader.meta.filter(wanted).to_pylist()}
        config = reader.manifest.config
        v_limits = config["networks"]["voltage_limits"]
        v_nev = resolve_v_nev_max_v(v_limits.get("v_nev_max_v"))  # absent before it existed
        obj_settings = ObjectiveSettings.from_config(config)
        thermal = thermal_mode_of(config)
        kva_per_kw = (config.get("dg") or {}).get("inverter_kva_per_kw")
        loss_aware = obj_settings.zip_objective == "loss_aware"
        loads = (rows_by_key(reader.rows("scenarios/loads", ids, ["scenario_id", "element_idx",
                 "p_w"]), "scenario_id") if loss_aware else {})  # fmt: skip
        out: dict[int, OPFScenarioSpec] = {}
        for sid in ids:
            m, lab = meta[sid], labels[sid]
            der = {r["element_idx"]: r for r in units[sid].to_pylist()} if sid in units else {}
            rows = dispatch[sid].to_pylist() if sid in dispatch else []
            pv, wind, bess, dg = (
                [r for r in rows if der[r["element_idx"]]["der_type"] == kind] for kind in DER_ORDER
            )
            pv_units, wind_units, bess_units, dg_units = (
                [der[r["element_idx"]] for r in kind] for kind in (pv, wind, bess, dg)
            )
            if dg and kva_per_kw is None:
                raise ValueError(f"{reader.root}: generators of a dataset made before their "
                                 "capability circle (no dg.inverter_kva_per_kw)")  # fmt: skip
            controls = pv + wind + bess + dg
            elements = reader.variant(m["variant_id"]).model.elements
            p_max = _column(dg_units, "p_avail_w")
            load_rows = loads[sid].to_pylist() if sid in loads else []
            out[sid] = cls(
                controls=DERControls(
                    pv_names=tuple(elements[r["element_idx"]].name for r in pv),
                    wind_names=tuple(elements[r["element_idx"]].name for r in wind),
                    bess_names=tuple(elements[r["element_idx"]].name for r in bess),
                    dg_names=tuple(elements[r["element_idx"]].name for r in dg),
                    pv=UnitBounds(
                        p_avail_w=_column(pv_units, "p_avail_w"),
                        s_rated_va=_column(pv_units, "s_rated_va"),
                        q_max_var=_column(pv, "q_max_var"),
                    ),
                    wind=UnitBounds(
                        p_avail_w=_column(wind_units, "p_avail_w"),
                        s_rated_va=_column(wind_units, "s_rated_va"),
                        q_max_var=_column(wind, "q_max_var"),
                    ),
                    bess=UnitBounds(
                        p_avail_w=_column(bess_units, "p_avail_w"),  # its set-point
                        s_rated_va=_column(bess_units, "s_rated_va"),
                        q_max_var=_column(bess, "q_max_var"),
                    ),
                    dg=UnitBounds(
                        p_avail_w=p_max,
                        s_rated_va=float(kva_per_kw or 0.0) * p_max,
                        q_max_var=_column(dg, "q_max_var"),
                    ),
                ),
                costs=CostTerms(
                    source_c1=float(lab["source_c1"]),
                    source_c2=float(lab["source_c2"]),
                    der_c1=_column(controls, "c1"),
                    der_c2=_column(controls, "c2"),
                    der_cq=tiebreak(
                        obj_settings.q_tiebreak_pu,
                        _column([der[r["element_idx"]] for r in controls], "s_rated_va"),
                    ),
                    source_c1_export=lab["source_c1_export"],  # null before schema 2.3.0
                    source_c2_export=lab["source_c2_export"],
                ),
                source=SourceSpec(
                    source_v_pu=float(m["source_v_pu"]),
                    source_u2=float(m["source_u2"] or 0.0),
                    source_u2_angle_rad=m["source_u2_angle_rad"],
                    source_power_at=obj_settings.source_power_at,
                ),
                limits=Limits(
                    vmin_pu=float(v_limits["vmin_pu"]),
                    vmax_pu=float(v_limits["vmax_pu"]),
                    v_nev_max_v=v_nev,
                    trafo_thermal_mode=thermal,
                ),
                label=Label(
                    label_objective=float(lab["objective"]),
                    label_dispatch=OPFDispatch(
                        pv_p_w=_column(pv, "p_w"),
                        pv_q_var=_column(pv, "q_var"),
                        wind_p_w=_column(wind, "p_w"),
                        wind_q_var=_column(wind, "q_var"),
                        bess_p_w=_column(bess, "p_w"),
                        bess_q_var=_column(bess, "q_var"),
                        dg_p_w=_column(dg, "p_w"),
                        dg_q_var=_column(dg, "q_var"),
                    ),
                    controls_hold=lab["controls_hold"],
                ),
                settings=OpfSettings(
                    zip_objective=obj_settings.zip_objective,
                    load_names=tuple(elements[r["element_idx"]].name for r in load_rows),
                    load_p_w=_column(load_rows, "p_w"),
                ),
            )
        return out


def _column(rows: list[dict[str, Any]], key: str) -> FloatArray:
    return np.array([r[key] for r in rows], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class DispatchError:
    """Errors of a predicted dispatch against the label, over every PV unit, wind unit and
    generator (0 without units); ``p_rel_l1 = sum |dp| / sum |p_label|``, NaN when the label is
    all zero and the prediction is not."""

    p_mae_w: float
    p_rmse_w: float
    p_max_w: float
    q_mae_var: float
    q_rmse_var: float
    q_max_var: float
    p_rel_l1: float


def _check(spec: OPFScenarioSpec, d: OPFDispatch, name: str) -> None:
    n_pv, n_dg, n_wind = len(spec.pv_names), len(spec.dg_names), len(spec.wind_names)
    n_bess = len(spec.bess_names)
    n_all = n_pv + n_wind + n_bess + n_dg
    shapes = {
        f"{name}.pv_p_w": (d.pv_p_w, n_pv),
        f"{name}.pv_q_var": (d.pv_q_var, n_pv),
        f"{name}.dg_p_w": (d.dg_p_w, n_dg),
        f"{name}.dg_q_var": (d.dg_q_var, n_dg),
        f"{name}.wind_p_w": (d.wind_p_w, n_wind),
        f"{name}.wind_q_var": (d.wind_q_var, n_wind),
        "spec.pv_p_avail_w": (spec.pv_p_avail_w, n_pv),
        "spec.pv_s_rated_va": (spec.pv_s_rated_va, n_pv),
        "spec.pv_q_max_var": (spec.pv_q_max_var, n_pv),
        f"{name}.bess_p_w": (d.bess_p_w, n_bess),
        f"{name}.bess_q_var": (d.bess_q_var, n_bess),
        "spec.dg_p_max_w": (spec.dg_p_max_w, n_dg),
        "spec.dg_s_rated_va": (spec.dg_s_rated_va, n_dg),
        "spec.dg_q_max_var": (spec.dg_q_max_var, n_dg),
        "spec.wind_p_avail_w": (spec.wind_p_avail_w, n_wind),
        "spec.wind_s_rated_va": (spec.wind_s_rated_va, n_wind),
        "spec.wind_q_max_var": (spec.wind_q_max_var, n_wind),
        "spec.bess_p_w": (spec.bess_p_w, n_bess),
        "spec.bess_s_rated_va": (spec.bess_s_rated_va, n_bess),
        "spec.bess_q_max_var": (spec.bess_q_max_var, n_bess),
        "spec.der_c1": (spec.der_c1, n_all),
        "spec.der_c2": (spec.der_c2, n_all),
        "spec.load_p_w": (spec.load_p_w, len(spec.load_names)),
    }
    if spec.der_cq is not None:
        shapes["spec.der_cq"] = (spec.der_cq, n_all)
    for key, (values, n) in shapes.items():
        if np.shape(values) != (n,):
            raise ValueError(f"{key}: expected {n} values, got shape {np.shape(values)}")


def dispatch_error(predicted: OPFDispatch, label: OPFDispatch) -> DispatchError:
    """The :class:`DispatchError` of ``predicted`` against ``label`` (no engine)."""
    p_hat, p = predicted.p_w, label.p_w
    q_hat, q = predicted.q_var, label.q_var
    if p_hat.shape != p.shape or q_hat.shape != q.shape:
        raise ValueError(f"dispatches of different sizes: {p_hat.shape}, {p.shape}")
    if p.size == 0:
        return DispatchError(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dp, dq = np.abs(p_hat - p), np.abs(q_hat - q)
    total = float(np.sum(np.abs(p)))
    moved = float(np.sum(dp))
    return DispatchError(
        p_mae_w=float(dp.mean()),
        p_rmse_w=float(np.sqrt(np.mean(dp**2))),
        p_max_w=float(dp.max()),
        q_mae_var=float(dq.mean()),
        q_rmse_var=float(np.sqrt(np.mean(dq**2))),
        q_max_var=float(dq.max()),
        p_rel_l1=moved / total if total > 0 else (0.0 if moved == 0 else math.nan),
    )


def _largest(excess: FloatArray) -> float:
    """Largest of a per-unit excess array, 0 without units."""
    return float(np.max(excess, initial=0.0))


def inverter_excess(spec: OPFScenarioSpec, d: OPFDispatch, zero_tol_va: float = 0.0) -> float:
    """Largest ``|p + jq| / s_rated - 1`` over the PV and wind units and the generators (their
    capability circles), 0 within the ratings; on a unit rated 0 VA an output up to
    ``zero_tol_va`` is zero, a larger one an infinite excess. Scored by
    :func:`~gridfm_datakit_distr.opf.constraints.capability_circle_excess`, the same core the
    verification uses."""
    _check(spec, d, "dispatch")
    return _largest(
        capability_circle_excess(
            np.r_[d.inverter_p_w, d.dg_p_w],
            np.r_[d.inverter_q_var, d.dg_q_var],
            np.r_[spec.inverter_s_rated_va, spec.dg_s_rated_va],
            zero_tol_va,
        )
    )


def control_bound_excess(spec: OPFScenarioSpec, d: OPFDispatch, zero_tol_va: float = 0.0) -> float:
    """Largest excess of a control over its box bound (module docstring), 0 within them; on a
    unit of scale 0 an excess up to ``zero_tol_va`` (W or var) is zero, a larger one infinite.
    Scored by the box-bound functions of
    :mod:`~gridfm_datakit_distr.opf.constraints`, the same core the verification uses."""
    _check(spec, d, "dispatch")
    inverters = inverter_box_excess(
        d.inverter_p_w,
        d.inverter_q_var,
        np.concatenate([spec.pv_p_avail_w, spec.wind_p_avail_w]),
        np.concatenate([spec.pv_q_max_var, spec.wind_q_max_var]),
        spec.inverter_s_rated_va,
        zero_tol_va,
    )
    dg = dg_box_excess(d.dg_p_w, d.dg_q_var, spec.dg_p_max_w, spec.dg_q_max_var, zero_tol_va)
    bess = bess_box_excess(
        d.bess_p_w,
        d.bess_q_var,
        spec.bess_p_w,
        spec.bess_q_max_var,
        spec.bess_s_rated_va,
        zero_tol_va,
    )
    return max(_largest(inverters), _largest(dg), _largest(bess))


def storage_schedule_excess(
    limits: StorageLimits,
    e0_j: ArrayLike,
    dt_s: ArrayLike,
    p_w: ArrayLike,
    q_var: ArrayLike,
    zero_tol_va: float = 0.0,
) -> float:
    """Largest excess of a predicted storage schedule (``(H, n)``: W, var, held ``dt_s`` seconds
    each, from the energies ``e0_j``) over its units' ``limits``, 0 within them: the ratings, the
    reactive limit and circle per unit of the rating, the energy per unit of the capacity. Scored
    by :func:`~gridfm_datakit_distr.opf.constraints.storage_schedule_check`, the same core the
    coupled OPF and its verification use."""
    names = tuple(str(u) for u in range(limits.n_units))
    return storage_schedule_check(limits, e0_j, dt_s, p_w, q_var, names, zero_tol_va).max_excess


@dataclass(frozen=True, slots=True)
class OPFScenarioEvaluation:
    """One predicted dispatch after a power flow (excesses per unit, NaN where the power flow
    did not converge; the objective in the label's units)."""

    converged: bool
    setpoints_ok: bool
    feasible: bool
    voltage_excess_pu: float
    transformer_excess_pu: float
    line_excess_pu: float
    inverter_excess_pu: float
    control_bound_excess_pu: float
    objective_pred: float
    objective_gap_abs: float
    """``objective_pred - label_objective``: negative when the prediction is cheaper."""
    objective_gap_rel: float
    """``objective_gap_abs / max(|label_objective|, 1)``."""
    dispatch: DispatchError
    controls_hold: bool | None = None
    """The label's :attr:`OPFScenarioSpec.controls_hold`, not the prediction's."""


def evaluate_opf_dispatch(
    ctx: DssContext,
    model: ElectricalModel,
    source: Source,
    spec: OPFScenarioSpec,
    predicted: OPFDispatch,
    *,
    tol_pu: float = TOLERANCE_PU,
    zero_tol_va: float | None = None,
) -> OPFScenarioEvaluation:
    """Evaluate ``predicted`` in the scenario ``ctx`` holds (module docstring). ``model`` is the
    variant's model at the scenario's network state (the Yprims of its transformers at their
    taps), ``source`` the variant's (:func:`~gridfm_datakit_distr.extract.source.read_source`,
    or the stored ``variants/source``). The generators get back their outputs afterwards, also
    when the power flow fails or raises. ``ValueError`` on dispatches of the wrong size or a
    model without the Yprim of an enabled power-delivery element."""
    from gridfm_datakit_distr.opf.verify import solved_dispatch  # needs the engine

    _check_inputs(model, spec, predicted)
    source = live_source(model, source)
    with solved_dispatch(ctx, model, spec.names, predicted.p_w, predicted.q_var) as solved:
        pass
    if solved is None:
        return _score(model, source, spec, predicted, None, False, tol_pu, zero_tol_va)
    v, report = solved
    return _score(model, source, spec, predicted, v, report.passes(), tol_pu, zero_tol_va)


def evaluate_opf_scenario(
    scenario: ScenarioData,
    spec: OPFScenarioSpec,
    predicted: OPFDispatch,
    *,
    model_at_state: ElectricalModel | None = None,
    tol_pu: float = TOLERANCE_PU,
    zero_tol_va: float | None = None,
) -> OPFScenarioEvaluation:
    """Evaluate ``predicted`` in a stored scenario (``DatasetReader.scenarios`` with
    ``opf_state=True``: at the network state of its OPF, which a class-C scenario has apart)
    without OpenDSS:
    the scenario's draws with the PV units, wind units, storage units and generators of
    ``spec`` at the dispatch (a storage unit's ``p`` its set-point, its ``q`` dispatched; loads
    as stored), solved by
    :func:`~gridfm_datakit_distr.validate.closed_loop.fixed_point` on the admittance of its
    network state and the stored source, then measured as :func:`evaluate_opf_dispatch` does.
    The fixed point keeps every generator and constant-power load at its power and a ZIP load
    at its ZIP power at the voltage reached, so ``setpoints_ok`` is True whenever it converges:
    OpenDSS's switch to constant impedance outside ``[vminpu, vmaxpu]`` has no
    counterpart here. ``model_at_state`` is the model at that network state
    (``DatasetReader.state_model``), required when the variant has tap-dependent elements;
    the variant's model by default. The source voltage is the scenario's, as stored (float32),
    which :meth:`OPFScenarioSpec.from_dataset` also reads. ``ValueError`` on dispatches of the
    wrong size, a model without the Yprim of an enabled power-delivery element, a unit of
    ``spec`` that is not a load or generator of the variant, a scenario without a network state
    or source voltage, or a spec whose source differs from the scenario's."""
    model = model_at_state if model_at_state is not None else scenario.variant.model
    _check_inputs(model, spec, predicted)
    if scenario.y_state is None or scenario.source_e is None:
        raise ValueError(f"scenario {scenario.scenario_id} has no state or no source voltage")
    stored = (scenario.source_v_pu, scenario.source_u2 or 0.0, scenario.source_u2_angle_rad)
    if stored != (spec.source_v_pu, spec.source_u2, spec.source_u2_angle_rad):
        raise ValueError(f"scenario {scenario.scenario_id}: the spec's source differs from the "
                         "scenario's")  # fmt: skip
    var = scenario.variant
    units = {e.name: e.idx for e in model.elements if e.idx in var.branches}
    unknown = [n for n in spec.names if n not in units]
    if unknown:
        raise ValueError(f"{var.variant_id}: {', '.join(unknown[:3])} not a load or generator "
                         "of the variant")  # fmt: skip
    drawn = dict(scenario.s_drawn)  # drawn power: a generator's is minus its output
    for name, p, q in zip(spec.names, predicted.p_w, predicted.q_var, strict=True):
        drawn[units[name]] = -complex(p, q)
    source = live_source(model, Source(nodes=var.source_nodes, y_s=var.y_s, e_v=var.e_v))
    try:
        v, _ = fixed_point(replace(scenario, s_drawn=drawn))
    except ValueError:  # no fixed point, or a unit drawing power with no voltage across it
        return _score(model, source, spec, predicted, None, False, tol_pu, zero_tol_va)
    return _score(model, source, spec, predicted, v, True, tol_pu, zero_tol_va)


def _check_inputs(model: ElectricalModel, spec: OPFScenarioSpec, predicted: OPFDispatch) -> None:
    _check(spec, predicted, "predicted")
    _check(spec, spec.label_dispatch, "label_dispatch")
    missing = [e.name for e in model.elements if e.enabled and e.is_pd and e.yprim is None]
    if missing:
        raise ValueError(f"{model.variant_id}: no Yprim for {', '.join(missing[:3])}: pass the "
                         "model at the scenario's network state")  # fmt: skip


def _score(
    model: ElectricalModel,
    source: Source,
    spec: OPFScenarioSpec,
    predicted: OPFDispatch,
    v: NDArray[np.complex128] | None,
    setpoints_ok: bool,
    tol_pu: float,
    zero_tol_va: float | None = None,
) -> OPFScenarioEvaluation:
    """The evaluation of ``predicted`` at the solved node voltages ``v`` (V; None: the power
    flow did not converge). ``zero_tol_va`` overrides the zero-scale tolerance (W or var) of
    the excesses (float32 ML predictions); None: ``tol_pu * s_base_va`` when the spec has a
    power base, else 0."""
    if zero_tol_va is None:
        zero_tol = tol_pu * spec.s_base_va if spec.s_base_va is not None else 0.0
    else:
        zero_tol = zero_tol_va
    inverter = inverter_excess(spec, predicted, zero_tol)
    control = control_bound_excess(spec, predicted, zero_tol)
    dispatch = dispatch_error(predicted, spec.label_dispatch)
    if v is None:
        nan = math.nan
        return OPFScenarioEvaluation(
            False, False, False, nan, nan, nan, inverter, control, nan, nan, nan, dispatch,
            spec.controls_hold,
        )  # fmt: skip
    constraints = model_constraints(model, spec.vmin_pu, spec.vmax_pu, spec.v_nev_max_v)
    voltage = voltage_excess_pu(
        v, constraints.pairs, constraints.vpn_lo_v, constraints.vpn_hi_v, constraints.vpn_nominal_v
    )
    mode = spec.trafo_thermal_mode
    loading = transformer_loadings(constraints.transformers, v, mode)
    transformer = max(max(loading.values(), default=0.0) - 1.0, 0.0)
    line_load = line_loadings(constraints.lines, v)
    line = max(max(line_load.values(), default=0.0) - 1.0, 0.0)
    p_source = source_active_power(
        source, v, spec.source_v_pu, spec.source_u2, spec.source_u2_angle_rad,
        at=spec.source_power_at,
    )  # fmt: skip
    deviation = 0.0
    if spec.zip_objective == "loss_aware":
        deviation = zip_deviation_w(model, v, spec.load_names, spec.load_p_w)
    objective = spec.objective(p_source, predicted.p_w, predicted.q_var, deviation)
    gap = objective - spec.label_objective
    feasible = setpoints_ok and all(
        x <= tol_pu for x in (voltage, transformer, line, inverter, control)
    )
    return OPFScenarioEvaluation(
        converged=True,
        setpoints_ok=setpoints_ok,
        feasible=feasible,
        voltage_excess_pu=voltage,
        transformer_excess_pu=transformer,
        line_excess_pu=line,
        inverter_excess_pu=inverter,
        control_bound_excess_pu=control,
        objective_pred=objective,
        objective_gap_abs=gap,
        objective_gap_rel=gap / max(abs(spec.label_objective), 1.0),
        dispatch=dispatch,
        controls_hold=spec.controls_hold,
    )


@dataclass(frozen=True, slots=True)
class OPFMetrics:
    """OPF metrics over scenarios. Rates over every scenario; excesses and objective gaps over
    the scenarios where they are defined (the power flow converged; inverter and control bounds
    always), ``feasible_objective_gap_rel`` over the feasible ones; dispatch errors: the
    distribution over scenarios of each scenario's value. Excesses are summarised as errors
    (:class:`ErrorSummary`), objective gaps (signed) and dispatch errors as distributions
    (:class:`ValueSummary`)."""

    n_scenarios: int
    convergence_rate: float
    feasibility_rate: float
    voltage_excess_pu: ErrorSummary
    transformer_excess_pu: ErrorSummary
    line_excess_pu: ErrorSummary
    inverter_excess_pu: ErrorSummary
    control_bound_excess_pu: ErrorSummary
    objective_gap_abs: ValueSummary
    objective_gap_rel: ValueSummary
    feasible_objective_gap_rel: ValueSummary
    p_mae_w: ValueSummary
    p_rmse_w: ValueSummary
    p_max_w: ValueSummary
    q_mae_var: ValueSummary
    q_rmse_var: ValueSummary
    q_max_var: ValueSummary
    p_rel_l1: ValueSummary
    """Over the scenarios where it is defined (:class:`DispatchError`)."""
    controls_hold_true: int = 0
    """Scenarios whose label's controls hold (:attr:`OPFScenarioSpec.controls_hold` True)."""
    controls_hold_false: int = 0
    """Scenarios whose label's controls would move the taps or steps at its dispatch (False);
    the others have no controls."""

    def to_dict(self) -> dict[str, Any]:
        """Plain Python values (``json.dumps`` writes them; NaN where undefined)."""
        out = to_plain(self)
        assert isinstance(out, dict)
        return out


def _defined(values: Sequence[float]) -> FloatArray:
    return np.array([x for x in values if not math.isnan(x)], dtype=np.float64)


def aggregate_opf(evaluations: Sequence[OPFScenarioEvaluation]) -> OPFMetrics:
    """The metrics of ``evaluations`` (:class:`OPFMetrics`; rates NaN without scenarios)."""
    n = len(evaluations)

    def rate(count: int) -> float:
        return count / n if n else math.nan

    def excess(name: str) -> ErrorSummary:
        return ErrorSummary.of(_defined([float(getattr(e, name)) for e in evaluations]))

    def gap(name: str) -> ValueSummary:
        return ValueSummary.of(_defined([float(getattr(e, name)) for e in evaluations]))

    def dispatch(name: str) -> ValueSummary:  # NaN only from a non-finite prediction: kept
        return ValueSummary.of([float(getattr(e.dispatch, name)) for e in evaluations])

    return OPFMetrics(
        n_scenarios=n,
        convergence_rate=rate(sum(e.converged for e in evaluations)),
        feasibility_rate=rate(sum(e.feasible for e in evaluations)),
        voltage_excess_pu=excess("voltage_excess_pu"),
        transformer_excess_pu=excess("transformer_excess_pu"),
        line_excess_pu=excess("line_excess_pu"),
        inverter_excess_pu=excess("inverter_excess_pu"),
        control_bound_excess_pu=excess("control_bound_excess_pu"),
        objective_gap_abs=gap("objective_gap_abs"),
        objective_gap_rel=gap("objective_gap_rel"),
        feasible_objective_gap_rel=ValueSummary.of(
            _defined([e.objective_gap_rel for e in evaluations if e.feasible])
        ),
        p_mae_w=dispatch("p_mae_w"),
        p_rmse_w=dispatch("p_rmse_w"),
        p_max_w=dispatch("p_max_w"),
        q_mae_var=dispatch("q_mae_var"),
        q_rmse_var=dispatch("q_rmse_var"),
        q_max_var=dispatch("q_max_var"),
        p_rel_l1=ValueSummary.of(_defined([e.dispatch.p_rel_l1 for e in evaluations])),
        controls_hold_true=sum(e.controls_hold is True for e in evaluations),
        controls_hold_false=sum(e.controls_hold is False for e in evaluations),
    )
