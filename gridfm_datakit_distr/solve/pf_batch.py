"""Per-scenario power-flow loop of one variant.

A :class:`VariantRunner` loads a variant once (catalog recipe plus its edit script, normalised) and
runs scenarios by index. Each scenario:

1. draws its loads (profile provider), PV outputs (at the profile's time of day), wind outputs,
   storage and DG set-points, source voltage and source unbalance from its own streams;
2. sets them (``Loads``/``Generators`` setters, ``Vsources.PU``, the negative-sequence current
   source of :func:`add_negative_sequence_source`);
3. resets the controls to the variant's compiled state, then settles or keeps them;
4. solves with ``ControlMode=OFF``; a non-converged solve is retried once with ``MaxIterations``
   x 5; then the setpoint check and, on a sample of scenarios, the KCL residual. With
   ``pv.trip``, a converged solve at its setpoints where PV units are beyond their trip
   thresholds trips them all (``p = q = 0``, latched) and steps 2-4 run again, until no unit
   trips: the tripped set only grows, and the label is the power flow, at a state the controls
   hold, of the scenario with those units out. With volt-var or volt-watt, a converged solve at its
   setpoints whose PV units are off their curves moves them a damped step towards them
   (:class:`DroopLoop`) and steps 2-4 run again, until every unit is on its curves (then the trip
   check); past ``MAX_DROOP_ITER`` steps the scenario is ``not_converged``;
5. returns a :class:`ScenarioOutcome`: status, draws and, if converged at its setpoints, the node
   voltages (element currents are ``Yprim · V``, recomputed when needed). Any exception becomes
   ``pf_status = error`` with its message: nothing is dropped.

Every solve starts with ``Set Mode=Snap``: OpenDSS then starts from the same point whatever was
solved before, so a scenario's result is bitwise independent of the order and of the process that
runs it.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import (
    AsIsControls,
    GenerationConfig,
    SnapshotScenarios,
    StaticSettleControls,
)
from gridfm_datakit_distr.engine.context import DssContext, SolveStatus, engine_indices
from gridfm_datakit_distr.engine.setpoints import setpoint_report
from gridfm_datakit_distr.extract.injections import injections
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.extraction import MAX_CACHED_STATES
from gridfm_datakit_distr.model.ids import scenario_id
from gridfm_datakit_distr.model.seeds import (
    network_key,
    scenario_rng,
    scenario_seed,
)
from gridfm_datakit_distr.model.source import Source, negative_sequence, vsource_of
from gridfm_datakit_distr.model.state import NetworkState, Origin
from gridfm_datakit_distr.model.units import ALPHA
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import (
    LoadedNetwork,
    PrepareOptions,
    customers_of,
    load_network,
)
from gridfm_datakit_distr.scenarios.controls import (
    MAX_CONTROL_ITER,
    apply_state,
    has_controls,
    model_at_state,
    read_controls,
    read_state,
    settle,
)
from gridfm_datakit_distr.scenarios.der import (
    DGSetpoints,
    DroopLoop,
    DroopNotConverged,
    InverterControl,
    PVDraw,
    PVOutputs,
    StorageSetpoints,
    VoltageTrip,
    WindDraw,
    WindOutputs,
    dg_units,
    pv_units,
    storage_units,
    wind_units,
)
from gridfm_datakit_distr.scenarios.profiles import make_provider
from gridfm_datakit_distr.validate.residual import check_this_scenario, residual
from gridfm_datakit_distr.variants.generate import VariantResult

PFStatus = Literal["converged", "off_setpoint", "not_converged", "error"]
RETRY_FACTOR = 5
NATIVE_CLASSES = tuple(c for c in UNIT_CLASSES if c != "load")
"""The classes of the network's own units stored in ``scenarios/der``, in their order there."""
RAMP_STEPS = 10
"""Load-ramp fallback (``VariantRunner._ramp``): setpoints raised in this many equal steps."""
MAX_CONTROL_RESETTLE = 3
"""Outer control re-settling passes of :meth:`VariantRunner.run` after a PV trip: the discrete
controls settle once before the droop contraction and at most this many times more after trip
waves, so a trip storm cannot spin the settling solves forever."""
NEG_SEQUENCE_SOURCE = "source_neg_seq"
"""Name of the ``Isource`` that gives the voltage source its negative sequence."""


def prepare_options(config: GenerationConfig) -> PrepareOptions:
    """Normalisation and solver settings of a config."""
    networks, s_base = config.networks, config.networks.s_base_va
    return PrepareOptions(
        vminpu=networks.load_vminpu,
        vmaxpu=networks.load_vmaxpu,
        tolerance=config.settings.validation_tolerance,
        s_base_va=None if s_base == "auto" else s_base,
    )


def add_negative_sequence_source(ctx: DssContext, model: ElectricalModel) -> Source:
    """Add to the compiled circuit of ``model`` the current source that gives its voltage source
    a negative sequence, and return the voltage source (:func:`read_source`).

    A Thevenin source ``E_1 + E_2`` behind ``Y_s`` injects ``Y_s (E_1 + E_2 - V)``; the Vsource
    injects ``Y_s (E_1 - V)``, so an ideal current source at the same nodes injecting
    ``I_2 = Y_s E_2`` completes it, with no node and no admittance added. For a
    negative-sequence ``E_2`` and a source built from sequence impedances ``I_2`` is a balanced
    negative-sequence set: one ``Isource ... sequence=neg``, zero until
    :func:`negative_sequence_current` sets it. Added after the extraction, which does not take
    it: the model keeps one source. The system Y is rebuilt right away, as compiled: a new element
    makes the next solve rebuild it with the generators' admittances at that solve's setpoints,
    and every later solve would iterate on that matrix (OpenDSS rebuilds them only then), so the
    iterations would depend on the scenario solved first and diverge after one at high PV output.
    ``ValueError`` unless the source has three conductors and an admittance that keeps the
    sequences apart."""
    source = read_source(ctx, model)
    i = source.y_s @ negative_sequence(source.e_v)
    neg = (i[0] + ALPHA**2 * i[1] + ALPHA * i[2]) / 3
    if max(abs(i.sum()) / 3, abs(i[0] + ALPHA * i[1] + ALPHA**2 * i[2]) / 3) > 1e-9 * abs(neg):
        raise ValueError(f"{model.variant_id}: the source admittance couples the sequences")
    vs = vsource_of(model)
    ctx.activate_element(vs.name)
    with ctx.engine_call(f"CktElement.BusNames {vs.name}"):
        bus1 = str(ctx.api.CktElement.BusNames()[0])
    name = f"Isource.{NEG_SEQUENCE_SOURCE}"
    ctx.command(f"New {name} bus1={bus1} phases=3 amps=0 angle=0 sequence=neg")
    with ctx.engine_call("Solution.BuildYMatrix"):
        ctx.api.Solution.BuildYMatrix(2, True)  # the whole matrix, arrays resized
    return source


def negative_sequence_current(source: Source, v_src: float, u2: float, angle_rad: float) -> complex:
    """Current (A) of the first conductor of the negative-sequence current source for a source
    voltage ``v_src`` (pu) with ratio ``u2`` and angle ``angle_rad``: ``(Y_s E_2)_0``."""
    e2 = v_src * u2 * np.exp(1j * angle_rad) * negative_sequence(source.e_v)
    return complex((source.y_s @ e2)[0])


def set_setpoints(
    api: Any,
    load_idx: Sequence[int],
    load_p_w: NDArray[np.float64],
    load_q_var: NDArray[np.float64],
    der_idx: Sequence[int],
    der_p_w: NDArray[np.float64] | None,
    der_q_var: NDArray[np.float64] | None,
    source: str,
    v_src: float,
    i_neg: complex | None = None,
) -> None:
    """Set the customers' loads and the DER generators (PV, wind, storage, DG; W, var), the source's
    voltage (pu) and, with ``i_neg`` (A, :func:`negative_sequence_current`), the current of its
    negative-sequence source in the engine; ``der_p_w`` None leaves the generators as they
    are."""
    for j, p, q in zip(load_idx, load_p_w, load_q_var, strict=True):
        api.Loads.Idx(j)
        api.Loads.kW(float(p) / 1e3)
        api.Loads.kvar(float(q) / 1e3)
    if der_p_w is not None and der_q_var is not None:
        for j, p, q in zip(der_idx, der_p_w, der_q_var, strict=True):
            api.Generators.Idx(j)
            api.Generators.kW(float(p) / 1e3)
            api.Generators.kvar(float(q) / 1e3)
    api.Vsources.Name(source)
    api.Vsources.PU(v_src)
    if i_neg is not None:
        api.Isource.Name(NEG_SEQUENCE_SOURCE)
        api.Isource.Amps(abs(i_neg))
        api.Isource.AngleDeg(float(np.degrees(np.angle(i_neg))))


def der_setpoints(
    pv_p_w: NDArray[np.float64] | None,
    pv_q_var: NDArray[np.float64] | None,
    bess_p_w: NDArray[np.float64] | None,
    dg_p_w: NDArray[np.float64] | None = None,
    wind_p_w: NDArray[np.float64] | None = None,
    wind_q_var: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """The DER generators' setpoints in :attr:`VariantRunner.der_generators` order (PV, wind,
    then storage and DG at q = 0); None without units."""
    pairs = ((pv_p_w, pv_q_var), (wind_p_w, wind_q_var))
    inverters = [(p, q) for p, q in pairs if p is not None and q is not None]
    fixed = [(p, np.zeros(p.size)) for p in (bess_p_w, dg_p_w) if p is not None]
    parts = inverters + fixed
    if not parts:
        return None, None
    return np.concatenate([p for p, _ in parts]), np.concatenate([q for _, q in parts])


@dataclass(frozen=True, slots=True, eq=False)
class ChunkLayout:
    """The columns of a variant's ``scenarios/loads`` and ``scenarios/der`` rows that are the same
    for every scenario."""

    load_idx: NDArray[np.int32]
    """Element index of each load, in :attr:`VariantRunner.load_elements` order."""
    der_idx: NDArray[np.int32]
    """Element index of each DER generator, in :attr:`VariantRunner.der_generators` order, then
    of each of :attr:`VariantRunner.native_units`."""
    der_type: tuple[str, ...]
    """``pv``, ``wind``, ``bess`` or ``dg`` per DER generator, then the class of each of the
    network's own units (:attr:`VariantRunner.native_units`): ``generator``, ``pvsystem`` or
    ``storage``."""
    rated: NDArray[np.float64]
    """Apparent-power rating per DER generator (VA): an inverter's (PV, wind, storage), a DG's at
    availability 1, a network's own unit's OpenDSS ``kVA``."""
    n_pv: int
    """PV units: the first ``n_pv`` DER generators."""


def _empty_array() -> NDArray[np.float64]:
    return np.zeros(0)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class ScenarioDraws:
    """The scenario's drawn inputs: what was drawn and set on the engine."""

    profile_source: str = ""
    """The profile provider's name."""
    profile_time_s: int | None = None
    """The profile's time of day (s)."""
    der_penetration: float = 0.0
    """The realised share of customers with a PV unit."""
    source_v_pu: float = 0.0
    """The source's voltage set-point (pu)."""
    source_u2: float = 0.0
    """Negative-sequence ratio of the source's ideal voltage (:func:`scenario_e`)."""
    source_u2_angle_rad: float | None = None
    """Angle of its negative sequence relative to the positive one (rad); None when not drawn."""
    load_p_w: NDArray[np.float64] = field(default_factory=_empty_array)
    load_q_var: NDArray[np.float64] = field(default_factory=_empty_array)
    """Setpoints of the enabled loads ordered by name (``VariantRunner.load_elements``)."""
    pv_p_w: NDArray[np.float64] | None = None
    pv_q_var: NDArray[np.float64] | None = None
    wind_p_w: NDArray[np.float64] | None = None
    """Wind set-points (W), in ``runner.wind.units`` order; None without wind units."""
    wind_q_var: NDArray[np.float64] | None = None
    bess_p_w: NDArray[np.float64] | None = None
    """Storage set-points (W, discharging positive; q = 0), in ``runner.storage.units`` order."""
    dg_p_w: NDArray[np.float64] | None = None
    """DG set-points (W; q = 0), in ``runner.dg.units`` order."""
    inputs_drawn: bool = True
    """False on failure before the draws. A network without loads still draws its source."""
    pv_tripped: NDArray[np.bool_] | None = None
    """Per PV unit: tripped in the label (its ``pv_p_w``, ``pv_q_var`` are 0); None without
    ``pv.trip`` or when the scenario failed before its draws."""


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class PFResult:
    """How the scenario's power flow went."""

    pf_status: PFStatus = "error"
    state_id: str | None = None
    origin: Origin | None = None
    """How this scenario's controls reached its state (null with the state)."""
    n_off_setpoint: int = 0
    pf_iterations: int = 0
    residual_rel: float | None = None
    t_solve_s: float = 0.0
    message: str | None = None
    v: NDArray[np.complex128] | None = None
    """Node voltages (V) in the model's node order; only when converged at the setpoints."""
    t_extract_s: float = 0.0
    droop_iterations: int = 0
    """Damped volt-var/volt-watt steps the scenario took (0 without them; not stored)."""


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class OPFInputs:
    """The per-unit bounds and native outputs the OPF labeller reads."""

    pv_p_avail_w: NDArray[np.float64] | None = None
    pv_q_max_var: NDArray[np.float64] | None = None
    wind_p_avail_w: NDArray[np.float64] | None = None
    """Wind available powers (W), the OPF's bound of their ``p``."""
    wind_q_max_var: NDArray[np.float64] | None = None
    """Reactive bounds (var) at the drawn availability, before any control or curtailment."""
    dg_p_avail_w: NDArray[np.float64] | None = None
    """DG available capacities ``a · P^max`` (W), the OPF's bound of their ``p`` and ``q``."""
    native_p_w: NDArray[np.float64] | None = None
    """The network's own units (:attr:`VariantRunner.native_units`): OpenDSS's ``kW`` and
    ``kvar`` after the scenario's last solve, the setpoints the setpoint check holds them to (W,
    var; generation positive, a charging storage unit's ``kW`` negative); None without such
    units."""
    native_q_var: NDArray[np.float64] | None = None


_OUTCOME_GROUPS: dict[str, Any] = {
    "draws": ScenarioDraws,
    "pf": PFResult,
    "opf_inputs": OPFInputs,
}
"""The groups of :class:`ScenarioOutcome`, in their field order, with their classes."""

_OUTCOME_LEGACY: dict[str, str] = {
    name: group for group, cls in _OUTCOME_GROUPS.items() for name in cls.__dataclass_fields__
}
"""The flat field name of the old layout -> the group that holds it (the names are unchanged
inside the groups, so the map is name -> group)."""


def _build_outcome_group(cls: type[Any], sub: dict[str, Any], base: Any) -> Any:
    """The group ``cls``: ``base`` with the legacy overrides ``sub`` applied, or built from
    ``sub``."""
    if base is None:
        return cls(**sub)
    return replace(base, **sub) if sub else base


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ScenarioOutcome:
    """The outcome of one scenario: its identity, its draws, how the power flow went and the
    inputs the OPF labeller reads, grouped into cohesive frozen dataclasses.

    The constructor takes the identity fields and the three groups (keyword-only) and, for
    backward compatibility, the flat field names of the old layout as keywords — mapped into
    their group, which also keeps ``dataclasses.replace(o, <old name>=...)`` working. The old
    flat names remain readable as properties (the flat compat view below).
    """

    scenario_id: int
    network_id: str
    variant_id: str
    seed: int
    """Fingerprint of the scenario's seed sequence."""
    draws: ScenarioDraws
    """The scenario's drawn inputs."""
    pf: PFResult
    """How the power flow went."""
    opf_inputs: OPFInputs
    """The inputs the OPF labeller reads."""

    def __init__(
        self,
        scenario_id: int,
        network_id: str,
        variant_id: str,
        seed: int,
        *,
        draws: ScenarioDraws | None = None,
        pf: PFResult | None = None,
        opf_inputs: OPFInputs | None = None,
        **flat: Any,
    ) -> None:
        per_group: dict[str, dict[str, Any]] = {name: {} for name in _OUTCOME_GROUPS}
        for key in list(flat):
            group = _OUTCOME_LEGACY.get(key)
            if group is None:
                raise TypeError(f"unexpected keyword argument {key!r}")
            per_group[group][key] = flat.pop(key)
        object.__setattr__(self, "scenario_id", scenario_id)
        object.__setattr__(self, "network_id", network_id)
        object.__setattr__(self, "variant_id", variant_id)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(
            self, "draws", _build_outcome_group(ScenarioDraws, per_group["draws"], draws)
        )
        object.__setattr__(self, "pf", _build_outcome_group(PFResult, per_group["pf"], pf))
        object.__setattr__(
            self,
            "opf_inputs",
            _build_outcome_group(OPFInputs, per_group["opf_inputs"], opf_inputs),
        )

    # ------------------------------------------- flat compat view (the old field names)

    @property
    def profile_source(self) -> str:
        return self.draws.profile_source

    @property
    def profile_time_s(self) -> int | None:
        return self.draws.profile_time_s

    @property
    def der_penetration(self) -> float:
        return self.draws.der_penetration

    @property
    def source_v_pu(self) -> float:
        return self.draws.source_v_pu

    @property
    def source_u2(self) -> float:
        return self.draws.source_u2

    @property
    def source_u2_angle_rad(self) -> float | None:
        return self.draws.source_u2_angle_rad

    @property
    def load_p_w(self) -> NDArray[np.float64]:
        return self.draws.load_p_w

    @property
    def load_q_var(self) -> NDArray[np.float64]:
        return self.draws.load_q_var

    @property
    def pv_p_w(self) -> NDArray[np.float64] | None:
        return self.draws.pv_p_w

    @property
    def pv_q_var(self) -> NDArray[np.float64] | None:
        return self.draws.pv_q_var

    @property
    def wind_p_w(self) -> NDArray[np.float64] | None:
        return self.draws.wind_p_w

    @property
    def wind_q_var(self) -> NDArray[np.float64] | None:
        return self.draws.wind_q_var

    @property
    def bess_p_w(self) -> NDArray[np.float64] | None:
        return self.draws.bess_p_w

    @property
    def dg_p_w(self) -> NDArray[np.float64] | None:
        return self.draws.dg_p_w

    @property
    def inputs_drawn(self) -> bool:
        return self.draws.inputs_drawn

    @property
    def pv_tripped(self) -> NDArray[np.bool_] | None:
        return self.draws.pv_tripped

    @property
    def pf_status(self) -> PFStatus:
        return self.pf.pf_status

    @property
    def state_id(self) -> str | None:
        return self.pf.state_id

    @property
    def origin(self) -> Origin | None:
        return self.pf.origin

    @property
    def n_off_setpoint(self) -> int:
        return self.pf.n_off_setpoint

    @property
    def pf_iterations(self) -> int:
        return self.pf.pf_iterations

    @property
    def residual_rel(self) -> float | None:
        return self.pf.residual_rel

    @property
    def t_solve_s(self) -> float:
        return self.pf.t_solve_s

    @property
    def message(self) -> str | None:
        return self.pf.message

    @property
    def v(self) -> NDArray[np.complex128] | None:
        return self.pf.v

    @property
    def t_extract_s(self) -> float:
        return self.pf.t_extract_s

    @property
    def droop_iterations(self) -> int:
        return self.pf.droop_iterations

    @property
    def pv_p_avail_w(self) -> NDArray[np.float64] | None:
        return self.opf_inputs.pv_p_avail_w

    @property
    def pv_q_max_var(self) -> NDArray[np.float64] | None:
        return self.opf_inputs.pv_q_max_var

    @property
    def wind_p_avail_w(self) -> NDArray[np.float64] | None:
        return self.opf_inputs.wind_p_avail_w

    @property
    def wind_q_max_var(self) -> NDArray[np.float64] | None:
        return self.opf_inputs.wind_q_max_var

    @property
    def dg_p_avail_w(self) -> NDArray[np.float64] | None:
        return self.opf_inputs.dg_p_avail_w

    @property
    def native_p_w(self) -> NDArray[np.float64] | None:
        return self.opf_inputs.native_p_w

    @property
    def native_q_var(self) -> NDArray[np.float64] | None:
        return self.opf_inputs.native_q_var


class VariantRunner:
    """Runs the scenarios of one variant in one OpenDSS context."""

    def __init__(
        self,
        network: Network,
        variant: VariantResult,
        config: GenerationConfig,
        i: int,
        *,
        root: Path | None = None,
        prepared: LoadedNetwork | None = None,
    ) -> None:
        """``prepared``: the variant's compiled network (``generate_variant(keep_prepared=True)``),
        taken over with its context; None compiles it again."""
        if variant.perturbation is None:
            raise ValueError(f"{variant.variant_id} failed: no scenarios to run")
        if not isinstance(config.scenarios, SnapshotScenarios):
            raise ValueError(
                f"{variant.variant_id}: QSTS execution is not implemented yet (B13 A07-A10)"
            )
        self.config = config
        self.scenarios = config.scenarios
        """The snapshot scenarios (QSTS is refused above: execution is a later stage)."""
        self.i, self.k = i, variant.variant_idx
        self.net = network_key(network.id)
        """Key of the network's draws (the index ``i`` only numbers its scenario ids)."""
        self.variant_id = variant.variant_id
        self.network_id = network.id
        self.options = prepare_options(config)
        if prepared is None:
            prepared = load_network(
                network, self.options, root, variant_id=variant.variant_id, edits=variant.script
            )
        elif (prepared.model.variant_id, prepared.options) != (variant.variant_id, self.options):
            raise ValueError(f"{variant.variant_id}: the compiled network is another variant's")
        self.ctx, self.model = prepared.ctx, prepared.model
        self.customers = customers_of(prepared)
        """The customers: every enabled load, in name order."""
        self.load_elements = tuple(c.element for c in self.customers)
        """Their elements (``scenarios/loads`` rows, the OPF's loads)."""
        level = variant.perturbation.variant_scale
        self.loads = make_provider(config.loads, self.customers, network, root, level)
        units = pv_units(variant.perturbation, config.pv)
        self.pv = PVOutputs(units, config.pv, variant.perturbation.pv_latitude) if units else None
        wind_spec = config.wind
        wind = wind_units(variant.perturbation, wind_spec) if wind_spec is not None else ()
        self.wind = WindOutputs(wind, wind_spec) if wind and wind_spec else None
        storage, dg_spec = config.storage, config.dg
        bess = storage_units(variant.perturbation, storage) if storage is not None else ()
        self.storage = StorageSetpoints(bess, storage) if bess and storage else None
        dg = dg_units(variant.perturbation, dg_spec) if dg_spec is not None else ()
        self.dg = DGSetpoints(dg, dg_spec) if dg and dg_spec else None
        inverters = [u.generator for u in units] + [u.generator for u in wind]
        names = inverters + [u.generator for u in (*bess, *dg)]
        self.der_generators = tuple(names)
        """The DER generators: PV units, wind units, storage units, then DG (the rows of
        ``scenarios/der``)."""
        placed = {g.lower() for g in names}
        own = {
            cls: sorted(
                e.name
                for e in self.model.elements
                if e.element_class == cls and e.enabled and e.name.lower() not in placed
            )
            for cls in NATIVE_CLASSES
        }
        self.native_generators = tuple(own["generator"])
        """The network's own enabled generators (every enabled generator the variant did not
        place), in name order: never set here."""
        self.native_units = tuple(name for cls in NATIVE_CLASSES for name in own[cls])
        """The network's own units: its generators, then its enabled PV systems, then its
        enabled storage units, each in name order: never set here, stored after the DER
        generators."""
        api = self.ctx.api
        generators = api.Generators.AllNames()  # read once: the natives' and the DER's indices
        self._native_idx = engine_indices(generators, self.native_generators)
        """Their engine indices (1-based)."""
        native_rated = []
        for j in self._native_idx:
            api.Generators.Idx(j)
            native_rated.append(1e3 * float(api.Generators.kVARated()))
        self._native_at: list[tuple[str, NDArray[np.intp]]] = []
        """The OpenDSS class of the own PV systems and storage units and their places in its
        enabled elements' order (:meth:`DssContext.enabled_outputs`)."""
        for cls, engine_cls in (("pvsystem", "PVSystem"), ("storage", "Storage")):
            if own[cls]:
                place = {n.lower(): j for j, n in enumerate(self.ctx.enabled_names(engine_cls))}
                at = np.array([place[n.lower()] for n in own[cls]], dtype=np.intp)
                self._native_at.append((engine_cls, at))
                native_rated += (1e3 * self.ctx.enabled_floats(engine_cls, "kVA")[at]).tolist()
        index = {e.name: e.idx for e in self.model.elements}
        kinds = (("pv", units), ("wind", wind), ("bess", bess), ("dg", dg))
        self.layout = ChunkLayout(
            load_idx=np.array([index[e] for e in self.load_elements], dtype=np.int32),
            der_idx=np.array(
                [index[g] for g in (*self.der_generators, *self.native_units)], dtype=np.int32
            ),
            der_type=(
                *(kind for kind, placed in kinds for _ in placed),
                *(cls for cls in NATIVE_CLASSES for _ in own[cls]),
            ),
            rated=np.r_[
                [u.s_rated_va for u in units],
                [u.s_rated_va for u in wind],
                [u.s_rated_va for u in (*bess, *dg)],
                native_rated,
            ],
            n_pv=len(units),
        )
        n = len(self.customers)
        self.der_penetration = len(units) / n if n else 0.0
        thresholds = variant.perturbation.pv_trip
        self.trip = VoltageTrip(self.model, units, *thresholds) if thresholds and units else None
        """The PV units' protection (``pv.trip``); None without trip or without units."""
        self._trips = thresholds is not None
        self.control = (
            InverterControl(self.model, self.pv)
            if self.pv is not None and config.pv.voltage_control
            else None
        )
        """Volt-var and volt-watt of the PV units; None without either or without units."""
        self.controls = read_controls(self.ctx)
        """What the circuit's controls act on, read once."""
        self.initial_state = read_state(self.ctx, self.variant_id, "as_is", self.controls)
        self._settles = has_controls(self.ctx)
        """Without a control element the label solve is the power flow: no settling solves."""
        if not self._settles:
            self.ctx.command("Set ControlMode=OFF")
        self._load_idx = engine_indices(self.ctx.api.Loads.AllNames(), self.load_elements)
        self._der_idx = engine_indices(generators, self.der_generators)
        """Engine indices (1-based) of the customers' loads and the DER generators."""
        self._states: BoundedCache[str, ElectricalModel] = BoundedCache(MAX_CACHED_STATES)
        """The models at the last states met, whatever the unit (:meth:`state_model`)."""
        self._unit_states: dict[str, tuple[NetworkState, ElectricalModel]] = {}
        """The distinct states the scenarios of the current unit reached, by state id, with their
        model."""
        self._to_model = self.ctx.ynode_positions(n.opendss_node for n in self.model.nodes)
        self.ctx.api.Vsources.First()
        self._source = str(self.ctx.api.Vsources.Name())
        self.unbalance = (
            add_negative_sequence_source(self.ctx, self.model)
            if self.scenarios.source_unbalance.support()[1] > 0
            else None
        )
        """The source, when the circuit holds its negative-sequence current source."""

    def native_outputs(self) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        """The network's own units' ``kW`` and ``kvar`` as the engine holds them now (W, var;
        :attr:`native_units` order): after a scenario's last solve, or after
        :meth:`settle_no_der`, the OPF's fixed injections; None, None without such units."""
        if not self.native_units:
            return None, None
        api, p, q = self.ctx.api, [], []
        for j in self._native_idx:
            api.Generators.Idx(j)
            p.append(1e3 * float(api.Generators.kW()))
            q.append(1e3 * float(api.Generators.kvar()))
        for cls, at in self._native_at:
            s = 1e3 * self.ctx.enabled_outputs(cls)[at]
            p += s.real.tolist()
            q += s.imag.tolist()
        return np.array(p), np.array(q)

    @property
    def registry(self) -> dict[str, NetworkState]:
        """The distinct states of the current unit's scenarios, by state id."""
        return {sid: state for sid, (state, _) in self._unit_states.items()}

    def draw_frame(self, s: int) -> InputFrame:
        """The immutable input frame of scenario ``s``: every draw from the scenario's own
        streams, before anything is applied to the engine (B13 A06).

        Separated from application so the same frame can be applied to a live context and an
        isolated label context identically, and a solve retry reuses the exact same frame.
        """
        seed, net, k = self.config.settings.seed, self.net, self.k
        loads = self.loads.draw(seed, net, k, s)
        pv = self.pv.draw(seed, net, k, s, loads.time_s) if self.pv is not None else None
        rng = scenario_rng(seed, net, k, s, "source_voltage")
        v_src = float(self.scenarios.source_voltage_pu.sample(rng))
        u2, angle = 0.0, None
        if self.unbalance is not None:
            rng = scenario_rng(seed, net, k, s, "source_unbalance")
            u2 = float(self.scenarios.source_unbalance.sample(rng))
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
        bess = self.storage.draw(seed, net, k, s) if self.storage is not None else None
        dg, dg_avail = self.dg.draw(seed, net, k, s) if self.dg is not None else (None, None)
        wind = self.wind.draw(seed, net, k, s) if self.wind is not None else None
        return InputFrame(
            loads.p_w, loads.q_var, pv, loads.time_s, v_src, bess, dg, dg_avail, u2, angle, wind
        )

    def run(self, s: int) -> ScenarioOutcome:
        """Scenario ``s`` of the variant."""
        start = time.perf_counter()
        draws: InputFrame | None = None
        tripped: NDArray[np.bool_] | None = None
        try:
            draws = self.draw_frame(s)
            pv = draws.pv
            if self._trips:
                tripped = np.zeros(len(pv.p_w) if pv is not None else 0, dtype=bool)
            droop = None if self.control is None or pv is None else DroopLoop(self.control, pv)
            unsettled: str | None = None  # why the voltage controls did not settle
            steps = 0  # damped steps, over every trip pass
            # The discrete controls settle once, outside the droop contraction: re-settling
            # them inside every damped step would restart the taps and capacitors from the
            # initial state and break the smooth contraction across regulator deadbands.
            self.apply_frame(draws)
            state, status, note = self._controls(s, draws)
            if status is not None and not status.converged:
                return self._outcome(
                    s, draws, start, "not_converged", None, status.iterations,
                    note=note, tripped=tripped,
                )  # fmt: skip
            resettles = 0  # control re-settling passes after trip waves
            while True:  # one pass without trip or control; else until both hold
                status = self._solve()
                report = setpoint_report(self.ctx) if status.converged else None
                v: NDArray[np.complex128] | None = None  # of a converged solve at its setpoints
                if report is not None and report.passes():
                    v = self.ctx.ynode_voltages()[self._to_model]
                if v is None:  # a control or a trip acts on such solutions only
                    break
                if droop is not None:
                    assert draws.pv is not None
                    try:
                        moved = droop.step(v, draws.pv, tripped)
                    except DroopNotConverged as exc:
                        unsettled = str(exc)
                        break
                    if moved is not None:
                        draws, steps = replace(draws, pv=moved), steps + 1
                        self.apply_frame(draws)  # setpoints only: the controls stay settled
                        continue
                if self.trip is None:
                    break
                assert tripped is not None
                new = self.trip.beyond(v) & ~tripped
                if not new.any():
                    break
                tripped = tripped | new  # latched: tripped units stay out in every next pass
                draws = _without(draws, tripped)
                if droop is not None:  # the others settle again, from where they are
                    # carry the accumulated steps: the global cap holds over every trip wave
                    droop = DroopLoop(droop.control, droop.drawn, iterations=droop.iterations)
                self.apply_frame(draws)
                if self._settles and resettles < MAX_CONTROL_RESETTLE:
                    # a trip can move the voltages the controls react to: let them re-settle,
                    # at most MAX_CONTROL_RESETTLE times over the scenario
                    resettles += 1
                    state, status, note = self._controls(s, draws)
                    if status is not None and not status.converged:
                        return self._outcome(
                            s, draws, start, "not_converged", None, status.iterations,
                            note=note, tripped=tripped,
                        )  # fmt: skip
            solved = time.perf_counter()
            model = self._at_state(state)  # the state's Yprims, rebuilt by this solve
            extracted = time.perf_counter()
            if report is None or unsettled is not None:
                return self._outcome(
                    s, draws, start, "not_converged", state, status.iterations,
                    note=unsettled, tripped=tripped, droop=steps,
                )  # fmt: skip
            if v is None:
                return self._outcome(
                    s, draws, start, "off_setpoint", state, status.iterations,
                    n_off=len(report.off), tripped=tripped, droop=steps,
                )  # fmt: skip
            return self._outcome(
                s, draws, start, "converged", state, status.iterations,
                rel=self._residual(s, model, v), v=v,
                t_solve_s=solved - start, t_extract_s=extracted - solved, tripped=tripped,
                droop=steps,
            )  # fmt: skip
        except Exception as exc:  # recorded, never dropped
            return self._outcome(s, draws, start, "error", None, 0, error=exc, tripped=tripped)

    def settle_no_der(self, s: int, o: ScenarioOutcome) -> tuple[NetworkState, ElectricalModel]:
        """The state scenario ``s`` (outcome ``o``, whose draws it reuses) reaches with every PV,
        wind and DG unit at ``p = q = 0``, and the model at it: loads, storage set-points and the
        source as drawn, the network's own units as they are (never set, :meth:`native_outputs`
        reads them), the controls settled as :meth:`run` settles them, the initial state
        where they do not settle. The context is left solved at that state, controls frozen,
        holding those set-points, and the state is registered (:meth:`new_states`): the state of
        the OPF of a class-C scenario that reached none (``opf_meta.opf_state_id``)."""
        pv = wind = None
        if o.pv_p_avail_w is not None:
            zero = np.zeros_like(o.pv_p_avail_w)
            pv = PVDraw(o.pv_p_avail_w, zero, zero)
        if o.wind_p_avail_w is not None:
            zero = np.zeros_like(o.wind_p_avail_w)
            wind = WindDraw(o.wind_p_avail_w, zero, zero)
        dg = None if o.dg_p_w is None else np.zeros_like(o.dg_p_w)
        draws = InputFrame(
            o.load_p_w,
            o.load_q_var,
            pv,
            o.profile_time_s,
            o.source_v_pu,
            o.bess_p_w,
            dg,
            o.dg_p_avail_w,
            o.source_u2,
            o.source_u2_angle_rad,
            wind,
        )
        self.apply_frame(draws)
        state, status, _ = self._controls(s, draws)
        if status is not None and not status.converged:
            state = self.initial_state
            apply_state(self.ctx, state)
            self.apply_frame(draws)
        self._solve()  # the state's Yprims (model_at_state), converged or not
        return state, self._at_state(state)

    # ------------------------------------------------------------------ steps

    def apply_frame(self, draws: InputFrame) -> None:
        """Apply an input frame to the engine via :func:`set_setpoints` (B13 A06).

        The application responsibility, separated from the draw: the same frame applied to a
        live context and an isolated label context gives identical setpoints.
        """
        pv = draws.pv
        wind = draws.wind
        der_p, der_q = der_setpoints(
            pv.p_w if pv is not None else None,
            pv.q_var if pv is not None else None,
            draws.bess,
            draws.dg,
            wind.p_w if wind is not None else None,
            wind.q_var if wind is not None else None,
        )
        i_neg = None
        if self.unbalance is not None and draws.u2_angle is not None:
            i_neg = negative_sequence_current(self.unbalance, draws.v_src, draws.u2, draws.u2_angle)
        set_setpoints(
            self.ctx.api, self._load_idx, draws.p_w, draws.q_var, self._der_idx, der_p, der_q,
            self._source, draws.v_src, i_neg,
        )  # fmt: skip

    def _at_state(self, state: NetworkState) -> ElectricalModel:
        """The model at the current (frozen, solved) state, kept for the last states and, the
        first time the unit meets the state, for :meth:`new_states` (every route to a state gives
        the same content)."""
        sid = state.state_id
        model = self._states.get_or_set(sid, lambda: model_at_state(self.model, self.ctx))
        self._unit_states.setdefault(sid, (state, model))
        return model

    def state_model(self, state_id: str) -> ElectricalModel:
        """The model at a state met by a recent scenario (the last one's is always kept)."""
        return self._states[state_id]

    def begin_unit(self) -> None:
        """Start a work unit: :meth:`new_states` then reports every state the unit meets, also
        those met by earlier units of this runner (a unit's files do not depend on scheduling), and
        does not grow with the runner's history."""
        self._unit_states = {}

    def new_states(self) -> dict[str, tuple[NetworkState, ElectricalModel]]:
        """The states met since :meth:`begin_unit` (for the writer), with their model."""
        return dict(self._unit_states)

    def _residual(self, s: int, model: ElectricalModel, v: NDArray[np.complex128]) -> float | None:
        sid = scenario_id(self.i, self.k, s)
        if not check_this_scenario(sid, self.config.settings.residual_sample_rate):
            return None
        i_pc = injections(self.ctx, model)
        return residual(model, v, i_pc, tolerance=self.options.tolerance).rel

    def _controls(
        self, s: int, draws: InputFrame
    ) -> tuple[NetworkState, SolveStatus | None, str | None]:
        """The state the scenario's controls reach, the status of the last settling solve (None
        without one) and, when they did not settle, why (``pf_message``)."""
        controls, seed = self.scenarios.controls, self.config.settings.seed
        if not self._settles:
            origin: Origin = "as_is" if controls.mode == "as_is" else "static_settle"
            return replace(self.initial_state, origin=origin), None, None
        apply_state(self.ctx, self.initial_state)  # every scenario settles from the same state
        self.ctx.command("Set Mode=Snap")
        rng = scenario_rng(seed, self.net, self.k, s, "tap_jitter")
        args = (self.ctx, controls.mode, self.variant_id)
        jitter = _jitter_steps(controls)
        state, status = settle(*args, jitter_steps=jitter, rng=rng, controls=self.controls)
        if status is not None and not status.converged:
            with self._more_iterations():
                apply_state(self.ctx, self.initial_state)
                self.ctx.command("Set Mode=Snap")
                rng = scenario_rng(seed, self.net, self.k, s, "tap_jitter")
                state, status = settle(*args, jitter_steps=jitter, rng=rng, controls=self.controls)
        if status is not None and not status.converged:
            return self._ramp(s, draws)
        return state, status, None

    def _ramp(
        self, s: int, draws: InputFrame
    ) -> tuple[NetworkState, SolveStatus | None, str | None]:
        """Fallback when settling fails at the initial taps: OpenDSS moves the controls only after a
        converged solve, so a load the initial taps cannot carry never lets them move. The
        scenario's setpoints are raised from the initial state in :data:`RAMP_STEPS` equal steps
        with the controls active, the taps carried from step to step; then the controls settle
        as usual from the taps reached. Only the scenario's own draws enter: order-independent.
        A failure comes with its reason (the scenario's ``pf_message``)."""
        controls, seed, ctx = self.scenarios.controls, self.config.settings.seed, self.ctx
        apply_state(ctx, self.initial_state)
        ctx.command("Set Mode=Snap")
        ctx.command(f"Set ControlMode=STATIC MaxControlIter={MAX_CONTROL_ITER}")
        for step in range(1, RAMP_STEPS + 1):
            self.apply_frame(_scaled(draws, step / RAMP_STEPS))
            step_status = ctx.solve()
            if not step_status.converged:
                ctx.command("Set ControlMode=OFF")
                # restore the initial taps: the failed step left the engine's controls
                # desynchronized from self.initial_state
                apply_state(ctx, self.initial_state)
                self.apply_frame(draws)
                stopped = f"load ramp stopped at {step}/{RAMP_STEPS} of the setpoints"
                return (
                    self.initial_state,
                    step_status,
                    f"settling failed at the initial taps; {stopped}",
                )
        rng = scenario_rng(seed, self.net, self.k, s, "tap_jitter")
        args = (ctx, controls.mode, self.variant_id)
        jitter = _jitter_steps(controls)
        state, status = settle(*args, jitter_steps=jitter, rng=rng, controls=self.controls)
        failed = status is not None and not status.converged
        note = "settling failed at the initial taps; after the load ramp too" if failed else None
        ramped: Origin = (
            "static_settle+ramp+jitter"
            if state.origin == "static_settle+jitter"
            else "static_settle+ramp"
        )
        return replace(state, origin=ramped), status, note

    def _solve(self) -> SolveStatus:
        self.ctx.command("Set Mode=Snap")
        status = self.ctx.solve()
        if status.converged:
            return status
        with self._more_iterations():
            self.ctx.command("Set Mode=Snap")
            return self.ctx.solve()

    @contextmanager
    def _more_iterations(self) -> Iterator[None]:
        """``MaxIterations`` and ``MaxControlIter`` x :data:`RETRY_FACTOR` inside the block.
        Scaling ``MaxIterations`` alone on a ``MaxControlIter`` failure (OpenDSS error 485)
        guarantees the same deterministic failure: the control loop, not the circuit
        iteration, is what ran out."""
        base = self.options.max_iterations
        self.ctx.command(f"Set MaxIterations={base * RETRY_FACTOR}")
        self.ctx.command(f"Set MaxControlIter={MAX_CONTROL_ITER * RETRY_FACTOR}")
        try:
            yield
        finally:
            self.ctx.command(f"Set MaxIterations={base}")
            self.ctx.command(f"Set MaxControlIter={MAX_CONTROL_ITER}")

    def _outcome(
        self,
        s: int,
        draws: InputFrame | None,
        start: float,
        status: PFStatus,
        state: NetworkState | None,
        iterations: int,
        *,
        n_off: int = 0,
        rel: float | None = None,
        v: NDArray[np.complex128] | None = None,
        t_solve_s: float | None = None,
        t_extract_s: float = 0.0,
        error: Exception | None = None,
        note: str | None = None,
        tripped: NDArray[np.bool_] | None = None,
        droop: int = 0,
    ) -> ScenarioOutcome:
        message = note
        if error is not None:
            first = str(error).splitlines()[0] if str(error) else ""
            message = f"{type(error).__name__}: {first}"
        if status != "converged" and tripped is not None and tripped.any():
            after = f"after tripping {int(tripped.sum())} PV unit(s)"
            message = after if message is None else f"{message}; {after}"
        inputs_drawn = draws is not None
        if draws is None:  # failed before its draws: none recorded
            draws = _NO_FRAME
        pv, wind = draws.pv, draws.wind
        # Only a converged solve (at or off its setpoints) leaves meaningful native outputs;
        # on a failure the engine may hold mid-ramp values, and reading them can raise inside
        # this error path and lose the recorded failure.
        native_p = native_q = None
        if status in ("converged", "off_setpoint"):
            try:
                native_p, native_q = self.native_outputs()
            except Exception:
                native_p = native_q = None
        return ScenarioOutcome(
            scenario_id=scenario_id(self.i, self.k, s),
            network_id=self.network_id,
            variant_id=self.variant_id,
            seed=scenario_seed(self.config.settings.seed, self.net, self.k, s),
            draws=ScenarioDraws(
                profile_source=self.loads.name,
                profile_time_s=draws.time_s,
                der_penetration=self.der_penetration,
                source_v_pu=draws.v_src,
                source_u2=draws.u2,
                source_u2_angle_rad=draws.u2_angle,
                load_p_w=draws.p_w,
                load_q_var=draws.q_var,
                pv_p_w=None if pv is None else pv.p_w,
                pv_q_var=None if pv is None else pv.q_var,
                wind_p_w=None if wind is None else wind.p_w,
                wind_q_var=None if wind is None else wind.q_var,
                bess_p_w=draws.bess,
                dg_p_w=draws.dg,
                inputs_drawn=inputs_drawn,
                pv_tripped=None if tripped is None else tripped.copy(),
            ),
            pf=PFResult(
                pf_status=status,
                state_id=None if state is None else state.state_id,
                origin=None if state is None else state.origin,
                n_off_setpoint=n_off,
                pf_iterations=iterations,
                residual_rel=rel,
                t_solve_s=time.perf_counter() - start if t_solve_s is None else t_solve_s,
                message=message,
                v=v,
                t_extract_s=t_extract_s,
                droop_iterations=droop,
            ),
            opf_inputs=OPFInputs(
                pv_p_avail_w=None if pv is None else pv.p_avail_w,
                pv_q_max_var=None if pv is None else pv.q_max_var,
                wind_p_avail_w=None if wind is None else wind.p_avail_w,
                wind_q_max_var=None if wind is None else wind.q_max_var,
                dg_p_avail_w=draws.dg_avail,
                native_p_w=native_p,
                native_q_var=native_q,
            ),
        )


@dataclass(frozen=True, slots=True, eq=False)
class InputFrame:
    """The immutable per-step input frame of one scenario (B13 A06).

    Separates the **draw** responsibility (:meth:`VariantRunner.draw_frame`) from the
    **application** responsibility (:meth:`VariantRunner.apply_frame`, which calls
    :func:`set_setpoints`). The same frame can be applied identically to a live context and an
    isolated label context; a solve retry reuses the exact same frame, so a retry never sees
    different inputs. All arrays are in W and var, in the runner's customer and DER order.
    """

    p_w: NDArray[np.float64]
    """Load active set-points (W), in ``VariantRunner.load_elements`` order."""
    q_var: NDArray[np.float64]
    """Load reactive set-points (var), in ``VariantRunner.load_elements`` order."""
    pv: PVDraw | None
    """PV set-points and availability; None without PV units."""
    time_s: int | None
    """The profile time of day (s); None without a common profile time."""
    v_src: float
    """Source voltage magnitude (pu)."""
    bess: NDArray[np.float64] | None
    """Storage set-points (W, discharging positive); None without storage units."""
    dg: NDArray[np.float64] | None = None
    """DG set-points (W); None without DG units."""
    dg_avail: NDArray[np.float64] | None = None
    """DG available capacities (W), not ramped (as PV's available power)."""
    u2: float = 0.0
    """Negative-sequence ratio of the source."""
    u2_angle: float | None = None
    """Its angle (rad); None when not drawn."""
    wind: WindDraw | None = None
    """Wind set-points and availability; None without wind units."""


_NO_FRAME = InputFrame(np.zeros(0), np.zeros(0), None, None, 0.0, None)
"""The input frame of a scenario that failed before drawing (``scenario_meta`` only)."""


def _jitter_steps(controls: StaticSettleControls | AsIsControls) -> int:
    """The largest tap jitter of ``scenarios.controls``; 0 for ``as_is``, which keeps the taps."""
    return controls.tap_jitter_steps if isinstance(controls, StaticSettleControls) else 0


def _without(draws: InputFrame, tripped: NDArray[np.bool_]) -> InputFrame:
    """``draws`` with the tripped PV units at ``p = q = 0`` (available power kept)."""
    pv = draws.pv
    assert pv is not None
    p, q = np.where(tripped, 0.0, pv.p_w), np.where(tripped, 0.0, pv.q_var)
    return replace(draws, pv=replace(pv, p_w=p, q_var=q))


def _scaled(draws: InputFrame, factor: float) -> InputFrame:
    """``draws`` with every load, PV, wind, storage and DG setpoint times ``factor`` (source
    voltage and unbalance unchanged)."""
    pv, wind = draws.pv, draws.wind
    if pv is not None:
        pv = replace(pv, p_w=factor * pv.p_w, q_var=factor * pv.q_var)
    if wind is not None:
        wind = replace(wind, p_w=factor * wind.p_w, q_var=factor * wind.q_var)
    bess = None if draws.bess is None else factor * draws.bess
    dg = None if draws.dg is None else factor * draws.dg
    return replace(
        draws, p_w=factor * draws.p_w, q_var=factor * draws.q_var, pv=pv, bess=bess, dg=dg,
        wind=wind,
    )  # fmt: skip
