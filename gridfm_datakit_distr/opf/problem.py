"""The OPF problem of one network state: a nodal current-voltage NLP solved with Ipopt (CasADi).

Unknowns: the node voltages in rectangular coordinates, one current per branch of every load, unit
of the network's own (:func:`~gridfm_datakit_distr.opf.support.own_units`: its generators, PV
systems and storage units), PV unit, wind unit, storage unit and dispatchable generator (DG), the
active and reactive power of each PV unit, wind unit, storage unit and DG (the controls, in that
order), the source's current ``I_s`` into each of its nodes, and the current ``I_e`` through
each conductor of every closed switch, then, when the source's cost splits, its import and
export. A storage unit's active power is fixed at its set-point
by equal bounds. The network's own units are held at the power they deliver in the scenario's power
flow: each enters as a load of constant power drawing minus its output, never a ZIP load, and none
is a control. Constraints:

- Kirchhoff's current law at every node but an ideal ground
  (:func:`~gridfm_datakit_distr.opf.support.ideal_grounds`, voltage 0 in the NLP; the result sets
  it from its own row on ``Y_state``, ``OPFProblem._grounded_voltages``),
  ``Y_state V + C_e I_e = C_g I_g - C_l I_l + I_s``, ``I_s`` at the source nodes alone, linear,
  entered as one constant sparse matrix: ``Y_state`` is :meth:`ElectricalModel.ybus` (lines,
  switches, transformers at their taps, capacitors, reactors) without the series part of the
  closed switches, ``C_e`` places each ``I_e`` at its two ends;
- the source (:class:`Source`), an ideal voltage ``E`` behind its admittance ``Y_s``, in
  impedance form: ``E - V_s - Z_s I_s = 0``, ``Z_s = Y_s^-1``. Its coefficients are of order 1:
  ``Y_s`` itself, stiff, would turn a power-flow solution's rounding into residuals far above the
  solver's tolerance, and in the objective's gradient would set the objective's scale (below).
  In a zone tied to ground only through physical
  shunts (:func:`~gridfm_datakit_distr.model.ground.capacitive_zones`, IEEE 37 behind its
  delta-delta substation) one row is the zone's net current (:func:`_zone_rows`), so that its
  weakly held common-mode voltage meets the tolerance too;
- each closed switch (:func:`_closed_switches`) in impedance form,
  ``V_a - V_b - Z_e I_e = 0`` with ``Z_e = Y_e^-1``, ``Y_e`` its series admittance, as
  PowerModelsDistribution's IVR formulation writes a branch; its shunt part stays in ``Y_state``.
  A switch is a line of near-zero impedance (OpenDSS's default 1.4 milliohm, 1 microohm on
  IEEE 123): its admittance in a Kirchhoff row (5.8e7 per unit on IEEE 123) leaves a rounding
  floor of about 1e-8 there, and Ipopt, which scales such a row down to a largest gradient of
  100, accepts residuals in it that move the voltages beyond the verification's tolerance;
- each branch ``i, j`` of a device (:func:`~gridfm_datakit_distr.model.pairs.unit_branches`: wye or
  delta on one to three phases): ``(V_i - V_j) conj(I) = (P + jQ) / n_branches``, the load's
  constant power, the control's ``p + jq``, minus the output of a unit of the network's own; a ZIP
  load's (``Element.zip``) ``(P f_p(u) + jQ f_q(u)) / n_branches`` with ``f(u) = z u^2 + i u + p``
  at ``u = |V_i - V_j| / V_0``, its share ``(P + jQ) / n_branches`` a parameter;
- PV and wind units (inverters): ``0 <= p <= p_avail``, ``p^2 + q^2 <= s_rated^2``,
  ``|q| <= q_max`` (the unit's reactive limit);
- DG: ``0 <= p <= p_max``, ``|q| <= q_max`` and ``p^2 + q^2 <= s^2``; ``p_max`` is the
  scenario's available capacity ``a · P^max`` (0: out of service, fixed at zero as a PV unit at
  night), ``s`` its capability circle at that availability;
- storage units: ``p`` at the set-point (equal bounds), ``|q| <= q_max``, a box within the
  inverter's circle at that ``p`` (0: the reactive power fixed at zero);
- ``v_min <= |V_p - V_n| <= v_max`` at every phase node of every bus (``|V_p|`` where the bus
  has no neutral node; in a zone without a ground reference, the bus's phase-to-phase voltages
  instead), and on every phase-to-phase branch of a load or DER unit (delta, open delta,
  split-phase), per unit of the pair's nominal voltage
  (:func:`~gridfm_datakit_distr.model.pairs.voltage_bound_pairs`);
- with a neutral-to-earth cap ``v_nev`` (V), ``|V_n| <= v_nev`` at every explicit neutral node
  but an ideal ground and a node grounded by convention
  (:func:`~gridfm_datakit_distr.opf.support.nev_nodes`): its row's lower bound is minus
  infinity, not 0, so that the constraint is inactive at ``V_n = 0``, where its gradient
  vanishes;
- on every transformer with a rating, in ``trafo_thermal_mode``
  (:func:`~gridfm_datakit_distr.opf.support.transformer_loading`): ``|I_coil| <= I_rated`` on
  every coil of every winding and ``|I| <= √3 I_rated`` on every terminal of a delta winding
  (``current``, linear rows in the current block below), ``n |V_coil| |I_coil| <= rating`` on
  every coil alone, ``n`` the phases of the winding (``power``: a delta terminal has no share of
  the rating), or both; the currents ``I = T V`` of
  :func:`~gridfm_datakit_distr.opf.support.thermal_rows`. ``|S|`` into a winding is only a lower
  bound of the loading, phases cancel;
- ``|I_k| <= rating_a`` on every conductor, phases and neutral, at both ends of every line and
  switch with a declared ampacity (:func:`~gridfm_datakit_distr.opf.support.rated_lines`),
  ``I = Y_prim V`` (:func:`_line_current_matrix`); through a closed switch ``±I_e`` plus its
  shunt's current.

Objective: ``sum_k (c2_k p_k^2 + c1_k p_k) + sum_j cq_j q_j^2`` over the source and the controls
(:class:`Costs`), ``p_k`` the active power element ``k`` delivers, ``q_j`` the reactive power of
control ``j``. The source's term is convex piecewise
(:func:`~gridfm_datakit_distr.opf.support.source_cost`): ``c2 p^2 + c1 p`` on import ``p >= 0``,
``c2_export p^2 + c1_export p`` on export, ``0 <= c1_export <= c1``. Unless it is ``c1 p`` on
both sides, ``p`` splits into import and export, ``p = p_imp - p_exp``, both nonnegative, with
the cost ``c2 p_imp^2 + c1 p_imp - c1_export p_exp + c2_export p_exp^2`` (two variables after the
switch currents and one equality row): its derivative along ``(d, d)``,
``2 c2 p_imp + c1 - c1_export + 2 c2_export p_exp``, is positive wherever both are, so an optimum
has one of them at 0. The source's ``p`` is read at its terminal, ``Re(V_s^H I_s)``
(``source_power_at="terminal"``), or at its ideal voltages behind its impedance, ``Re(E^H I_s)``
(``"ideal"``, PowerModelsDistribution's reference generator, larger by the source impedance's
loss), ``I_s`` the source's current variable: the objective's gradient holds voltages and
currents, no admittance. Ipopt scales the objective by ``min(1, 100 / max|grad f(x0)|)``; written
as ``Y_s (E - V_s)``, or from the network's side of the source rows, the stiff source's or the
source bus's admittance (EDP industrial: 1.46e5 per unit) entered that gradient and shrank the
objective until Ipopt stalled short of its tolerance. With
``zip_objective="loss_aware"`` the objective also has minus the source's ``c1`` times the ZIP
loads' deviation from their set-points, ``sum_branches (P_0 / n) (z_p u^2 + i_p u + p_p - 1)``:
the power a lower voltage sheds counts as no saving. The model is built once per network state;
the source voltage and the costs are CasADi parameters, the loads (a ZIP load's: parameters too),
PV limits and ratings enter as the bounds of the call, so each scenario is one Ipopt solve from a
flat start.
``E`` is the scenario's (:func:`~gridfm_datakit_distr.model.source.scenario_e`):
``v_pu e + w n``, ``e`` the ideal voltages at 1 pu, ``n`` their negative sequence and
``w = v_pu u2 exp(j angle)``, so its parameters are ``v_pu`` and the real and imaginary parts of
``w`` (exact zeros for a balanced source, which then gives the problem it gave before the
negative sequence existed). The NLP is
scaled to per unit on each node's base voltage and a power base (:func:`power_base`); inputs and
results are SI.

Requires the ``opf`` extra (CasADi).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import casadi as ca
import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, zip_power
from gridfm_datakit_distr.model.ground import capacitive_zones
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.model.source import Source, SourcePowerAt, negative_sequence
from gridfm_datakit_distr.model.topology import is_open
from gridfm_datakit_distr.opf.support import (
    SOLVED,
    ThermalRows,
    TrafoThermalMode,
    ZIPObjective,
    build_bounds,
    enabled_by_name,
    export_split,
    generator_units,
    ideal_grounds,
    live_source,
    own_units,
    rated_lines,
    rated_transformers,
    thermal_rows,
    unsupported_reason,
)

S_BASE_VA = 1e3
"""Default and smallest power base of the NLP's scaling (VA): :func:`power_base`."""
IPOPT_OPTIONS: dict[str, Any] = {"tol": 1e-9, "max_iter": 3000, "bound_relax_factor": 0.0}
"""With ``max_wall_time`` from :class:`OPFProblem` (a limit hit ends as
``Maximum_WallTime_Exceeded``). Bounds are not relaxed: Ipopt's default relaxes each by 1e-8 of
``max(1, |bound|)``, a relative ``1e-8 (s_base / S)^2`` on an inverter circle in units of the
power base (5.6e-4 on ``|S|`` for 30 kVA under 10 MVA). Writing the circle per unit of the rating
instead cost EDP rural 11 of its 139 solved labels; unrelaxed, 153 of 200 solve (job 130114)."""

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class Costs:
    """Coefficients of ``c2 p^2 + c1 p`` per controllable element: the source, then the PV units
    in :attr:`OPFProblem.pv_names` order, the wind units in :attr:`OPFProblem.wind_names` order,
    the storage units in :attr:`OPFProblem.bess_names` order, then the DG in
    :attr:`OPFProblem.dg_names` order; ``p`` in W, ``c1`` per W, ``c2`` per W^2. ``cq``: the
    coefficient of ``q^2`` (per var^2) of each control, without the source; None: none. The
    source's ``c1`` and ``c2`` price its import; ``source_c1_export`` (None: its ``c1``) and
    ``source_c2_export`` its export, ``0 <= source_c1_export <= c1``, ``source_c2_export >= 0``,
    the source's ``c2 >= 0`` (:func:`~gridfm_datakit_distr.opf.support.source_cost`)."""

    c1: FloatArray
    c2: FloatArray
    cq: FloatArray | None = None
    source_c1_export: float | None = None
    source_c2_export: float = 0.0

    def __post_init__(self) -> None:
        if not float(self.c2[0]) >= 0.0:  # a concave import cost: the two-piece cost not convex
            raise ValueError(f"source c2 {self.c2[0]} is negative")
        c1e = self.source_c1_export
        if c1e is not None and not 0.0 <= c1e <= float(self.c1[0]):
            raise ValueError(f"source_c1_export {c1e} outside [0, source c1 {self.c1[0]}]")
        if not self.source_c2_export >= 0.0:
            raise ValueError(f"source_c2_export {self.source_c2_export} is negative")

    @property
    def c1_export(self) -> float:
        """The source's ``c1`` of export."""
        c1e = self.source_c1_export
        return float(self.c1[0]) if c1e is None else float(c1e)

    @property
    def export_split(self) -> bool:
        """Whether the source's cost needs import and export apart: anything but ``c1 p``
        (:func:`~gridfm_datakit_distr.opf.support.export_split`)."""
        return export_split(float(self.c1[0]), float(self.c2[0]), self.c1_export,
                            self.source_c2_export)  # fmt: skip


DG_C1 = 0.1
"""``c1`` of a DG in the preset ``economic``: a tenth of the source's, as Geth, Claeys and
Deconinck (PSCC 2022, DG case study: "ten times smaller than the generation cost of the reference
bus generator")."""


def economic(n_pv: int, n_dg: int = 0, n_bess: int = 0) -> Costs:
    """Preset ``economic`` without its tie-break: source ``c1 = 1``, DG ``c1 = DG_C1``,
    everything else 0 (``n_pv``: the PV and wind units, both free; ``n_bess``: the storage units,
    between them and the DG). Without DG the objective is the power the source delivers (W): the
    minimum import. Export counts as negative import: with DG the optimum can export."""
    c1 = np.r_[1.0, np.zeros(n_pv + n_bess), np.full(n_dg, DG_C1)]
    return Costs(c1=c1, c2=np.zeros(1 + n_pv + n_bess + n_dg))


@dataclass(frozen=True, slots=True, eq=False)
class OPFResult:
    """One solve, whatever its outcome."""

    status: str
    """Ipopt's return status as returned; only :data:`SOLVED` counts as solved."""
    objective: float
    """The objective at the returned point (cost units; W with :func:`economic`), the source's
    term the cost of :attr:`source_p_w` (:func:`~gridfm_datakit_distr.opf.support.source_cost`):
    with the source's power split, not Ipopt's ``f``, which also counts the barrier's leftover
    of the inactive import or export (about ``(c1 - c1_export) · 1e-7`` W)."""
    iterations: int
    t_solve_s: float
    v: NDArray[np.complex128]
    """Node voltages to ground (V), in the model's node order."""
    pv_p_w: FloatArray
    """Active power each PV unit injects (W), in :attr:`OPFProblem.pv_names` order."""
    pv_q_var: FloatArray
    """Reactive power each PV unit injects (var)."""
    source_p_w: float
    """Active power the source delivers at the returned point (W), at its terminal or at its
    ideal voltages (:attr:`OPFProblem.source_power_at`): the ``p`` of the source's cost."""
    dg_p_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Active power each DG injects (W), in :attr:`OPFProblem.dg_names` order."""
    dg_q_var: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Reactive power each DG injects (var)."""
    pv_s_rated_va: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The PV units' inverter ratings the solve bounded ``|p + jq|`` by (VA)."""
    wind_p_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Active power each wind unit injects (W), in :attr:`OPFProblem.wind_names` order."""
    wind_q_var: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Reactive power each wind unit injects (var)."""
    wind_s_rated_va: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The wind units' inverter ratings (VA)."""
    dg_s_rated_va: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The DG's capability circles the solve bounded ``|p + jq|`` by (VA)."""
    dg_q_max_var: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The DG's reactive limits (var): ``|q| <= q_max``."""
    bess_p_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Active power each storage unit injects (W, its set-point), in :attr:`OPFProblem.bess_names`
    order."""
    bess_q_var: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Reactive power each storage unit injects (var)."""
    bess_q_max_var: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The storage units' reactive limits (var)."""
    pv_p_avail_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The PV units' available powers (W): the bound of their ``p``."""
    pv_q_max_var: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The PV units' reactive limits (var): ``|q| <= q_max``."""
    wind_p_avail_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The wind units' available powers (W): the bound of their ``p``."""
    wind_q_max_var: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The wind units' reactive limits (var): ``|q| <= q_max``."""
    dg_p_max_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The DG's available capacities (W): the bound of their ``p``."""
    bess_p_set_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The storage units' active-power set-points (W): their fixed ``p``."""
    bess_s_rated_va: FloatArray = field(default_factory=lambda: np.zeros(0))
    """The storage units' inverter ratings (VA)."""

    @property
    def solved(self) -> bool:
        return self.status == SOLVED


class OPFProblem:
    """The NLP of one network state, built once; each scenario is one :meth:`solve`."""

    def __init__(
        self,
        model: ElectricalModel,
        source: Source,
        vmin_pu: float,
        vmax_pu: float,
        time_limit_s: float = 300.0,
        s_base_va: float = S_BASE_VA,
        v_nev_max_v: float | None = None,
        *,
        zip_objective: ZIPObjective = "import_cost",
        source_power_at: SourcePowerAt = "terminal",
        trafo_thermal_mode: TrafoThermalMode = "current",
        export_split: bool = False,
        fixed_der: Sequence[str] | None = None,
    ) -> None:
        """``vmin_pu``, ``vmax_pu``: bounds of the phase-to-neutral voltage magnitudes, per unit
        of each phase node's nominal line-to-neutral voltage, and of the phase-to-phase ones in a
        zone without a ground reference and across a delta or phase-to-phase unit
        (:func:`~gridfm_datakit_distr.opf.support.vpn_bounds`);
        ``time_limit_s``: wall-clock limit of one solve (s); ``s_base_va``: power base of the NLP's
        scaling (:func:`power_base`), with no effect on the problem itself; ``v_nev_max_v``: the
        cap (V) on each neutral's voltage to earth, None for none; ``zip_objective`` and
        ``source_power_at``: the objective; ``trafo_thermal_mode``: the transformers' thermal
        rows; ``export_split``: the source's power apart into import and export, for costs
        whose :attr:`Costs.export_split` is true, the only ones :meth:`solve` takes then
        (module docstring); ``fixed_der``: the network's own generators, PV systems and storage
        units by name, held at the powers :meth:`solve` is given (None:
        :func:`~gridfm_datakit_distr.opf.support.own_units`, by the naming convention). Their
        OpenDSS ``model=1`` is the caller's to check
        (:func:`~gridfm_datakit_distr.opf.support.unsupported_reason`)."""
        reason = unsupported_reason(model)
        if reason is not None:
            raise ValueError(f"{model.variant_id} is outside the OPF's scope: {reason}")
        fixed = own_units(model) if fixed_der is None else _own_units(model, fixed_der)
        self.bounds = build_bounds(model, vmin_pu, vmax_pu, s_base_va, v_nev_max_v,
                                   trafo_thermal_mode, {e.name for e in fixed})  # fmt: skip
        """The bounds the verification of a dispatch and the labels read."""
        self.zip_objective = zip_objective
        self.source_power_at = source_power_at
        self.export_split = export_split
        pv_share = self._set_devices(model, fixed)
        self._set_switches(model)
        n, vb = self._n, self._vb
        cl, cg = _incidence(n, self._lb, vb), _incidence(n, self._gb, vb)
        scaled = self._scaled_source(model, source)
        scale = sp.diags(vb)
        y_state = _shunts_only(model, self._switches).ybus()  # the closed switches: rows of I_e
        y_net = (scale @ sp.csr_matrix(y_state) @ scale / self.s_base_va).tocsr()
        thermal = [(e, thermal_rows(e)) for e in rated_transformers(model)]
        power = thermal if trafo_thermal_mode in ("power", "both") else []
        self._source = scaled
        x, par, f, h = self._device_rows(scaled, cl, cg, pv_share, power)
        a_kcl, b_kcl = self._kcl(model, scaled, cl, cg, y_net)
        if export_split:  # p_imp, p_exp: no KCL coefficient
            a_kcl = sp.hstack([a_kcl, sp.csr_matrix((a_kcl.shape[0], 2))], format="csr")
        first = np.cumsum([0] + [e.n_conductors for e in self._switches])[:-1]
        series = {e.name: int(o) for e, o in zip(self._switches, first, strict=True)}
        ne = self._ne
        m_rated = _line_current_matrix(rated_lines(model), vb, n, series, self.s_base_va, ne)
        if trafo_thermal_mode != "power":  # no I_e column: a transformer is never a switch
            current = _trafo_current_matrix(thermal, vb, n)
            no_e = sp.csc_matrix((current.shape[0], ne), dtype=np.complex128)
            m_rated = sp.vstack([sp.hstack([current, no_e]), m_rated], format="csc")
        self._solver = self._nlp(x, par, f, h, a_kcl, b_kcl, m_rated, time_limit_s)
        g = self._grounded
        if g.size:  # an ideal ground's KCL row on the full Y_state (switches included), per unit
            # shortcut: a source node at an ideal ground keeps no Y_s coupling here, as in the
            # NLP, and only the ground's rows are solved, so a closed switch at an ideal ground
            # leaves its other end off by Y_sw dV, about (Y_sw / Y_gg) of the ground current
            # (none in the catalog); solve those nodes too if a network has either
            y_full = (scale @ sp.csr_matrix(model.ybus()) @ scale / self.s_base_va).tocsr()
            self._ground_rows = (y_full[g], cl[g], cg[g])
        base_p = vb[self.pairs[:, 0]]
        # a lower bound of 0 (a capped neutral) is none: active at V = 0, where the gradient is 0
        lo = np.where(self.vpn_lo_v > 0, (self.vpn_lo_v / base_p) ** 2, -np.inf)
        self._vpn2 = (lo, (self.vpn_hi_v / base_p) ** 2)

    @property
    def pv_names(self) -> tuple[str, ...]:
        """PV generators by name: the order of the variant's PV units."""
        return self.bounds.pv_names

    @property
    def wind_names(self) -> tuple[str, ...]:
        """Wind generators by name, the controls after the PV units: the order of the variant's
        wind units."""
        return self.bounds.wind_names

    @property
    def dg_names(self) -> tuple[str, ...]:
        """Dispatchable generators by name, the last controls: the order of the network's DG."""
        return self.bounds.dg_names

    @property
    def bess_names(self) -> tuple[str, ...]:
        """Storage generators by name, the controls after the wind units: the order of the
        variant's units."""
        return self.bounds.bess_names

    @property
    def pairs(self) -> NDArray[np.int64]:
        """Phase and neutral node (or second phase) of every bounded voltage."""
        return self.bounds.pairs

    @property
    def vpn_lo_v(self) -> FloatArray:
        """Lower bound of each pair's voltage magnitude (V)."""
        return self.bounds.vpn_lo_v

    @property
    def vpn_hi_v(self) -> FloatArray:
        """Upper bound of each pair's voltage magnitude (V)."""
        return self.bounds.vpn_hi_v

    @property
    def conventional(self) -> list[NDArray[np.int64]]:
        """Zones whose voltage to ground is a numerical convention: only differences count."""
        return self.bounds.conventional

    @property
    def transformer_names(self) -> tuple[str, ...]:
        """Transformers whose coil loading is bounded by their ratings."""
        return self.bounds.transformer_names

    @property
    def trafo_thermal_mode(self) -> TrafoThermalMode:
        """What holds a rated transformer to its ratings (module docstring)."""
        return self.bounds.trafo_thermal_mode

    @property
    def line_names(self) -> tuple[str, ...]:
        """Lines and switches whose conductor currents are bounded by their ampacity."""
        return self.bounds.line_names

    @property
    def s_base_va(self) -> float:
        """Power base of the NLP's scaling (VA)."""
        return self.bounds.s_base_va

    def _set_devices(self, model: ElectricalModel, fixed: list[Element]) -> sp.csr_matrix:
        """The loads, then the network's own units ``fixed``, and the controls (PV units, wind
        units, storage units, then DG) with their branches, the node bases and the ideal grounds;
        returns the controls' ``(branches, controls)`` shares (:func:`_shares`)."""
        pvs, winds, bess, dgs = generator_units(model, {e.name for e in fixed})
        loads = enabled_by_name(model, "load")
        self.load_names = tuple(e.name for e in loads)
        """Load elements by name: the order of the scenario's customers."""
        self.fixed_names = tuple(e.name for e in fixed)
        """The network's own generators, PV systems and storage units, held at fixed powers:
        constant-power loads after the loads, drawing minus their output."""
        self._n_loads = len(loads)
        loads = loads + fixed
        self._vb = model.base_v()
        self._n_pv = len(pvs)
        self._n_inv = len(pvs) + len(winds)
        """The PV and wind units, the first controls."""
        self._n_bess = len(bess)
        controls = pvs + winds + bess + dgs
        n_ctl = len(controls)
        self._circle = np.r_[np.arange(self._n_inv), np.arange(self._n_inv + len(bess), n_ctl)]
        """The controls bounded by a circle row: all but the storage units, whose box lies
        within theirs."""
        n, nl, ng = model.n_nodes, len(loads), len(controls)  # nl: the loads and own units
        lb, gb = _branches(model, loads), _branches(model, controls)
        self._lb, self._gb = lb, gb
        self._n, self._nl, self._ng = n, nl, ng
        self._nlb, self._ngb = len(lb), len(gb)
        self._load_share = _shares(lb, nl)  # (branches, loads): 1 / n_branches
        # Per unit on each node's own base voltage and s_base: Y_pu = D Y D / s_base, D the
        # diagonal of the bases; a device's current is per unit of its first node's base. Only a
        # load has a ZIP (Element.zip): an own unit's branches draw constant power.
        zips = [(k, loads[j].zip) for k, (_, _, j) in enumerate(lb.tolist()) if loads[j].zip]
        self._zip = np.array([k for k, _ in zips], dtype=np.int64)
        """The load branches of ZIP loads (none: the NLP of constant powers alone)."""
        a = lb[self._zip, 0]
        self._zip_scale = self._vb[a] / np.array([z.v_rated_v for _, z in zips], dtype=np.float64)
        """``u`` per unit of the branch's per-unit voltage: its first node's base over ``V_0``."""
        self._zip_w = np.array([z.weights for _, z in zips], dtype=np.float64).reshape(-1, 6)
        self._grounded = ideal_grounds(model)
        return _shares(gb, ng)

    def _set_switches(self, model: ElectricalModel) -> None:
        """The closed switches in impedance form (:func:`_closed_switches`): the two nodes of each
        of their conductors, ``C_e`` placing each current ``I_e`` (per unit of its first node's
        base) at them, and the series admittances ``Y_e`` and impedances ``Z_e = Y_e^-1`` per
        unit, block diagonal."""
        self._switches = _closed_switches(model)
        vb, ends, y_e = self._vb, [], []
        for e in self._switches:
            assert e.yprim is not None  # pd_elements checked it
            m = e.n_conductors
            a, b = (np.array(t, dtype=np.int64) for t in e.terminals)
            ends.append(np.c_[a, b])
            y_e.append(-vb[a][:, None] * e.yprim[:m, m:] * vb[a][None, :] / self.s_base_va)
        self._ends = np.concatenate(ends) if ends else np.zeros((0, 2), dtype=np.int64)
        self._ne = len(self._ends)
        self._c_e = _incidence(model.n_nodes, self._ends, vb)
        self._y_e, self._z_e = (  # sparse-matrix blocks: dense ones return a sparse array
            sp.block_diag([sp.coo_matrix(b) for b in blocks], format="csr", dtype=np.complex128)
            if blocks
            else sp.csr_matrix(np.zeros((0, 0), dtype=np.complex128))
            for blocks in (y_e, [np.linalg.inv(y) for y in y_e])
        )

    def _scaled_source(self, model: ElectricalModel, source: Source) -> _ScaledSource:
        """The source the NLP sees (:func:`live_source`) per unit, and the flat start."""
        vb = self._vb
        source = live_source(model, source)
        src = source.nodes
        e = source.e_v / vb[src]  # pu at 1 pu
        three_phase = source.e_v.shape == (3,)
        en = negative_sequence(source.e_v) / vb[src] if three_phase else np.zeros_like(e)
        self._three_phase = three_phase
        ys = vb[src][:, None] * source.y_s * vb[src][None, :] / self.s_base_va
        self._e_node = _flat_start(model, source, e)
        return _ScaledSource(src, ys, e, en)

    def _device_rows(
        self,
        s: _ScaledSource,
        cl: sp.csc_matrix,
        cg: sp.csc_matrix,
        pv_share: sp.csr_matrix,
        rated: Sequence[tuple[Element, ThermalRows]],
    ) -> tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
        """The NLP's variables ``x`` and parameters in SX, its objective and its device rows
        (branch powers, voltage magnitudes, inverter circles, the power rows of the ``rated``
        transformers); also the source's active power as a function of both."""
        n, nlb, ngb, ng, vb = self._n, self._nlb, self._ngb, self._ng, self._vb
        d = _incidence(n, self.pairs, vb).T  # (V_p - V_n) / base_p per pair
        # Device rows, bounds and objective in SX; KCL and the line currents as sparse constants
        # in MX: through SX AD the KCL Jacobian costs one colour per nonzero of the densest row
        # (hub buses), and the line rows in SX build slower (IEEE 8500: 16.1 s, in MX 11.8 s).
        # the source's current, the switch currents, then the source's import and export
        k = s.nodes.size
        nx = 2 * n + 2 * nlb + 2 * ngb + 2 * ng + 2 * k + 2 * self._ne + 2 * self.export_split
        nz = self._zip.size
        x = ca.SX.sym("x", nx)
        par = ca.SX.sym("p", 3 + 2 * (1 + ng) + ng + 2 * nz + 2)
        vr, vi = x[:n], x[n : 2 * n]
        o = 2 * n
        lr, li = x[o : o + nlb], x[o + nlb : o + 2 * nlb]
        o += 2 * nlb
        gr, gi = x[o : o + ngb], x[o + ngb : o + 2 * ngb]
        o += 2 * ngb
        gp, gq = x[o : o + ng], x[o + ng : o + 2 * ng]
        o += 2 * ng
        self._o_s = o
        isr, isi = x[o : o + k], x[o + k : o + 2 * k]  # I_s
        ulr, uli = ca.mtimes(_dm(cl.T), vr), ca.mtimes(_dm(cl.T), vi)
        ugr, ugi = ca.mtimes(_dm(cg.T), vr), ca.mtimes(_dm(cg.T), vi)
        dvr, dvi = ca.mtimes(_dm(d), vr), ca.mtimes(_dm(d), vi)
        share = _dm(pv_share)
        e, en, src = s.e, s.en, s.nodes
        v_pu, wr, wi = par[0], par[1], par[2]
        er = v_pu * ca.DM(e.real) + wr * ca.DM(en.real) - wi * ca.DM(en.imag)
        ei = v_pu * ca.DM(e.imag) + wr * ca.DM(en.imag) + wi * ca.DM(en.real)
        ks = src.tolist()
        # Re(V_s^H I_s) at the terminal, or Re(E^H I_s), larger by I_s^H R_s I_s
        terminal = self.source_power_at == "terminal"
        vsr, vsi = (vr[ks], vi[ks]) if terminal else (er, ei)
        p_src = ca.dot(vsr, isr) + ca.dot(vsi, isi)
        c1, c2 = par[3 : 4 + ng], par[4 + ng : 5 + 2 * ng]
        cq = par[5 + 2 * ng : 5 + 3 * ng]
        split = []
        if self.export_split:  # p_src = p_imp - p_exp, both >= 0
            p_imp, p_exp = x[nx - 2], x[nx - 1]
            c1e, c2e = par[-2], par[-1]
            f = c2[0] * p_imp**2 + c1[0] * p_imp - c1e * p_exp + c2e * p_exp**2
            c1g, c2g = par[4 : 4 + ng], par[5 + ng : 5 + 2 * ng]  # c1[1:] is 1x0 when ng = 0
            f += ca.dot(c1g, gp) + ca.dot(c2g, gp**2) + ca.dot(cq, gq**2)
            split = [p_imp - p_exp - p_src]
        else:
            p_k = ca.vertcat(p_src, gp)
            f = ca.dot(c1, p_k) + ca.dot(c2, p_k**2) + ca.dot(cq, gq**2)
        phases = [_power_loadings2(e, rows, vb, vr, vi) for e, rows in rated]
        p_l, q_l = ulr * lr + uli * li, uli * lr - ulr * li  # load branch P, Q
        if nz:  # minus a ZIP branch's f_p(u) P_0, f_q(u) Q_0: rows of 0 (parameters P_0, Q_0)
            k = self._zip.tolist()
            u2 = (ulr[k] ** 2 + uli[k] ** 2) * ca.DM(self._zip_scale**2)
            u = ca.sqrt(u2)
            w = [ca.DM(col) for col in self._zip_w.T]
            o = 5 + 3 * ng
            fp = w[0] * u2 + w[1] * u + w[2]
            p_l[k] = p_l[k] - par[o : o + nz] * fp
            q_l[k] = q_l[k] - par[o + nz : o + 2 * nz] * (w[3] * u2 + w[4] * u + w[5])
            if self.zip_objective == "loss_aware":  # minus c1 times the loads' deviation
                f -= c1[0] * ca.dot(par[o : o + nz], fp - 1)
        h = ca.vertcat(
            p_l, q_l,  # load branch P, Q
            ugr * gr + ugi * gi - ca.mtimes(share, gp),  # PV branch p
            ugi * gr - ugr * gi - ca.mtimes(share, gq),  # PV branch q
            dvr**2 + dvi**2,  # |V_p - V_n|^2, then a capped neutral's |V_n|^2
            gp[self._circle.tolist()] ** 2 + gq[self._circle.tolist()] ** 2,  # circles
            *phases,  # (n |V_coil| |I_coil| / rating)^2
            *split,  # p_imp - p_exp - p_src = 0
        )  # fmt: skip
        self._nt = sum(p.numel() for p in phases)
        self._p_source = ca.Function("p_source", [x, par], [p_src])
        self._f = ca.Function("f", [x, par], [f])
        return x, par, f, h

    def _kcl(
        self,
        model: ElectricalModel,
        s: _ScaledSource,
        cl: sp.csc_matrix,
        cg: sp.csc_matrix,
        y_net: sp.csr_matrix,
    ) -> tuple[sp.csr_matrix, FloatArray]:
        """The KCL rows of every node but an ideal ground in real form, then the source's rows,
        then the closed switches' rows, ``A x = v_pu b_0 + wr b_1 + wi b_2``: ``A`` with the
        per-unit network admittance, the devices' branch currents, the source's current ``I_s``,
        its impedance and the switch currents, ``b`` the three right-hand sides (rows)."""
        n, ng, vb, ne = self._n, self._ng, self._vb, self._ne
        src, ys, e, en = s.nodes, s.ys, s.e, s.en
        k = len(src)
        y = y_net.tocsc()
        zero = sp.csc_matrix((n, 2 * ng))
        # I_s enters the source nodes' rows: Y_state V + ... - I_s = 0
        inj = -sp.csc_matrix((np.ones(k), (src, np.arange(k))), shape=(n, k))
        c_e = sp.block_diag((self._c_e, self._c_e))  # I_e leaves its first node, enters its second
        a_kcl = sp.hstack([sp.bmat(
            [[y.real, -y.imag, cl, None, -cg, None, zero, inj, None],
             [y.imag, y.real, None, cl, None, -cg, None, None, inj]]
        ), c_e])  # fmt: skip
        a_kcl = _zone_rows(sp.csr_matrix(a_kcl), capacitive_zones(model), vb, n)
        # The source's rows V_s + Z_s I_s = E (E - V_s - Z_s I_s = 0), real parts then imaginary
        # parts; their right-hand sides E, the negative sequence times w = wr + j wi:
        # wr [re; im] + wi [-im; re].
        zs = np.linalg.inv(ys)
        pick = sp.csr_matrix((np.ones(k), (np.arange(k), src)), shape=(k, n))
        z_s = sp.csr_matrix(np.block([[zs.real, -zs.imag], [zs.imag, zs.real]]))
        middle = sp.csr_matrix((2 * k, 2 * self._nlb + 2 * self._ngb + 2 * ng))
        a_src = sp.hstack([sp.block_diag((pick, pick)), middle, z_s,
                           sp.csr_matrix((2 * k, 2 * ne))])  # fmt: skip
        a_kcl = sp.vstack([a_kcl, a_src], format="csr")
        b = np.zeros((3, 2 * n + 2 * k))
        b[0, 2 * n :] = np.r_[e.real, e.imag]
        b[1, 2 * n :] = np.r_[en.real, en.imag]
        b[2, 2 * n :] = np.r_[-en.imag, en.real]
        # the closed switches' rows (V_a - V_b) / vb_a - Z_e I_e = 0, right-hand side 0
        z = self._z_e
        z_e = sp.vstack([sp.hstack([z.real, -z.imag]), sp.hstack([z.imag, z.real])])
        middle = sp.csr_matrix((2 * ne, a_kcl.shape[1] - 2 * n - 2 * ne))
        a_kcl = sp.csr_matrix(sp.vstack([a_kcl, sp.hstack([c_e.T, middle, -z_e])]))
        b = np.hstack([b, np.zeros((3, 2 * ne))])
        grounded = self._grounded
        keep = np.setdiff1d(np.arange(a_kcl.shape[0]), np.r_[grounded, n + grounded])  # no ground
        return a_kcl[keep], b[:, keep]

    def _nlp(
        self,
        x: ca.SX,
        par: ca.SX,
        f: ca.SX,
        h: ca.SX,
        a_kcl: sp.csr_matrix,
        b_kcl: FloatArray,
        m_line: sp.csc_matrix,
        time_limit_s: float,
    ) -> ca.Function:
        """The Ipopt solver of the NLP in MX: the KCL rows (:meth:`_kcl`) and the rated currents
        ``m_line`` (``(m, n + n_e)``, per unit of their limits, from the node voltages and the
        closed switches' currents ``I_e``: transformer coils and terminals in ``current`` mode,
        then line and switch conductors) as sparse constants, the device rows of
        :meth:`_device_rows`."""
        n, nx, ne = self._n, x.numel(), self._ne
        self._nl_lim = m_line.shape[0]
        xm, pm = ca.MX.sym("x", nx), ca.MX.sym("p", par.numel())
        f_m, h_m = ca.Function("fh", [x, par], [f, h])(xm, pm)
        a_keep = _dm(a_kcl)
        kcl = ca.mtimes(a_keep, xm) - pm[0] * ca.DM(b_kcl[0])
        g = ca.vertcat(kcl - pm[1] * ca.DM(b_kcl[1]) - pm[2] * ca.DM(b_kcl[2]), h_m)
        # Exact derivatives written out (KCL constant, device rows by SX AD): CasADi's MX AD of g
        # colours the whole Jacobian, most of the build, memory and solve time (EDP rural: 16.5 s,
        # 2.8 GiB, 387 ms a Jacobian call).
        sig, lam_h = ca.SX.sym("sig"), ca.SX.sym("lam_h", h.numel())
        jac_h = ca.Function("jac_h", [x, par], [ca.jacobian(h, x)])
        hess_h = ca.Function(
            "hess_h", [x, par, sig, lam_h], [ca.triu(ca.hessian(sig * f + ca.dot(lam_h, h), x)[0])]
        )
        r_h = a_kcl.shape[0]
        r_line = r_h + h.numel()  # first rows of h and of the line block
        sig_m, lam_m = ca.MX.sym("sig"), ca.MX.sym("lam_g", r_line + self._nl_lim)
        jac = ca.vertcat(a_keep, jac_h(xm, pm))
        hess = hess_h(xm, pm, sig_m, lam_m[r_h:r_line])
        if self._nl_lim:  # (|I_k| / limit)^2 = (A x)^2 + (B x)^2, from V and I_e
            mv, me = m_line[:, :n], m_line[:, n:]
            n_pe = 2 * self.export_split  # p_imp, p_exp: after I_e
            pad = sp.csc_matrix((self._nl_lim, nx - 2 * n - 2 * ne - n_pe))
            tail = sp.csc_matrix((self._nl_lim, n_pe))
            a = _dm(sp.hstack([mv.real, -mv.imag, pad, me.real, -me.imag, tail]))
            b = _dm(sp.hstack([mv.imag, mv.real, pad, me.imag, me.real, tail]))
            irm, iim = ca.mtimes(a, xm), ca.mtimes(b, xm)
            g = ca.vertcat(g, irm**2 + iim**2)
            jac = ca.vertcat(jac, 2 * (ca.mtimes(ca.diag(irm), a) + ca.mtimes(ca.diag(iim), b)))
            lam = ca.diag(lam_m[r_line:])
            hess += ca.triu(2 * (ca.mtimes([a.T, lam, a]) + ca.mtimes([b.T, lam, b])))
        opts: dict[str, Any] = {"print_time": False, "error_on_fail": False}
        opts["jac_g"] = ca.Function("jac_g", [xm, pm], [g, jac])
        opts["hess_lag"] = ca.Function("hess_lag", [xm, pm, sig_m, lam_m], [hess])
        opts |= {"ipopt.print_level": 0, "ipopt.sb": "yes"}
        opts |= {f"ipopt.{key}": value for key, value in IPOPT_OPTIONS.items()}
        opts["ipopt.max_wall_time"] = time_limit_s
        return ca.nlpsol("opf", "ipopt", {"x": xm, "p": pm, "f": f_m, "g": g}, opts)

    def parameters(
        self,
        source_v_pu: float,
        source_u2: float,
        source_u2_angle_rad: float | None,
        c1: FloatArray,
        c2: FloatArray,
        zip_pu: ArrayLike = (),
        cq: ArrayLike | None = None,
        export: tuple[float, float] = (0.0, 0.0),
    ) -> FloatArray:
        """The NLP's parameter vector: ``v_pu``, the real and imaginary parts of ``w = v_pu u2
        exp(j angle)``, then ``c1``, ``c2`` and ``cq`` (``c2`` and ``cq`` already scaled by the
        power base; ``cq`` None: zeros), then the real and imaginary parts of ``zip_pu``, each ZIP
        load branch's share of its setpoint (per unit of the power base; one per ZIP branch),
        then the source's export ``c1`` and ``c2`` (scaled as ``c2``; read with
        ``export_split`` alone)."""
        if source_u2 != 0.0 and not self._three_phase:
            raise ValueError("a negative sequence needs a three-phase source")
        w = source_v_pu * source_u2 * np.exp(1j * (source_u2_angle_rad or 0.0))
        z = np.asarray(zip_pu, dtype=np.complex128).ravel()
        if z.size != self._zip.size:
            raise ValueError(f"zip_pu: expected {self._zip.size} values, got {z.size}")
        q2 = np.zeros(self._ng) if cq is None else _vector(cq, self._ng, "cq")
        par = np.r_[source_v_pu, w.real, w.imag, c1, c2, q2, z.real, z.imag, export]
        return np.asarray(par, np.float64)

    def _zip_powers(self, share: NDArray[np.complex128], dv: NDArray[np.complex128]) -> None:
        """The load branches' shares ``share`` at their per-unit voltages ``dv``, in place: a ZIP
        branch's at ``u``, as its rows (:meth:`_device_rows`)."""
        k = self._zip
        share[k] = zip_power(share[k], np.abs(dv[k]) * self._zip_scale, self._zip_w)

    def _source_e(self, par: FloatArray) -> NDArray[np.complex128]:
        """The source's ideal voltages (pu) at the parameters ``par`` (:meth:`parameters`)."""
        s = self._source
        return np.asarray(par[0] * s.e + complex(par[1], par[2]) * s.en, dtype=np.complex128)

    def _source_current(
        self, v: NDArray[np.complex128], e: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """``I_s = Y_s (E - V_s)`` (pu) at the per-unit node voltages ``v``."""
        s = self._source
        return np.asarray(s.ys @ (e - v[s.nodes]), dtype=np.complex128)

    def _start_from(
        self,
        start: PowerFlowStart,
        load_pu: NDArray[np.complex128],
        bess_pu: FloatArray,
        e: NDArray[np.complex128],
    ) -> FloatArray:
        """The NLP's variables at a power-flow solution, per unit as the problem scales them
        (``load_pu``: the loads' and own units' drawn powers); the storage units at their
        set-points ``bess_pu`` and no reactive power, as in the power flow; the source's current
        ``Y_s (E - V_s)`` at the source's ideal voltages ``e`` (pu, :meth:`_source_e`)."""
        v = start.v / self._vb
        il = _branch_currents(
            v, self._vb, self._lb, load_pu, self._zip_powers if self._zip.size else None
        )
        p = np.r_[np.asarray(start.pv_p_w), np.asarray(start.wind_p_w)] / self.s_base_va
        q = np.r_[np.asarray(start.pv_q_var), np.asarray(start.wind_q_var)] / self.s_base_va
        g = np.r_[
            p + 1j * q,
            bess_pu,
            (np.asarray(start.dg_p_w) + 1j * np.asarray(start.dg_q_var)) / self.s_base_va,
        ]
        ig = _branch_currents(v, self._vb, self._gb, g)
        i_e = self._y_e @ (self._c_e.T @ v)  # Y_e (V_a - V_b), per unit of a's base
        i_s = self._source_current(v, e)
        parts = [v.real, v.imag, il.real, il.imag, ig.real, ig.imag, g.real, g.imag]
        parts += [i_s.real, i_s.imag, i_e.real, i_e.imag]
        return np.asarray(np.concatenate(parts), dtype=np.float64)

    def solve(
        self,
        *,
        source_v_pu: float,
        load_p_w: ArrayLike,
        load_q_var: ArrayLike,
        pv_p_avail_w: ArrayLike,
        pv_s_rated_va: ArrayLike,
        costs: Costs,
        pv_q_max_var: ArrayLike | None = None,
        start: PowerFlowStart | None = None,
        bess_p_w: ArrayLike = (),
        dg_p_max_w: ArrayLike = (),
        source_u2: float = 0.0,
        source_u2_angle_rad: float | None = None,
        wind_p_avail_w: ArrayLike = (),
        wind_s_rated_va: ArrayLike = (),
        wind_q_max_var: ArrayLike | None = None,
        dg_s_rated_va: ArrayLike | None = None,
        dg_q_max_var: ArrayLike | None = None,
        bess_q_max_var: ArrayLike | None = None,
        bess_s_rated_va: ArrayLike | None = None,
        p_fixed_w: ArrayLike = (),
        q_fixed_var: ArrayLike = (),
    ) -> OPFResult:
        """Solve one scenario from a flat start (source voltages ``source_v_pu · E``, neutral 0),
        or from ``start``, a power-flow solution of the same scenario. The source's ideal
        voltages are :func:`~gridfm_datakit_distr.model.source.scenario_e` of ``source_v_pu``,
        ``source_u2`` and ``source_u2_angle_rad`` (the flat start stays balanced).

        Loads in :attr:`load_names` order, PV units in :attr:`pv_names` order (W, var, VA), each
        drawing an equal share through each of its branches; ``pv_q_max_var`` bounds ``|q|`` per
        unit (default: the rating alone); ``wind_*``: the same for the wind units in
        :attr:`wind_names` order; ``bess_p_w``: the storage units' fixed set-points in
        :attr:`bess_names` order (W, discharging positive), ``bess_q_max_var`` the bound of their
        ``|q|`` (default: 0, no reactive power); ``dg_p_max_w``: the DG's available capacities in
        :attr:`dg_names` order (W), the bound of ``p``, ``dg_s_rated_va`` their capability
        circles (default: ``dg_p_max_w``), ``dg_q_max_var`` the bound of ``|q|`` (default: the
        circle alone); ``p_fixed_w``, ``q_fixed_var``: the output of the network's own units in
        :attr:`fixed_names` order (W, var, generation positive), their power in the scenario's
        power flow. The status is returned, never raised; ``ValueError`` on costs whose
        :attr:`Costs.export_split` is not the problem's ``export_split``.
        """
        if costs.export_split != self.export_split:
            raise ValueError(f"costs with export_split={costs.export_split} on a problem built "
                             f"with export_split={self.export_split}")  # fmt: skip
        n, nc, ng, s = self._n, self._n_loads, self._ng, self.s_base_va
        nb, npv, ninv = self._n_bess, self._n_pv, self._n_inv
        nw, nd, nf = ninv - npv, ng - ninv - nb, self._nl - nc
        p_own, q_own = _vector(p_fixed_w, nf, "p_fixed_w"), _vector(q_fixed_var, nf, "q_fixed_var")
        pl = np.r_[_vector(load_p_w, nc, "load_p_w"), -p_own] / s  # an own unit draws -output
        ql = np.r_[_vector(load_q_var, nc, "load_q_var"), -q_own] / s
        p_bess = _vector(bess_p_w, nb, "bess_p_w") / s
        q_bess = np.zeros(nb) if bess_q_max_var is None else _vector(
            bess_q_max_var, nb, "bess_q_max_var") / s  # fmt: skip
        if bess_s_rated_va is None:
            # not given: a storage unit's rating covers its set-point and reactive bound
            bess_rated = np.maximum(np.abs(p_bess), q_bess)
        else:
            bess_rated = _vector(bess_s_rated_va, nb, "bess_s_rated_va") / s
        p_max = _vector(dg_p_max_w, nd, "dg_p_max_w") / s
        dg_rated = p_max if dg_s_rated_va is None else _vector(
            dg_s_rated_va, nd, "dg_s_rated_va") / s  # fmt: skip
        q_dg = dg_rated if dg_q_max_var is None else _vector(dg_q_max_var, nd, "dg_q_max_var") / s
        pv_rated = _vector(pv_s_rated_va, npv, "pv_s_rated_va") / s
        w_rated = _vector(wind_s_rated_va, nw, "wind_s_rated_va") / s
        q_pv = pv_rated if pv_q_max_var is None else _vector(pv_q_max_var, npv, "pv_q_max_var") / s
        q_w = (
            w_rated if wind_q_max_var is None else _vector(wind_q_max_var, nw, "wind_q_max_var") / s
        )
        p_lo = np.r_[np.zeros(ninv), p_bess, np.zeros(nd)]
        p_hi = np.r_[
            _vector(pv_p_avail_w, npv, "pv_p_avail_w") / s,
            _vector(wind_p_avail_w, nw, "wind_p_avail_w") / s,
            p_bess,
            p_max,
        ]
        q_hi = np.r_[q_pv, q_w, q_bess, q_dg]
        circle = self._circle
        s_rated = np.r_[pv_rated, w_rated, dg_rated]
        # p, |q| <= s follow from the circle; as bounds they fix a unit rated 0 at exactly 0
        p_hi[circle] = np.minimum(p_hi[circle], s_rated)
        q_hi[circle] = np.minimum(q_hi[circle], s_rated)
        # a control fixed at zero has no circle: a row of zero gradient at its bound of 0
        free_ctl = (p_hi[circle] > 0) | (q_hi[circle] > 0)
        circle_hi = np.where(free_ctl, s_rated**2, np.inf)
        c1, c2 = _vector(costs.c1, 1 + ng, "c1"), _vector(costs.c2, 1 + ng, "c2") * s
        cq = None if costs.cq is None else _vector(costs.cq, ng, "cq") * s
        free = np.full(2 * n + 2 * self._nlb + 2 * self._ngb, np.inf)
        free_e = np.full(2 * self._source.nodes.size + 2 * self._ne, np.inf)  # I_s, I_e
        n_split = int(self.export_split)  # p_imp, p_exp in [0, inf); their row at 0
        plb, qlb = self._load_share @ pl, self._load_share @ ql
        zip_pu = plb[self._zip] + 1j * qlb[self._zip]
        plb[self._zip] = qlb[self._zip] = 0.0  # a ZIP branch's row: its power minus f(u) P_0
        lo, hi = self._vpn2
        n_src = 2 * self._source.nodes.size  # KCL, source and switch rows
        zeros = np.zeros(2 * n - 2 * self._grounded.size + n_src + 2 * self._ne)
        pv_rows = np.zeros(2 * self._ngb)
        n_up = circle.size + self._nt  # circles, transformer power rows: up to a bound
        bounds = {
            "lbx": np.r_[-free, p_lo, -q_hi, -free_e, np.zeros(2 * n_split)],
            "ubx": np.r_[free, p_hi, q_hi, free_e, np.full(2 * n_split, np.inf)],
            "lbg": np.r_[zeros, plb, qlb, pv_rows, lo, np.full(n_up, -np.inf), np.zeros(n_split),
                         np.full(self._nl_lim, -np.inf)],
            "ubg": np.r_[zeros, plb, qlb, pv_rows, hi, circle_hi, np.ones(self._nt),
                         np.zeros(n_split), np.ones(self._nl_lim)],
        }  # fmt: skip
        export = (costs.c1_export, costs.source_c2_export * s)
        par = self.parameters(source_v_pu, source_u2, source_u2_angle_rad, c1, c2, zip_pu, cq,
                              export)  # fmt: skip
        e = self._source_e(par)
        if start is None:  # I_e = 0: a switch's ends start at the same voltage
            v0 = source_v_pu * self._e_node
            v0[self._source.nodes] = e  # with its negative sequence: I_s = 0, no Y_s in ∇f(x0)
            i_s = self._source_current(v0, e)
            x0 = np.r_[v0.real, v0.imag, np.zeros(2 * self._nlb + 2 * self._ngb + 2 * ng)]
            x0 = np.r_[x0, i_s.real, i_s.imag, np.zeros(2 * self._ne)]
        else:
            x0 = self._start_from(start, pl + 1j * ql, p_bess, e)
        x0 = np.r_[x0, np.zeros(2 * n_split)]
        tied = np.r_[self._grounded, n + self._grounded]
        x0[tied] = bounds["lbx"][tied] = bounds["ubx"][tied] = 0.0  # V = 0 at an ideal ground
        t0 = time.perf_counter()
        sol = self._solver(x0=x0, p=par, **bounds)
        t_solve = time.perf_counter() - t0
        stats = self._solver.stats()
        x = np.asarray(sol["x"], dtype=np.float64).ravel()
        p_src = float(self._p_source(x, par))
        objective = sol["f"]
        if self.export_split:  # the source's cost of p alone, without the barrier's slack
            xf = x.copy()
            xf[-2:] = max(p_src, 0.0), max(-p_src, 0.0)
            objective = self._f(xf, par)
        o = 2 * n + 2 * self._nlb + 2 * self._ngb
        p, q = x[o : o + ng] * s, x[o + ng : o + 2 * ng] * s
        kinds = np.cumsum([0, npv, nw, nb, nd])
        pv, wind, bess, dg = (slice(a, b) for a, b in itertools.pairwise(kinds))
        return OPFResult(
            status=str(stats["return_status"]),
            objective=float(objective) * s,
            iterations=int(stats["iter_count"]),
            t_solve_s=t_solve,
            v=self._grounded_voltages(x) * self._vb,
            pv_p_w=p[pv],
            pv_q_var=q[pv],
            source_p_w=p_src * s,
            dg_p_w=p[dg],
            dg_q_var=q[dg],
            pv_s_rated_va=pv_rated * s,
            wind_p_w=p[wind],
            wind_q_var=q[wind],
            wind_s_rated_va=w_rated * s,
            dg_s_rated_va=dg_rated * s,
            dg_q_max_var=q_dg * s,
            bess_p_w=p[bess],
            bess_q_var=q[bess],
            bess_q_max_var=q_bess * s,
            pv_p_avail_w=_vector(pv_p_avail_w, npv, "pv_p_avail_w"),
            pv_q_max_var=q_pv * s,
            wind_p_avail_w=_vector(wind_p_avail_w, nw, "wind_p_avail_w"),
            wind_q_max_var=q_w * s,
            dg_p_max_w=p_max * s,
            bess_p_set_w=p_bess * s,
            bess_s_rated_va=bess_rated * s,
        )

    def _grounded_voltages(self, x: FloatArray) -> NDArray[np.complex128]:
        """The node voltages (per unit) of the NLP's solution ``x``, each ideal ground's set
        from its own KCL row on the full ``Y_state`` with the devices' currents of ``x``: the
        NLP holds it at 0 without a row, the stored ``Y_state`` keeps its grounding element, so
        at 0 the stored label would miss Kirchhoff's law there by the whole ground current. The
        voltage moves by that current times the element's impedance (nV)."""
        n, nlb, ngb, g = self._n, self._nlb, self._ngb, self._grounded
        v = (x[:n] + 1j * x[n : 2 * n]).astype(np.complex128)
        if g.size:
            y, cl, cg = self._ground_rows
            o = 2 * n
            il = x[o : o + nlb] + 1j * x[o + nlb : o + 2 * nlb]
            o += 2 * nlb
            ig = x[o : o + ngb] + 1j * x[o + ngb : o + 2 * ngb]
            r = y @ v + cl @ il - cg @ ig
            v[g] -= np.linalg.solve(y[:, g].toarray(), r)  # the rows are linear in v
        return v


@dataclass(frozen=True, slots=True, eq=False)
class _ScaledSource:
    """The source the NLP sees, per unit: its nodes, admittance ``Y_s`` (on the nodes' bases and
    the power base), ideal voltages ``e`` at 1 pu and their negative sequence ``en``."""

    nodes: NDArray[np.int64]
    ys: NDArray[np.complex128]
    e: NDArray[np.complex128]
    en: NDArray[np.complex128]


@dataclass(frozen=True, slots=True, eq=False)
class PowerFlowStart:
    """A power-flow solution of the scenario as the NLP's start: node voltages (V), the PV
    units', the DG's and the wind units' outputs (W, var), in the problem's orders."""

    v: NDArray[np.complex128]
    pv_p_w: FloatArray
    pv_q_var: FloatArray
    dg_p_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    dg_q_var: FloatArray = field(default_factory=lambda: np.zeros(0))
    wind_p_w: FloatArray = field(default_factory=lambda: np.zeros(0))
    wind_q_var: FloatArray = field(default_factory=lambda: np.zeros(0))


def power_base(load_va: ArrayLike) -> float:
    """Power base (VA) of the NLP's scaling: the power of ten at or below a tenth of the total
    nominal load, at least 1 kVA. Measured: with the median load, MV networks of small
    loads (IEEE 34: 10 kVA, EDP industrial: 1 kVA) ended class-A scenarios in restoration
    failures. The total load itself (rounded to a power of ten) verifies as well on every network
    still supported (IEEE 13, 34, EULV, a CSIRO feeder, EDP industrial: 65 of 65 solved dispatches
    within 1e-6 pu); its failures were on IEEE 123, refused since for its floating bus. Neither was
    better on that survey (it moves one IEEE 13 scenario from the iteration limit to infeasible),
    so the tenth stays."""
    total = float(np.sum(np.abs(np.asarray(load_va, dtype=np.float64))))
    if total <= 0:
        return S_BASE_VA
    return max(S_BASE_VA, 10.0 ** np.floor(np.log10(total / 10.0)))


def _branch_currents(
    v: NDArray[np.complex128],
    vb: FloatArray,
    branches: NDArray[np.int64],
    power: ArrayLike,
    at_voltage: Callable[[NDArray[np.complex128], NDArray[np.complex128]], None] | None = None,
) -> NDArray[np.complex128]:
    """Per-unit branch currents at per-unit node voltages ``v`` for devices of per-unit powers
    ``power`` (an equal share per branch), as the NLP defines them; ``at_voltage(share, dv)``
    turns the shares into the powers at the branch voltages ``dv`` in place (ZIP loads)."""
    s = np.asarray(power, dtype=np.complex128)
    owner = branches[:, 2]
    counts = np.bincount(owner, minlength=s.size)
    a, b = branches[:, 0], branches[:, 1]
    ground = b == GROUND
    vb_b = np.where(ground, 1.0, vb[np.maximum(b, 0)])
    dv = v[a] - np.where(ground, 0.0, vb_b / vb[a] * v[np.maximum(b, 0)])
    share = s[owner] / counts[owner]
    if at_voltage is not None:
        at_voltage(share, dv)
    return np.asarray(np.conj(share / dv), dtype=np.complex128)


def _own_units(model: ElectricalModel, names: Sequence[str]) -> list[Element]:
    """The enabled generators, PV systems and storage units ``names``, in that order;
    ``ValueError`` on any other name."""
    units = {e.name: e for e in model.elements
             if e.enabled and e.element_class in ("generator", "pvsystem", "storage")}  # fmt: skip
    unknown = [name for name in names if name not in units]
    if unknown:
        raise ValueError(f"fixed_der: {', '.join(unknown[:3])} not an enabled generator, PV "
                         "system or storage unit")  # fmt: skip
    return [units[name] for name in names]


def _branches(model: ElectricalModel, devices: list[Element]) -> NDArray[np.int64]:
    """``(m, 3)``: the two nodes of every branch of the devices and the device's position."""
    rows = []
    for j, e in enumerate(devices):
        branches = unit_branches(model, e)
        if branches is None:  # unsupported_reason has refused the network
            raise ValueError(f"{e.name}: connection not covered")
        rows += [(a, b, j) for a, b in branches]
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def _shares(branches: NDArray[np.int64], n_devices: int) -> sp.csr_matrix:
    """``(branches, devices)``: 1 / (number of branches of the device) where the branch is its."""
    owner = branches[:, 2]
    counts = np.bincount(owner, minlength=n_devices)
    return sp.csr_matrix(
        (1.0 / counts[owner], (np.arange(len(owner)), owner)), shape=(len(owner), n_devices)
    )


def _zone_rows(
    a: sp.csr_matrix, zones: Sequence[Sequence[int]], vb: FloatArray, n: int
) -> sp.csr_matrix:
    """The KCL matrix ``a`` (real form, the real parts of the ``n`` complex rows first, then
    the imaginary parts) with the rows of each zone's
    first node ``k`` replaced by the zone's net current, the sum of its rows in amperes (weights
    ``vb[k] / vb[i]``), over its common-mode self-admittance ``y_cm`` (the net current of a unit
    shift of every voltage of the zone): the row's residual is the zone's common-mode voltage
    error, per unit of ``vb[k]``. An invertible row operation: the same solutions.

    In a :func:`~gridfm_datakit_distr.model.ground.capacitive_zones` zone the common mode hangs
    on a weak shunt alone. Ipopt scales each row down to a largest gradient of 100 and asks the
    scaled rows to meet its tolerance, so a KCL row of coefficients up to 7.8e4 (IEEE 37, power
    base 100 kVA) does not see a common-mode shift below 2.6e-6 pu; such residuals moved the
    common mode by up to 9e-6 pu, beyond the verification's 1e-6. In the net-current row series
    admittances and two-node device branches cancel, and over ``y_cm`` (0.067 pu there) its
    tolerance bounds the common-mode error at 1e-9 pu, however weak the shunt (up to the
    rounding of the series terms that cancel)."""
    if not zones:
        return a
    keep = np.ones(2 * n)
    rows, cols, vals = [], [], []
    for zone in zones:
        z = np.asarray(zone, dtype=np.int64)
        k = int(z[0])
        w = vb[k] / vb[z]  # amperes and volts on k's base
        y_cm = w @ (a[z][:, z] + 1j * a[n + z][:, z]).toarray() @ w
        keep[[k, n + k]] = 0.0
        rows += [np.full(z.size, k), np.full(z.size, n + k)]
        cols += [z, n + z]
        vals += [w / abs(y_cm)] * 2
    data = (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))
    t = sp.diags(keep, format="csr") + sp.csr_matrix(data, shape=(2 * n, 2 * n))
    return sp.csr_matrix(t @ a)


def _power_loadings2(
    element: Element, rows: ThermalRows, vb: FloatArray, vr: ca.SX, vi: ca.SX
) -> ca.SX:
    """``(n |V| |I| / rating)^2`` of every row of a rated transformer with a rating
    (:class:`~gridfm_datakit_distr.opf.support.ThermalRows`), 1 at the rating, the node voltages
    per unit on their bases ``vb``."""
    local = element.local_nodes()
    zero = ca.SX(0)
    ar = ca.vertcat(*[zero if node == GROUND else vb[node] * vr[node] for node in local])  # V
    ai = ca.vertcat(*[zero if node == GROUND else vb[node] * vi[node] for node in local])
    keep = rows.share_va > 0
    c = rows.current[keep] / rows.share_va[keep][:, None]  # A per VA of the row's share
    g, b = _dm(sp.csc_matrix(c.real)), _dm(sp.csc_matrix(c.imag))
    u = _dm(sp.csc_matrix(rows.voltage[keep]))
    ir, ii = ca.mtimes(g, ar) - ca.mtimes(b, ai), ca.mtimes(b, ar) + ca.mtimes(g, ai)
    dr, di = ca.mtimes(u, ar), ca.mtimes(u, ai)
    return (dr**2 + di**2) * (ir**2 + ii**2)


def _trafo_current_matrix(
    rated: Sequence[tuple[Element, ThermalRows]], vb: FloatArray, n: int
) -> sp.csc_matrix:
    """``(m, n)``, complex: the coil and terminal currents of the rated transformers per unit of
    their rated currents (:class:`~gridfm_datakit_distr.opf.support.ThermalRows`), from the node
    voltages per unit of their bases ``vb``. No row where the rating is 0 (no limit); of rows
    parallel to within :data:`PARALLEL_REL` (a two-winding transformer's coils without
    magnetising current carry the same loading) the largest alone: the same constraint twice
    would leave the constraint Jacobian rank-deficient where it binds."""
    blocks = []
    for e, rows in rated:
        keep = rows.rated_a() > 0  # a winding rated 0: no limit
        loc = np.array(e.local_nodes(), dtype=np.int64)
        on = loc >= 0  # ground: no voltage
        nodes, at = np.unique(loc[on], return_inverse=True)
        m = np.zeros((int(keep.sum()), nodes.size), dtype=np.complex128)
        scaled = rows.current[keep][:, on] * vb[loc[on]] / rows.rating_a[keep][:, None]
        np.add.at(m.T, at, scaled.T)  # positions on one node add up
        m = _largest_of_parallel(m)
        at_rows = (np.repeat(np.arange(len(m)), nodes.size), np.tile(nodes, len(m)))
        blocks.append(sp.csr_matrix((m.ravel(), at_rows), shape=(len(m), n)))
    return sp.vstack(blocks, format="csc") if blocks else sp.csc_matrix((0, n), dtype=complex)


PARALLEL_REL = 1e-9
"""Distance of two unit rated-current rows (up to a complex factor) at which they count as
parallel (:func:`_trafo_current_matrix`)."""


def _largest_of_parallel(m: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """The rows of ``m`` without zero rows and without any row parallel (:data:`PARALLEL_REL`)
    to a row of larger norm, or of equal norm earlier: ``|r V| <= 1`` for the row kept implies it
    for the rows dropped, up to that distance."""
    norm = np.linalg.norm(m, axis=1)
    order = [k for k in np.argsort(-norm, kind="stable").tolist() if norm[k] > 0]
    kept: list[NDArray[np.complex128]] = []
    rows: list[int] = []
    for k in order:
        u = m[k] / norm[k]
        if all(np.linalg.norm(u - np.vdot(j, u) / max(abs(np.vdot(j, u)), 1e-300) * j)
               > PARALLEL_REL for j in kept):  # fmt: skip
            kept.append(u)
            rows.append(k)
    return m[sorted(rows)]


def _closed_switches(model: ElectricalModel) -> list[Element]:
    """The switches written in impedance form, in element order: every enabled ``switch``
    (OpenDSS's ``Switch=yes`` lines, whatever their impedance) that is closed (not
    :func:`~gridfm_datakit_distr.model.topology.is_open`), with two terminals, no conductor at
    ground and a series block ``Y_e = -Yprim_ab = -Yprim_ba`` of full rank, so that
    ``Z_e = Y_e^-1`` exists and the impedance form is the same element. Any other switch stays an
    admittance, as every other element: exact too, only stiffer."""
    found = []
    for e in model.pd_elements():
        if e.element_class != "switch" or e.n_terminals != 2 or is_open(e):
            continue
        assert e.yprim is not None  # pd_elements checked it
        m, y = e.n_conductors, e.yprim
        if GROUND in e.local_nodes() or not np.array_equal(y[:m, m:], y[m:, :m]):
            continue
        if np.linalg.matrix_rank(y[:m, m:]) == m:
            found.append(e)
    return found


def _shunt_yprim(element: Element) -> NDArray[np.complex128]:
    """The Yprim of a two-terminal element without its series part ``-Yprim_ab``: its shunts
    ``Yprim_aa + Yprim_ab`` and ``Yprim_bb + Yprim_ba`` (zero for a switch without capacitance),
    with ``Yprim_ab = Yprim_ba``; no series term is subtracted, none is left by rounding."""
    assert element.yprim is not None
    m, y = element.n_conductors, element.yprim
    shunt = np.zeros_like(y)
    shunt[:m, :m] = y[:m, :m] + y[:m, m:]
    shunt[m:, m:] = y[m:, m:] + y[m:, :m]
    return shunt


def _shunts_only(model: ElectricalModel, elements: Sequence[Element]) -> ElectricalModel:
    """``model`` with each of ``elements`` reduced to its shunts (:func:`_shunt_yprim`)."""
    if not elements:
        return model
    names = {e.name for e in elements}
    return replace(
        model,
        elements=[replace(e, yprim=_shunt_yprim(e)) if e.name in names else e
                  for e in model.elements],
    )  # fmt: skip


def _line_current_matrix(
    lines: Sequence[Element],
    vb: FloatArray,
    n: int,
    series: dict[str, int],
    s_base_va: float,
    n_e: int,
) -> sp.csc_matrix:
    """``(m, n + n_e)``, complex: the conductor currents of ``lines`` per unit of their ampacity,
    ``I / rating_a``, from the node voltages per unit of their bases ``vb`` and the ``n_e``
    switch currents ``I_e`` per unit of their first nodes' bases (power base ``s_base_va``): a
    closed switch in impedance form (its first conductor at ``series[name]``) carries ``±I_e``
    plus its shunt's current, any other element ``Yprim V``. One row per conductor at both ends;
    at one end only for a two-terminal element without shunt admittance (its ends carry opposite
    currents: the same constraint twice would leave the constraint Jacobian rank-deficient where
    it binds); no row where the current is zero (no coupling to a node)."""
    rows, cols, vals = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0, complex)]
    m = 0
    for e in lines:
        assert e.yprim is not None
        assert e.rating_a
        first = series.get(e.name)
        y = e.yprim if first is None else _shunt_yprim(e)
        loc = np.array(e.local_nodes(), dtype=np.int64)
        keep = loc >= 0  # ground: no voltage
        nodes = loc[keep]
        ym = y[:, keep] * (vb[nodes][None, :] / e.rating_a)
        c = e.n_conductors
        if first is not None:  # +I_e at the first end, -I_e at the second (A per pu: s / vb_a)
            amps = np.diag(s_base_va / vb[loc[:c]] / e.rating_a)
            ym = np.hstack([ym, np.vstack([amps, -amps])])
            nodes = np.r_[nodes, n + first + np.arange(c)]
        if e.n_terminals == 2 and np.array_equal(y[:c], -y[c:]):
            ym = ym[:c]
        ym = ym[np.any(ym != 0, axis=1)]
        k = len(nodes)
        rows.append(np.repeat(np.arange(m, m + len(ym)), k))
        cols.append(np.tile(nodes, len(ym)))
        vals.append(ym.ravel())
        m += len(ym)
    data = (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))
    return sp.csc_matrix(data, shape=(m, n + n_e))


def _incidence(n: int, ends: NDArray[np.int64], vb: FloatArray) -> sp.csc_matrix:
    """``n x m``: +1 at the first node ``a`` of each pair, ``-vb[b] / vb[a]`` at its second ``b``
    (-1 on one voltage level); nothing at ground. Its transpose gives ``(V_a - V_b) / vb[a]`` in
    per unit; its columns put a current per unit of ``vb[a]`` into the per-unit KCL rows."""
    ends = ends[:, :2]
    m = len(ends)
    a, b = ends[:, 0], ends[:, 1]
    keep = b != GROUND
    rows = np.r_[a, b[keep]]
    cols = np.r_[np.arange(m), np.arange(m)[keep]]
    vals = np.r_[np.ones(m), -vb[b[keep]] / vb[a[keep]]]
    return sp.csc_matrix((vals, (rows, cols)), shape=(n, m))


def _flat_start(
    model: ElectricalModel, source: Source, e: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Per node, the ideal source voltage of its conductor (pu of the node's base, at 1 pu): the
    source's angle and 1 pu on every phase node, 0 on neutrals."""
    by_conductor = {
        model.nodes[int(i)].conductor: ek for i, ek in zip(source.nodes, e, strict=True)
    }
    # A centre-tap secondary has two opposite legs. Starting both at zero makes the
    # derivative of a ZIP load's voltage magnitude undefined at the first iteration.
    by_conductor.setdefault("s1", e[0])
    by_conductor.setdefault("s2", -by_conductor["s1"])
    return np.array([by_conductor.get(node.conductor, 0.0) for node in model.nodes], dtype=complex)


def _vector(values: ArrayLike, n: int, name: str) -> FloatArray:
    out = np.asarray(values, dtype=np.float64).ravel()
    if out.shape != (n,):
        raise ValueError(f"{name}: expected {n} values, got {out.size}")
    return out


def _dm(a: sp.spmatrix) -> ca.DM:
    """A SciPy sparse matrix as a CasADi sparse ``DM``."""
    a = sp.csc_matrix(a, copy=True)  # .real/.imag share data: eliminate_zeros would rewrite it
    a.eliminate_zeros()
    a.sort_indices()
    sparsity = ca.Sparsity(a.shape[0], a.shape[1], a.indptr.tolist(), a.indices.tolist())
    return ca.DM(sparsity, a.data.tolist())
