"""The OPF problem of one network state: a nodal current-voltage NLP solved with Ipopt (CasADi).

Unknowns: the node voltages in rectangular coordinates, one current per branch of every load and
of the network's own units, of every control (PV, wind, storage, DG), the controls' active and
reactive powers, the source's current ``I_s`` into each of its nodes, the current ``I_e`` through
each conductor of every closed switch and, when the source's cost splits, its import and export.
Constraints: Kirchhoff's current law at every node but an ideal ground; the source and each closed
switch in impedance form; each device branch's constant-power (or ZIP) row; the controls' boxes
and inverter circles; the bounded voltage pairs, neutral-to-earth caps, transformer thermal rows
and line ampacities. Objective: ``sum_k (c2_k p_k^2 + c1_k p_k) + sum_j cq_j q_j^2`` over the
source and the controls, the source's term convex piecewise on import and export. The model is
built once per network state; each scenario is one Ipopt solve from a flat start or a power-flow
start, scaled to per unit on each node's base voltage and a power base (:func:`power_base`);
inputs and results are SI.

The formulation is split over five modules, and the exact position of every block of the flat
vectors ``x``, ``p`` and ``g`` is specified once, in
:class:`~gridfm_datakit_distr.opf.layout.NLPLayout`:

- :mod:`~gridfm_datakit_distr.opf.costs` — :class:`Costs`, :func:`economic` and their validation;
- :mod:`~gridfm_datakit_distr.opf.layout` — :class:`NLPLayout`, the named slices of ``x``, ``p``
  and ``g`` (which block lives where, in which order);
- :mod:`~gridfm_datakit_distr.opf.matrices` — the CasADi-free assembly helpers (the scaled
  source, the closed switches, the incidence and current matrices, the zone rows, the flat start);
- :mod:`~gridfm_datakit_distr.opf.stage` — the NLP of one period as CasADi functions of its own
  ``x`` and ``p`` (:class:`~gridfm_datakit_distr.opf.stage.ACStage`), its exact derivatives, the
  ZIP loads' ``ca.sqrt(u2)`` zero-derivative guard, and stages side by side as one Ipopt NLP;
- this module — :class:`OPFProblem` (the network state's rows, the stage built from them, the
  scenario's bounds and start, the result), :class:`SolveInputs`, :class:`OPFResult`,
  :class:`PowerFlowStart` and :func:`power_base`.

Names importable from here before the split are re-exported for backward compatibility.

Requires the ``opf`` extra (CasADi).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.model.electrical import ElectricalModel, Element, zip_power
from gridfm_datakit_distr.model.ground import capacitive_zones
from gridfm_datakit_distr.model.source import Source, SourcePowerAt, negative_sequence
from gridfm_datakit_distr.opf.costs import DG_C1 as DG_C1
from gridfm_datakit_distr.opf.costs import Costs
from gridfm_datakit_distr.opf.costs import economic as economic
from gridfm_datakit_distr.opf.layout import NLPLayout
from gridfm_datakit_distr.opf.matrices import (
    PARALLEL_REL as PARALLEL_REL,
)
from gridfm_datakit_distr.opf.matrices import (
    _branch_currents,
    _branches,
    _closed_switches,
    _flat_start,
    _incidence,
    _line_current_matrix,
    _own_units,
    _ScaledSource,
    _shares,
    _shunts_only,
    _trafo_current_matrix,
    _vector,
    _zone_rows,
)
from gridfm_datakit_distr.opf.matrices import (
    _largest_of_parallel as _largest_of_parallel,
)
from gridfm_datakit_distr.opf.matrices import (
    _shunt_yprim as _shunt_yprim,
)
from gridfm_datakit_distr.opf.stage import _ZIP_SQRT_EPS as _ZIP_SQRT_EPS
from gridfm_datakit_distr.opf.stage import IPOPT_OPTIONS as IPOPT_OPTIONS
from gridfm_datakit_distr.opf.stage import (
    ACStage,
    StageData,
    build_stage,
    stage_solver,
)
from gridfm_datakit_distr.opf.stage import _zip_magnitude as _zip_magnitude
from gridfm_datakit_distr.opf.support import (
    SOLVED,
    TrafoThermalMode,
    ZIPObjective,
    build_bounds,
    enabled_by_name,
    generator_units,
    ideal_grounds,
    live_source,
    own_units,
    rated_lines,
    rated_transformers,
    thermal_rows,
    unsupported_reason,
)
from gridfm_datakit_distr.opf.support import (
    export_split as export_split,
)

S_BASE_VA = 1e3
"""Default and smallest power base of the NLP's scaling (VA): :func:`power_base`."""

FloatArray = NDArray[np.float64]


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
        # the rated-current rows before the NLP: their count is a block of the layout
        first = np.cumsum([0] + [e.n_conductors for e in self._switches])[:-1]
        series = {e.name: int(o) for e, o in zip(self._switches, first, strict=True)}
        ne = self._ne
        m_rated = _line_current_matrix(rated_lines(model), vb, n, series, self.s_base_va, ne)
        if trafo_thermal_mode != "power":  # no I_e column: a transformer is never a switch
            current = _trafo_current_matrix(thermal, vb, n)
            no_e = sp.csc_matrix((current.shape[0], ne), dtype=np.complex128)
            m_rated = sp.vstack([sp.hstack([current, no_e]), m_rated], format="csc")
        k = scaled.nodes.size
        self.layout = NLPLayout.build(
            n_nodes=n, n_load_branches=self._nlb, n_gen_branches=self._ngb,
            n_controls=self._ng, n_source_nodes=k, n_switch_currents=ne,
            n_zip_branches=self._zip.size, n_pairs=self.pairs.shape[0],
            n_circles=self._circle.size,
            n_trafo_power_rows=sum(int(np.count_nonzero(rows.share_va > 0))
                                   for _, rows in power),
            n_kcl_rows=2 * (n - self._grounded.size) + 2 * k + 2 * ne,
            n_line_rows=m_rated.shape[0], export_split=export_split,
        )  # fmt: skip
        """The exact slices of the NLP's vectors ``x``, ``p`` and ``g`` (:class:`NLPLayout`)."""
        a_kcl, b_kcl = self._kcl(model, scaled, cl, cg, y_net)
        assert a_kcl.shape[0] == self.layout.g_kcl.stop
        if export_split:  # p_imp, p_exp: no KCL coefficient
            a_kcl = sp.hstack([a_kcl, sp.csr_matrix((a_kcl.shape[0], 2))], format="csr")
        self.stage: ACStage = build_stage(StageData(
            layout=self.layout, vb=vb, pairs=self.pairs, load_incidence=cl, gen_incidence=cg,
            gen_share=pv_share, circle=self._circle, zip_branches=self._zip,
            zip_scale=self._zip_scale, zip_weights=self._zip_w, source=scaled,
            rated_power=tuple(power), a_kcl=a_kcl, b_kcl=b_kcl, m_rated=m_rated,
            source_power_at=source_power_at, export_split=export_split,
            zip_objective=zip_objective,
        ))  # fmt: skip
        """This network state's NLP as one period: CasADi functions of its own ``x`` and ``p``."""
        self._nt, self._nl_lim = self.stage.n_trafo_power, self.stage.n_rated
        self._p_source, self._f = self.stage.p_source, self.stage.f
        self._o_s = self.layout.x_isr.start
        self._solver = stage_solver([self.stage], [1.0], time_limit_s)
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

    @property
    def control_kinds(self) -> tuple[slice, slice, slice, slice]:
        """Where the PV, wind, storage and DG units sit among the controls (the blocks
        ``x_gp``, ``x_gq`` of :attr:`layout`), in ``DER_ORDER``."""
        npv, nb = self._n_pv, self._n_bess
        nw, nd = self._n_inv - npv, self._ng - self._n_inv - nb
        a = itertools.accumulate((0, npv, nw, nb, nd))
        pv, wind, bess, dg = (slice(i, j) for i, j in itertools.pairwise(a))
        return pv, wind, bess, dg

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
        layout = self.layout
        par = np.zeros(layout.n_par)
        par[layout.p_v_pu] = source_v_pu
        par[layout.p_wr] = w.real
        par[layout.p_wi] = w.imag
        par[layout.p_c1] = c1
        par[layout.p_c2] = c2
        par[layout.p_cq] = q2
        par[layout.p_zip_p] = z.real
        par[layout.p_zip_q] = z.imag
        par[layout.p_c1_export] = export[0]
        par[layout.p_c2_export] = export[1]
        return par

    def _zip_powers(self, share: NDArray[np.complex128], dv: NDArray[np.complex128]) -> None:
        """The load branches' shares ``share`` at their per-unit voltages ``dv``, in place: a ZIP
        branch's at ``u``, as its rows (:meth:`_device_rows`)."""
        k = self._zip
        share[k] = zip_power(share[k], np.abs(dv[k]) * self._zip_scale, self._zip_w)

    def _source_e(self, par: FloatArray) -> NDArray[np.complex128]:
        """The source's ideal voltages (pu) at the parameters ``par`` (:meth:`parameters`)."""
        s = self._source
        layout = self.layout
        w = par[layout.p_wr] + 1j * par[layout.p_wi]
        return np.asarray(par[layout.p_v_pu] * s.e + w * s.en, dtype=np.complex128)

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
        layout = self.layout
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
        x0 = np.zeros(layout.nx)
        x0[layout.x_vr], x0[layout.x_vi] = v.real, v.imag
        x0[layout.x_lr], x0[layout.x_li] = il.real, il.imag
        x0[layout.x_gr], x0[layout.x_gi] = ig.real, ig.imag
        x0[layout.x_gp], x0[layout.x_gq] = g.real, g.imag
        x0[layout.x_isr], x0[layout.x_isi] = i_s.real, i_s.imag
        x0[layout.x_ier], x0[layout.x_iei] = i_e.real, i_e.imag
        return x0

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
        return self._solve(
            SolveInputs(
                source_v_pu=source_v_pu, load_p_w=load_p_w, load_q_var=load_q_var,
                pv_p_avail_w=pv_p_avail_w, pv_s_rated_va=pv_s_rated_va, costs=costs,
                pv_q_max_var=pv_q_max_var, start=start, bess_p_w=bess_p_w,
                dg_p_max_w=dg_p_max_w, source_u2=source_u2,
                source_u2_angle_rad=source_u2_angle_rad, wind_p_avail_w=wind_p_avail_w,
                wind_s_rated_va=wind_s_rated_va, wind_q_max_var=wind_q_max_var,
                dg_s_rated_va=dg_s_rated_va, dg_q_max_var=dg_q_max_var,
                bess_q_max_var=bess_q_max_var, bess_s_rated_va=bess_s_rated_va,
                p_fixed_w=p_fixed_w, q_fixed_var=q_fixed_var,
            )
        )  # fmt: skip

    def _solve(self, inputs: SolveInputs) -> OPFResult:
        """One solve from structured :class:`SolveInputs` (:meth:`solve` builds them)."""
        nlp = self.stage_nlp(inputs)
        bounds = {"lbx": nlp.lbx, "ubx": nlp.ubx, "lbg": nlp.lbg, "ubg": nlp.ubg}
        t0 = time.perf_counter()
        sol = self._solver(x0=nlp.x0, p=nlp.par, **bounds)
        t_solve = time.perf_counter() - t0
        stats = self._solver.stats()
        x = np.asarray(sol["x"], dtype=np.float64).ravel()
        return self.read_result(nlp, x, float(sol["f"]), str(stats["return_status"]),
                                int(stats["iter_count"]), t_solve)  # fmt: skip

    def stage_nlp(self, inputs: SolveInputs) -> StageNLP:
        """The numbers of one scenario on this network state's NLP (:attr:`stage`): its start,
        parameters and bounds, and the limits its result reports; ``ValueError`` on inputs of the
        wrong size or costs whose :attr:`Costs.export_split` is not the problem's."""
        costs = inputs.costs
        if costs.export_split != self.export_split:
            raise ValueError(f"costs with export_split={costs.export_split} on a problem built "
                             f"with export_split={self.export_split}")  # fmt: skip
        nc, ng, s = self._n_loads, self._ng, self.s_base_va
        nb, npv, ninv = self._n_bess, self._n_pv, self._n_inv
        nw, nd, nf = ninv - npv, ng - ninv - nb, self._nl - nc
        p_own = _vector(inputs.p_fixed_w, nf, "p_fixed_w")
        q_own = _vector(inputs.q_fixed_var, nf, "q_fixed_var")
        # an own unit draws minus its output
        pl = np.r_[_vector(inputs.load_p_w, nc, "load_p_w"), -p_own] / s
        ql = np.r_[_vector(inputs.load_q_var, nc, "load_q_var"), -q_own] / s
        p_bess = _vector(inputs.bess_p_w, nb, "bess_p_w") / s
        q_bess = np.zeros(nb) if inputs.bess_q_max_var is None else _vector(
            inputs.bess_q_max_var, nb, "bess_q_max_var") / s  # fmt: skip
        if inputs.bess_s_rated_va is None:
            # not given: a storage unit's rating covers its set-point and reactive bound
            bess_rated = np.maximum(np.abs(p_bess), q_bess)
        else:
            bess_rated = _vector(inputs.bess_s_rated_va, nb, "bess_s_rated_va") / s
        p_max = _vector(inputs.dg_p_max_w, nd, "dg_p_max_w") / s
        dg_rated = p_max if inputs.dg_s_rated_va is None else _vector(
            inputs.dg_s_rated_va, nd, "dg_s_rated_va") / s  # fmt: skip
        q_dg = (
            dg_rated
            if inputs.dg_q_max_var is None
            else _vector(inputs.dg_q_max_var, nd, "dg_q_max_var") / s
        )
        pv_rated = _vector(inputs.pv_s_rated_va, npv, "pv_s_rated_va") / s
        w_rated = _vector(inputs.wind_s_rated_va, nw, "wind_s_rated_va") / s
        q_pv = (
            pv_rated
            if inputs.pv_q_max_var is None
            else _vector(inputs.pv_q_max_var, npv, "pv_q_max_var") / s
        )
        q_w = (
            w_rated
            if inputs.wind_q_max_var is None
            else _vector(inputs.wind_q_max_var, nw, "wind_q_max_var") / s
        )
        p_avail = _vector(inputs.pv_p_avail_w, npv, "pv_p_avail_w")
        w_avail = _vector(inputs.wind_p_avail_w, nw, "wind_p_avail_w")
        p_lo = np.r_[np.zeros(ninv), p_bess, np.zeros(nd)]
        p_hi = np.r_[p_avail / s, w_avail / s, p_bess, p_max]
        q_hi = np.r_[q_pv, q_w, q_bess, q_dg]
        circle = self._circle
        s_rated = np.r_[pv_rated, w_rated, dg_rated]
        # p, |q| <= s follow from the circle; as bounds they fix a unit rated 0 at exactly 0
        p_hi[circle] = np.minimum(p_hi[circle], s_rated)
        q_hi[circle] = np.minimum(q_hi[circle], s_rated)
        # a control fixed at zero has no circle: a row of zero gradient at its bound of 0
        free_ctl = (p_hi[circle] > 0) | (q_hi[circle] > 0)
        circle_hi = np.where(free_ctl, s_rated**2, np.inf)
        c1 = _vector(costs.c1, 1 + ng, "c1")
        c2 = _vector(costs.c2, 1 + ng, "c2") * s
        cq = None if costs.cq is None else _vector(costs.cq, ng, "cq") * s
        plb, qlb = self._load_share @ pl, self._load_share @ ql
        zip_pu = plb[self._zip] + 1j * qlb[self._zip]
        plb[self._zip] = qlb[self._zip] = 0.0  # a ZIP branch's row: its power minus f(u) P_0
        lbx, ubx, lbg, ubg = self._bounds(p_lo, p_hi, q_hi, plb, qlb, circle_hi)
        export = (costs.c1_export, costs.source_c2_export * s)
        par = self.parameters(inputs.source_v_pu, inputs.source_u2, inputs.source_u2_angle_rad,
                              c1, c2, zip_pu, cq, export)  # fmt: skip
        e = self._source_e(par)
        if inputs.start is None:  # I_e = 0: a switch's ends start at the same voltage
            v0 = inputs.source_v_pu * self._e_node
            v0[self._source.nodes] = e  # with its negative sequence: I_s = 0, no Y_s in ∎f(x0)
            i_s = self._source_current(v0, e)
            x0 = np.zeros(self.layout.nx)
            x0[self.layout.x_vr], x0[self.layout.x_vi] = v0.real, v0.imag
            x0[self.layout.x_isr], x0[self.layout.x_isi] = i_s.real, i_s.imag
        else:
            x0 = self._start_from(inputs.start, pl + 1j * ql, p_bess, e)
        tied = np.r_[self._grounded, self._n + self._grounded]
        x0[tied] = lbx[tied] = ubx[tied] = 0.0  # V = 0 at an ideal ground
        return StageNLP(
            x0=x0, par=par, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg,
            pv_s_rated_va=pv_rated * s, pv_p_avail_w=p_avail, pv_q_max_var=q_pv * s,
            wind_s_rated_va=w_rated * s, wind_p_avail_w=w_avail, wind_q_max_var=q_w * s,
            dg_p_max_w=p_max * s, dg_s_rated_va=dg_rated * s, dg_q_max_var=q_dg * s,
            bess_p_set_w=p_bess * s, bess_q_max_var=q_bess * s, bess_s_rated_va=bess_rated * s,
        )  # fmt: skip

    def _bounds(
        self,
        p_lo: FloatArray,
        p_hi: FloatArray,
        q_hi: FloatArray,
        plb: FloatArray,
        qlb: FloatArray,
        circle_hi: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """``lbx, ubx, lbg, ubg`` of one scenario (per unit): the controls' boxes, the load
        branches' powers, the voltage pairs, the circles and every rated row at 1."""
        layout = self.layout
        lo, hi = self._vpn2
        lbx = np.full(layout.nx, -np.inf)
        ubx = np.full(layout.nx, np.inf)
        lbx[layout.x_gp], ubx[layout.x_gp] = p_lo, p_hi
        lbx[layout.x_gq], ubx[layout.x_gq] = -q_hi, q_hi
        lbx[layout.x_p_imp] = lbx[layout.x_p_exp] = 0.0  # import and export nonnegative
        lbg = np.full(layout.n_g, -np.inf)
        ubg = np.full(layout.n_g, np.inf)
        lbg[layout.g_kcl] = ubg[layout.g_kcl] = 0.0
        lbg[layout.g_load_p] = ubg[layout.g_load_p] = plb
        lbg[layout.g_load_q] = ubg[layout.g_load_q] = qlb
        lbg[layout.g_gen_p] = ubg[layout.g_gen_p] = 0.0
        lbg[layout.g_gen_q] = ubg[layout.g_gen_q] = 0.0
        lbg[layout.g_vpn2], ubg[layout.g_vpn2] = lo, hi
        ubg[layout.g_circle] = circle_hi
        ubg[layout.g_trafo_power] = 1.0
        lbg[layout.g_split] = ubg[layout.g_split] = 0.0
        ubg[layout.g_line] = 1.0
        return lbx, ubx, lbg, ubg

    def read_result(
        self,
        nlp: StageNLP,
        x: FloatArray,
        f: float,
        status: str,
        iterations: int,
        t_solve_s: float,
    ) -> OPFResult:
        """The :class:`OPFResult` of ``x``, this stage's block of a solution of the scenario
        ``nlp`` (``f``: its objective as solved, per unit; ``status``, ``iterations`` and
        ``t_solve_s``: the solve's)."""
        layout, s = self.layout, self.s_base_va
        p_src = float(self._p_source(x, nlp.par))
        objective = f
        if self.export_split:  # the source's cost of p alone, without the barrier's slack
            xf = x.copy()
            xf[layout.x_p_imp] = max(p_src, 0.0)
            xf[layout.x_p_exp] = max(-p_src, 0.0)
            objective = float(self._f(xf, nlp.par))
        p, q = x[layout.x_gp] * s, x[layout.x_gq] * s
        pv, wind, bess, dg = self.control_kinds
        return OPFResult(
            status=status,
            objective=objective * s,
            iterations=iterations,
            t_solve_s=t_solve_s,
            v=self._grounded_voltages(x) * self._vb,
            pv_p_w=p[pv],
            pv_q_var=q[pv],
            source_p_w=p_src * s,
            dg_p_w=p[dg],
            dg_q_var=q[dg],
            pv_s_rated_va=nlp.pv_s_rated_va,
            wind_p_w=p[wind],
            wind_q_var=q[wind],
            wind_s_rated_va=nlp.wind_s_rated_va,
            dg_s_rated_va=nlp.dg_s_rated_va,
            dg_q_max_var=nlp.dg_q_max_var,
            bess_p_w=p[bess],
            bess_q_var=q[bess],
            bess_q_max_var=nlp.bess_q_max_var,
            pv_p_avail_w=nlp.pv_p_avail_w,
            pv_q_max_var=nlp.pv_q_max_var,
            wind_p_avail_w=nlp.wind_p_avail_w,
            wind_q_max_var=nlp.wind_q_max_var,
            dg_p_max_w=nlp.dg_p_max_w,
            bess_p_set_w=nlp.bess_p_set_w,
            bess_s_rated_va=nlp.bess_s_rated_va,
        )

    def _grounded_voltages(self, x: FloatArray) -> NDArray[np.complex128]:
        """The node voltages (per unit) of the NLP's solution ``x``, each ideal ground's set
        from its own KCL row on the full ``Y_state`` with the devices' currents of ``x``: the
        NLP holds it at 0 without a row, the stored ``Y_state`` keeps its grounding element, so
        at 0 the stored label would miss Kirchhoff's law there by the whole ground current. The
        voltage moves by that current times the element's impedance (nV)."""
        g = self._grounded
        layout = self.layout
        v = (x[layout.x_vr] + 1j * x[layout.x_vi]).astype(np.complex128)
        if g.size:
            y, cl, cg = self._ground_rows
            il = x[layout.x_lr] + 1j * x[layout.x_li]
            ig = x[layout.x_gr] + 1j * x[layout.x_gi]
            r = y @ v + cl @ il - cg @ ig
            v[g] -= np.linalg.solve(y[:, g].toarray(), r)  # the rows are linear in v
        return v


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class StageNLP:
    """One scenario on a network state's NLP (:meth:`OPFProblem.stage_nlp`): its start,
    parameters and bounds, per unit in the stage's layout, and the limits its result reports
    (SI, as :class:`OPFResult`)."""

    x0: FloatArray
    par: FloatArray
    lbx: FloatArray
    ubx: FloatArray
    lbg: FloatArray
    ubg: FloatArray
    pv_s_rated_va: FloatArray
    pv_p_avail_w: FloatArray
    pv_q_max_var: FloatArray
    wind_s_rated_va: FloatArray
    wind_p_avail_w: FloatArray
    wind_q_max_var: FloatArray
    dg_p_max_w: FloatArray
    dg_s_rated_va: FloatArray
    dg_q_max_var: FloatArray
    bess_p_set_w: FloatArray
    bess_q_max_var: FloatArray
    bess_s_rated_va: FloatArray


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


@dataclass(frozen=True, slots=True, kw_only=True)
class SolveInputs:
    """The inputs of one :meth:`OPFProblem.solve`, structured: the source's voltage and negative
    sequence, the loads' and the own units' powers, each kind of control's limits, the costs and
    the optional power-flow start. :meth:`OPFProblem.solve` keeps its keyword arguments and
    builds one of these to delegate, so existing callers are unchanged."""

    source_v_pu: float
    """The source's voltage magnitude (pu)."""
    load_p_w: ArrayLike
    """Each load's active power (W), in :attr:`OPFProblem.load_names` order."""
    load_q_var: ArrayLike
    """Each load's reactive power (var)."""
    pv_p_avail_w: ArrayLike
    """Each PV unit's available power (W), in :attr:`OPFProblem.pv_names` order."""
    pv_s_rated_va: ArrayLike
    """Each PV unit's inverter rating (VA)."""
    costs: Costs
    """The objective's coefficients (:class:`Costs`)."""
    pv_q_max_var: ArrayLike | None = None
    """Each PV unit's reactive limit (var); None: the rating alone."""
    start: PowerFlowStart | None = None
    """A power-flow solution of the same scenario to start from; None: the flat start."""
    bess_p_w: ArrayLike = ()
    """Each storage unit's active set-point (W), in :attr:`OPFProblem.bess_names` order."""
    dg_p_max_w: ArrayLike = ()
    """Each DG's available capacity (W), in :attr:`OPFProblem.dg_names` order."""
    source_u2: float = 0.0
    """The source's negative-sequence ratio (0: balanced)."""
    source_u2_angle_rad: float | None = None
    """The negative sequence's angle (rad); None: 0."""
    wind_p_avail_w: ArrayLike = ()
    """Each wind unit's available power (W), in :attr:`OPFProblem.wind_names` order."""
    wind_s_rated_va: ArrayLike = ()
    """Each wind unit's inverter rating (VA)."""
    wind_q_max_var: ArrayLike | None = None
    """Each wind unit's reactive limit (var); None: the rating alone."""
    dg_s_rated_va: ArrayLike | None = None
    """Each DG's capability circle (VA); None: ``dg_p_max_w``."""
    dg_q_max_var: ArrayLike | None = None
    """Each DG's reactive limit (var); None: the circle alone."""
    bess_q_max_var: ArrayLike | None = None
    """Each storage unit's reactive limit (var); None: 0."""
    bess_s_rated_va: ArrayLike | None = None
    """Each storage unit's rating (VA); None: covers set-point and reactive bound."""
    p_fixed_w: ArrayLike = ()
    """Each own unit's active output (W), in :attr:`OPFProblem.fixed_names` order."""
    q_fixed_var: ArrayLike = ()
    """Each own unit's reactive output (var)."""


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
