"""OPF labels of a variant's scenarios, right after each scenario's power flow.

An :class:`OPFLabeller` serves one :class:`VariantRunner`. For a scenario whose power flow gave a
label it builds the :class:`OPFProblem` of the scenario's network state (kept for the last few
states), solves it from a flat start and, if solved, verifies the dispatch in OpenDSS in the
runner's context, which still holds the scenario. A scenario whose power flow ran with its inputs
drawn but gave no label (``off_setpoint``, ``not_converged``) is solved too, from a flat start
alone (no power flow to start from), at the state its power flow reached, or, when its controls
did not settle, at the state they reach with every PV, wind and DG unit at zero
(:meth:`~gridfm_datakit_distr.solve.pf_batch.VariantRunner.settle_no_der`): its OPF's network
state, ``opf_meta.opf_state_id``. The network's own generators, PV systems and storage units
(:attr:`~gridfm_datakit_distr.solve.pf_batch.VariantRunner.native_units`) stay at the power
OpenDSS gives them after the scenario's last solve (after ``settle_no_der`` in its place): fixed
injections of the OPF, no controls, never set. Every scenario gets a row (outputs.md §8):

- the Ipopt status of the solve (``Solve_Succeeded`` is a label once verified);
- ``fixed_feasible`` for a class-A scenario with nothing free: its power flow is the label, already
  solved and checked in OpenDSS, with no NLP built or solved and no second solve (storage units at
  their set-points, no reactive power);
- ``not_supported`` with the reason, for a network outside the OPF's scope (opf.md);
- ``no_free_variable`` for a class-B or class-C scenario with nothing free (not solved);
- ``no_pf_label`` for a scenario whose power flow raised or failed before its draws (not solved);
- ``error`` with the exception, if building, solving or verifying raised.

``opf_class``: ``A`` if the uncontrolled power flow keeps every bounded voltage within the OPF's
bounds, every rated transformer within its ratings (``networks.trafo_thermal_mode``) and every
conductor of every rated line or switch within its ampacity, ``B`` if not, ``C`` without a
power-flow label. The bounds are ``networks.voltage_limits`` in per unit of each pair's nominal
voltage (:func:`~gridfm_datakit_distr.opf.support.vpn_bounds`), and its ``v_nev_max_v`` on each
neutral's voltage to earth.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import EconomicCosts, GenerationConfig
from gridfm_datakit_distr.extract.extract_electrical import unit_models
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.model.pairs import pair_voltages
from gridfm_datakit_distr.model.seeds import scenario_rng
from gridfm_datakit_distr.model.source import Source, source_active_power
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.opf.constraints import (
    line_loadings,
    transformer_loadings,
    voltage_within_bounds,
)
from gridfm_datakit_distr.opf.problem import (
    Costs,
    FloatArray,
    OPFProblem,
    OPFResult,
    PowerFlowStart,
    economic,
    power_base,
)
from gridfm_datakit_distr.opf.support import (
    FIXED_FEASIBLE,
    NO_FREE_VARIABLE,
    OPFBounds,
    build_bounds,
    is_opf_label,
    live_source,
    model_constraints,
    source_cost,
    tiebreak,
    unsupported_reason,
    zip_deviation_w,
)
from gridfm_datakit_distr.opf.support import LABEL_STATUSES as LABEL_STATUSES  # re-exported
from gridfm_datakit_distr.opf.verify import Verification, controls_hold, verify
from gridfm_datakit_distr.scenarios.controls import has_controls
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner

ACTIVE_REL = 1e-6
"""A limit is counted active when the solution is within this relative distance of it."""
NO_FREE_MESSAGE = "PV units all fixed (none, or no power or reactive range): nothing can move"
NO_FREE_DG_MESSAGE = (
    "PV units all fixed (none, or no power or reactive range) and dispatchable generators all "
    "out of service: nothing can move"
)
"""The message when the variant has dispatchable generators (the other one stays unchanged)."""
NO_RETRY_STATUSES = frozenset({"Maximum_WallTime_Exceeded"})
"""Ipopt statuses after which the flat start is not followed by a second solve from the power
flow: a solve that ran out of time could take as long again."""
MAX_CACHED_PROBLEMS = 4
"""OPF problems kept, those of the most recent states (about 6.5 MiB each on IEEE 13): with
regulators nearly every scenario meets a new state."""


@dataclass(frozen=True, slots=True, eq=False)
class OPFRow:
    """The OPF of one scenario."""

    scenario_id: int
    status: str
    opf_class: str
    message: str | None = None
    result: OPFResult | None = None
    verification: Verification | None = None
    curtailment_w: float | None = None
    """The renewable curtailment of a label (:func:`is_opf_label`), ``sum(min(p_avail, s_rated)
    - p_opf)`` over the PV and wind units (W): the power the OPF leaves unused of what each
    inverter could inject; None without a label."""
    costs: Costs | None = None
    """The scenario's cost coefficients (source first, then the PV units, the wind units, the
    storage units, the DG)."""
    q_max_var: FloatArray | None = None
    """The largest |q| each PV unit, wind unit, storage unit, then DG could dispatch (var)."""
    active: tuple[int, int, int] | None = None
    """Limits active at a label's solution: voltages at their lower and upper bounds,
    transformers and rated lines or switches at their rating (within :data:`ACTIVE_REL` of the
    bound); None without a label."""
    start: str | None = None
    """``flat``, or ``power_flow`` when the flat start did not solve and the label comes from a
    second solve started at the scenario's power flow."""
    state_id: str | None = None
    """The network state of the OPF (``opf_meta.opf_state_id``): the scenario's, or for a class-C
    scenario without one the state :meth:`~gridfm_datakit_distr.solve.pf_batch.VariantRunner.
    settle_no_der` reached; None without either."""


class OPFLabeller:
    """The OPF labels of one runner's scenarios."""

    def __init__(
        self,
        runner: VariantRunner,
        config: GenerationConfig,
        *,
        cost_rng: Callable[[int], np.random.Generator] | None = None,
    ) -> None:
        self.runner = runner
        self.cost_rng = cost_rng
        """The ``"opf_costs"`` stream of a scenario id for ``sampled`` costs; None: the snapshot
        scenario's (:func:`scenario_rng`)."""
        self.seed = config.settings.seed
        opf = config.opf
        if opf is None:
            raise ValueError("OPF labels need the config's opf section")
        self.costs = opf.costs
        self.time_limit_s = opf.time_limit_s
        self.zip_objective = opf.zip_objective
        self.source_power_at = opf.source_power_at
        self.trafo_thermal_mode = config.networks.trafo_thermal_mode
        model = runner.model
        self.reason = unsupported_reason(model, unit_models=unit_models(runner.ctx))
        """Why the network is outside the OPF's scope; None inside."""
        units = runner.pv.units if runner.pv is not None else ()
        self.units = units
        index = {e.name: e.idx for e in model.elements}
        self.pv_idx = np.array([index[u.generator] for u in units], dtype=np.int32)
        self.s_rated_va = np.array([u.s_rated_va for u in units], dtype=np.float64)
        self.wind_units = runner.wind.units if runner.wind is not None else ()
        self.wind_idx = np.array([index[u.generator] for u in self.wind_units], dtype=np.int32)
        self.wind_s_rated_va = np.array([u.s_rated_va for u in self.wind_units], dtype=np.float64)
        self.dg_units = runner.dg.units if runner.dg is not None else ()
        self.dg_idx = np.array([index[u.generator] for u in self.dg_units], dtype=np.int32)
        self.bess_units = runner.storage.units if runner.storage is not None else ()
        self.bess_idx = np.array([index[u.generator] for u in self.bess_units], dtype=np.int32)
        ratings = np.r_[
            self.s_rated_va,
            self.wind_s_rated_va,
            [u.s_rated_va for u in self.bess_units],
            [u.s_rated_va for u in self.dg_units],
        ]
        self.s_ref_va = ratings.astype(np.float32).astype(np.float64)
        """Each control's ``scenarios/der.s_rated_va`` as stored (float32; PV, wind, storage,
        DG): the scale of the ``economic`` tie-break, which the stored tables then reproduce
        exactly."""
        limits = config.networks.voltage_limits
        self.limits_pu = (limits.vmin_pu, limits.vmax_pu)
        self.v_nev_max_v = limits.resolved_v_nev_max_v()
        """The cap (V) on each neutral's voltage to earth; None: none."""
        self.source = None if self.reason is not None else read_source(runner.ctx, model)
        self.s_base_va = power_base([abs(complex(c.p_w, c.q_var)) for c in runner.customers])
        """Power base of the NLP's scaling, from the customers' nominal loads."""
        self.bounds = build_bounds(model, *self.limits_pu, self.s_base_va, self.v_nev_max_v,
                                   self.trafo_thermal_mode, runner.native_units)  # fmt: skip
        """The OPF's bounds on the variant: each scenario's class, the check of a fixed one."""
        self._problems: BoundedCache[tuple[str, bool], OPFProblem] = BoundedCache(
            MAX_CACHED_PROBLEMS
        )
        """By state and whether the source's power splits into import and export."""
        self._live_source: Source | None = None
        """The source without its nodes tied to ideal ground, as the NLP's (:func:`live_source`)."""

    def label(self, o: ScenarioOutcome) -> OPFRow:
        """The OPF row of scenario ``o``, run right after ``runner.run`` returned it."""
        row = self._label(o)
        return row if row.state_id is not None else replace(row, state_id=o.state_id)

    def _label(self, o: ScenarioOutcome) -> OPFRow:
        labelled = o.pf_status == "converged" and o.v is not None and o.state_id is not None
        # the model at the scenario's state (Yprims at its taps), looked up once
        model = self.runner.state_model(str(o.state_id)) if labelled else None
        opf_class = self._class(o.v, model) if model is not None and o.v is not None else "C"
        costs = self.costs_of(o.scenario_id)
        if self.reason is not None:
            return OPFRow(o.scenario_id, "not_supported", opf_class, self.reason, costs=costs)
        if model is None and (o.pf_status == "error" or not o.inputs_drawn):
            return OPFRow(o.scenario_id, "no_pf_label", opf_class, costs=costs)
        p_avail = o.pv_p_avail_w if o.pv_p_avail_w is not None else np.zeros(0)
        bess = o.bess_p_w if o.bess_p_w is not None else np.zeros(0)
        bess_q = self.runner.storage.q_max_var(bess) if self.runner.storage else np.zeros(0)
        # each DG's available capacity a · P^max (W): the bound of its p; its circle and |q|
        dg_max = o.dg_p_avail_w if o.dg_p_avail_w is not None else np.zeros(0)
        dg_s, dg_q = self.runner.dg.limits(dg_max) if self.runner.dg else (dg_max, dg_max)
        q_max = o.pv_q_max_var if o.pv_q_max_var is not None else np.zeros(0)
        w_avail = o.wind_p_avail_w if o.wind_p_avail_w is not None else np.zeros(0)
        w_q_max = o.wind_q_max_var if o.wind_q_max_var is not None else np.zeros(0)
        own_p = o.native_p_w if o.native_p_w is not None else np.zeros(0)
        own_q = o.native_q_var if o.native_q_var is not None else np.zeros(0)
        free = (  # the placed units alone: the network's own are fixed
            np.any((p_avail > 0) | (q_max > 0))
            or np.any((w_avail > 0) | (w_q_max > 0))
            or np.any(dg_max > 0)
            or np.any(bess_q > 0)
        )
        limits = np.r_[q_max, w_q_max, bess_q, dg_q]
        if opf_class != "A" and not free:
            # No free variable: the NLP is the power flow's square system, which Ipopt solves while
            # ignoring the bounds (`Feasible_Point_Found`); the violation stands by construction.
            message = NO_FREE_DG_MESSAGE if self.dg_units else NO_FREE_MESSAGE
            if self.wind_units:
                message = message.replace("PV units", "PV and wind units", 1)
            return OPFRow(o.scenario_id, NO_FREE_VARIABLE, opf_class, message, costs=costs)
        # the power flow injects nothing either (otherwise Ipopt decides, as for any scenario)
        outputs = (o.pv_p_w, o.pv_q_var, o.wind_p_w, o.wind_q_var, o.dg_p_w)
        idle = not any(np.any(a) for a in outputs if a is not None)
        state_id = None if o.state_id is None else str(o.state_id)
        try:
            if model is None:  # class C: the state its power flow reached, else one without DER
                if state_id is None:
                    state, model = self._settle_no_der(o)
                    state_id = state.state_id
                    settled_p, settled_q = self.runner.native_outputs()  # None: no own units
                    if settled_p is not None and settled_q is not None:
                        own_p, own_q = settled_p, settled_q
                else:
                    model = self.runner.state_model(state_id)
            elif not free and idle:
                return self._fixed(o, costs, limits, model)
            assert state_id is not None  # labelled, or class C at a state
            problem = self.problem(state_id, costs.export_split)

            bess_s_rated = np.array([u.s_rated_va for u in self.bess_units], dtype=np.float64)

            def solve(start: PowerFlowStart | None = None) -> OPFResult:
                return problem.solve(
                    source_v_pu=o.source_v_pu, load_p_w=o.load_p_w, load_q_var=o.load_q_var,
                    pv_p_avail_w=p_avail, pv_s_rated_va=self.s_rated_va, costs=costs,
                    pv_q_max_var=q_max, start=start, bess_p_w=bess, dg_p_max_w=dg_max,
                    source_u2=o.source_u2, source_u2_angle_rad=o.source_u2_angle_rad,
                    wind_p_avail_w=w_avail, wind_s_rated_va=self.wind_s_rated_va,
                    wind_q_max_var=w_q_max, dg_s_rated_va=dg_s, dg_q_max_var=dg_q,
                    bess_q_max_var=bess_q, bess_s_rated_va=bess_s_rated,
                    p_fixed_w=own_p, q_fixed_var=own_q,
                )  # fmt: skip

            result = solve()
            start = "flat"
            note: str | None = None
            retry = not result.solved and result.status not in NO_RETRY_STATUSES
            if retry and labelled and o.v is not None:
                # A second solve from the power-flow solution, a feasible point when the scenario
                # is of class A: from the flat start Ipopt can end such a scenario infeasible or
                # unfinished (seen on IEEE 13, 34, 123). Class C has no power flow to start from.
                empty, w_empty = np.zeros(len(self.units)), np.zeros(len(self.wind_units))
                n_dg = len(self.dg_units)
                pf = PowerFlowStart(
                    v=o.v,
                    pv_p_w=o.pv_p_w if o.pv_p_w is not None else empty,
                    pv_q_var=o.pv_q_var if o.pv_q_var is not None else empty,
                    dg_p_w=o.dg_p_w if o.dg_p_w is not None else np.zeros(n_dg),
                    dg_q_var=np.zeros(n_dg),
                    wind_p_w=o.wind_p_w if o.wind_p_w is not None else w_empty,
                    wind_q_var=o.wind_q_var if o.wind_q_var is not None else w_empty,
                )
                second = solve(pf)
                if not second.solved:  # keep Ipopt's verdict from the flat start too
                    note = f"flat start: {result.status}"
                result = replace(second, t_solve_s=result.t_solve_s + second.t_solve_s)
                start = "power_flow"
            check = None
            if result.solved:
                check = verify(self.runner.ctx, model, problem.bounds, result)
        except Exception as exc:  # recorded, never dropped
            first = str(exc).splitlines()[0] if str(exc) else ""
            message = f"{type(exc).__name__}: {first}"
            return OPFRow(o.scenario_id, "error", opf_class, message, costs=costs,
                          state_id=state_id)  # fmt: skip
        curtailment: float | None = None
        active: tuple[int, int, int] | None = None
        if is_opf_label(result.status, None if check is None else check.verified):
            # what each inverter can inject: its available power, clipped at its rating
            rated = np.r_[self.s_rated_va, self.wind_s_rated_va]
            p_max = np.minimum(np.r_[p_avail, w_avail], rated)
            curtailment = float(np.sum(p_max - np.r_[result.pv_p_w, result.wind_p_w]))
            active = self._active(problem.bounds, result.v, model)
        return OPFRow(
            o.scenario_id, result.status, opf_class, note, result, check, curtailment, costs,
            limits, active, start, state_id,
        )  # fmt: skip

    def _settle_no_der(self, o: ScenarioOutcome) -> tuple[NetworkState, ElectricalModel]:
        return self.runner.settle_no_der(split_scenario_id(o.scenario_id)[2], o)

    def _fixed(
        self, o: ScenarioOutcome, costs: Costs, q_max: FloatArray, model: ElectricalModel
    ) -> OPFRow:
        """The :data:`FIXED_FEASIBLE` row of ``o`` (``model``: at its state): its power flow,
        every control at zero but the storage units, at their set-points without reactive power
        (``q_max``: the controls' reactive limits, PV, wind, storage, DG)."""
        assert o.v is not None
        assert self.source is not None
        if self._live_source is None:  # inside label's try: a bad source is recorded per scenario
            self._live_source = live_source(self.runner.model, self.source)
        t0 = time.perf_counter()
        p_src = source_active_power(self._live_source, o.v, o.source_v_pu, o.source_u2,
                                    o.source_u2_angle_rad, at=self.source_power_at)  # fmt: skip
        n_pv, n_wind, n_dg = len(self.units), len(self.wind_units), len(self.dg_units)
        n_bess = len(self.bess_units)
        bess = o.bess_p_w if o.bess_p_w is not None else np.zeros(0)
        objective = source_cost(p_src, costs.c1[0], costs.c2[0], costs.c1_export,
                                costs.source_c2_export)  # fmt: skip
        objective += costs.c1[1 + n_pv + n_wind : 1 + n_pv + n_wind + n_bess] @ bess
        objective += costs.c2[1 + n_pv + n_wind : 1 + n_pv + n_wind + n_bess] @ bess**2
        if self.zip_objective == "loss_aware":
            names = self.runner.load_elements
            objective -= costs.c1[0] * zip_deviation_w(model, o.v, names, o.load_p_w)
        p_avail = o.pv_p_avail_w if o.pv_p_avail_w is not None else np.zeros(0)
        w_avail = o.wind_p_avail_w if o.wind_p_avail_w is not None else np.zeros(0)
        dg_max = o.dg_p_avail_w if o.dg_p_avail_w is not None else np.zeros(0)
        pv_q_max = o.pv_q_max_var if o.pv_q_max_var is not None else np.zeros(0)
        w_q_max = o.wind_q_max_var if o.wind_q_max_var is not None else np.zeros(0)
        bess_s_rated = np.array([u.s_rated_va for u in self.bess_units], dtype=np.float64)
        result = OPFResult(
            status=FIXED_FEASIBLE,
            objective=float(objective),
            iterations=0,
            t_solve_s=time.perf_counter() - t0,
            v=o.v,
            pv_p_w=np.zeros(n_pv),
            pv_q_var=np.zeros(n_pv),
            source_p_w=p_src,
            dg_p_w=np.zeros(n_dg),
            dg_q_var=np.zeros(n_dg),
            pv_s_rated_va=self.s_rated_va,
            wind_p_w=np.zeros(n_wind),
            wind_q_var=np.zeros(n_wind),
            wind_s_rated_va=self.wind_s_rated_va,
            dg_s_rated_va=np.zeros(n_dg),
            dg_q_max_var=np.zeros(n_dg),
            bess_p_w=bess,
            bess_q_var=np.zeros(n_bess),
            bess_q_max_var=q_max[n_pv + n_wind : n_pv + n_wind + n_bess],
            pv_p_avail_w=p_avail,
            pv_q_max_var=pv_q_max,
            wind_p_avail_w=w_avail,
            wind_q_max_var=w_q_max,
            dg_p_max_w=dg_max,
            bess_p_set_w=bess,
            bess_s_rated_va=bess_s_rated,
        )
        # No second solve: o is OpenDSS's converged solution at its setpoints, every PV unit and DG
        # at zero in the context, and class A checked every bound on o.v, more tightly than verify.
        ctx = self.runner.ctx
        hold = controls_hold(ctx, model.variant_id) if has_controls(ctx) else None
        check = Verification(True, None, True, 0.0, 0.0, hold)
        active = self._active(self.bounds, o.v, model)
        return OPFRow(
            o.scenario_id, FIXED_FEASIBLE, "A", None, result, check, 0.0, costs, q_max, active,
        )  # fmt: skip

    def _active(
        self, bounds: OPFBounds, v: NDArray[np.complex128], model: ElectricalModel
    ) -> tuple[int, int, int]:
        """Counts of the voltage bounds and of the ratings of transformers, lines and switches
        in ``bounds`` active at the voltages ``v`` of the state ``model``."""
        vpn = np.abs(pair_voltages(v, bounds.pairs))
        # a lower bound of 0 (a capped neutral) is none, as in the NLP
        low = int(np.sum((bounds.vpn_lo_v > 0) & (vpn <= bounds.vpn_lo_v * (1 + ACTIVE_REL))))
        high = int(np.sum(vpn >= bounds.vpn_hi_v * (1 - ACTIVE_REL)))
        constraints = model_constraints(model, *self.limits_pu, self.v_nev_max_v)
        names, lines = set(bounds.transformer_names), set(bounds.line_names)
        loading = transformer_loadings(constraints.transformers, v, bounds.trafo_thermal_mode)
        line_load = line_loadings(constraints.lines, v)
        at_rating = sum(x >= 1 - ACTIVE_REL for name, x in loading.items() if name in names)
        at_rating += sum(x >= 1 - ACTIVE_REL for name, x in line_load.items() if name in lines)
        return low, high, int(at_rating)

    def costs_of(self, sid: int) -> Costs:
        """The cost coefficients of scenario ``sid`` (source, PV units, wind units, storage units,
        DG): the preset ``economic`` with its tie-break (:func:`~gridfm_datakit_distr.opf.support.
        tiebreak` of each control's rating; no ``c2`` on a storage unit, whose active power is
        fixed), or ``sampled`` drawn from the scenario's ``"opf_costs"`` stream (source c1, c2,
        then c1 and c2 per PV unit, then c1 and c2 per DG, then c1 and c2 per wind unit: each kind
        added after the others leaves their draws unchanged); storage units cost nothing. Either
        way the source's export costs ``export_price_ratio`` times its ``c1`` per W, with no
        ``c2``."""
        n, n_dg, spec = len(self.units), len(self.dg_units), self.costs
        n_wind, n_bess = len(self.wind_units), len(self.bess_units)
        if isinstance(spec, EconomicCosts):
            base = economic(n + n_wind, n_dg, n_bess)  # PV and wind both at 0
            p2 = tiebreak(spec.p_tiebreak_pu, self.s_ref_va)
            p2[n + n_wind : n + n_wind + n_bess] = 0.0
            cq = tiebreak(spec.q_tiebreak_pu, self.s_ref_va)
            c1e = spec.export_price_ratio * float(base.c1[0])
            return Costs(c1=base.c1, c2=np.r_[base.c2[0], p2], cq=cq, source_c1_export=c1e)
        if self.cost_rng is not None:
            rng = self.cost_rng(sid)
        else:
            s = split_scenario_id(sid)[2]
            rng = scenario_rng(self.seed, self.runner.net, self.runner.k, s, "opf_costs")
        source = [float(spec.source_c1.sample(rng)), float(spec.source_c2.sample(rng))]
        c1 = [float(spec.pv_c1.sample(rng)) for _ in range(n)]
        c2 = [float(spec.pv_c2.sample(rng)) for _ in range(n)]
        dg1 = [float(spec.dg_c1.sample(rng)) for _ in range(n_dg)]  # after: PV draws unchanged
        dg2 = [float(spec.dg_c2.sample(rng)) for _ in range(n_dg)]
        w1 = [float(spec.wind_c1.sample(rng)) for _ in range(n_wind)]  # last: the others unchanged
        w2 = [float(spec.wind_c2.sample(rng)) for _ in range(n_wind)]
        none = [0.0] * n_bess
        return Costs(
            c1=np.array([source[0], *c1, *w1, *none, *dg1]),
            c2=np.array([source[1], *c2, *w2, *none, *dg2]),
            source_c1_export=spec.export_price_ratio * source[0],
        )

    def problem(self, state_id: str, split: bool) -> OPFProblem:
        """The problem of the network state ``state_id`` (its model known to the runner) and the
        source's export ``split``, kept in a bounded cache."""
        return self._problems.get_or_set(
            (state_id, split), lambda: self._new_problem(state_id, split)
        )

    def _new_problem(self, state_id: str, split: bool) -> OPFProblem:
        assert self.source is not None
        model = self.runner.state_model(state_id)
        problem = OPFProblem(model, self.source, *self.limits_pu, self.time_limit_s, self.s_base_va,
                             self.v_nev_max_v, zip_objective=self.zip_objective,
                             source_power_at=self.source_power_at,
                             trafo_thermal_mode=self.trafo_thermal_mode,
                             export_split=split, fixed_der=self.runner.native_units)  # fmt: skip
        runner = self.runner
        loads = runner.load_elements
        pv = tuple(u.generator for u in (runner.pv.units if runner.pv is not None else ()))
        wind = tuple(u.generator for u in self.wind_units)
        bess = tuple(u.generator for u in self.bess_units)
        dg = tuple(u.generator for u in self.dg_units)
        names = (problem.load_names, problem.pv_names, problem.wind_names, problem.bess_names,
                 problem.dg_names, problem.fixed_names)  # fmt: skip
        if names != (loads, pv, wind, bess, dg, runner.native_units):
            raise ValueError("the OPF's loads or DER units differ from the scenario's")
        return problem

    def _class(self, v: NDArray[np.complex128], model: ElectricalModel) -> str:
        """``A`` when the uncontrolled power flow keeps every voltage within its bounds, every
        coil of a rated transformer within its share of the rating
        (:func:`~gridfm_datakit_distr.opf.support.transformer_loading`, in
        ``networks.trafo_thermal_mode``) and every conductor of a rated line or switch within its
        ampacity (:func:`~gridfm_datakit_distr.opf.support.line_loading`), ``B`` otherwise;
        ``model`` at the scenario's state."""
        b = self.bounds
        inside = voltage_within_bounds(v, b.pairs, b.vpn_lo_v, b.vpn_hi_v)
        constraints = model_constraints(model, *self.limits_pu, self.v_nev_max_v)
        mode = b.trafo_thermal_mode
        loading = transformer_loadings(constraints.transformers, v, mode)
        line_load = line_loadings(constraints.lines, v)
        rated = all(x <= 1.0 for x in loading.values()) and all(
            x <= 1.0 for x in line_load.values()
        )
        return "A" if inside and rated else "B"

    def tables(self, rows: Sequence[OPFRow]) -> dict[str, pa.Table]:
        """``opf/opf_meta`` for every row; ``opf/opf_der`` (the PV units, the wind units, the
        storage units, then the DG: the rows of ``scenarios/der``) and ``opf/opf_node_results``
        for the labels (:func:`is_opf_label`: verified)."""
        meta = [
            {
                "scenario_id": r.scenario_id,
                "opf_status": r.status,
                "opf_message": r.message,
                "opf_class": r.opf_class,
                "cost_preset": self.costs.preset,
                "source_c1": float(r.costs.c1[0]) if r.costs is not None else None,
                "source_c2": float(r.costs.c2[0]) if r.costs is not None else None,
                "source_c1_export": r.costs.c1_export if r.costs is not None else None,
                "source_c2_export": r.costs.source_c2_export if r.costs is not None else None,
                "objective": None if r.result is None else r.result.objective,
                "source_p_w": None if r.result is None else r.result.source_p_w,
                "iterations": None if r.result is None else r.result.iterations,
                "t_solve_s": None if r.result is None else r.result.t_solve_s,
                "curtailment_w": r.curtailment_w,
                "verified": None if r.verification is None else r.verification.verified,
                "verify_reason": None if r.verification is None else r.verification.reason,
                "verify_max_dv_pu": None if r.verification is None else r.verification.max_dv_pu,
                "verify_max_bound_excess_pu": None
                if r.verification is None
                else r.verification.max_bound_excess_pu,
                "controls_hold": None if r.verification is None else r.verification.controls_hold,
                "n_vmin_active": None if r.active is None else r.active[0],
                "n_vmax_active": None if r.active is None else r.active[1],
                "n_rating_active": None if r.active is None else r.active[2],
                "opf_start": r.start,
                "opf_state_id": r.state_id,
            }
            for r in rows
        ]
        out = {"opf/opf_meta": pa.Table.from_pylist(meta, schema=schema.OPF_META)}
        der_idx = np.r_[self.pv_idx, self.wind_idx, self.bess_idx, self.dg_idx].astype(np.int32)
        n_nodes = self.runner.model.n_nodes
        # one table per output, of the labels' arrays concatenated
        sids: list[int] = []
        p, q, q_max, c1, c2, v = [], [], [], [], [], []
        for r in rows:
            if (
                r.result is None
                or r.verification is None
                or not is_opf_label(r.status, r.verification.verified)
            ):
                continue
            assert r.costs is not None
            assert r.q_max_var is not None
            sids.append(r.scenario_id)
            res = r.result
            p.append(np.r_[res.pv_p_w, res.wind_p_w, res.bess_p_w, res.dg_p_w])
            q.append(np.r_[res.pv_q_var, res.wind_q_var, res.bess_q_var, res.dg_q_var])
            q_max.append(r.q_max_var)
            c1.append(r.costs.c1[1:])
            c2.append(r.costs.c2[1:])
            v.append(r.result.v)
        ids = np.array(sids, dtype=np.int64)
        out["opf/opf_der"] = pa.table(
            {
                "scenario_id": np.repeat(ids, der_idx.size),
                "element_idx": np.tile(der_idx, ids.size),
                "p_w": _cat(p),
                "q_var": _cat(q),
                "q_max_var": _cat(q_max),
                "c1": _cat(c1),
                "c2": _cat(c2),
            }
        ).cast(schema.OPF_DER)
        voltages = _cat(v)
        out["opf/opf_node_results"] = pa.table(
            {
                "scenario_id": np.repeat(ids, n_nodes),
                "node_idx": np.tile(np.arange(n_nodes, dtype=np.int32), ids.size),
                "v_re": voltages.real,
                "v_im": voltages.imag,
            }
        ).cast(schema.NODE_RESULTS)
        return out


def _cat(parts: Sequence[NDArray[Any]]) -> NDArray[Any]:
    return np.concatenate(parts) if parts else np.zeros(0)
