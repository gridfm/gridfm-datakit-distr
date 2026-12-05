"""OPF labels of a variant's scenarios, right after each scenario's power flow.

An :class:`OPFLabeller` serves one :class:`VariantRunner`. For a scenario whose power flow gave a
label it builds the :class:`OPFProblem` of the scenario's network state (kept for the last few
states), solves it from a flat start and, if solved, verifies the dispatch in OpenDSS in the
runner's context, which still holds the scenario. Every scenario gets a row (outputs.md §8):

- the Ipopt status of the solve (``Solve_Succeeded`` is a label);
- ``fixed_feasible`` for a class-A scenario with nothing free: its power flow is the label, verified
  in OpenDSS, with no NLP built or solved;
- ``not_supported`` with the reason, for a network outside the OPF's scope (opf.md);
- ``no_pf_label`` for a scenario without a power-flow label (not solved);
- ``error`` with the exception, if building, solving or verifying raised.

``opf_class``: ``A`` if the uncontrolled power flow keeps every phase-to-neutral voltage within the
OPF's bounds, every rated transformer within its rating and every conductor of every rated line
or switch within its ampacity, ``B`` if not, ``C`` without a power-flow label. The bounds are
``networks.voltage_limits`` in per unit of each phase node's nominal line-to-neutral voltage.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.extract.source import Source, read_source, scenario_e
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.ground import conventional_zones
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.opf.problem import (
    SOLVED,
    Costs,
    FloatArray,
    OPFProblem,
    OPFResult,
    PowerFlowStart,
    _ideal_grounds,
    economic,
    power_base,
)
from gridfm_datakit_distr.opf.support import (
    line_loading,
    rated_lines,
    transformer_loading,
    unsupported_reason,
    vpn_bounds,
)
from gridfm_datakit_distr.opf.verify import Verifiable, Verification, verify
from gridfm_datakit_distr.scenarios.seeds import ScenarioStream, scenario_rng
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner
from gridfm_datakit_distr.solve.tables import concat_cast

ACTIVE_REL = 1e-6
"""A limit is counted active when the solution is within this relative distance of it."""
NO_FREE_VARIABLE = "no_free_variable"
"""Status of a class-B scenario whose PV units and dispatchable generators are all fixed: none
placed, PV units without available power or a reactive range, generators out of service
(availability 0). Not solved: nothing can move to remove the violation."""
NO_FREE_MESSAGE = "PV units all fixed (none, or no power or reactive range): nothing can move"
NO_FREE_DG_MESSAGE = (
    "PV units all fixed (none, or no power or reactive range) and dispatchable generators all "
    "out of service: nothing can move"
)
"""The message when the variant has dispatchable generators (the other one stays unchanged)."""
FIXED_FEASIBLE = "fixed_feasible"
"""Status of a class-A scenario with nothing free (PV units without available power or a reactive
range, dispatchable generators out of service or absent): the NLP's equations are the power flow's,
whose solution meets every bound, so the power flow at p = q = 0 is the label. Not solved with
Ipopt; verified in OpenDSS and written to ``opf/opf_der`` and ``opf/opf_node_results``."""
LABEL_STATUSES = frozenset({SOLVED, FIXED_FEASIBLE})
"""``opf_status`` values that carry an OPF label (rows in ``opf_der`` and ``opf_node_results``)."""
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
    """``sum(p_pf - p_opf)`` over the PV units (W), against the uncontrolled dispatch."""
    costs: Costs | None = None
    """The scenario's cost coefficients (source first, then the PV units, then the DG)."""
    q_max_var: FloatArray | None = None
    """The largest |q| each PV unit could dispatch (var), then each DG's capacity."""
    active: tuple[int, int, int] | None = None
    """Limits active at the solution: voltages at their lower and upper bounds, transformers and
    rated lines or switches at their rating (within :data:`ACTIVE_REL` of the bound)."""
    start: str | None = None
    """``flat``, or ``power_flow`` when the flat start did not solve and the label comes from a
    second solve started at the scenario's power flow."""


@dataclass(frozen=True, slots=True)
class _FixedBounds:
    """What :func:`verify` reads of an OPF problem, without building one."""

    pv_names: tuple[str, ...]
    dg_names: tuple[str, ...]
    pairs: NDArray[np.int64]
    vpn_lo_v: NDArray[np.float64]
    vpn_hi_v: NDArray[np.float64]
    conventional: list[NDArray[np.int64]]
    transformer_names: tuple[str, ...]
    s_base_va: float
    line_names: tuple[str, ...]


class OPFLabeller:
    """The OPF labels of one runner's scenarios."""

    def __init__(self, runner: VariantRunner, config: GenerationConfig) -> None:
        self.runner = runner
        self.seed = config.settings.seed
        opf = config.labels.opf
        self.preset = opf.costs
        self.sampled = opf.sampled
        self.time_limit_s = opf.time_limit_s
        model = runner.model
        self.reason = unsupported_reason(model)
        """Why the network is outside the OPF's scope; None inside."""
        units = runner.pv.units if runner.pv is not None else ()
        self.units = units
        index = {e.name: e.idx for e in model.elements}
        self.pv_idx = np.array([index[u.generator] for u in units], dtype=np.int32)
        self.s_rated_va = np.array([u.s_rated_va for u in units], dtype=np.float64)
        self.dg_units = runner.dg.units if runner.dg is not None else ()
        self.dg_idx = np.array([index[u.generator] for u in self.dg_units], dtype=np.int32)
        limits = config.networks.voltage_limits
        self.limits_pu = (limits.vmin_pu, limits.vmax_pu)
        self.pairs, self.vpn_lo_v, self.vpn_hi_v = vpn_bounds(model, *self.limits_pu)
        self.source = None if self.reason is not None else read_source(runner.ctx, model)
        self.s_base_va = power_base([abs(complex(c.p_w, c.q_var)) for c in runner.customers])
        """Power base of the NLP's scaling, from the customers' nominal loads."""
        self._problems: dict[str, OPFProblem] = {}
        self._bounds: _FixedBounds | None = None
        self._live_source: Source | None = None
        if self.source is not None:
            rated = [e for e in model.elements
                     if e.enabled and e.element_class == "transformer" and e.rating_va]  # fmt: skip
            self._bounds = _FixedBounds(
                tuple(u.generator for u in units), tuple(u.generator for u in self.dg_units),
                self.pairs, self.vpn_lo_v, self.vpn_hi_v,
                [np.array(z, dtype=np.int64) for z in conventional_zones(model)],
                tuple(sorted(e.name for e in rated)), self.s_base_va,
                tuple(e.name for e in rated_lines(model)),
            )  # fmt: skip
            src = self.source  # without the nodes tied to ideal ground, as the NLP's source
            live = ~np.isin(src.nodes, _ideal_grounds(model))
            self._live_source = Source(src.nodes[live], src.y_s[np.ix_(live, live)], src.e_v[live])

    def label(self, o: ScenarioOutcome) -> OPFRow:
        """The OPF row of scenario ``o``, run right after ``runner.run`` returned it."""
        labelled = o.pf_status == "converged" and o.v is not None and o.state_id is not None
        opf_class = self._class(o.v, str(o.state_id)) if labelled and o.v is not None else "C"
        costs = self.costs_of(o.scenario_id)
        if self.reason is not None:
            return OPFRow(o.scenario_id, "not_supported", opf_class, self.reason, costs=costs)
        if not labelled:
            return OPFRow(o.scenario_id, "no_pf_label", opf_class, costs=costs)
        p_avail = o.pv_p_avail_w if o.pv_p_avail_w is not None else np.zeros(0)
        bess = o.bess_p_w if o.bess_p_w is not None else np.zeros(0)
        # each DG's available capacity a · P^max (W): the bound of its p and q
        dg_max = o.dg_p_avail_w if o.dg_p_avail_w is not None else np.zeros(0)
        q_max = np.array([u.q_max_var(float(p)) for u, p in zip(self.units, p_avail, strict=True)])
        free = np.any((p_avail > 0) | (q_max > 0)) or np.any(dg_max > 0)
        if opf_class == "B" and not free:
            # No free variable: the NLP is the power flow's square system, which Ipopt solves while
            # ignoring the bounds (`Feasible_Point_Found`); the violation stands by construction.
            message = NO_FREE_DG_MESSAGE if self.dg_units else NO_FREE_MESSAGE
            return OPFRow(o.scenario_id, NO_FREE_VARIABLE, opf_class, message, costs=costs)
        # the power flow injects nothing either (otherwise Ipopt decides, as for any scenario)
        idle = not any(np.any(a) for a in (o.pv_p_w, o.pv_q_var, o.dg_p_w) if a is not None)
        try:
            if not free and idle:
                return self._fixed(o, costs, np.r_[q_max, dg_max])
            problem = self._problem(str(o.state_id))

            def solve(start: PowerFlowStart | None = None) -> OPFResult:
                return problem.solve(
                    source_v_pu=o.source_v_pu, load_p_w=o.load_p_w, load_q_var=o.load_q_var,
                    pv_p_avail_w=p_avail, pv_s_rated_va=self.s_rated_va, costs=costs,
                    pv_q_max_var=q_max, start=start, bess_p_w=bess, dg_p_max_w=dg_max,
                    source_u2=o.source_u2, source_u2_angle_rad=o.source_u2_angle_rad,
                )  # fmt: skip

            result = solve()
            start = "flat"
            note: str | None = None
            if not result.solved and result.status not in NO_RETRY_STATUSES:
                # A second solve from the power-flow solution, a feasible point when the scenario
                # is of class A: from the flat start Ipopt can end such a scenario infeasible or
                # unfinished (seen on IEEE 13, 34, 123).
                assert o.v is not None
                empty = np.zeros(len(self.units))
                n_dg = len(self.dg_units)
                pf = PowerFlowStart(
                    v=o.v,
                    pv_p_w=o.pv_p_w if o.pv_p_w is not None else empty,
                    pv_q_var=o.pv_q_var if o.pv_q_var is not None else empty,
                    dg_p_w=o.dg_p_w if o.dg_p_w is not None else np.zeros(n_dg),
                    dg_q_var=np.zeros(n_dg),
                )
                retry = solve(pf)
                if not retry.solved:  # keep Ipopt's verdict from the flat start too
                    note = f"flat start: {result.status}"
                result = replace(retry, t_solve_s=result.t_solve_s + retry.t_solve_s)
                start = "power_flow"
            check = None
            if result.solved:
                model = self.runner.state_model(str(o.state_id))  # Yprims at the scenario's taps
                check = verify(self.runner.ctx, model, problem, result)
        except Exception as exc:  # recorded, never dropped
            first = str(exc).splitlines()[0] if str(exc) else ""
            message = f"{type(exc).__name__}: {first}"
            return OPFRow(o.scenario_id, "error", opf_class, message, costs=costs)
        p_pf = o.pv_p_w if o.pv_p_w is not None else np.zeros(0)
        curtailment = float(np.sum(p_pf - result.pv_p_w))
        active = None
        if result.solved:
            active = self._active(problem, result.v, self.runner.state_model(str(o.state_id)))
        q_max = np.r_[q_max, dg_max]
        return OPFRow(
            o.scenario_id, result.status, opf_class, note, result, check, curtailment, costs,
            q_max, active, start,
        )  # fmt: skip

    def _fixed(self, o: ScenarioOutcome, costs: Costs, q_max: FloatArray) -> OPFRow:
        """The :data:`FIXED_FEASIBLE` row of ``o``: its power flow, every control at zero."""
        assert o.v is not None
        assert self._bounds is not None
        assert self._live_source is not None
        t0 = time.perf_counter()
        p_src = _source_p_w(self._live_source, o.v, o.source_v_pu, o.source_u2,
                            o.source_u2_angle_rad)  # fmt: skip
        n_pv, n_dg = len(self.units), len(self.dg_units)
        result = OPFResult(
            status=FIXED_FEASIBLE,
            objective=float(costs.c1[0] * p_src + costs.c2[0] * p_src**2),
            iterations=0,
            t_solve_s=time.perf_counter() - t0,
            v=o.v,
            pv_p_w=np.zeros(n_pv),
            pv_q_var=np.zeros(n_pv),
            source_p_w=p_src,
            dg_p_w=np.zeros(n_dg),
            dg_q_var=np.zeros(n_dg),
            pv_s_rated_va=self.s_rated_va,
        )
        model = self.runner.state_model(str(o.state_id))
        check = verify(self.runner.ctx, model, self._bounds, result)
        active = self._active(self._bounds, o.v, model)
        return OPFRow(
            o.scenario_id, FIXED_FEASIBLE, "A", None, result, check, 0.0, costs, q_max, active,
        )  # fmt: skip

    def _active(
        self, problem: Verifiable, v: NDArray[np.complex128], model: ElectricalModel
    ) -> tuple[int, int, int]:
        """Counts of the voltage bounds and of the ratings of transformers, lines and switches
        active at the voltages ``v`` of the state ``model``."""
        pairs = problem.pairs
        neutral = np.where(pairs[:, 1] == GROUND, 0.0, v[pairs[:, 1]])
        vpn = np.abs(v[pairs[:, 0]] - neutral)
        low = int(np.sum(vpn <= problem.vpn_lo_v * (1 + ACTIVE_REL)))
        high = int(np.sum(vpn >= problem.vpn_hi_v * (1 - ACTIVE_REL)))
        names = set(problem.transformer_names)
        rated = [e for e in model.elements if e.name in names and e.rating_va]
        at_rating = sum(transformer_loading(e, v) >= 1 - ACTIVE_REL for e in rated)
        lines = set(problem.line_names)
        at_rating += sum(
            line_loading(e, v) >= 1 - ACTIVE_REL
            for e in model.elements
            if e.name in lines and e.rating_a
        )
        return low, high, int(at_rating)

    def costs_of(self, sid: int) -> Costs:
        """The cost coefficients of scenario ``sid``: the preset ``economic``, or ``sampled``
        drawn from the scenario's ``OPF_COSTS`` stream (source c1, c2, then c1 and c2 per PV unit,
        then c1 and c2 per DG)."""
        n, n_dg = len(self.units), len(self.dg_units)
        if self.preset == "economic":
            return economic(n, n_dg)
        s = split_scenario_id(sid)[2]
        rng = scenario_rng(self.seed, self.runner.net, self.runner.k, s, ScenarioStream.OPF_COSTS)
        spec = self.sampled
        source = [float(spec.source_c1.sample(rng)), float(spec.source_c2.sample(rng))]
        c1 = [float(spec.pv_c1.sample(rng)) for _ in range(n)]
        c2 = [float(spec.pv_c2.sample(rng)) for _ in range(n)]
        c1 += [float(spec.dg_c1.sample(rng)) for _ in range(n_dg)]  # after: PV draws unchanged
        c2 += [float(spec.dg_c2.sample(rng)) for _ in range(n_dg)]
        return Costs(c1=np.array([source[0], *c1]), c2=np.array([source[1], *c2]))

    def _problem(self, state_id: str) -> OPFProblem:
        if state_id not in self._problems:
            assert self.source is not None
            model = self.runner.state_model(state_id)
            problem = OPFProblem(
                model, self.source, *self.limits_pu, self.time_limit_s, self.s_base_va
            )
            runner = self.runner
            loads = runner.load_elements
            pv = tuple(u.generator for u in (runner.pv.units if runner.pv is not None else ()))
            bess = tuple(u.generator for u in (runner.storage.units if runner.storage else ()))
            dg = tuple(u.generator for u in self.dg_units)
            if (problem.load_names, problem.pv_names, problem.bess_names, problem.dg_names) != (
                loads, pv, bess, dg,
            ):  # fmt: skip
                raise ValueError("the OPF's loads or DER units differ from the scenario's")
            if len(self._problems) >= MAX_CACHED_PROBLEMS:
                self._problems.pop(next(iter(self._problems)))  # the oldest
            self._problems[state_id] = problem
        return self._problems[state_id]

    def _class(self, v: NDArray[np.complex128], state_id: str) -> str:
        """``A`` when the uncontrolled power flow keeps every voltage within its bounds, every
        coil of a rated transformer within its share of the rating
        (:func:`~gridfm_datakit_distr.opf.support.transformer_loading`) and every conductor of a
        rated line or switch within its ampacity
        (:func:`~gridfm_datakit_distr.opf.support.line_loading`), ``B`` otherwise."""
        neutral = np.where(self.pairs[:, 1] == GROUND, 0.0, v[self.pairs[:, 1]])
        vpn = np.abs(v[self.pairs[:, 0]] - neutral)
        inside = bool(np.all((vpn >= self.vpn_lo_v) & (vpn <= self.vpn_hi_v)))
        model = self.runner.state_model(state_id)
        rated = all(
            transformer_loading(e, v) <= 1.0
            for e in model.elements
            if e.enabled and e.element_class == "transformer" and e.rating_va
        ) and all(line_loading(e, v) <= 1.0 for e in rated_lines(model))
        return "A" if inside and rated else "B"

    def tables(self, rows: Sequence[OPFRow]) -> dict[str, pa.Table]:
        """``opf/opf_meta`` for every row; ``opf/opf_der`` (the PV units, then the DG) and
        ``opf/opf_node_results`` for the labelled scenarios (:data:`LABEL_STATUSES`)."""
        meta = [
            {
                "scenario_id": r.scenario_id,
                "opf_status": r.status,
                "opf_message": r.message,
                "opf_class": r.opf_class,
                "cost_preset": self.preset,
                "source_c1": float(r.costs.c1[0]) if r.costs is not None else None,
                "source_c2": float(r.costs.c2[0]) if r.costs is not None else None,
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
            }
            for r in rows
        ]
        out = {"opf/opf_meta": pa.Table.from_pylist(meta, schema=schema.OPF_META)}
        labelled = [r for r in rows if r.result is not None and r.status in LABEL_STATUSES]
        der_idx = np.r_[self.pv_idx, self.dg_idx].astype(np.int32)
        n_nodes = self.runner.model.n_nodes
        der, nodes = [], []
        for r in labelled:
            assert r.result is not None
            assert r.costs is not None
            assert r.q_max_var is not None
            der.append(
                pa.table(
                    {
                        "scenario_id": np.full(der_idx.size, r.scenario_id, dtype=np.int64),
                        "element_idx": der_idx,
                        "p_w": np.r_[r.result.pv_p_w, r.result.dg_p_w],
                        "q_var": np.r_[r.result.pv_q_var, r.result.dg_q_var],
                        "q_max_var": r.q_max_var,
                        "c1": r.costs.c1[1:],
                        "c2": r.costs.c2[1:],
                    }
                )
            )
            nodes.append(
                pa.table(
                    {
                        "scenario_id": np.full(n_nodes, r.scenario_id, dtype=np.int64),
                        "node_idx": np.arange(n_nodes, dtype=np.int32),
                        "v_re": r.result.v.real,
                        "v_im": r.result.v.imag,
                    }
                )
            )
        out["opf/opf_der"] = concat_cast(der, schema.OPF_DER)
        out["opf/opf_node_results"] = concat_cast(nodes, schema.NODE_RESULTS)
        return out


def _source_p_w(
    source: Source,
    v: NDArray[np.complex128],
    source_v_pu: float,
    source_u2: float,
    source_u2_angle_rad: float | None,
) -> float:
    """Active power the voltage source delivers at node voltages ``v`` (W), as the NLP's source
    cost: ``Re(E^H Y_s (E - V_s))``, ``E`` the scenario's ideal voltages (:func:`scenario_e`)."""
    e_v = scenario_e(source.e_v, source_v_pu, source_u2, source_u2_angle_rad)
    return float(np.real(np.vdot(e_v, source.y_s @ (e_v - v[source.nodes]))))
