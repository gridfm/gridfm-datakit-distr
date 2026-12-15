"""Local optimality of OPF solutions, checked outside the solver (needs the ``opf`` extra).

``verify`` checks that a dispatch is feasible and that OpenDSS reproduces it, not that it is
optimal. Here every unit's active and reactive power is stepped by a small amount either way;
each step that stays within the unit's limits is solved in OpenDSS and, if every voltage bound,
transformer rating and line ampacity holds, its objective must not be lower than the solution's.
The objective of the solution and of each step are evaluated the same way (OpenDSS's voltages,
the NLP's source power), so the solvers' rounding cancels in the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.engine.setpoints import setpoint_report
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.model.source import Source, source_active_power
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf.problem import SOLVED, Costs, OPFProblem, OPFResult, economic
from gridfm_datakit_distr.opf.support import line_loading, source_cost, transformer_loading
from gridfm_datakit_distr.solve.pf_batch import (
    NEG_SEQUENCE_SOURCE,
    add_negative_sequence_source,
    negative_sequence_current,
)
from tests.circuits import OPF_DEVICES, OPF_FEEDER, rated_line, write_circuit

STEP_REL = 1e-3
"""A step: this fraction of the unit's bound (W, var)."""
TOL_REL = 1e-7
"""A step may lower the objective by this fraction of it (of 1 W at least) without failing.
Measured on these cases: OpenDSS solves a dispatch again to the same voltages bit for bit, and a
step at an interior optimum raises the objective by about 4e-5 W (second order); a first-order
gain is far larger (the off-optimum case below: 0.07 W)."""


@dataclass
class Case:
    """One scenario of an inline network: the problem and the scenario's inputs."""

    prepared: PreparedNetwork
    problem: OPFProblem
    source: Source
    p_avail: list[float]
    s_rated: list[float]
    q_max: list[float] | None
    costs: Costs
    dg_max: tuple[float, ...] = ()
    bess: tuple[float, ...] = ()
    bess_q_max: tuple[float, ...] = ()
    u2: float = 0.0
    angle: float | None = None

    def solve(self) -> OPFResult:
        customers = customers_of(self.prepared)
        assert tuple(c.element for c in customers) == self.problem.load_names
        return self.problem.solve(
            source_v_pu=1.0, load_p_w=[c.p_w for c in customers],
            load_q_var=[c.q_var for c in customers], pv_p_avail_w=self.p_avail,
            pv_s_rated_va=self.s_rated, costs=self.costs, pv_q_max_var=self.q_max,
            bess_p_w=self.bess, dg_p_max_w=self.dg_max, source_u2=self.u2,
            source_u2_angle_rad=self.angle, bess_q_max_var=self.bess_q_max or None,
        )  # fmt: skip


def make_case(root: Path, circuit: dict[str, str], **inputs: Any) -> Case:
    write_circuit(root / "src", circuit)
    prepared = prepare_network(Network(id="t/opt", source="src", master="master.dss"), root=root)
    source = read_source(prepared.ctx, prepared.model)
    export_split = inputs["costs"].export_split
    problem = OPFProblem(prepared.model, source, 0.94, 1.10, export_split=export_split)
    u2, angle = float(inputs.get("u2", 0.0)), inputs.get("angle")
    if u2:  # the engine holds the negative sequence as a current source
        ctx = prepared.ctx
        i_neg = negative_sequence_current(
            add_negative_sequence_source(ctx, prepared.model), 1.0, u2, angle
        )
        ctx.api.Isource.Name(NEG_SEQUENCE_SOURCE)
        ctx.api.Isource.Amps(abs(i_neg))
        ctx.api.Isource.AngleDeg(float(np.degrees(np.angle(i_neg))))
    return Case(prepared, problem, source, **inputs)


def objective(case: Case, p: np.ndarray, q: np.ndarray, *, strict: bool = True) -> float | None:
    """The objective at the dispatch ``p``, ``q`` (PV units, storage, then DG) as OpenDSS solves
    it; ``strict``: None unless converged at the set points within every bound and rating."""
    ctx, problem, model = case.prepared.ctx, case.problem, case.prepared.model
    api = ctx.api
    names = problem.pv_names + problem.bess_names + problem.dg_names
    before: list[tuple[float, float]] = []
    try:
        for name, p_w, q_var in zip(names, p, q, strict=True):
            api.Generators.Name(name.split(".", 1)[1])
            before.append((float(api.Generators.kW()), float(api.Generators.kvar())))
            api.Generators.kW(float(p_w) / 1e3)
            api.Generators.kvar(float(q_var) / 1e3)
        ctx.command("Set ControlMode=OFF")
        ctx.command("Set Mode=Snap")
        if not ctx.solve().converged or not setpoint_report(ctx).passes():
            assert strict, "the solution does not hold in OpenDSS"
            return None
        v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    finally:
        for name, (kw, kvar) in zip(names, before, strict=False):
            api.Generators.Name(name.split(".", 1)[1])
            api.Generators.kW(kw)
            api.Generators.kvar(kvar)
    pairs = problem.pairs
    vpn = np.abs(v[pairs[:, 0]] - np.where(pairs[:, 1] == GROUND, 0.0, v[pairs[:, 1]]))
    rated = [e for e in model.elements if e.name in problem.transformer_names]
    lines = [e for e in model.elements if e.name in problem.line_names]
    inside = (
        np.all((vpn >= problem.vpn_lo_v) & (vpn <= problem.vpn_hi_v))
        and all(transformer_loading(e, v) <= 1.0 for e in rated)
        and all(line_loading(e, v) <= 1.0 for e in lines)
    )
    if strict and not inside:
        return None
    p_src = source_active_power(case.source, v, 1.0, case.u2, case.angle)
    c = case.costs
    cq = 0.0 if c.cq is None else float(c.cq @ q**2)
    f_src = source_cost(p_src, c.c1[0], c.c2[0], c.c1_export, c.source_c2_export)
    return float(f_src + c.c1[1:] @ p + c.c2[1:] @ p**2) + cq


def steps(case: Case, p: np.ndarray, q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every dispatch one step of one unit away from ``p``, ``q`` within the unit's limits: PV
    units and DG within their box and circle, storage in reactive power alone."""
    npv, nb = len(case.p_avail), len(case.bess)
    q_max = case.s_rated if case.q_max is None else case.q_max
    out = []
    for k in range(len(p)):
        if k < npv:
            p_lo, p_hi, q_hi, s = 0.0, case.p_avail[k], q_max[k], case.s_rated[k]
        elif k < npv + nb:
            p_lo = p_hi = case.bess[k - npv]
            q_hi, s = case.bess_q_max[k - npv], np.inf
        else:  # the circle and |q| bound default to the available capacity
            p_lo, p_hi = 0.0, case.dg_max[k - npv - nb]
            q_hi = s = p_hi
        dp, dq = STEP_REL * max(abs(p_hi), 1.0), STEP_REL * max(q_hi, 1.0)
        for p_step, q_step in ((-dp, 0.0), (dp, 0.0), (0.0, -dq), (0.0, dq)):
            pk, qk = p[k] + p_step, q[k] + q_step
            if p_lo <= pk <= p_hi and abs(qk) <= q_hi and pk**2 + qk**2 <= s**2:
                p2, q2 = p.copy(), q.copy()
                p2[k], q2[k] = pk, qk
                out.append((p2, q2))
    return out


def gains(case: Case, result: OPFResult) -> tuple[float, list[float]]:
    """The objective at ``result``'s dispatch and the change each feasible step brings."""
    p = np.r_[result.pv_p_w, result.bess_p_w, result.dg_p_w]
    q = np.r_[result.pv_q_var, result.bess_q_var, result.dg_q_var]
    f0 = objective(case, p, q, strict=False)
    assert f0 is not None
    changes = []
    for p2, q2 in steps(case, p, q):
        f = objective(case, p2, q2)
        if f is not None:
            changes.append(f - f0)
    return f0, changes


FEEDER = {"circuit": OPF_FEEDER, "costs": economic(2)}
DEVICES = {  # one PV unit, one dispatchable generator, one storage unit discharging 10 kW
    # (rated 10 kW, 11 kVA: |q| <= sqrt(11² - 10²) kvar)
    "circuit": {
        "master.dss": OPF_DEVICES["master.dss"]
        .replace("Generator.pv_house", "Generator.dg_house")
        .replace("Generator.pv_delta3", "Generator.bess_delta3")
    },
    "p_avail": [10e3], "s_rated": [11e3], "q_max": [0.44 * 11e3], "costs": economic(1, 1, 1),
    "dg_max": (3e3,), "bess": (10e3,), "bess_q_max": (float(np.sqrt(11e3**2 - 10e3**2)),),
}  # fmt: skip
CASES = {
    # 30 kW at the far end: overvoltage, PV curtailed to the voltage bound
    "curtailment": {**FEEDER, "p_avail": [30e3] * 2, "s_rated": [30e3] * 2, "q_max": None},
    # class A: every unit at its available power, the reactive power reduces the losses
    "reactive_losses": {**FEEDER, "p_avail": [5e3] * 2, "s_rated": [5.5e3] * 2,
                        "q_max": [0.44 * 5.5e3] * 2},
    "quadratic_costs": {
        **FEEDER, "p_avail": [30e3] * 2, "s_rated": [33e3] * 2, "q_max": [0.44 * 33e3] * 2,
        "costs": Costs(c1=np.array([1.0, 0.3, 0.7]), c2=np.array([2e-6, 5e-6, 1e-6])),
    },
    "unbalanced_source": {**FEEDER, "p_avail": [30e3] * 2, "s_rated": [30e3] * 2,
                          "q_max": None, "u2": 0.02, "angle": 1.7},
    "dg_pv_storage": DEVICES,
    # Line.l2 rated 60 A: phases 2 and 3 bind there, every voltage below its bound
    "line_ampacity": {**FEEDER, "circuit": rated_line(OPF_FEEDER, "Line.l2", 60.0),
                      "p_avail": [30e3] * 2, "s_rated": [30e3] * 2, "q_max": None},
}  # fmt: skip


@pytest.mark.parametrize("name", list(CASES))
def test_no_feasible_step_lowers_the_objective(tmp_path: Path, name: str) -> None:
    inputs = dict(CASES[name])
    case = make_case(tmp_path, inputs.pop("circuit"), **inputs)
    result = case.solve()
    assert result.status == SOLVED
    lines = [e for e in case.prepared.model.elements if e.name in case.problem.line_names]
    assert all(line_loading(e, result.v) == pytest.approx(1.0, rel=1e-6) for e in lines)  # binds
    f0, changes = gains(case, result)
    assert changes  # some steps stay feasible
    assert min(changes) >= -TOL_REL * max(abs(f0), 1.0), (f0, sorted(changes)[:3])


def test_a_dispatch_off_the_optimum_is_caught(tmp_path: Path) -> None:
    """The check has the power to fail: with the reactive power of the class-A case set to zero,
    a step towards the optimum's reactive power lowers the objective by more than the
    tolerance."""
    inputs = dict(CASES["reactive_losses"])
    case = make_case(tmp_path, inputs.pop("circuit"), **inputs)
    result = case.solve()
    assert result.status == SOLVED
    assert np.max(np.abs(result.pv_q_var)) > 100 * STEP_REL * 0.44 * 5.5e3  # q matters here
    f0, changes = gains(case, replace(result, pv_q_var=np.zeros(2)))
    assert min(changes) < -TOL_REL * max(abs(f0), 1.0)
