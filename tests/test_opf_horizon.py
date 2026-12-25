"""A horizon of OPF periods side by side (needs the ``opf`` extra).

One period of weight 1 is the snapshot OPF down to Ipopt's iterates; weighted, the same optimum.
Without coupling the periods are separable whatever their network states (a changed tap), their
scenarios (loads, source, availability, costs) and weights: no Jacobian or Hessian entry couples
two periods, and the horizon's optimum is the periods' own, side by side. A worker keeps its
horizons by structure, boundedly.

Two solutions are compared by cross-evaluation in one period's NLP (:func:`cross`): each must be
feasible there and both must reach the same objective, so an alternate optimum (same objective,
both feasible, another dispatch) is told apart from a different formulation (one infeasible in
the other's NLP, or another objective).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("casadi")

import casadi as ca

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.pairs import pair_voltages
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.networks.catalog import Network, load_catalog
from gridfm_datakit_distr.networks.compile import compile_network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf.horizon import (
    HorizonCache,
    HorizonResult,
    OPFHorizon,
    devices,
)
from gridfm_datakit_distr.opf.problem import (
    Costs,
    OPFProblem,
    OPFResult,
    PowerFlowStart,
    SolveInputs,
    StageNLP,
    economic,
)
from gridfm_datakit_distr.opf.support import SOLVED, tiebreak
from gridfm_datakit_distr.opf.temporal import UNCOUPLED
from gridfm_datakit_distr.opf.verify import Verification, verify
from gridfm_datakit_distr.scenarios.controls import apply_state, model_at_state, read_state
from tests.circuits import OPF_DEVICES, OPF_FEEDER, write_circuit
from tests.test_opf_problem import EVERY_BLOCK
from tests.test_zip_loads import loads_of, zip_edit

VMIN_PU, VMAX_PU = 0.94, 1.10
FEASIBLE = 1e-8
"""Largest violation of a solution's rows in a period's NLP, each row scaled as Ipopt scales it
(:func:`violation`): ten times Ipopt's tolerance."""
SAME_OBJECTIVE = 1e-8
"""Difference of two optima's objectives per unit of the larger of the objective and the power
base: ten times Ipopt's tolerance, which holds on per-unit quantities."""
SAME_VOLTAGE_PU = 1e-6
"""The verification's tolerance on node voltages, per unit of each node's base."""
SAME_DISPATCH = 1e-6
"""Difference of two dispatches of a unique optimum, per unit of each control's rating."""
TAP_STEP = 0.00625
"""A regulator's tap step (pu): 32 steps over +-10 %."""
VARIANT = "t/horizon"

# The device network with a regulator on its transformer's LV winding: its tap is part of the
# network state, so a changed tap is a new state, a new stage.
REGULATED = {
    "master.dss": OPF_DEVICES["master.dss"].replace(
        "Set VoltageBases",
        "New RegControl.t transformer=t winding=2 vreg=120 band=2 ptratio=2\nSet VoltageBases",
    )
}
ZIP_EDITS = tuple(zip_edit(n, (0.3, 0.5, 0.2, 0.6, 0.1, 0.3)) for n in loads_of(OPF_FEEDER))


@dataclass
class Net:
    """A prepared network and the network states met so far, each with its model."""

    prepared: PreparedNetwork
    states: dict[str, tuple[NetworkState, ElectricalModel]] = field(default_factory=dict)

    @property
    def ctx(self) -> DssContext:
        return self.prepared.ctx

    @property
    def compiled(self) -> str:
        """The state as compiled (the first registered)."""
        return next(iter(self.states))

    def register(self, state: NetworkState) -> str:
        """The model at ``state``: its taps applied and solved, the controls off."""
        apply_state(self.ctx, state)
        self.ctx.command("Set ControlMode=OFF")
        assert self.ctx.solve().converged
        self.states[state.state_id] = (state, model_at_state(self.prepared.model, self.ctx))
        return state.state_id

    def problem(self, state_id: str | None = None, **options: object) -> OPFProblem:
        model = self.states[state_id or self.compiled][1]
        source = read_source(self.ctx, self.prepared.model)
        return OPFProblem(model, source, VMIN_PU, VMAX_PU, **options)  # type: ignore[arg-type]

    def inputs(self, problem: OPFProblem, *, load: float = 1.0, **given: object) -> SolveInputs:
        """The compiled loads times ``load``; PV units of 10 kW, rated 11 kVA, storage at 1 kW,
        DG of 5 kW, at ``economic`` costs with the tie-break; or as ``given``."""
        customers = customers_of(self.prepared)
        assert tuple(c.element for c in customers) == problem.load_names
        n_pv, n_dg, n_bess = len(problem.pv_names), len(problem.dg_names), len(problem.bess_names)
        s_pv = np.full(n_pv, 11e3)
        base = economic(n_pv, n_dg, n_bess)
        s_ref = np.r_[s_pv, np.full(n_bess + n_dg, 5e3)]
        costs = Costs(base.c1, np.r_[0.0, tiebreak(1e-3, s_ref)], tiebreak(1e-3, s_ref))
        values: dict[str, object] = {
            "source_v_pu": 1.0, "load_p_w": [load * c.p_w for c in customers],
            "load_q_var": [load * c.q_var for c in customers], "pv_p_avail_w": [10e3] * n_pv,
            "pv_s_rated_va": s_pv, "pv_q_max_var": 0.44 * s_pv, "costs": costs,
            "bess_p_w": [1e3] * n_bess, "dg_p_max_w": [5e3] * n_dg,
        }  # fmt: skip
        return SolveInputs(**(values | given))  # type: ignore[arg-type]

    @contextlib.contextmanager
    def holding(self, state_id: str, inputs: SolveInputs) -> Iterator[ElectricalModel]:
        """The OpenDSS context holding one period, its state's taps, loads and source voltage;
        the compiled loads and source back on leaving."""
        customers = customers_of(self.prepared)
        p_w, q_var = np.asarray(inputs.load_p_w), np.asarray(inputs.load_q_var)
        for c, p, q in zip(customers, p_w.tolist(), q_var.tolist(), strict=True):
            self.ctx.command(f"Edit {c.element} kW={p / 1e3!r} kvar={q / 1e3!r}")
        self.ctx.command(f"Edit Vsource.source pu={float(inputs.source_v_pu)!r}")
        state, model = self.states[state_id]
        apply_state(self.ctx, state)
        try:
            yield model
        finally:
            for c in customers:
                self.ctx.command(f"Edit {c.element} kW={c.p_w / 1e3!r} kvar={c.q_var / 1e3!r}")
            self.ctx.command("Edit Vsource.source pu=1.0")


def make_net(root: Path | None, circuit: dict[str, str] | str, edits: Sequence[str] = ()) -> Net:
    """A toy circuit under ``root``, or the catalog network ``circuit``; its compiled state."""
    if isinstance(circuit, str):
        prepared = prepare_network(load_catalog().network(circuit), edits=list(edits))
    else:
        assert root is not None
        write_circuit(root / "src", circuit)
        network = Network(id="t/hz", source="src", master="master.dss")
        prepared = prepare_network(network, root=root, edits=list(edits))
    net = Net(prepared)
    net.register(read_state(net.ctx, VARIANT, "as_is"))
    return net


def snapshot(problem: OPFProblem, inputs: SolveInputs) -> OPFResult:
    return problem.solve(**{f.name: getattr(inputs, f.name) for f in fields(inputs)})


def verified(net: Net, state_id: str, problem: OPFProblem, inputs: SolveInputs,
             r: OPFResult) -> Verification:  # fmt: skip
    """OpenDSS's verification of ``r``, the context holding its period."""
    with net.holding(state_id, inputs) as model:
        check = verify(net.ctx, model, problem.bounds, r)
    assert check.verified, check.reason
    return check


def scipy_of(m: ca.DM) -> sp.csr_matrix:
    """A CasADi sparse matrix as SciPy's, its stored entries kept (structural zeros too)."""
    s = m.sparsity()
    data = np.asarray(m.nonzeros(), dtype=np.float64)
    return sp.csc_matrix((data, s.row(), s.colind()), shape=m.shape).tocsr()


def violation(problem: OPFProblem, nlp: StageNLP, x: np.ndarray) -> float:
    """Largest violation of ``x`` in the period's NLP ``nlp``: of its boxes, and of its rows each
    scaled as Ipopt's gradient-based scaling does, to a largest gradient of 100 at the start (a
    KCL row's coefficients reach 1e4 pu): the scale Ipopt's tolerance holds on."""
    g = np.asarray(problem.stage.fg(x, nlp.par)[1]).ravel()
    peak = abs(scipy_of(problem.stage.jac_g(nlp.x0, nlp.par)[1])).max(axis=1).toarray().ravel()
    scale = np.minimum(1.0, 100.0 / np.where(peak > 0, peak, 1.0))
    rows = np.maximum(nlp.lbg - g, g - nlp.ubg) * scale
    boxes = np.maximum(nlp.lbx - x, x - nlp.ubx)
    return float(max(rows.max(initial=0.0), boxes.max(initial=0.0), 0.0))


def cross(problem: OPFProblem, inputs: SolveInputs, xa: np.ndarray, xb: np.ndarray) -> None:
    """``xa`` and ``xb`` both feasible in the period's NLP, at the same objective there."""
    nlp = problem.stage_nlp(inputs)
    assert violation(problem, nlp, xa) <= FEASIBLE
    assert violation(problem, nlp, xb) <= FEASIBLE
    fa, fb = (float(problem.stage.fg(x, nlp.par)[0]) for x in (xa, xb))
    assert abs(fa - fb) <= SAME_OBJECTIVE * max(1.0, abs(fa))


RESULT_ARRAYS = ("v", "pv_p_w", "pv_q_var", "wind_p_w", "wind_q_var", "dg_p_w", "dg_q_var",
                 "bess_p_w", "bess_q_var", "pv_s_rated_va", "pv_q_max_var",
                 "bess_p_set_w")  # fmt: skip


def same_result(a: OPFResult, b: OPFResult) -> None:
    """Status, iterations, voltages, dispatch and source power bit for bit; the objective to
    a rounding (the horizon evaluates it at the solution, Ipopt rescales its own)."""
    assert (a.status, a.iterations) == (b.status, b.iterations)
    for name in RESULT_ARRAYS:
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert a.source_p_w == b.source_p_w
    assert a.objective == pytest.approx(b.objective, rel=4 * np.finfo(float).eps)


# ------------------------------------------------------------------ one period is the snapshot


@pytest.fixture(scope="module")
def regulated(tmp_path_factory: pytest.TempPathFactory) -> Net:
    return make_net(tmp_path_factory.mktemp("regulated"), REGULATED)


@pytest.fixture(scope="module")
def feeder(tmp_path_factory: pytest.TempPathFactory) -> Net:
    return make_net(tmp_path_factory.mktemp("feeder"), OPF_FEEDER)


def power_flow_start(net: Net, problem: OPFProblem, inputs: SolveInputs) -> PowerFlowStart:
    """OpenDSS's power flow of the period, the PV units at their compiled output, as a start."""
    ctx, nodes = net.ctx, net.prepared.model.nodes
    with net.holding(net.compiled, inputs):
        assert ctx.solve().converged
        v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in nodes)]
    p = compiled_pv_w(net, problem)
    return PowerFlowStart(v, p, np.zeros_like(p))


def compiled_pv_w(net: Net, problem: OPFProblem) -> np.ndarray:
    """The PV units' compiled powers (W), in the problem's order."""
    api, out = net.ctx.api, []
    for name in problem.pv_names:
        api.Generators.Name(name.split(".", 1)[1])
        out.append(float(api.Generators.kW()) * 1e3)
    return np.array(out)


OVERVOLTAGE: dict[str, object] = {
    "pv_p_avail_w": [30e3] * 2, "pv_s_rated_va": [33e3] * 2, "pv_q_max_var": [0.0, 0.0],
}  # fmt: skip
"""30 kW of PV at unity power factor on each of the feeder's two units: above the upper voltage
bound at full output."""
ONE_PERIOD: dict[str, tuple[str, dict[str, object], dict[str, object]]] = {
    # mixed wye and delta loads and units, a delta-wye transformer, an explicit LV neutral and a
    # regulator, whose verdict on the dispatch the verification reports
    "devices_flat": ("regulated", {}, {}),
    "devices_power_flow_start": ("regulated", {}, {"start": "power_flow"}),
    # a constrained feeder: the PV curtailed at the upper voltage bound (class B)
    "feeder_curtailed": ("feeder", {}, OVERVOLTAGE),
    "feeder_power_flow_start": ("feeder", {}, OVERVOLTAGE | {"start": "power_flow"}),
    # nothing free: no PV power or reactive range
    "no_free_variable": ("feeder", {}, {"pv_p_avail_w": [0.0, 0.0], "pv_q_max_var": [0.0, 0.0]}),
    # export priced below import: the source's power split into import and export
    "export_priced": ("feeder", {"export_split": True}, {"source_v_pu": 1.02, "export": 0.05}),
}


def one_period(name: str, nets: dict[str, Net]) -> tuple[Net, OPFProblem, SolveInputs]:
    which, options, given = ONE_PERIOD[name]
    net = nets[which]
    problem = net.problem(**options)
    given = dict(given)
    start, export = given.pop("start", None), given.pop("export", None)
    inputs = net.inputs(problem, **given)
    if export is not None:
        inputs = replace(inputs, costs=replace(inputs.costs, source_c1_export=export))
    if start is not None:
        inputs = replace(inputs, start=power_flow_start(net, problem, inputs))
    return net, problem, inputs


@pytest.mark.parametrize("name", list(ONE_PERIOD))
def test_one_period_is_the_snapshot(name: str, regulated: Net, feeder: Net) -> None:
    """Same status, iterations, voltages and dispatch bit for bit, the same objective, and the
    same verification in OpenDSS (the regulator's verdict included) as the snapshot OPF."""
    net, problem, inputs = one_period(name, {"regulated": regulated, "feeder": feeder})
    snap = snapshot(problem, inputs)
    horizon = OPFHorizon([problem]).solve([inputs])
    assert horizon.objective == horizon.periods[0].objective
    same_result(horizon.periods[0], snap)
    assert snap.solved
    state = net.compiled
    check = verified(net, state, problem, inputs, snap)
    assert verified(net, state, problem, inputs, horizon.periods[0]) == check
    assert (check.controls_hold is None) == (net is feeder)


def test_the_constrained_feeder_is_curtailed_at_its_bound(feeder: Net) -> None:
    """The feeder's case of :func:`test_one_period_is_the_snapshot` is of class B: at full PV
    the power flow exceeds the upper voltage bound; the optimum curtails to it."""
    _, problem, inputs = one_period("feeder_curtailed", {"feeder": feeder})
    r = OPFHorizon([problem]).solve([inputs]).periods[0]
    assert r.solved
    assert r.pv_p_w.sum() < 0.99 * np.sum(inputs.pv_p_avail_w)
    vpn = np.abs(pair_voltages(r.v, problem.pairs))
    assert np.max(vpn / problem.vpn_hi_v) == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize("edits", [(), ZIP_EDITS], ids=["storage_and_dg", "zip_loss_aware"])
def test_one_period_with_storage_dg_or_zip_loads_is_the_snapshot(
    tmp_path: Path, edits: tuple[str, ...]
) -> None:
    """Storage held at its set-point, DG and rated rows of every kind (with a negative sequence
    too, compared in the NLP alone); or ZIP loads under the loss-aware objective: still the
    snapshot, bit for bit, verified alike in OpenDSS."""
    if edits:
        net = make_net(tmp_path, OPF_FEEDER, edits)
        problem = net.problem(zip_objective="loss_aware")
    else:
        net = make_net(tmp_path, EVERY_BLOCK)
        problem = net.problem(trafo_thermal_mode="both")
        assert problem.bess_names
        assert problem.dg_names
        unbalanced = net.inputs(problem, source_u2=0.01, source_u2_angle_rad=0.3)
        period = OPFHorizon([problem]).solve([unbalanced]).periods[0]
        same_result(period, snapshot(problem, unbalanced))
    inputs = net.inputs(problem)
    snap = snapshot(problem, inputs)
    assert snap.solved
    period = OPFHorizon([problem]).solve([inputs]).periods[0]
    same_result(period, snap)
    np.testing.assert_array_equal(period.bess_p_w, inputs.bess_p_w)  # the set-point, fixed
    check = verified(net, net.compiled, problem, inputs, snap)
    assert verified(net, net.compiled, problem, inputs, period) == check


@pytest.mark.parametrize("dt_h", [0.25, 4.0])
def test_a_weighted_period_reaches_the_snapshot_optimum(feeder: Net, dt_h: float) -> None:
    """Weighted by its duration, a period's objective is the snapshot's times ``dt_h``; undone,
    the snapshot's, the voltages the snapshot's to the verification's tolerance, and each
    solution feasible in the other's NLP at the same objective."""
    _, problem, inputs = one_period("feeder_curtailed", {"feeder": feeder})
    unit = OPFHorizon([problem]).solve([inputs])
    weighted = OPFHorizon([problem], [dt_h]).solve([inputs])
    assert weighted.solved
    assert unit.solved
    assert weighted.objective / dt_h == pytest.approx(unit.objective, rel=SAME_OBJECTIVE)
    assert weighted.periods[0].objective == pytest.approx(unit.objective, rel=SAME_OBJECTIVE)
    gap = np.abs(weighted.periods[0].v - unit.periods[0].v) / problem._vb
    assert np.max(gap) <= SAME_VOLTAGE_PU
    cross(problem, inputs, weighted.x, unit.x)


def test_a_horizon_checks_its_periods(feeder: Net, regulated: Net) -> None:
    problem = feeder.problem()
    with pytest.raises(ValueError, match="at least one period"):
        OPFHorizon([])
    with pytest.raises(ValueError, match="differ"):
        OPFHorizon([problem, regulated.problem()])
    with pytest.raises(ValueError, match="periods' inputs"):
        OPFHorizon([problem]).solve([feeder.inputs(problem)] * 2)
    with pytest.raises(ValueError, match="weight"):
        OPFHorizon([problem], [0.0])


# ------------------------------------------------------- periods without coupling are separable


def tap_step(net: Net) -> str:
    """The compiled state with the first regulated winding one tap step up: a new stage."""
    compiled = net.states[net.compiled][0]
    (name, taps), *rest = compiled.taps
    moved = replace(compiled, taps=((name, (*taps[:-1], taps[-1] + TAP_STEP)), *rest))
    state_id = net.register(moved)
    before, after = net.states[net.compiled][1], net.states[state_id][1]
    changed = [a.name for a, b in zip(before.elements, after.elements, strict=True)
               if a.yprim is not None and not np.array_equal(a.yprim, b.yprim)]  # fmt: skip
    assert changed == [next(e.name for e in before.elements if e.name.lower().endswith(name))]
    return state_id


def sampled_costs(problem: OPFProblem, rng: np.random.Generator, split: bool) -> Costs:
    """Positive quadratic costs on every control's p and q (a unique optimum), a source price,
    with ``split`` an export price below it and a quadratic import cost."""
    n = len(problem.pv_names) + len(problem.dg_names) + len(problem.bess_names)
    c1 = np.r_[rng.uniform(0.5, 1.5), rng.uniform(0.0, 0.2, n)]
    c2 = np.r_[rng.uniform(0, 1e-6) if split else 0.0, rng.uniform(1e-7, 1e-6, n)]
    export = rng.uniform(0.0, 0.5) * c1[0] if split else None
    return Costs(c1, c2, rng.uniform(1e-7, 1e-6, n), source_c1_export=export)


@dataclass(frozen=True)
class Period:
    """One period's state and scenario: the compiled loads times ``load``, the source's voltage,
    the PV units' available power per unit of their compiled power."""

    state_id: str
    load: float
    source_v_pu: float
    pv: float


def periods_of(
    net: Net, periods: Sequence[Period], split: bool, seed: int
) -> tuple[list[OPFProblem], list[SolveInputs]]:
    """One problem per distinct state, shared by its periods; each period its own scenario and
    sampled costs, the PV units rated 1.6 times their compiled power."""
    states = dict.fromkeys(p.state_id for p in periods)
    problems = {s: net.problem(s, export_split=split) for s in states}
    pv = compiled_pv_w(net, problems[periods[0].state_id])
    rng = np.random.default_rng(seed)
    chosen, inputs = [], []
    for p in periods:
        problem = problems[p.state_id]
        chosen.append(problem)
        inputs.append(net.inputs(
            problem, load=p.load, source_v_pu=p.source_v_pu, pv_p_avail_w=p.pv * pv,
            pv_s_rated_va=1.6 * pv, pv_q_max_var=0.44 * 1.6 * pv,
            costs=sampled_costs(problem, rng, split),
        ))  # fmt: skip
    return chosen, inputs


def assert_block_diagonal(horizon: OPFHorizon, inputs: Sequence[SolveInputs], seed: int) -> None:
    """Off the periods' diagonal blocks the Jacobian and Lagrangian Hessian Ipopt receives, and
    CasADi's AD of the horizon's own ``g`` and Lagrangian, store no entry; on the diagonal the
    two agree to round-off of the largest entry."""
    rng = np.random.default_rng(seed)
    lay, solver = horizon.layout, horizon._solver
    nlps = [p.stage_nlp(i) for p, i in zip(horizon.problems, inputs, strict=True)]
    par = np.concatenate([n.par for n in nlps])
    x, lam = rng.uniform(-1, 1, lay.x[-1].stop), rng.uniform(-1, 1, lay.g[-1].stop)
    xs = ca.MX.sym("x", x.size)
    f, g = solver.get_function("nlp_f")(xs, par), solver.get_function("nlp_g")(xs, par)
    lagrangian = 0.7 * f + ca.dot(ca.DM(lam), g)
    ad = ca.Function("ad", [xs], [ca.jacobian(g, xs), ca.triu(ca.hessian(lagrangian, xs)[0])])
    given = (solver.get_function("nlp_jac_g")(x, par)[1],
             solver.get_function("nlp_hess_l")(x, par, 0.7, lam))  # fmt: skip
    for mine, theirs, rows in zip(given, ad(x), (lay.g, lay.x), strict=True):
        m, t = scipy_of(mine), scipy_of(theirs)
        for i, r in enumerate(rows):
            for j, c in enumerate(lay.x):
                if i != j:
                    assert m[r, c].nnz == 0, (i, j)
                    assert t[r, c].nnz == 0, (i, j)
        scale = np.max(np.abs(t.data))
        assert np.max(np.abs((m - t).data), initial=0.0) <= 1e-12 * scale


def dispatch(r: OPFResult) -> np.ndarray:
    """Every control's p, then q (W, var)."""
    return np.r_[r.pv_p_w, r.wind_p_w, r.bess_p_w, r.dg_p_w,
                 r.pv_q_var, r.wind_q_var, r.bess_q_var, r.dg_q_var]  # fmt: skip


def rating(r: OPFResult) -> np.ndarray:
    """Every control's rating, for its p and its q (VA)."""
    s = np.r_[r.pv_s_rated_va, r.wind_s_rated_va, r.bess_s_rated_va, r.dg_s_rated_va]
    return np.r_[s, s]


def assert_additive(
    horizon: OPFHorizon, inputs: Sequence[SolveInputs], together: HorizonResult
) -> list[float]:
    """The horizon's optimum is the periods' own side by side: each period's objective, voltages
    and dispatch those of its own solve (a horizon of one period, the snapshot), the two
    solutions cross-evaluated in its NLP, and the objective their weighted sum. Returns each
    period's relative objective gap."""
    assert together.solved
    gaps, total = [], 0.0
    for t, (problem, i) in enumerate(zip(horizon.problems, inputs, strict=True)):
        own = OPFHorizon([problem]).solve([i])
        assert own.solved, t
        mine, alone = together.periods[t], own.periods[0]
        scale = max(abs(alone.objective), problem.s_base_va)
        gaps.append(abs(mine.objective - alone.objective) / scale)
        assert gaps[-1] <= SAME_OBJECTIVE, t
        assert np.max(np.abs(mine.v - alone.v) / problem._vb) <= SAME_VOLTAGE_PU, t
        assert np.max(np.abs(dispatch(mine) - dispatch(alone)) / rating(alone)) <= SAME_DISPATCH
        cross(problem, i, together.x[horizon.layout.x[t]], own.x)
        total += horizon.weights[t] * alone.objective
    scale = max(abs(total), max(p.s_base_va for p in horizon.problems))
    assert abs(together.objective - total) <= SAME_OBJECTIVE * scale
    return gaps


def assert_separable(
    net: Net, periods: Sequence[Period], split: bool, weights: Sequence[float] | None
) -> OPFHorizon:
    problems, inputs = periods_of(net, periods, split, seed=len(periods))
    horizon = OPFHorizon(problems, weights)
    assert_block_diagonal(horizon, inputs, seed=len(periods))
    together = horizon.solve(inputs)
    assert_additive(horizon, inputs, together)
    for p, problem, i, r in zip(periods, problems, inputs, together.periods, strict=True):
        verified(net, p.state_id, problem, i, r)
    return horizon


def test_two_periods_at_two_taps_are_separable(regulated: Net) -> None:
    """Two periods at two taps of the regulator, other loads, source voltage, PV and costs:
    block-diagonal derivatives, the optimum each period's own, each verified at its tap."""
    a, b = regulated.compiled, tap_step(regulated)
    periods = [Period(a, 1.0, 1.0, 1.0), Period(b, 0.6, 1.02, 1.4)]
    horizon = assert_separable(regulated, periods, split=False, weights=None)
    assert horizon.problems[0].stage is not horizon.problems[1].stage


def test_four_weighted_periods_with_a_repeated_state_are_separable(regulated: Net) -> None:
    """Four quarter-hour periods, the source's export priced: the compiled state three times
    (one stage, other loads, source voltage, PV and costs each time) and the tap step once."""
    a, b = regulated.compiled, tap_step(regulated)
    periods = [Period(a, 1.0, 1.0, 1.0), Period(b, 0.6, 1.02, 1.4),
               Period(a, 1.3, 0.99, 0.2), Period(a, 0.3, 1.01, 1.5)]  # fmt: skip
    horizon = assert_separable(regulated, periods, split=True, weights=[0.25] * 4)
    assert horizon.problems[0] is horizon.problems[2] is horizon.problems[3]


def test_a_period_infeasible_alone_leaves_the_horizon_unsolved(feeder: Net) -> None:
    """Separable both ways: a period no dispatch can keep within its bounds (twenty times the
    load, no PV) fails alone, and a horizon holding it next to a feasible period fails too."""
    problem = feeder.problem()
    ok = feeder.inputs(problem)
    heavy = feeder.inputs(problem, load=20.0, pv_p_avail_w=[0.0, 0.0], pv_q_max_var=[0.0, 0.0])
    assert OPFHorizon([problem]).solve([ok]).solved
    assert not OPFHorizon([problem]).solve([heavy]).solved
    assert not OPFHorizon([problem, problem]).solve([ok, heavy]).solved


def pv_edits(network_id: str, share: float) -> list[str]:
    """A PV unit at every fourth load, of ``share`` times the load's power, on its bus."""
    ctx = DssContext.new()
    compile_network(ctx, load_catalog().network(network_id))
    edits, api = [], ctx.api
    for k, name in enumerate(api.Loads.AllNames(), start=1):
        if k % 4 == 0:
            api.Loads.Name(name)
            kw, kv = float(api.Loads.kW()), float(api.Loads.kV())
            ctx.activate_element(f"Load.{name}")
            bus, phases = api.CktElement.BusNames()[0], int(api.CktElement.NumPhases())
            edits.append(f"New Generator.pv_{name} Bus1={bus} Phases={phases} kV={kv} "
                         f"kW={share * kw} kvar=0 Model=1 vminpu=0.6 vmaxpu=1.5")  # fmt: skip
    return edits


CATALOG = {"ieee13": 1.5, "csiro_enwl/n05_f8": 8.0}
"""Each catalog feeder and its PV units' power, per unit of their loads' (reverse power flow)."""


@pytest.mark.network_data
@pytest.mark.slow
@pytest.mark.parametrize("network_id", list(CATALOG))
def test_catalog_periods_without_coupling_are_separable(
    network_master: Callable[[str], Path], network_id: str
) -> None:
    """Four quarter-hour periods of a catalog feeder (IEEE 13 at two regulator taps), each
    against its own solve from the same flat start: the objectives and voltages match, each
    solution feasible in the other's NLP, and every period verifies in OpenDSS."""
    network_master(network_id)
    net = make_net(None, network_id, pv_edits(network_id, CATALOG[network_id]))
    a = net.compiled
    b = tap_step(net) if net.states[a][0].taps else a
    periods = [Period(a, 0.7, 1.0, 1.0), Period(b, 0.4, 1.0, 1.0),
               Period(a, 0.5, 1.0, 0.8), Period(b, 0.2, 1.0, 1.0)]  # fmt: skip
    problems, inputs = periods_of(net, periods, split=True, seed=7)
    horizon = OPFHorizon(problems, [0.25] * 4)
    together = horizon.solve(inputs)
    assert_additive(horizon, inputs, together)
    for p, problem, i, r in zip(periods, problems, inputs, together.periods, strict=True):
        verified(net, p.state_id, problem, i, r)


# ------------------------------------------------------------------- the structural cache


def test_horizons_are_kept_by_structure_and_boundedly(feeder: Net) -> None:
    """A horizon is built once per key (states in order, devices, objective structure and
    weights, coupling), each distinct state's problem asked once; beyond its size the least
    recently used is dropped; a problem not of the key's devices or objective is refused."""
    problems = {False: feeder.problem(), True: feeder.problem(export_split=True)}
    asked: list[tuple[str, bool]] = []

    def problem_of(state_id: str, split: bool) -> OPFProblem:
        asked.append((state_id, split))
        return problems[split]

    layout = devices(problems[False])
    cache = HorizonCache(problem_of, layout, size=2)
    first = cache.horizon(["a", "b"], False)
    assert asked == [("a", False), ("b", False)]
    assert cache.horizon(("a", "b"), False) is first  # a hit: nothing asked
    assert len(asked) == 2
    key = cache.key(["a", "b"], False)
    assert key in cache
    assert (key.horizon, key.devices, key.weights, key.coupling) == (2, layout, (1.0, 1.0),
                                                                     UNCOUPLED)  # fmt: skip
    weighted = cache.horizon(["a", "b"], False, [0.25, 0.25])  # other weights: another NLP
    assert weighted is not first
    assert weighted.weights == (0.25, 0.25)
    repeated = cache.horizon(["a", "b", "a"], False)  # each distinct state asked once
    assert asked[-2:] == [("a", False), ("b", False)]
    assert repeated.problems[0] is repeated.problems[2]
    assert len(cache) == 2  # bounded: the least recently used, ``first``, dropped
    assert key not in cache
    assert cache.horizon(["a", "b"], False) is not first
    assert cache.horizon(["a", "b"], True).problems[0].export_split
    assert cache.key(["b", "a"], False) != key  # the order of the states is the structure
    wrong = HorizonCache(problem_of, layout, zip_objective="loss_aware")
    with pytest.raises(ValueError, match="does not match"):
        wrong.horizon(["a"], False)
    assert len(wrong) == 0


# Storage the only controls: a load behind a short line, the unit at the source's terminal.
STORAGE_ONLY = {
    "master.dss": """\
Clear
New Circuit.st basekv=0.4 pu=1.0 phases=3 bus1=src.1.2.3 MVAsc3=100 MVAsc1=100
New Line.l1 bus1=src.1.2.3 bus2=b.1.2.3 phases=3 r1=0.01 x1=0.01 r0=0.01 x0=0.01 c1=0 c0=0
~ length=0.01 units=km
New Load.l bus1=b.1.2.3 phases=3 kV=0.4 kW=5 kvar=0 model=1
New Generator.bess_1 bus1=src.1.2.3 phases=3 kV=0.4 kW=1 kvar=0 model=1
Set VoltageBases=[0.4]
CalcVoltageBases
"""
}


def test_storage_alone_adds_no_circle_row(tmp_path: Path) -> None:
    """With storage the only controls no unit has a capability-circle row: the snapshot builds
    and solves at the storage unit's set point."""
    net = make_net(tmp_path, STORAGE_ONLY)
    problem = net.problem()
    assert problem.bess_names
    assert problem.pv_names + problem.wind_names + problem.dg_names == ()
    inputs = net.inputs(problem)
    result = snapshot(problem, inputs)
    assert result.status == SOLVED
    np.testing.assert_allclose(result.bess_p_w, inputs.bess_p_w, rtol=1e-9)
