"""The single-period OPF block (needs the ``opf`` extra): what Ipopt receives from the snapshot
problem is the stage's own functions, bit for bit; the stage's written-out derivatives are the
derivatives of its own constraints and Lagrangian; its residuals vanish at a solved point."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

import casadi as ca

from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf.problem import SOLVED, OPFProblem, SolveInputs, economic
from gridfm_datakit_distr.opf.stage import stage_solver
from tests.circuits import OPF_FEEDER, closed_switch, write_circuit
from tests.test_opf_problem import EVERY_BLOCK
from tests.test_zip_loads import loads_of, zip_edit

ZIP_EDITS = tuple(zip_edit(n, (0.3, 0.5, 0.2, 0.6, 0.1, 0.3)) for n in loads_of(OPF_FEEDER))
CASES = {
    "every_block": (EVERY_BLOCK, (), {"trafo_thermal_mode": "both", "export_split": True,
                                       "source_power_at": "ideal"}),
    "feeder": (OPF_FEEDER, (), {}),
    "zip_loss_aware": (OPF_FEEDER, ZIP_EDITS, {"zip_objective": "loss_aware"}),
    "closed_switch": (closed_switch(OPF_FEEDER, amps=60.0), (), {"trafo_thermal_mode": "power"}),
}  # fmt: skip
"""Every block of the NLP between them: transformer power and current rows, rated lines and a
rated closed switch, ideal grounds, DG, storage, ZIP rows, the source's export split, either
source power and either ZIP objective."""
JVP_REL = 1e-12
"""Written-out against AD derivatives: round-off of the largest entry, as for the Jacobian."""


@dataclass
class Case:
    prepared: PreparedNetwork
    problem: OPFProblem


@pytest.fixture(scope="module", params=list(CASES))
def case(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Case:
    circuit, edits, options = CASES[request.param]
    root = tmp_path_factory.mktemp(request.param)
    write_circuit(root / "src", circuit)
    prepared = prepare_network(
        Network(id="t/stage", source="src", master="master.dss"), root=root, edits=list(edits)
    )
    source = read_source(prepared.ctx, prepared.model)
    return Case(prepared, OPFProblem(prepared.model, source, 0.94, 1.10, **options))


def point(problem: OPFProblem, seed: int) -> tuple[np.ndarray, ...]:
    """A random ``x``, parameters (quadratic costs of p and q, a negative sequence, ZIP set-points
    and export prices), multipliers and a direction."""
    rng = np.random.default_rng(seed)
    layout, ng, nz = problem.layout, problem._ng, problem._zip.size
    c1, c2, cq = rng.uniform(0, 1, 1 + ng), rng.uniform(0.1, 1, 1 + ng), rng.uniform(0.1, 1, ng)
    zip_pu = rng.uniform(0, 1, nz) + 1j * rng.uniform(0, 1, nz)
    par = problem.parameters(1.02, 0.02, 2.2, c1, c2, zip_pu, cq, export=(0.3 * c1[0], 0.4))
    x = rng.uniform(-1, 1, layout.nx)
    return x, par, rng.uniform(-1, 1, layout.n_g), rng.uniform(-1, 1, layout.nx)


def dense(m: ca.DM) -> np.ndarray:
    return np.array(ca.densify(m))


def same(a: ca.DM, b: ca.DM) -> bool:
    """Equal values and sparsity, bit for bit."""
    return bool(a.sparsity() == b.sparsity()) and np.array_equal(a.nonzeros(), b.nonzeros())


def test_ipopt_receives_the_stage_itself(case: Case) -> None:
    """The snapshot solver's objective, residuals, gradient, Jacobian and Lagrangian Hessian are
    the stage's at the same point, values and sparsity alike, bit for bit."""
    problem = case.problem
    solver, stage = problem._solver, problem.stage
    for seed in range(3):
        x, par, lam, _ = point(problem, seed)
        f, g = stage.fg(x, par)
        assert same(solver.get_function("nlp_f")(x, par), f)
        assert same(solver.get_function("nlp_g")(x, par), g)
        jac = solver.get_function("nlp_jac_g")(x, par)
        assert same(jac[0], g)
        assert same(jac[1], stage.jac_g(x, par)[1])
        hess = solver.get_function("nlp_hess_l")(x, par, 0.7, lam)
        assert same(hess, stage.hess_lag(x, par, 0.7, lam))
        xs, ps = ca.MX.sym("x", x.size), ca.MX.sym("p", par.size)
        grad = ca.Function("grad", [xs, ps], [ca.gradient(stage.fg(xs, ps)[0], xs)])
        assert same(solver.get_function("nlp_grad_f")(x, par)[1], grad(x, par))
        assert float(stage.f(x, par)) == float(f)  # the SX objective alone


def test_the_stage_derivatives_are_those_of_its_own_rows(case: Case) -> None:
    """Jacobian-vector and Hessian-vector products of the written-out derivatives equal CasADi's
    forward AD of the stage's own ``g`` and of its Lagrangian's gradient, to round-off."""
    problem = case.problem
    stage, layout = problem.stage, problem.layout
    xs, ps = ca.MX.sym("x", layout.nx), ca.MX.sym("p", layout.n_par)
    vs, ls = ca.MX.sym("v", layout.nx), ca.MX.sym("lam", layout.n_g)
    f, g = stage.fg(xs, ps)
    lagrangian = 0.7 * f + ca.dot(ls, g)
    hv = ca.jtimes(ca.gradient(lagrangian, xs), xs, vs)
    ad = ca.Function("ad", [xs, ps, vs, ls], [ca.jtimes(g, xs, vs), hv])
    for seed in range(3):
        x, par, lam, v = point(problem, seed)
        jv_ad, hv_ad = (dense(m).ravel() for m in ad(x, par, v, lam))
        jv = dense(stage.jac_g(x, par)[1]) @ v
        upper = dense(stage.hess_lag(x, par, 0.7, lam))
        hv = (upper + upper.T - np.diag(np.diag(upper))) @ v
        for mine, theirs in ((jv, jv_ad), (hv, hv_ad)):
            assert np.max(np.abs(mine - theirs)) <= JVP_REL * np.max(np.abs(theirs))


def test_the_stage_residuals_vanish_at_a_solved_point(case: Case) -> None:
    """At the snapshot's optimum the stage's own rows meet the scenario's bounds: equalities to
    Ipopt's tolerance, inequalities and boxes exactly (bounds are not relaxed)."""
    problem, customers = case.problem, customers_of(case.prepared)
    n_pv, n_dg, n_bess = len(problem.pv_names), len(problem.dg_names), len(problem.bess_names)
    costs = economic(n_pv, n_dg, n_bess)
    if problem.export_split:
        costs = replace(costs, source_c1_export=0.1)
    inputs = SolveInputs(
        source_v_pu=1.0, load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers], pv_p_avail_w=[10e3] * n_pv,
        pv_s_rated_va=[11e3] * n_pv, costs=costs, bess_p_w=[1e3] * n_bess,
        dg_p_max_w=[5e3] * n_dg,
    )  # fmt: skip
    nlp = problem.stage_nlp(inputs)
    sol = problem._solver(x0=nlp.x0, p=nlp.par, lbx=nlp.lbx, ubx=nlp.ubx, lbg=nlp.lbg, ubg=nlp.ubg)
    assert problem._solver.stats()["return_status"] == SOLVED
    x = np.asarray(sol["x"]).ravel()
    g = dense(problem.stage.fg(x, nlp.par)[1]).ravel()
    eq = nlp.lbg == nlp.ubg
    assert np.max(np.abs(g[eq] - nlp.lbg[eq])) <= 1e-9
    assert np.all(g[~eq] >= nlp.lbg[~eq])
    assert np.all(g[~eq] <= nlp.ubg[~eq])
    assert np.all(x >= nlp.lbx)
    assert np.all(x <= nlp.ubx)


@pytest.mark.parametrize("weights", [[], [1.0, 1.0], [0.0], [-1.0], [float("nan")]])
def test_stages_side_by_side_need_one_positive_weight_each(
    tmp_path: Path, weights: list[float]
) -> None:
    write_circuit(tmp_path / "src", OPF_FEEDER)
    prepared = prepare_network(Network(id="t/w", source="src", master="master.dss"), root=tmp_path)
    problem = OPFProblem(prepared.model, read_source(prepared.ctx, prepared.model), 0.94, 1.10)
    with pytest.raises(ValueError, match="weight"):
        stage_solver([problem.stage], weights, 10.0)
