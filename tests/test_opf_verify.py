"""Verification of an OPF dispatch in OpenDSS on the inline feeder (needs the ``opf`` extra)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("casadi")

from pathlib import Path

from gridfm_datakit_distr.config.schema import resolve_v_nev_max_v
from gridfm_datakit_distr.evaluation import OPFDispatch, OPFScenarioSpec, evaluate_opf_dispatch
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.model.pairs import pair_voltages
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf.problem import S_BASE_VA, SOLVED, OPFProblem, OPFResult, economic
from gridfm_datakit_distr.opf.verify import TOLERANCE_PU, Verification, verify
from gridfm_datakit_distr.scenarios.controls import model_at_state, read_state, settle
from tests.circuits import CONTROLLED, write_circuit
from tests.test_opf_problem import VMAX_PU, VMIN_PU, Case, make_case, solve


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> Case:
    return make_case(tmp_path_factory.mktemp("opf_verify"))


def uncontrolled(case: Case, pv_kw: float) -> np.ndarray:
    """Set the scenario's PV outputs (unity power factor) and solve its power flow: the state
    the scenario loop leaves the context in. Returns the node voltages (V), model order."""
    ctx = case.prepared.ctx
    for name in case.problem.pv_names:
        ctx.command(f"Edit {name} kW={pv_kw!r} kvar=0")
    ctx.command("Set Mode=Snap")
    assert ctx.solve().converged
    return ctx.ynode_voltages()[case.to_model]


def outputs(case: Case) -> list[tuple[float, float]]:
    api = case.prepared.ctx.api
    out = []
    for name in case.problem.pv_names:
        api.Generators.Name(name.split(".", 1)[1])
        out.append((float(api.Generators.kW()), float(api.Generators.kvar())))
    return out


@pytest.mark.parametrize(("pv_kw", "kva_per_kwp"), [(2.0, 1.25), (30.0, 1.0)])
def test_the_opf_dispatch_verifies(case: Case, pv_kw: float, kva_per_kwp: float) -> None:
    uncontrolled(case, pv_kw)
    result = solve(case, pv_kw=pv_kw, kva_per_kwp=kva_per_kwp)
    assert result.solved
    check = verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result)
    assert check.verified, check.reason
    assert check.reason is None
    assert check.converged
    assert check.max_dv_pu <= TOLERANCE_PU
    assert check.max_bound_excess_pu <= TOLERANCE_PU


NEV_CAP_V = resolve_v_nev_max_v("ieee1695_stray")


def test_a_neutral_to_earth_cap_curtails_to_the_cap_and_verifies(case: Case) -> None:
    """15 kW of single-phase PV on b2's phases b and c lift its neutral to 14 V to earth with
    every phase voltage within its bounds; the uncapped OPF, trading active for reactive power
    to cut the losses, still leaves it at 12 V. Capped at IEEE 1695's 10 V, each neutral's row is
    bounded above only (inactive at the flat start's V_n = 0, where its gradient vanishes): the
    OPF curtails more, until b2's neutral sits at the cap, no phase bound active, and the
    dispatch verifies in OpenDSS within it."""
    assert NEV_CAP_V == 10.0
    v_pf = uncontrolled(case, 15.0)
    model = case.prepared.model
    problem = OPFProblem(model, case.source, VMIN_PU, VMAX_PU, v_nev_max_v=NEV_CAP_V)
    capped = problem.vpn_lo_v == 0
    nev = problem.pairs[capped, 0]
    assert sorted(model.nodes[i].bus for i in nev) == ["b1", "b2", "src"]
    assert {model.nodes[i].conductor for i in nev} == {"n"}
    assert (problem.pairs[capped, 1] == GROUND).all()
    assert np.isneginf(problem._vpn2[0][capped]).all()
    np.testing.assert_allclose(problem.vpn_hi_v[capped], NEV_CAP_V, rtol=0)
    phase, lo, hi = problem.pairs[~capped], problem.vpn_lo_v[~capped], problem.vpn_hi_v[~capped]
    vpn = np.abs(pair_voltages(v_pf, phase))
    assert np.all((lo < vpn) & (vpn < hi))  # class A but for the neutral
    assert np.abs(v_pf[nev]).max() > 1.4 * NEV_CAP_V
    try:
        free = solve(case, pv_kw=15.0, kva_per_kwp=1.0)
        assert free.solved
        assert np.abs(free.v[nev]).max() > 1.2 * NEV_CAP_V
        result = solve(replace(case, problem=problem), pv_kw=15.0, kva_per_kwp=1.0)
        assert result.status == SOLVED
        assert np.sum(free.pv_p_w - result.pv_p_w) > 100.0  # W: curtailed for the cap
        assert np.abs(result.v[nev]).max() == pytest.approx(NEV_CAP_V, rel=1e-6)
        vpn = np.abs(pair_voltages(result.v, phase))
        assert np.all((lo * (1 + 1e-3) < vpn) & (vpn < hi * (1 - 1e-3)))
        check = verify(case.prepared.ctx, model, problem.bounds, result)
        assert check.verified, check.reason
        assert check.max_bound_excess_pu <= TOLERANCE_PU
    finally:
        uncontrolled(case, 2.0)  # the circuit's own outputs, for the tests after


def test_a_dispatch_altered_by_hand_fails_on_the_voltages(case: Case) -> None:
    uncontrolled(case, 30.0)
    result = solve(case, pv_kw=30.0, kva_per_kwp=1.0)
    p = result.pv_p_w.copy()
    p[0] *= 1.01
    check = verify(
        case.prepared.ctx, case.prepared.model, case.problem.bounds, replace(result, pv_p_w=p)
    )
    assert not check.verified
    assert check.converged
    assert check.reason is not None
    assert check.reason.startswith("voltages")
    assert check.max_dv_pu > TOLERANCE_PU


def test_a_dispatch_outside_an_inverter_rating_is_not_verified(case: Case) -> None:
    uncontrolled(case, 30.0)
    result = solve(case, pv_kw=30.0, kva_per_kwp=1.0)
    ctx, model = case.prepared.ctx, case.prepared.model
    assert verify(ctx, model, case.problem.bounds, result).verified
    derated = replace(result, pv_s_rated_va=0.95 * result.pv_s_rated_va)
    check = verify(ctx, model, case.problem.bounds, derated)
    assert not check.verified
    assert check.reason is not None
    assert check.reason.startswith("inverter rating exceeded: Generator.pv_h")


def zero_rated(case: Case) -> OPFResult:
    """The OPF with the first PV unit rated at 0 VA (and 2 kW available on both)."""
    uncontrolled(case, 2.0)
    customers = customers_of(case.prepared)
    result = case.problem.solve(
        source_v_pu=1.0,
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=[2e3, 2e3],
        pv_s_rated_va=[0.0, 2.5e3],
        costs=economic(2),
    )
    assert result.solved
    return result


@pytest.mark.parametrize("s_base_va", [S_BASE_VA, 1e6])
def test_a_unit_rated_at_zero_verifies_at_zero_output(case: Case, s_base_va: float) -> None:
    """The NLP bounds a unit rated 0 VA to exactly 0 (its box clipped to the rating), under any
    power base."""
    problem = OPFProblem(case.prepared.model, case.source, VMIN_PU, VMAX_PU, s_base_va=s_base_va)
    result = zero_rated(replace(case, problem=problem))
    assert result.pv_p_w[0] == result.pv_q_var[0] == 0.0
    check = verify(case.prepared.ctx, case.prepared.model, problem.bounds, result)
    assert check.verified, check.reason


@pytest.mark.parametrize("s_base_va", [S_BASE_VA, 1e6])
def test_a_verified_label_with_a_unit_rated_at_zero_is_feasible(
    case: Case, s_base_va: float
) -> None:
    """The evaluation accepts the round-off the verification accepts on a unit rated 0 VA,
    given the NLP's power base; without it any output there is an infinite excess."""
    problem = OPFProblem(case.prepared.model, case.source, VMIN_PU, VMAX_PU, s_base_va=s_base_va)
    result = zero_rated(replace(case, problem=problem))
    q = result.pv_q_var.copy()
    q[0] = 1e-2 * TOLERANCE_PU * s_base_va  # a round-off of the base, as an older label may hold
    result = replace(result, pv_q_var=q)
    ctx, model = case.prepared.ctx, case.prepared.model
    assert verify(ctx, model, problem.bounds, result).verified
    label = OPFDispatch(result.pv_p_w, result.pv_q_var)
    spec = OPFScenarioSpec(
        pv_names=problem.pv_names, dg_names=(), pv_p_avail_w=np.array([2e3, 2e3]),
        pv_s_rated_va=result.pv_s_rated_va, pv_q_max_var=result.pv_s_rated_va,
        dg_p_max_w=np.zeros(0), source_c1=1.0, source_c2=0.0, der_c1=np.zeros(2),
        der_c2=np.zeros(2), source_v_pu=1.0, vmin_pu=VMIN_PU, vmax_pu=VMAX_PU,
        label_objective=result.objective, label_dispatch=label, s_base_va=s_base_va,
    )  # fmt: skip
    e = evaluate_opf_dispatch(ctx, model, case.source, spec, label)
    assert e.feasible
    assert e.inverter_excess_pu == e.control_bound_excess_pu == 0.0
    strict = evaluate_opf_dispatch(ctx, model, case.source, replace(spec, s_base_va=None), label)
    assert strict.inverter_excess_pu == math.inf
    assert not strict.feasible


def test_a_unit_rated_at_zero_fails_verification_with_nonzero_output(case: Case) -> None:
    result = zero_rated(case)
    p = result.pv_p_w.copy()
    p[0] = 1.0  # W, on a unit rated 0 VA
    check = verify(
        case.prepared.ctx, case.prepared.model, case.problem.bounds, replace(result, pv_p_w=p)
    )
    assert not check.verified
    assert check.reason is not None
    assert "inverter rating exceeded: Generator.pv_h2" in check.reason


def test_the_uncontrolled_power_flow_is_reproduced_afterwards(case: Case) -> None:
    before = uncontrolled(case, 30.0)
    set_before = outputs(case)
    result = solve(case, pv_kw=30.0, kva_per_kwp=1.0)
    assert verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result).verified
    assert outputs(case) == set_before
    ctx = case.prepared.ctx
    ctx.command("Set Mode=Snap")
    assert ctx.solve().converged
    np.testing.assert_array_equal(ctx.ynode_voltages()[case.to_model], before)


def test_controls_hold_tells_whether_the_controls_keep_the_state(tmp_path: Path) -> None:
    write_circuit(tmp_path / "src", CONTROLLED)
    prepared = prepare_network(
        Network(id="t/ctrl", source="src", master="master.dss"), root=tmp_path
    )
    ctx = prepared.ctx
    settle(ctx, "static_settle", "t/ctrl/v0000")  # taps and steps the controls hold, frozen
    settled = read_state(ctx, "t/ctrl/v0000", "as_is")
    held = controlled_case_at(prepared)
    assert held.verified, held.reason
    assert held.controls_hold is True
    assert read_state(ctx, "t/ctrl/v0000", "as_is").state_id == settled.state_id  # restored
    (t, taps) = settled.taps[0]
    ctx.api.Transformers.Name(t)
    ctx.api.Transformers.Wdg(2)
    ctx.api.Transformers.Tap(taps[1] + 0.05)  # a state the regulator would leave
    moved = controlled_case_at(prepared)
    assert moved.verified, moved.reason
    assert moved.controls_hold is False


def controlled_case_at(prepared: PreparedNetwork) -> Verification:
    """Verification of the OPF at the state the context holds."""
    ctx = prepared.ctx
    ctx.command("Set ControlMode=OFF")
    ctx.command("Set Mode=Snap")
    assert ctx.solve().converged
    model = model_at_state(prepared.model, ctx)
    problem = OPFProblem(model, read_source(ctx, model), 0.5, 1.5)
    customers = customers_of(prepared)
    ctx.api.Vsources.First()
    result = problem.solve(
        source_v_pu=float(ctx.api.Vsources.PU()),
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=[],
        pv_s_rated_va=[],
        costs=economic(0),
    )
    assert result.solved
    return verify(ctx, model, problem.bounds, result)


def test_without_controls_controls_hold_is_none(case: Case) -> None:
    uncontrolled(case, 2.0)
    result = solve(case, pv_kw=2.0, kva_per_kwp=1.25)
    check = verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result)
    assert check.controls_hold is None
