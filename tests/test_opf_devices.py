"""The OPF's device models against OpenDSS: transformers, three-wire buses, wye, delta and
multi-phase loads and PV units; the transformer rating; the scaling on a medium-voltage feeder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("casadi")

from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.model.ground import capacitive_zones
from gridfm_datakit_distr.model.pairs import pair_voltages, phase_neutral_pairs
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf import problem as opf_problem
from gridfm_datakit_distr.opf import support as opf_support
from gridfm_datakit_distr.opf.problem import (
    SOLVED,
    OPFProblem,
    OPFResult,
    PowerFlowStart,
    economic,
    power_base,
)
from gridfm_datakit_distr.opf.support import transformer_loading, unsupported_reason
from gridfm_datakit_distr.opf.verify import TOLERANCE_PU, verify, voltage_gap
from tests.circuits import (
    DELTA_DELTA,
    DELTA_DELTA_ASYMMETRIC,
    DELTA_DELTA_CABLE,
    LATERAL,
    OPF_DEVICES,
    write_circuit,
)

WIDE = (0.5, 1.5)
"""Voltage limits that never bind here: the solution is the power flow at the dispatch."""


@dataclass
class Case:
    prepared: PreparedNetwork
    problem: OPFProblem


def build(root: Path, circuit: dict[str, str]) -> Case:
    write_circuit(root / "src", circuit)
    prepared = prepare_network(Network(id="t/dev", source="src", master="master.dss"), root=root)
    customers = customers_of(prepared)
    s_base = power_base([abs(complex(c.p_w, c.q_var)) for c in customers])
    source = read_source(prepared.ctx, prepared.model)
    return Case(prepared, OPFProblem(prepared.model, source, *WIDE, 300.0, s_base))


@pytest.fixture(scope="module")
def devices(tmp_path_factory: pytest.TempPathFactory) -> Case:
    return build(tmp_path_factory.mktemp("opf_devices"), OPF_DEVICES)


def solve(case: Case, p_avail_w: list[float], q_max_var: list[float] | None = None) -> OPFResult:
    customers = customers_of(case.prepared)
    assert tuple(c.element for c in customers) == case.problem.load_names
    n = len(case.problem.pv_names)
    api = case.prepared.ctx.api
    api.Vsources.First()
    return case.problem.solve(
        source_v_pu=float(api.Vsources.PU()),  # the circuit's own source voltage
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=p_avail_w,
        pv_s_rated_va=[1e6] * n,
        costs=economic(n),
        pv_q_max_var=[0.0] * n if q_max_var is None else q_max_var,
    )


def test_every_device_is_covered(devices: Case) -> None:
    assert unsupported_reason(devices.prepared.model) is None
    assert devices.problem.pv_names == (
        "Generator.pv_delta3",
        "Generator.pv_house",
        "Generator.pv_wye3",
    )
    assert devices.problem.transformer_names == ("Transformer.t",)
    model = devices.prepared.model
    three_wire = {n.bus for n in model.nodes if n.bus.startswith("mv")}
    assert not any(n.conductor == "n" for n in model.nodes if n.bus in three_wire)


def test_a_fixed_dispatch_reproduces_the_opendss_power_flow(devices: Case) -> None:
    """With no limit binding, the OPF keeps every unit at its available power (q held at 0):
    its solution is the power flow OpenDSS solves at the same set points."""
    p_avail = [10e3, 3e3, 10e3]  # the units' compiled outputs
    result = solve(devices, p_avail)
    assert result.status == SOLVED
    np.testing.assert_allclose(result.pv_p_w, p_avail, rtol=1e-6)
    np.testing.assert_allclose(result.pv_q_var, 0.0, atol=1e-3)
    check = verify(devices.prepared.ctx, devices.prepared.model, devices.problem.bounds, result)
    assert check.verified, check.reason
    assert check.max_dv_pu <= TOLERANCE_PU


def test_dispatchable_generators_have_a_capability_circle(tmp_path: Path) -> None:
    """The device network with its PV units as dispatchable generators of 1.1 kVA per kW: the
    NLP bounds each unit's ``p² + q²`` by its rating squared and ``|q|`` by 0.44 of it; a unit
    with no capacity has no circle row (unbounded: its gradient is zero at its fixed ``p = q =
    0``), and the dispatch verifies."""
    dss = OPF_DEVICES["master.dss"].replace("Generator.pv_", "Generator.dg_")
    case = build(tmp_path, {"master.dss": dss})
    problem = case.problem
    assert (len(problem.pv_names), len(problem.dg_names)) == (0, 3)
    solver, bounds = problem._solver, {}

    class Recorder:
        def __call__(self, **kwargs: Any) -> Any:
            bounds.update(kwargs)
            return solver(**kwargs)

        def stats(self) -> Any:
            return solver.stats()

    problem._solver = Recorder()
    customers = customers_of(case.prepared)
    api = case.prepared.ctx.api
    api.Vsources.First()
    p_max = np.array([10e3, 3e3, 0.0])
    s_rated, q_max = 1.1 * p_max, 0.44 * 1.1 * p_max
    result = problem.solve(
        source_v_pu=float(api.Vsources.PU()), load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers], pv_p_avail_w=[], pv_s_rated_va=[],
        costs=economic(0, 3), dg_p_max_w=p_max, dg_s_rated_va=s_rated, dg_q_max_var=q_max,
    )  # fmt: skip
    ubg = np.asarray(bounds["ubg"]).ravel()
    n_rated = problem._nt + problem._nl_lim
    circle = ubg[ubg.size - n_rated - 3 : ubg.size - n_rated]
    np.testing.assert_allclose(circle[:2], (s_rated[:2] / problem.s_base_va) ** 2, rtol=1e-12)
    assert circle[2] == np.inf
    assert result.status == SOLVED
    np.testing.assert_allclose(result.dg_p_w, p_max, rtol=1e-6, atol=1e-6)  # cheaper: at p_max
    assert np.all(np.abs(result.dg_q_var) <= q_max * (1 + 1e-7) + 1e-6)
    assert np.all(result.dg_p_w**2 + result.dg_q_var**2 <= s_rated**2 * (1 + 1e-7) + 1e-6)
    np.testing.assert_allclose(result.dg_s_rated_va, s_rated, rtol=1e-15)
    np.testing.assert_allclose(result.dg_q_max_var, q_max, rtol=1e-15)
    check = verify(case.prepared.ctx, case.prepared.model, problem.bounds, result)
    assert check.verified, check.reason


def test_reverse_flow_is_curtailed_to_the_transformer_rating(devices: Case) -> None:
    p_avail = [250e3, 3e3, 250e3]  # far more than the loads and the 250 kVA transformer
    result = solve(devices, p_avail, q_max_var=[0.0, 0.0, 0.0])
    assert result.status == SOLVED
    assert sum(p_avail) - result.pv_p_w.sum() > 1e3
    (xfm,) = [e for e in devices.prepared.model.elements if e.name == "Transformer.t"]
    assert transformer_loading(xfm, result.v) == pytest.approx(1.0, rel=1e-6)
    assert xfm.yprim is not None  # the loads are unbalanced: a phase binds before the total
    local = np.array([0.0 if k < 0 else result.v[k] for k in xfm.local_nodes()])
    assert abs(np.sum(local[:4] * np.conj(xfm.yprim[:4] @ local))) < 0.995 * 250e3  # was 1
    check = verify(devices.prepared.ctx, devices.prepared.model, devices.problem.bounds, result)
    assert check.verified, check.reason


def test_the_power_base_follows_the_loads() -> None:
    assert power_base([800.0, 1200.0, 3000.0]) == 1e3  # 5 kVA in all
    assert power_base([2e5, 5e5, 9e5]) == 1e5  # 1.6 MVA in all
    assert power_base([]) == 1e3
    assert power_base([10.0]) == 1e3  # never below 1 kVA


def test_a_medium_voltage_feeder_solves_on_its_power_base(tmp_path: Path) -> None:
    case = build(tmp_path, LATERAL)  # 11 kV, loads of 104 and 538 kVA
    assert case.problem.s_base_va == 1e4  # a tenth of 642 kVA, floored
    result = solve(case, [])
    assert result.status == SOLVED
    check = verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result)
    assert check.verified, check.reason


def test_a_start_at_the_power_flow_reaches_the_same_optimum(devices: Case) -> None:
    """The second start of the labeller: at the power flow of the same scenario."""
    ctx = devices.prepared.ctx
    p_avail = [10e3, 3e3, 10e3]  # the units' compiled outputs: the power flow ctx holds
    order = {name: j for j, name in enumerate(ctx.ynode_order())}
    v = ctx.ynode_voltages()[[order[n.opendss_node.lower()] for n in devices.prepared.model.nodes]]
    start = PowerFlowStart(v=v, pv_p_w=np.array(p_avail), pv_q_var=np.zeros(3))
    flat = solve(devices, p_avail)
    customers = customers_of(devices.prepared)
    ctx.api.Vsources.First()
    warm = devices.problem.solve(
        source_v_pu=float(ctx.api.Vsources.PU()),
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=p_avail,
        pv_s_rated_va=[1e6] * 3,
        costs=economic(3),
        pv_q_max_var=[0.0] * 3,
        start=start,
    )
    assert (flat.status, warm.status) == (SOLVED, SOLVED)
    assert warm.objective == pytest.approx(flat.objective, rel=1e-9)
    assert warm.iterations < flat.iterations


def test_a_zone_grounded_by_convention_is_bounded_and_verified_phase_to_phase(
    tmp_path: Path,
) -> None:
    """Bus x floats behind a delta-delta transformer: its bounds are phase to phase, on √3 times
    the nominal line-to-neutral voltage, and the dispatch verifies in OpenDSS."""
    case = build(tmp_path, DELTA_DELTA)
    model = case.prepared.model
    x = sorted(n.idx for n in model.nodes if n.bus == "x")
    assert [list(z) for z in case.problem.conventional] == [x]
    pairs = [tuple(p) for p in case.problem.pairs if p[0] in x]
    assert pairs == [(x[0], x[1]), (x[1], x[2]), (x[2], x[0])]
    at_x = np.isin(case.problem.pairs[:, 0], x)
    nominal = np.sqrt(3.0) * model.nodes[x[0]].nominal_v_ln
    np.testing.assert_allclose(case.problem.vpn_hi_v[at_x], WIDE[1] * nominal, rtol=1e-12)
    result = solve(case, [20e3])
    assert result.status == SOLVED
    check = verify(case.prepared.ctx, model, case.problem.bounds, result)
    assert check.verified, check.reason


def ipopt_sees(problem: OPFProblem, zone: list[int]) -> float:
    """The smallest common-mode shift of ``zone`` (pu) that Ipopt's convergence test sees in the
    KCL rows: its tolerance 1e-9 over the largest change of a row per unit shift, each row
    scaled as Ipopt's gradient-based scaling does (largest gradient 100)."""
    n_x = problem._solver.size1_in("x0")
    costs = economic(len(problem.pv_names))
    par = problem.parameters(1.0, 0.0, None, costs.c1, costs.c2)
    jac = sp.csr_matrix(problem._solver.get_function("nlp_jac_g")(np.zeros(n_x), par)[1].sparse())
    kcl = jac[: 2 * problem._n - 2 * problem._grounded.size]
    shift = np.zeros(n_x)
    shift[zone] = 1.0  # the real parts of the zone's voltages, one base
    peak = np.asarray(abs(kcl).max(axis=1).todense()).ravel()
    seen = np.abs(kcl @ shift) * np.minimum(1.0, 100.0 / np.where(peak > 0, peak, 1.0))
    return 1e-9 / float(seen.max())


def test_a_capacitive_zone_is_bounded_phase_to_phase_and_verified_to_ground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a zone the cable's capacitance ties to ground the voltages to ground are labels,
    verified as they are; with no ground reference they hang on that weak shunt, so the bounds
    are on the phase-to-phase voltages, the ones its delta loads see. Its net-current row lets
    Ipopt see a common-mode error of 1e-9 pu; its KCL rows alone, scaled by their series
    admittances, see none below 1e-5 pu, ten times the verification's tolerance."""
    case = build(tmp_path / "rows", DELTA_DELTA_CABLE)
    model = case.prepared.model
    zone = sorted(n.idx for n in model.nodes if n.bus in ("x", "y"))
    assert unsupported_reason(model) is None
    assert capacitive_zones(model) == [zone]
    assert case.problem.conventional == []  # no common mode removed in the verification
    at_zone = np.isin(case.problem.pairs[:, 0], zone)
    assert np.isin(case.problem.pairs[at_zone, 1], zone).all()  # phase to phase, in the zone
    assert at_zone.sum() == 6  # each bus's ring; the delta units' branches are on it
    assert ipopt_sees(case.problem, zone) <= np.sqrt(2.0) * 1e-9  # real and imaginary rows
    result = solve(case, [20e3])
    assert result.status == SOLVED
    check = verify(case.prepared.ctx, model, case.problem.bounds, result)
    assert check.verified, check.reason
    assert check.max_dv_pu <= TOLERANCE_PU
    monkeypatch.setattr(opf_problem, "_zone_rows", lambda a, *_: a)
    plain = build(tmp_path / "plain", DELTA_DELTA_CABLE)
    assert ipopt_sees(plain.problem, zone) > 1e-5


def test_an_ungrounded_zone_is_feasible_phase_to_phase_where_to_ground_it_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the cable's capacitance on phase a alone, the zone's common mode follows a: its
    voltage to ground is about 0, b's and c's about √3 times their nominal, outside any bound a
    dispatch could meet, while the phase-to-phase voltages are at 0.99 pu. Bounded phase to
    phase, the dispatch solves and verifies in OpenDSS (voltages to ground as they are); bounded
    phase to ground, as before such zones were read so, the same NLP is infeasible."""
    case = build(tmp_path / "pp", DELTA_DELTA_ASYMMETRIC)
    model = case.prepared.model
    zone = sorted(n.idx for n in model.nodes if n.bus in ("x", "y"))
    assert capacitive_zones(model) == [zone]
    ctx = case.prepared.ctx
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    to_ground = np.abs(v[zone]) / np.array([model.nodes[i].nominal_v_ln for i in zone])
    assert to_ground.min() < 0.01
    assert to_ground.max() > np.sqrt(3.0) * 0.98 > WIDE[1]
    at_zone = np.isin(case.problem.pairs[:, 0], zone)
    pp = np.abs(pair_voltages(v, case.problem.pairs[at_zone])) / case.problem.vpn_hi_v[at_zone]
    assert np.all(pp * WIDE[1] > 0.98)  # about 1 pu of √3 times the nominal
    result = solve(case, [20e3])
    assert result.status == SOLVED
    check = verify(ctx, model, case.problem.bounds, result)
    assert check.verified, check.reason
    assert check.max_dv_pu <= TOLERANCE_PU
    monkeypatch.setattr(opf_support, "voltage_bound_pairs", lambda m: phase_neutral_pairs(m))
    to_ground_bounds = build(tmp_path / "pg", DELTA_DELTA_ASYMMETRIC)
    assert np.all(to_ground_bounds.problem.pairs[:, 1] == GROUND)
    assert solve(to_ground_bounds, [20e3]).status != SOLVED


def test_the_gap_ignores_a_common_mode_shift_only() -> None:
    """In a zone grounded by convention a common-mode shift passes and a perturbed
    phase-to-phase voltage fails: the comparison is not vacuous."""
    base = np.full(5, 1000.0)
    v = np.exp(-2j * np.pi / 3 * np.arange(5)) * 1000.0
    zone = [np.array([2, 3, 4], dtype=np.int64)]
    shifted = v.copy()
    shifted[2:] += 37.0 - 12.0j  # the zone's common mode moves
    assert voltage_gap(shifted, v, base, zone) <= 1e-12
    assert voltage_gap(shifted, v, base, []) > 1e-2  # without the zone it would fail
    perturbed = shifted.copy()
    perturbed[3] += 2e-3  # one phase-to-phase voltage moves by 2e-6 pu
    assert voltage_gap(perturbed, v, base, zone) > TOLERANCE_PU
    outside = v.copy()
    outside[0] += 2e-3
    assert voltage_gap(outside, v, base, zone) > TOLERANCE_PU
