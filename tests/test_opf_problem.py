"""The OPF problem on an inline four-wire feeder (needs the ``opf`` extra)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("casadi")

import casadi as ca

from gridfm_datakit_distr.engine.context import complex_from_interleaved
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.source import Source, SourcePowerAt
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf import problem as opf_problem
from gridfm_datakit_distr.opf import support as opf_support
from gridfm_datakit_distr.opf.problem import (
    SOLVED,
    Costs,
    OPFProblem,
    OPFResult,
    PowerFlowStart,
    _closed_switches,
    _shunts_only,
    _zone_rows,
    economic,
)
from gridfm_datakit_distr.solve.pf_batch import (
    NEG_SEQUENCE_SOURCE,
    add_negative_sequence_source,
    negative_sequence_current,
)
from tests.circuits import (
    FOUR_WIRE,
    OPF_DEVICES,
    OPF_FEEDER,
    OPF_LOADS,
    closed_switch,
    rated_line,
    write_circuit,
)

VMIN_PU, VMAX_PU = 0.94, 1.10
"""Per unit of the nominal voltage: the feeder's 0.4 kV base, 230.94 V phase-to-neutral."""
REL_TOL = 1e-6
"""Solver accuracy asked of a label: Ipopt runs at tol 1e-9 on per-unit quantities."""


@dataclass
class Case:
    prepared: PreparedNetwork
    source: Source
    problem: OPFProblem
    to_model: np.ndarray


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> Case:
    return make_case(tmp_path_factory.mktemp("opf"))


def make_case(root: Path, circuit: dict[str, str] = OPF_FEEDER) -> Case:
    """The inline feeder (or ``circuit``, the same feeder changed) prepared, its source and its
    OPF problem."""
    write_circuit(root / "src", circuit)
    prepared = prepare_network(Network(id="t/opf", source="src", master="master.dss"), root=root)
    source = read_source(prepared.ctx, prepared.model)
    problem = OPFProblem(prepared.model, source, VMIN_PU, VMAX_PU)
    order = {name: j for j, name in enumerate(prepared.ctx.ynode_order())}
    to_model = np.array([order[n.opendss_node.lower()] for n in prepared.model.nodes])
    return Case(prepared, source, problem, to_model)


def solve(case: Case, pv_kw: float, kva_per_kwp: float, source_v_pu: float = 1.0) -> OPFResult:
    customers = customers_of(case.prepared)
    assert tuple(c.element for c in customers) == case.problem.load_names
    assert case.problem.pv_names == ("Generator.pv_h2", "Generator.pv_h3")
    return case.problem.solve(
        source_v_pu=source_v_pu,
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=[pv_kw * 1e3] * 2,
        pv_s_rated_va=[pv_kw * kva_per_kwp * 1e3] * 2,
        costs=economic(2),
    )


def vpn(case: Case, v: np.ndarray) -> np.ndarray:
    nodes = case.prepared.model.nodes
    neutral = {n.bus: n.idx for n in nodes if n.conductor == "n"}
    return np.array([abs(v[n.idx] - v[neutral[n.bus]]) for n in nodes if n.conductor != "n"])


def test_the_source_reproduces_the_power_flow(case: Case) -> None:
    ctx = case.prepared.ctx
    assert case.prepared.solve.converged
    v = ctx.ynode_voltages()[case.to_model]
    ctx.activate_element("Vsource.source")
    i_into = complex_from_interleaved(ctx.api.CktElement.Currents())[:3]
    e = v[case.source.nodes] - np.linalg.solve(case.source.y_s, i_into)
    assert np.max(np.abs(e - case.source.e_v)) < 1e-9 * np.max(np.abs(case.source.e_v))


def test_without_violation_every_unit_keeps_its_available_power(case: Case) -> None:
    result = solve(case, pv_kw=2.0, kva_per_kwp=1.25)
    assert result.status == SOLVED
    assert result.solved
    np.testing.assert_allclose(result.pv_p_w, 2e3, rtol=REL_TOL, atol=0)
    lo, hi = case.problem.vpn_lo_v.min(), case.problem.vpn_hi_v.max()
    assert lo < vpn(case, result.v).min() <= vpn(case, result.v).max() < hi
    # The dispatch, reactive power included, gives OpenDSS the same voltages.
    ctx = case.prepared.ctx
    for name, p, q in zip(case.problem.pv_names, result.pv_p_w, result.pv_q_var, strict=True):
        ctx.command(f"Edit {name} kW={float(p) / 1e3!r} kvar={float(q) / 1e3!r}")
    try:
        assert ctx.solve().converged
        v_dss = ctx.ynode_voltages()[case.to_model]
    finally:
        for name in case.problem.pv_names:
            ctx.command(f"Edit {name} kW=2 kvar=0")
    assert np.max(np.abs(v_dss - result.v)) < 1e-6 * 230.0


def test_overvoltage_is_curtailed_to_the_bound(case: Case) -> None:
    # Inverters rated at their kWp: no reactive power without curtailing (with headroom the
    # reactive power alone clears this overvoltage).
    result = solve(case, pv_kw=30.0, kva_per_kwp=1.0)
    assert result.status == SOLVED
    assert np.sum(30e3 - result.pv_p_w) > 1.0  # W, far above the solver's accuracy
    v_max = vpn(case, result.v).max()
    v_bound = VMAX_PU * 400 / 3**0.5  # V
    assert np.allclose(case.problem.vpn_hi_v, v_bound, rtol=1e-12)
    assert abs(v_max - v_bound) <= REL_TOL * v_bound
    s2 = result.pv_q_var**2 + result.pv_p_w**2
    np.testing.assert_array_less(s2, (30e3) ** 2 * (1 + REL_TOL))


def test_a_model_serves_scenario_after_scenario(case: Case) -> None:
    first = solve(case, pv_kw=2.0, kva_per_kwp=1.25)
    solve(case, pv_kw=30.0, kva_per_kwp=1.0)
    again = solve(case, pv_kw=2.0, kva_per_kwp=1.25)
    assert (again.status, again.objective, again.iterations) == (
        first.status,
        first.objective,
        first.iterations,
    )
    np.testing.assert_array_equal(again.v, first.v)


def test_an_infeasible_scenario_returns_its_status(case: Case) -> None:
    result = solve(
        case, pv_kw=2.0, kva_per_kwp=1.25, source_v_pu=1.2
    )  # 277 V at the source bus itself
    assert not result.solved
    assert result.status != SOLVED
    assert result.status


def test_a_network_outside_the_scope_is_refused(tmp_path: Path) -> None:
    dead = ("New Line.sw bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 r1=0.1 x1=0.1 r0=0.1 x0=0.1 "
            "c1=0 c0=0 length=0.01 units=km\nOpen Line.sw 1\nSet VoltageBases")  # fmt: skip
    write_circuit(
        tmp_path / "src", {"master.dss": FOUR_WIRE["master.dss"].replace("Set VoltageBases", dead)}
    )
    prepared = prepare_network(
        Network(id="t/other", source="src", master="master.dss"), root=tmp_path
    )
    with pytest.raises(ValueError, match="buses no source reaches"):
        OPFProblem(prepared.model, read_source(prepared.ctx, prepared.model), VMIN_PU, VMAX_PU)


def test_different_costs_give_different_dispatches(case: Case) -> None:
    """With an overvoltage to remove, the costs decide which unit curtails."""
    customers = customers_of(case.prepared)

    def dispatch(pv_c1: list[float]) -> np.ndarray:
        result = case.problem.solve(
            source_v_pu=1.0,
            load_p_w=[c.p_w for c in customers],
            load_q_var=[c.q_var for c in customers],
            pv_p_avail_w=[30e3, 30e3],
            pv_s_rated_va=[30e3, 30e3],
            costs=Costs(c1=np.array([1.0, *pv_c1]), c2=np.zeros(3)),
        )
        assert result.status == SOLVED
        return result.pv_p_w

    cheap_h2, cheap_h3 = dispatch([0.1, 0.9]), dispatch([0.9, 0.1])
    assert cheap_h2[0] > cheap_h3[0] + 1.0  # W
    assert cheap_h3[1] > cheap_h2[1] + 1.0


def test_the_inverter_rating_holds_whatever_the_power_base(case: Case) -> None:
    """Ipopt relaxes a bound by 1e-8 of max(1, |bound|): on |S|^2 in units of a power base far
    above the unit's rating, a relative 1e-8 (s_base/S)^2 (1e-3 for 30 kVA under 10 MVA)."""
    problem = OPFProblem(case.prepared.model, case.source, VMIN_PU, VMAX_PU, s_base_va=1e7)
    result = solve(replace(case, problem=problem), pv_kw=30.0, kva_per_kwp=1.0)
    assert result.status == SOLVED
    s = np.hypot(result.pv_p_w, result.pv_q_var)
    assert np.max(s) == pytest.approx(30e3, rel=1e-3)  # the circle binds
    assert np.max(s) <= 30e3 * (1 + REL_TOL)


def test_a_unit_rated_at_zero_stays_at_zero(case: Case) -> None:
    customers = customers_of(case.prepared)
    result = case.problem.solve(
        source_v_pu=1.0,
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=[2e3, 2e3],
        pv_s_rated_va=[0.0, 2.5e3],
        costs=economic(2),
    )
    assert result.status == SOLVED
    assert abs(complex(result.pv_p_w[0], result.pv_q_var[0])) <= 1e-6  # W, var
    assert result.pv_p_w[1] == pytest.approx(2e3, rel=REL_TOL)


def nlp_rows(
    case: Case, x: np.ndarray, source_v_pu: float = 1.0, u2: float = 0.0, angle: float = 0.0
) -> np.ndarray:
    """The NLP's constraint rows at ``x`` (per unit as the problem scales them)."""
    costs = economic(2)
    par = case.problem.parameters(source_v_pu, u2, angle, costs.c1, costs.c2)
    g = case.problem._solver.get_function("nlp_g")(x=x, p=par)["g"]
    return np.asarray(g, dtype=np.float64).ravel()


def source_rows(case: Case, g: np.ndarray) -> np.ndarray:
    """The source's rows ``V_s + Z_s I_s - E``, after the KCL rows, as complex numbers."""
    p = case.problem
    o, k = 2 * p._n - 2 * p._grounded.size, case.source.nodes.size
    return g[o : o + k] + 1j * g[o + k : o + 2 * k]


def source_kcl_rows(case: Case, g: np.ndarray) -> np.ndarray:
    """The KCL rows of the source nodes, ``(Y_state V + ...)_s - I_s``, as complex numbers."""
    p = case.problem
    kept = np.setdiff1d(np.arange(p._n), p._grounded)
    at = np.searchsorted(kept, case.source.nodes)
    return g[at] + 1j * g[kept.size + at]


def thevenin_rows(case: Case, g: np.ndarray) -> np.ndarray:
    """``E - V_s - Z_s I`` with ``I`` the current the network draws at the source nodes (their
    KCL rows from the network's side), whatever the NLP's ``I_s``."""
    z = np.linalg.inv(case.problem._source.ys)
    return -(source_rows(case, g) + z @ source_kcl_rows(case, g))


def test_the_source_rows_are_written_in_impedance_form(case: Case) -> None:
    """``E - V_s - Z_s I_s = 0`` at the source nodes, ``I_s`` a variable that enters their KCL
    rows: with every voltage and current at zero the source rows are minus the ideal source
    voltages (order 1 in per unit), not ``Y_s E`` (order |Y_s|), and every KCL row is zero."""
    n_x = case.problem._solver.size1_in("x0")
    g = nlp_rows(case, np.zeros(n_x), source_v_pu=1.02)
    e_pu = 1.02 * case.source.e_v / case.problem._vb[case.source.nodes]
    np.testing.assert_allclose(source_rows(case, g), -e_pu, rtol=0, atol=1e-12)
    assert not g[: 2 * case.problem._n - 2 * case.problem._grounded.size].any()


NO_BESS = np.zeros(0)


def power_flow_x(case: Case, v: np.ndarray, u2: float = 0.0, angle: float = 0.0) -> np.ndarray:
    """The NLP's variables at the engine's power flow ``v`` (V), the PV units at their compiled
    2 kW, 0 kvar."""
    p = case.problem
    s = p.s_base_va
    load = np.array([complex(c.p_w, c.q_var) for c in customers_of(case.prepared)]) / s
    costs = economic(2)
    e = p._source_e(p.parameters(1.0, u2, angle, costs.c1, costs.c2))
    return p._start_from(PowerFlowStart(v, np.full(2, 2e3), np.zeros(2)), load, NO_BESS, e)


def test_the_source_rows_hold_at_the_power_flow(case: Case) -> None:
    """At the engine's power-flow solution the source's Thevenin rows, with the current the
    network draws there, are satisfied to the solver's tolerance: the stiff source admittance
    does not amplify the engine's rounding."""
    ctx = case.prepared.ctx
    assert ctx.solve().converged  # PV units at their compiled 2 kW, 0 kvar
    v = ctx.ynode_voltages()[case.to_model]
    g = nlp_rows(case, power_flow_x(case, v))
    assert np.max(np.abs(thevenin_rows(case, g))) <= 1e-9
    assert np.max(np.abs(source_rows(case, g))) <= 1e-12  # I_s starts at Y_s (E - V_s)


def test_the_source_rows_hold_at_an_unbalanced_power_flow(tmp_path: Path) -> None:
    """With a negative sequence realised in the engine (its current source), the source rows of
    the same ratio and angle hold at the engine's solution; the balanced rows, or the angle
    reversed, do not: the OPF's ``E`` has the engine's sign and phase order."""
    case = make_case(tmp_path)
    ctx = case.prepared.ctx
    source = add_negative_sequence_source(ctx, case.prepared.model)
    u2, angle = 0.02, 2.2
    i_neg = negative_sequence_current(source, 1.0, u2, angle)
    ctx.api.Isource.Name(NEG_SEQUENCE_SOURCE)
    ctx.api.Isource.Amps(abs(i_neg))
    ctx.api.Isource.AngleDeg(float(np.degrees(np.angle(i_neg))))
    assert ctx.solve().converged
    v = ctx.ynode_voltages()[case.to_model]
    x = power_flow_x(case, v, u2, angle)
    assert np.max(np.abs(thevenin_rows(case, nlp_rows(case, x, 1.0, u2, angle)))) <= 1e-9
    for wrong in ((0.0, 0.0), (u2, -angle)):
        assert np.max(np.abs(thevenin_rows(case, nlp_rows(case, x, 1.0, *wrong)))) > 1e-3


def test_zone_rows_write_the_common_mode_error_of_a_zone() -> None:
    """Nodes 1, 3, 4 form a zone of series admittances with small shunts, tied to node 0 by a
    transformer-like coupling, on two bases: its first row becomes the net current over the
    common-mode self-admittance, where the series terms cancel, so that a common-mode shift of
    the zone moves that row by the shift itself (pu of node 1's base); every other row stays."""
    rng = np.random.default_rng(1)
    n, zone = 5, np.array([1, 3, 4])
    vb = np.array([400.0, 230.0, 400.0, 230.0, 460.0])  # bases differ in the zone
    y = np.zeros((n, n), dtype=complex)
    for i, j in [(1, 3), (3, 4), (1, 4)]:
        ys = complex(*rng.uniform(10, 50, 2))
        y[np.ix_([i, j], [i, j])] += ys * np.array([[1, -1], [-1, 1]])
    y[zone, zone] += 1j * rng.uniform(1e-4, 2e-4, 3)  # cable charging
    y[np.ix_([0, 1], [0, 1])] += 1e-6 * np.array([[1, -1], [-1, 1]])  # anti-float coupling
    y_pu = vb[:, None] * y * vb[None, :] / 1e3
    devices = rng.normal(size=(2 * n, 3))
    a = sp.csr_matrix(np.hstack([np.block([[y_pu.real, -y_pu.imag], [y_pu.imag, y_pu.real]]),
                                 devices]))  # fmt: skip
    a2 = _zone_rows(a, [zone], vb, n).toarray()
    rows = [1, n + 1]
    np.testing.assert_array_equal(np.delete(a2, rows, axis=0), np.delete(a.toarray(), rows, axis=0))
    w = vb[1] / vb[zone]
    shift = np.zeros(a.shape[1])
    shift[zone] = 1e-5 * w  # 1e-5 pu of node 1's base on every node of the zone
    moved = a2[1] @ shift + 1j * (a2[n + 1] @ shift)
    assert abs(moved) == pytest.approx(1e-5, rel=1e-9)
    zone_columns = np.r_[zone, n + zone]
    assert np.abs(a2[np.ix_(rows, zone_columns)]).max() < 1.0  # no series term left
    assert np.abs(a.toarray()[np.ix_(zone, zone_columns)]).max() > 1e3


def grounded_case(root: Path, reactor: str, four_wire: bool) -> Case:
    """The inline feeder with its grounding reactor replaced; ``four_wire``: the weekly PMD
    test's source (the 3x3 impedance repeated on the neutral, ideal voltage 0 there)."""
    old = "New Reactor.grounding phases=1 bus1=src.4 bus2=src.0 R=0 X=0.01"
    assert old in OPF_FEEDER["master.dss"]
    write_circuit(root / "src", {"master.dss": OPF_FEEDER["master.dss"].replace(old, reactor)})
    prepared = prepare_network(Network(id="t/opf", source="src", master="master.dss"), root=root)
    model = prepared.model
    source = read_source(prepared.ctx, model)
    if four_wire:
        z3 = np.linalg.inv(source.y_s)
        z4 = z3[0, 1] + (z3[0, 0] - z3[0, 1]) * np.eye(4)
        (neutral,) = [n.idx for n in model.nodes if n.bus == "src" and n.conductor == "n"]
        source = Source(np.r_[source.nodes, neutral], np.linalg.inv(z4), np.r_[source.e_v, 0.0])
    problem = OPFProblem(model, source, VMIN_PU, VMAX_PU)
    return Case(prepared, source, problem, np.zeros(0, dtype=np.int64))


@pytest.mark.parametrize("four_wire", [False, True])
@pytest.mark.parametrize("buses", ["bus1=src.4 bus2=src.0", "bus1=src.0 bus2=src.4"])
def test_a_near_zero_grounding_reactor_is_an_ideal_ground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, buses: str, four_wire: bool
) -> None:
    """A 1e-10 ohm reactor from the source's neutral to ground, written either way round and
    with a three- or four-wire source, grounds the neutral ideally: the NLP holds it at 0 V, the
    result sets it from its current-law row (the ground current times 1e-10 ohm: nanovolts), and
    the optimum is the one of the reactor kept as an admittance."""
    reactor = f"New Reactor.grounding phases=1 {buses} R=0 X=1e-10"
    c = grounded_case(tmp_path / "ideal", reactor, four_wire)
    (neutral,) = [n.idx for n in c.prepared.model.nodes if n.bus == "src" and n.conductor == "n"]
    assert c.problem._grounded.tolist() == [neutral]
    ideal = solve(c, pv_kw=10.0, kva_per_kwp=1.1)
    assert ideal.solved
    assert 0 < abs(ideal.v[neutral]) < 1e-6
    monkeypatch.setattr(opf_support, "GROUND_OHM", 1e-12)  # the reactor stays an admittance
    stiff = grounded_case(tmp_path / "stiff", reactor, four_wire)
    assert stiff.problem._grounded.size == 0
    kept = solve(stiff, pv_kw=10.0, kva_per_kwp=1.1)
    assert kept.solved
    assert ideal.objective == pytest.approx(kept.objective, rel=1e-8)
    if not four_wire:  # with the neutral a source node its Y_s coupling is left out (nanovolts)
        assert ideal.v[neutral] == pytest.approx(kept.v[neutral], rel=1e-6)


def test_a_milliohm_grounding_reactor_stays_an_admittance(tmp_path: Path) -> None:
    reactor = "New Reactor.grounding phases=1 bus1=src.4 bus2=src.0 R=0 X=0.001"
    c = grounded_case(tmp_path, reactor, four_wire=True)
    assert opf_support.ideal_grounds(c.prepared.model).size == 0
    assert solve(c, pv_kw=10.0, kva_per_kwp=1.1).solved


SWITCHED = closed_switch(OPF_FEEDER)


def test_a_closed_switch_is_written_in_impedance_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A closed switch leaves ``Y_state`` for a current per conductor and a row
    ``V_a - V_b - Z_e I_e = 0``: the split adds up to the admittance, its rows hold at the
    engine's power flow, and the optimum is the one of the switch kept as an admittance, whatever
    the power base (the switch is chosen by its class, not by its per-unit admittance)."""
    sw = make_case(tmp_path / "sw", SWITCHED)
    model, problem = sw.prepared.model, sw.problem
    assert [e.name for e in problem._switches] == ["Line.sw"]
    n, ne, s = problem._n, problem._ne, problem.s_base_va
    assert ne == 4
    scale = sp.diags(problem._vb)
    full = scale @ model.ybus() @ scale / s
    rest = scale @ _shunts_only(model, problem._switches).ybus() @ scale / s
    c_e = problem._c_e
    back = (rest + c_e @ problem._y_e @ c_e.T - full).toarray()
    assert np.abs(back).max() <= 1e-12 * abs(full).max()
    ctx = sw.prepared.ctx
    assert ctx.solve().converged  # PV units at their compiled 2 kW, 0 kvar
    g = nlp_rows(sw, power_flow_x(sw, ctx.ynode_voltages()[sw.to_model]))
    src = sw.source.nodes
    kcl = np.delete(g[: 2 * n], np.r_[src, n + src])  # the source nodes': I_s, below
    assert np.abs(kcl).max() <= 1e-9  # Kirchhoff
    assert np.abs(thevenin_rows(sw, g)).max() <= 1e-9
    o = 2 * n + 2 * src.size
    assert np.abs(g[o : o + 2 * ne]).max() <= 1e-12  # the switch's rows
    a = solve(sw, pv_kw=10.0, kva_per_kwp=1.1)
    big = OPFProblem(model, sw.source, VMIN_PU, VMAX_PU, s_base_va=1e5)
    assert big._switches == problem._switches
    b = solve(replace(sw, problem=big), pv_kw=10.0, kva_per_kwp=1.1)
    monkeypatch.setattr(opf_problem, "_closed_switches", lambda model: [])
    kept = make_case(tmp_path / "kept", SWITCHED)
    assert kept.problem._ne == 0
    c = solve(kept, pv_kw=10.0, kva_per_kwp=1.1)
    assert a.solved
    for other in (b, c):
        assert other.solved
        assert a.objective == pytest.approx(other.objective, rel=REL_TOL)
        np.testing.assert_allclose(a.v, other.v, rtol=0, atol=1e-6 * np.abs(a.v).max())


def test_only_closed_reciprocal_switches_off_ground_take_the_impedance_form() -> None:
    """Of the switches below only those closed, with two terminals off ground and
    ``Yprim_ab = Yprim_ba`` of full rank take the impedance form, a nonsymmetric one too; an open
    switch, one with an open conductor, one with ``Yprim_ab != Yprim_ba``, one with a conductor at
    ground and a line of the same admittance stay admittances. For those taken, the shunts and
    the series stamps add up to the admittance exactly."""
    y = np.array([[2 - 4j, 0.5 - 1j], [0.3 - 0.8j, 2.5 - 4j]])  # a nonsymmetric series block
    sh = np.diag([1e-6j, 2e-6j])

    def yprim(y_ab: np.ndarray, y_ba: np.ndarray) -> np.ndarray:
        return np.block([[sh - y_ab, y_ab], [y_ba, sh - y_ba]])

    sym = (y + y.T) / 2
    closed, skew = yprim(-sym, -sym), yprim(-y, -y)
    half = yprim(-np.diag([2 - 4j, 0]), -np.diag([2 - 4j, 0]))  # conductor 2 open
    nodes = [Node(i, f"b{i // 2}", "ab"[i % 2], f"b{i // 2}.{i % 2 + 1}", 0.23) for i in range(8)]
    specs = [
        ("Line.sw_closed", "switch", [[0, 1], [2, 3]], closed),
        ("Line.sw_skew", "switch", [[2, 3], [4, 5]], skew),
        ("Line.sw_open", "switch", [[4, 5], [6, 7]], yprim(0 * y, 0 * y)),
        ("Line.sw_half", "switch", [[4, 5], [6, 7]], half),
        ("Line.sw_turned", "switch", [[4, 5], [6, 7]], yprim(-y, -y.T)),
        ("Line.sw_ground", "switch", [[4, 5], [6, GROUND]], closed),
        ("Line.l", "line", [[4, 5], [6, 7]], closed),
    ]
    elements = [
        Element(k, name, cls, True, terminals, yp.astype(np.complex128))
        for k, (name, cls, terminals, yp) in enumerate(specs)
    ]
    model = ElectricalModel("t/sw", "t/sw/v0000", nodes, elements)
    found = _closed_switches(model)
    assert [e.name for e in found] == ["Line.sw_closed", "Line.sw_skew"]
    rest = _shunts_only(model, found).ybus().toarray()
    for e in found:
        assert e.yprim is not None
        (a0, a1), (b0, b1) = e.terminals
        c = np.zeros((8, 2))
        c[[a0, a1], [0, 1]], c[[b0, b1], [0, 1]] = 1.0, -1.0
        rest += c @ -e.yprim[:2, 2:] @ c.T
    full = model.ybus().toarray()
    np.testing.assert_allclose(rest, full, rtol=0, atol=1e-15 * np.abs(full).max())


# Every block of the NLP: the device network (a rated transformer, PV units) with its MV line
# rated and charged (current rows at both ends), an LV line rated without shunt (rows at one end),
# a rated switch open at one end (purely capacitive rows), a DG, a storage unit and an ideal
# ground on an LV neutral.
EVERY_BLOCK = {
    "master.dss": rated_line(OPF_DEVICES, "Line.lv2", 60.0)["master.dss"]
    .replace("c1=0 c0=0", "c1=300 c0=300 normamps=40")
    .replace(
        "Set VoltageBases",
        "New Generator.dg_1 bus1=b1.1.2.3.4 phases=3 kV=0.4 kW=10 kvar=0 model=1\n"
        "New Generator.bess_1 bus1=b2.1.4 phases=1 kV=0.23 kW=2 kvar=0 model=1\n"
        "New Reactor.gnd phases=1 bus1=b2.4 bus2=b2.0 R=0 X=1e-10\n"
        "New Line.tie bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 switch=yes normamps=10\n"
        "Open Line.tie 1\n"
        "Set VoltageBases",
    )
}


@pytest.mark.parametrize("at", ["terminal", "ideal"])
@pytest.mark.parametrize(
    "circuit",
    [EVERY_BLOCK, OPF_FEEDER, OPF_LOADS, closed_switch(OPF_FEEDER, amps=60.0)],
    ids=["every_block", "feeder", "no_units", "rated_closed_switch"],
)
def test_the_derivatives_given_to_ipopt_are_exact(
    tmp_path: Path, circuit: dict[str, str], at: SourcePowerAt
) -> None:
    """The constraint Jacobian and the Hessian of the Lagrangian Ipopt receives equal CasADi's
    AD of the NLP's own constraints and objective at a random point, quadratic costs of active
    and reactive power, a negative sequence and either source power included, to round-off of
    the matrix's largest entry (the source's ``c2 p^2`` reaches 5e9 here, one ulp 1e-6); the
    Hessian is the upper triangle Ipopt expects. Every block: transformer rows of both thermal
    modes and the source's import and export apart."""
    write_circuit(tmp_path / "src", circuit)
    prepared = prepare_network(Network(id="t/d", source="src", master="master.dss"), root=tmp_path)
    source = read_source(prepared.ctx, prepared.model)
    every = circuit is EVERY_BLOCK
    problem = OPFProblem(prepared.model, source, VMIN_PU, VMAX_PU, source_power_at=at,
                         trafo_thermal_mode="both" if every else "current",
                         export_split=every)  # fmt: skip
    if every:
        assert all((problem._nl_lim, problem._nt, problem._grounded.size))
        assert all((problem.pv_names, problem.dg_names, problem.bess_names))
    assert (problem._ne > 0) == ("Line.sw " in circuit["master.dss"])  # rows from I_e
    rng = np.random.default_rng(0)
    ng = problem._ng
    c1, c2, cq = rng.uniform(0, 1, 1 + ng), rng.uniform(0.1, 1, 1 + ng), rng.uniform(0.1, 1, ng)
    par = problem.parameters(1.02, 0.02, 2.2, c1, c2, cq=cq, export=(0.3 * c1[0], 0.4))
    assert_exact_derivatives(problem, par, rng)


def test_the_derivatives_with_a_neutral_to_earth_cap_are_exact(case: Case) -> None:
    """The rows ``|V_n|^2`` of a neutral-to-earth cap, one per neutral node, enter the same
    exact derivatives."""
    problem = OPFProblem(case.prepared.model, case.source, VMIN_PU, VMAX_PU, v_nev_max_v=10.0)
    assert np.count_nonzero(problem.vpn_lo_v == 0) == 3  # the neutrals of src, b1 and b2
    rng = np.random.default_rng(1)
    nc = 1 + problem._ng
    par = problem.parameters(1.0, 0.0, None, rng.uniform(0, 1, nc), rng.uniform(0.1, 1, nc))
    assert_exact_derivatives(problem, par, rng)


def assert_exact_derivatives(
    problem: OPFProblem, par: np.ndarray, rng: np.random.Generator
) -> None:
    """The NLP's Jacobian and upper-triangle Hessian of the Lagrangian equal CasADi's AD of its
    constraints and objective at a random point, to round-off of the largest entry."""
    solver = problem._solver
    x = rng.uniform(-1, 1, solver.size1_in("x0"))
    lam_g = rng.uniform(-1, 1, solver.size1_in("lam_g0"))
    xs = ca.MX.sym("x", x.size)
    f, g = solver.get_function("nlp_f")(xs, par), solver.get_function("nlp_g")(xs, par)
    hess_ref = ca.triu(ca.hessian(0.7 * f + ca.dot(ca.DM(lam_g), g), xs)[0])
    ref = ca.Function("ref", [xs], [ca.jacobian(g, xs), hess_ref])(x)
    jac = solver.get_function("nlp_jac_g")(x, par)[1]
    hess_l = solver.get_function("nlp_hess_l")
    assert hess_l.sparsity_out(0).is_triu()
    got = (jac, hess_l(x, par, 0.7, lam_g))
    for mine, theirs in zip(got, ref, strict=True):
        scale = np.max(np.abs(np.array(ca.densify(theirs))))
        assert np.max(np.abs(np.array(ca.densify(mine - theirs)))) <= 1e-12 * scale
