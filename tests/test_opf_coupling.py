"""Coupled horizons: periods tied by storage energy, DG ramps, a terminal rule and a tariff
(needs the ``opf`` extra).

On a lossless toy (the storage unit at the source's terminal, the load behind a short line) the
two-price arbitrage of 1 kWh between 20 and 120 EUR/MWh saves exactly 0.10 EUR, each terminal
rule its own analytic amount, and a lossy cycle at a flat price nothing. On a four-wire feeder a
fixed injection beyond the upper voltage bound needs the storage unit's active power, free only
in the coupled model; a full unit can absorb it only by charging and discharging at once, which
the relaxed mode does and flags, and the prescribed modes refuse. DG follow their ramps through
an outage and an unreachable ramp or terminal target fails the solve with its cause named.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.model.pairs import pair_voltages
from gridfm_datakit_distr.networks.prepare import customers_of
from gridfm_datakit_distr.opf.horizon import HorizonCache, HorizonResult, OPFHorizon, devices
from gridfm_datakit_distr.opf.plan import check_plan, plan_of
from gridfm_datakit_distr.opf.problem import Costs, OPFProblem, SolveInputs
from gridfm_datakit_distr.opf.support import SOLVED, tiebreak
from gridfm_datakit_distr.opf.temporal import (
    Coupling,
    DgRamp,
    Tariff,
    TemporalInputs,
    TerminalRule,
)
from gridfm_datakit_distr.opf.verify import verify
from gridfm_datakit_distr.scenarios.storage import (
    J_PER_KWH,
    StorageLimits,
    energy_trace,
    q_limit_var,
)
from tests.circuits import OPF_FEEDER
from tests.test_opf_horizon import Net, make_net
from tests.test_opf_problem import EVERY_BLOCK, assert_exact_derivatives

SAVING_EUR = 1e-6
"""Tolerance of an analytic saving (EUR): the toy's line losses move with the source's voltage
by about 1e-7 EUR over the window, Ipopt's tolerance by less."""
INFEASIBLE = "Infeasible_Problem_Detected"

# The storage unit and a PV unit at the source's terminal: the power they move reaches the
# source without losses; the load behind a short line.
ARBITRAGE = {
    "master.dss": """\
Clear
New Circuit.arb basekv=0.4 pu=1.0 phases=3 bus1=src.1.2.3 MVAsc3=100 MVAsc1=100
New Line.l1 bus1=src.1.2.3 bus2=b.1.2.3 phases=3 r1=0.01 x1=0.01 r0=0.01 x0=0.01 c1=0 c0=0
~ length=0.01 units=km
New Load.l bus1=b.1.2.3 phases=3 kV=0.4 kW=5 kvar=0 model=1
New Generator.pv_1 bus1=src.1.2.3 phases=3 kV=0.4 kW=1 kvar=0 model=1
New Generator.bess_1 bus1=src.1.2.3 phases=3 kV=0.4 kW=1 kvar=0 model=1
Set VoltageBases=[0.4]
CalcVoltageBases
"""
}
# A storage unit and the network's own CHP (held at its given output) on phase 2 at the feeder's
# end, where 18.5 kW of it exceed the upper voltage bound.
OVERVOLTAGE = {
    "master.dss": OPF_FEEDER["master.dss"].replace(
        "Set VoltageBases",
        "New Generator.bess_h2 bus1=b2.2.4 phases=1 kV=0.23 kW=3 kvar=0 model=1 vminpu=0.6"
        " vmaxpu=1.5\n"
        "New Generator.chp bus1=b2.2.4 phases=1 kV=0.23 kW=1 kvar=0 model=1 vminpu=0.6"
        " vmaxpu=1.5\n"
        "Set VoltageBases",
    )
}
CHP_W = 18.5e3


def limits(**given: float) -> StorageLimits:
    """1 kWh empty to full, 1 kW ratings, lossless, 1 kVA, 1 kvar; or as ``given``."""
    values = {
        "e_capacity_j": J_PER_KWH,
        "e_min_j": 0.0,
        "e_max_j": J_PER_KWH,
        "p_ch_max_w": 1e3,
        "p_dis_max_w": 1e3,
        "eta_c": 1.0,
        "eta_d": 1.0,
        "s_rated_va": 1e3,
        "q_max_var": 1e3,
    }
    return StorageLimits(**(values | given))  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Net:
    return make_net(tmp_path_factory.mktemp("arbitrage"), ARBITRAGE)


@pytest.fixture(scope="module")
def feeder(tmp_path_factory: pytest.TempPathFactory) -> Net:
    return make_net(tmp_path_factory.mktemp("overvoltage"), OVERVOLTAGE)


def toy_inputs(net: Net, pv_w: float = 0.0) -> SolveInputs:
    """The compiled load, the PV unit (8 kVA) with ``pv_w`` available at unity power factor,
    the storage unit starting idle, the economic preset's tie-break terms alone (none on the
    storage unit's active power; no price but the tariff's)."""
    customers = customers_of(net.prepared)
    s = np.array([8e3, 1e3])
    costs = Costs(c1=np.zeros(3), c2=np.r_[0.0, tiebreak(1e-3, s[:1]), 0.0], cq=tiebreak(1e-3, s))
    return SolveInputs(
        source_v_pu=1.0,
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=[pv_w],
        pv_s_rated_va=[8e3],
        pv_q_max_var=[0.0],
        costs=costs,
        bess_p_w=[0.0],
    )


def solve(
    net: Net, temporal: TemporalInputs, pv_w: tuple[float, ...] = (), split: bool = False
) -> HorizonResult:
    """The toy's horizon of ``temporal``'s periods (each its own PV availability)."""
    dt = np.asarray(temporal.dt_s, dtype=float)
    problem = net.problem(export_split=split)
    horizon = OPFHorizon([problem] * dt.size, list(dt / 3600), coupling=temporal.coupling)
    pv = pv_w or (0.0,) * dt.size
    return horizon.solve([toy_inputs(net, p) for p in pv], temporal)


def saving(
    net: Net, temporal: TemporalInputs, pv_w: tuple[float, ...] = (), split: bool = False
) -> tuple[HorizonResult, float]:
    """The coupled solve and what it saves (EUR) against the storage unit idle (fixed at 0)
    under the same tariff."""
    r = solve(net, temporal, pv_w, split)
    idle = solve(net, TemporalInputs(dt_s=temporal.dt_s, tariff=temporal.tariff), pv_w, split)
    assert r.temporal is not None
    assert idle.temporal is not None
    assert idle.solved
    assert r.temporal.costs is not None
    assert idle.temporal.costs is not None
    return r, idle.temporal.costs.cost_eur - r.temporal.costs.cost_eur


def two_price(**given: object) -> TemporalInputs:
    """Two hours at 20 then 120 EUR/MWh, the lossless unit empty, charging then discharging,
    cyclic; or as ``given``."""
    values: dict[str, object] = {
        "dt_s": [3600.0, 3600.0],
        "storage": limits(),
        "e0_j": [0.0],
        "charging": [[True], [False]],
        "terminal": "cyclic",
        "tariff": Tariff(buy_eur_per_mwh=[20.0, 120.0]),
    }
    return TemporalInputs(**(values | given))  # type: ignore[arg-type]


def verified_periods(net: Net, problem: OPFProblem, r: HorizonResult, chp_w: float = 0.0) -> None:
    """Every period's AC dispatch verified in OpenDSS (the own CHP at ``chp_w``)."""
    with chp(net, chp_w):
        for period in r.periods:
            check = verify(net.ctx, net.states[net.compiled][1], problem.bounds, period)
            assert check.verified, check.reason


@contextlib.contextmanager
def chp(net: Net, p_w: float) -> Iterator[None]:
    """The context with the own CHP at ``p_w`` (W), when the network has one."""
    if not any(e.name == "Generator.chp" for e in net.prepared.model.elements):
        yield
        return
    net.ctx.command(f"Edit Generator.chp kW={p_w / 1e3!r}")
    try:
        yield
    finally:
        net.ctx.command("Edit Generator.chp kW=1")


# --------------------------------------------------------------- G06: money and terminal rules


def test_the_two_price_arbitrage_saves_ten_cents(toy: Net) -> None:
    """Lossless, uncongested, 1 kW and 1 kWh, cyclic, zero throughput price, 20 then 120
    EUR/MWh: charge 1 kWh in the cheap hour, discharge it in the dear one, 0.10 EUR saved; the
    energy follows the balance, each period's money is ``dt / 3.6e9 · buy · P_source``, the
    tie-break terms add next to nothing and each period verifies in OpenDSS."""
    r, saved = saving(toy, two_price())
    t = r.temporal
    assert t is not None
    assert t.costs is not None
    assert r.status == SOLVED
    assert r.physical
    assert saved == pytest.approx(0.10, abs=SAVING_EUR)
    assert t.e_j[:, 0] == pytest.approx([0.0, J_PER_KWH, 0.0], abs=1e-8 * J_PER_KWH)
    rebuilt = energy_trace([0.0], t.p_ch_w * 3600, t.p_dis_w * 3600, 1.0, 1.0)
    assert t.e_j == pytest.approx(rebuilt, abs=1e-6)  # the NLP's balance
    source = np.array([p.source_p_w for p in r.periods])
    assert t.costs.energy_eur == pytest.approx(3600 / 3.6e9 * np.array([20.0, 120.0]) * source)
    assert 0.0 <= t.costs.tiebreak_eur < 1e-6
    assert t.costs.rate_eur_per_h == pytest.approx(t.costs.period_eur)  # one-hour periods
    verified_periods(toy, toy.problem(), r)


@pytest.mark.parametrize(
    ("rule", "given", "expected"),
    [
        ("cyclic", {}, 0.10),
        ("cyclic_min", {}, 0.10),
        ("free", {}, 0.10),
        # end with at least 0.5 kWh: buy 1 kWh at 20, sell back 0.5 at 120
        ("band", {"terminal_band_j": ([0.5 * J_PER_KWH], [J_PER_KWH])}, 0.12 * 0.5 - 0.02),
        # 150 EUR/MWh for what remains: keep the kWh bought at 20
        ("value", {"terminal_value_eur_per_mwh": [150.0]}, 0.15 - 0.02),
    ],
)
def test_each_terminal_rule_saves_its_analytic_amount(
    toy: Net, rule: TerminalRule, given: dict[str, object], expected: float
) -> None:
    r, saved = saving(toy, two_price(terminal=rule, **given))
    assert r.physical
    assert saved == pytest.approx(expected, abs=SAVING_EUR)


@pytest.mark.parametrize("charging", [[[True], [False]], None], ids=["prescribed", "relaxed"])
def test_a_lossy_cycle_at_a_flat_price_earns_nothing(toy: Net, charging: object) -> None:
    """Efficiencies 0.9 and 50 EUR/MWh in both hours: any cycle loses 19 % of what it moves, so
    the optimum stays idle (no saving, no power), in either mode."""
    temporal = two_price(
        storage=limits(eta_c=0.9, eta_d=0.9),
        charging=charging,
        tariff=Tariff(buy_eur_per_mwh=[50.0, 50.0]),
    )
    r, saved = saving(toy, temporal)
    assert r.temporal is not None
    assert r.physical
    assert abs(saved) <= 1e-8
    assert np.max(r.temporal.p_ch_w + r.temporal.p_dis_w) <= 1e-3


def test_euro_tariffs_are_scaled_like_the_economic_objective(toy: Net) -> None:
    """The solver minimises the cost over the largest price: the same tariff in EUR or in
    milli-euros solves alike (status, iterations, dispatch), its money scaled; the economic
    W-based objective converges as cleanly on the same problem."""
    r = solve(toy, two_price())
    t = two_price(tariff=Tariff(buy_eur_per_mwh=[20e3, 120e3]))
    milli = solve(toy, t)
    assert (r.status, r.iterations) == (milli.status, milli.iterations) == (SOLVED, r.iterations)
    assert r.temporal is not None
    assert milli.temporal is not None
    assert r.temporal.costs is not None
    assert milli.temporal.costs is not None
    np.testing.assert_allclose(milli.temporal.p_ch_w, r.temporal.p_ch_w, rtol=1e-9, atol=1e-9)
    assert milli.temporal.costs.cost_eur == pytest.approx(1e3 * r.temporal.costs.cost_eur, rel=1e-9)
    economic = two_price(tariff=None)  # W-based costs: minimise the source's energy
    problem = toy.problem()
    inputs = replace(toy_inputs(toy), costs=replace(toy_inputs(toy).costs, c1=np.r_[1.0, 0, 0]))
    w = OPFHorizon([problem] * 2, [1.0, 1.0], coupling=economic.coupling).solve(
        [inputs] * 2, economic
    )
    assert w.status == SOLVED
    assert abs(w.iterations - r.iterations) <= 10


def test_export_priced_below_import_stores_the_surplus(toy: Net) -> None:
    """6.5 kW of PV for a 5 kW load in the first hour, none in the second; import at 100,
    export at 10 EUR/MWh: storing 1 kWh of the surplus instead of exporting it saves
    0.10 - 0.01 EUR; the rest still exports (the source off its import/export kink)."""
    temporal = two_price(
        tariff=Tariff(buy_eur_per_mwh=[100.0, 100.0], sell_eur_per_mwh=[10.0, 10.0])
    )
    r, saved = saving(toy, temporal, pv_w=(6.5e3, 0.0), split=True)
    assert r.physical
    assert saved == pytest.approx(0.09, abs=SAVING_EUR)
    assert r.periods[0].source_p_w == pytest.approx(-500.0, abs=0.1)


def test_an_unreachable_final_target_fails_with_its_cause(toy: Net) -> None:
    """From empty, 1 kW for two quarter hours reaches 0.5 kWh: a target of 0.9 kWh is refused
    by the solver and named by the screen."""
    temporal = two_price(
        dt_s=[900.0, 900.0],
        charging=None,
        terminal="band",
        terminal_band_j=([0.9 * J_PER_KWH], [J_PER_KWH]),
    )
    r = solve(toy, temporal)
    assert r.status == INFEASIBLE
    assert not r.physical
    assert r.temporal is not None
    assert r.temporal.causes == (
        "terminal_band: Generator.bess_1 needs [3.24e+06, 3.6e+06] J, reachable [0, 1.8e+06] J",
    )


def test_the_coupled_derivatives_given_to_ipopt_are_exact(toy: Net, feeder: Net) -> None:
    """The coupled NLP's Jacobian and upper-triangle Lagrangian Hessian equal CasADi's AD of its
    constraints and objective at a random point: storage rows reading the periods' entries, the
    cyclic row, DG ramps."""
    rng = np.random.default_rng(3)
    for net, coupling in (
        (toy, Coupling("relaxed", "cyclic", tariff=True)),
        (feeder, Coupling("prescribed", "value", tariff=True)),
    ):
        problem = net.problem()
        horizon = OPFHorizon([problem] * 3, [0.25] * 3, coupling=coupling)
        par = rng.uniform(0.5, 1.5, horizon._solver.size1_in("p"))
        assert_exact_derivatives(horizon, par, rng)  # type: ignore[arg-type]


# ----------------------------------------------------------- G04: free storage power, circle


def feeder_inputs(net: Net, chp_w: float) -> SolveInputs:
    """The compiled loads, no PV, the own CHP at ``chp_w``, economic costs (import)."""
    customers = customers_of(net.prepared)
    costs = Costs(c1=np.r_[1.0, 0, 0, 0], c2=np.zeros(4), cq=np.full(3, 1e-9))
    return SolveInputs(
        source_v_pu=1.0,
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=[0.0, 0.0],
        pv_s_rated_va=[3e3, 3e3],
        pv_q_max_var=[0.0, 0.0],
        costs=costs,
        bess_p_w=[0.0],
        p_fixed_w=[chp_w],
        q_fixed_var=[0.0],
    )


def feeder_unit(**given: float) -> StorageLimits:
    """1 kWh, efficiencies 0.9, 1.5 kW and 1.5 kVA, 1.5 kvar; or as ``given``."""
    return limits(
        **(
            {
                "eta_c": 0.9,
                "eta_d": 0.9,
                "p_ch_max_w": 1.5e3,
                "p_dis_max_w": 1.5e3,
                "s_rated_va": 1.5e3,
                "q_max_var": 1.5e3,
            }
            | given
        )
    )


def feeder_solve(net: Net, temporal: TemporalInputs) -> tuple[OPFHorizon, HorizonResult]:
    problem = net.problem()
    horizon = OPFHorizon([problem] * 2, [0.25, 0.25], coupling=temporal.coupling)
    return horizon, horizon.solve([feeder_inputs(net, CHP_W)] * 2, temporal)


def test_storage_power_is_free_only_in_the_coupled_model(feeder: Net) -> None:
    """At 18.5 kW of CHP the snapshot, its storage set-point fixed at 0, has no feasible point;
    coupled, the unit charges within its ratings to hold the voltage, its reactive power within
    the circle at that active power, each period reporting the planned set-point and the
    envelope ``min(Q_max, sqrt(S^2 - P^2))`` there, verified in OpenDSS, the schedule within its
    limits."""
    problem = feeder.problem()
    inputs = feeder_inputs(feeder, CHP_W)
    snap = problem.solve(**{k: getattr(inputs, k) for k in SolveInputs.__dataclass_fields__})
    assert snap.status == INFEASIBLE
    lim = feeder_unit()
    temporal = TemporalInputs(
        dt_s=[900.0, 900.0], storage=lim, e0_j=[0.5 * J_PER_KWH], charging=[[True], [True]]
    )
    _, r = feeder_solve(feeder, temporal)
    assert r.status == SOLVED
    assert r.physical
    for period in r.periods:
        p, q = period.bess_p_w, period.bess_q_var
        assert -1.5e3 <= p[0] < -100.0  # charging, the set-point of 0 left
        assert np.hypot(p, q)[0] <= 1.5e3 * (1 + 1e-9)
        np.testing.assert_array_equal(period.bess_p_set_w, p)
        np.testing.assert_array_equal(
            period.bess_q_max_var, q_limit_var(lim.q_max_var, lim.s_rated_va, p)
        )
        vpn = np.abs(pair_voltages(period.v, problem.pairs))
        assert np.max(vpn / problem.vpn_hi_v) == pytest.approx(1.0, abs=1e-6)  # binding
    states = ("s",) * 2
    plan = plan_of(r, temporal, problem, start_s=0.0, target_s=np.cumsum(temporal.dt_s),
                   states=states, state_ids=states)  # fmt: skip
    joint = check_plan(plan)
    assert joint.ok, joint.reason
    verified_periods(feeder, problem, r, CHP_W)


def test_the_circle_row_admits_a_reactive_command_at_zero_power_not_at_rated(
    feeder: Net,
) -> None:
    """The coupled NLP's circle row at a solution: moved to ``(P, Q) = (0, 1 kvar)`` it lies
    within ``S^2`` (1.5 kVA), at ``(1.5 kW, 1 kvar)`` beyond it, by ``Q^2``."""
    lim = feeder_unit()
    temporal = TemporalInputs(
        dt_s=[900.0, 900.0], storage=lim, e0_j=[0.5 * J_PER_KWH], charging=[[True], [True]]
    )
    horizon, r = feeder_solve(feeder, temporal)
    block = horizon._block
    assert block is not None
    layout, bess_p, bess_q, _ = horizon._positions()
    s = feeder.problem().s_base_va
    x = r.x.copy()
    par = np.zeros(layout.n_par)
    par[layout.p_dt_h], par[layout.p_eta_c], par[layout.p_inv_eta_d] = 0.25, 0.9, 1 / 0.9

    def circle(p_w: float, q_var: float) -> float:
        x[bess_p[0]], x[bess_q[0]] = p_w / s, q_var / s
        g = np.asarray(block.fg(block.y(x, x[horizon.layout.x[-1].stop :]), par)[1]).ravel()
        return float(g[layout.g_circle][0])

    bound = (1.5e3 / s) ** 2
    assert circle(0.0, 1e3) <= bound
    assert circle(1.5e3, 1e3) - bound == pytest.approx((1e3 / s) ** 2, rel=1e-12)


# ---------------------------------------------- G05: linking, exclusivity, ramps and outages


def test_a_full_unit_under_overvoltage_absorbs_only_by_charging_and_discharging_at_once(
    feeder: Net,
) -> None:
    """A full unit (no reactive power) must absorb active power to hold the voltage: with
    efficiencies below one it can, net of its energy, only by charging and discharging at once.
    The relaxed mode solves so, and the label is invalidated (both periods flagged, the net
    schedule's rebuilt energy beyond the capacity); either prescribed mode has no feasible
    point."""
    full = TemporalInputs(
        dt_s=[900.0, 900.0],
        storage=feeder_unit(p_ch_max_w=10e3, p_dis_max_w=10e3, s_rated_va=10e3, q_max_var=0.0),
        e0_j=[J_PER_KWH],
    )
    _, r = feeder_solve(feeder, full)
    assert r.temporal is not None
    assert r.status == SOLVED
    assert r.temporal.simultaneous == ((0, "Generator.bess_h2"), (1, "Generator.bess_h2"))
    assert not r.temporal.exclusive
    assert not r.physical
    assert r.temporal.schedule is not None
    assert r.temporal.schedule.reason is not None
    assert r.temporal.schedule.reason.startswith("energy_max: Generator.bess_h2")
    assert np.all(np.minimum(r.temporal.p_ch_w, r.temporal.p_dis_w) > 1e3)
    for mode in (True, False):
        _, prescribed = feeder_solve(feeder, replace(full, charging=[[mode], [mode]]))
        assert prescribed.status == INFEASIBLE


DG_RATE = 2e3 / 900  # W/s: 2 kW per quarter hour


def ramped(
    net: Net,
    p_max: tuple[float, ...],
    p_prev: float,
    down: float = 5e3 / 900,
) -> HorizonResult:
    """Three quarter hours of the every-block network, its DG (cheaper than import) ramping up
    at :data:`DG_RATE` and down at ``down`` from ``p_prev``, available ``p_max`` per period;
    its storage unit at its set-point."""
    problem = net.problem()
    ramp = DgRamp(up_w_per_s=[DG_RATE], down_w_per_s=[down], p_prev_w=[p_prev], delta0_s=900.0)
    temporal = TemporalInputs(dt_s=[900.0] * 3, dg_ramp=ramp)
    horizon = OPFHorizon([problem] * 3, [0.25] * 3, coupling=temporal.coupling)
    return horizon.solve([net.inputs(problem, dg_p_max_w=[p]) for p in p_max], temporal)


@pytest.fixture(scope="module")
def every_block(tmp_path_factory: pytest.TempPathFactory) -> Net:
    return make_net(tmp_path_factory.mktemp("every_block"), EVERY_BLOCK)


def test_dg_follow_their_ramps_through_an_outage(every_block: Net) -> None:
    """From 0 W the DG climbs 2 kW per period to its 5 kW; out in the second period it drops to
    0 and climbs back 2 kW; every step within its rates and each period verified."""
    up = ramped(every_block, (5e3, 5e3, 5e3), 0.0)
    assert up.physical
    # within Ipopt's barrier of a bound: 1e-5 pu of the 1 kVA power base
    assert [p.dg_p_w[0] for p in up.periods] == pytest.approx([2e3, 4e3, 5e3], abs=1e-2)
    out = ramped(every_block, (5e3, 0.0, 5e3), 0.0)
    assert out.physical
    dg = np.array([p.dg_p_w[0] for p in out.periods])
    assert dg == pytest.approx([2e3, 0.0, 2e3], abs=1e-2)
    assert np.all(np.abs(np.diff(np.r_[0.0, dg])) <= 5e3 + 1e-3)
    assert out.temporal is not None
    assert out.temporal.causes == ()
    verified_periods(every_block, every_block.problem(), out)


def test_a_ramp_conflict_fails_with_its_cause(every_block: Net) -> None:
    """At 5 kW and dropping at most 2 kW per period, the DG cannot meet an outage in the first
    period: the solver finds no feasible point, the screen names the DG and the period."""
    r = ramped(every_block, (0.0, 5e3, 5e3), 5e3, down=DG_RATE)
    assert r.status == INFEASIBLE
    assert not r.physical
    assert r.temporal is not None
    assert r.temporal.causes == (
        "dg_ramp: Generator.dg_1 cannot reach [0, 0] W in period 0 from 5000 W",
    )


def test_every_coupling_is_cached_under_its_own_key(toy: Net) -> None:
    """Each coupling a horizon of its own in a worker's bounded cache; the same coupling a hit."""
    problem = toy.problem()
    cache = HorizonCache(lambda s, split: problem, devices(problem), size=3)
    couplings = (
        Coupling(),
        Coupling("prescribed", "cyclic", tariff=True),
        Coupling("relaxed", "cyclic", tariff=True),
    )
    built = [cache.horizon(["a", "a"], False, [1.0, 1.0], c) for c in couplings]
    assert len({id(h) for h in built}) == 3
    assert [h.coupling for h in built] == list(couplings)
    assert cache.horizon(["a", "a"], False, [1.0, 1.0], couplings[1]) is built[1]
    keys = {cache.key(["a", "a"], False, [1.0, 1.0], c) for c in couplings}
    assert len(keys) == 3
