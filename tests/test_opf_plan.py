"""Independent verification of a planned window: stages in OpenDSS, joint checks outside the
solver, each perturbation caught by its own check (needs the ``opf`` extra).

On the lossless toy of ``test_opf_coupling`` (the storage unit at the source's terminal), a
four-hour window at 20, 30, 120 and 110 EUR/MWh with a 2 kWh, 1 kW unit charging then
discharging, cyclic, has the unique optimum ``P = (-1, -1, 1, 1)`` kW and saves 0.18 EUR; the
two-hour window of the 0.10 EUR hand calculation too. Each plan verifies; a changed sign, rating,
duration, state or terminal requirement in the middle of the window fails at its own check, and so
does a charge or discharge power that does not make up the net power, is negative or runs against
the prescribed direction.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import astuple, replace

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.opf.horizon import HorizonResult, OPFHorizon
from gridfm_datakit_distr.opf.plan import WindowPlan, check_plan, plan_of
from gridfm_datakit_distr.opf.plan_verify import PlanVerdict, verify_stages
from gridfm_datakit_distr.opf.problem import SolveInputs
from gridfm_datakit_distr.opf.support import SOLVED
from gridfm_datakit_distr.opf.temporal import Tariff, TemporalInputs
from gridfm_datakit_distr.scenarios.storage import J_PER_KWH
from tests.test_opf_coupling import ARBITRAGE, limits, toy_inputs, two_price
from tests.test_opf_horizon import Net, make_net

KWH = J_PER_KWH
MIDDLE = 1


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Net:
    return make_net(tmp_path_factory.mktemp("plan"), ARBITRAGE)


def four_hours() -> TemporalInputs:
    """2 kWh empty, 1 kW, lossless; 20, 30, 120, 110 EUR/MWh; charge, charge, discharge,
    discharge; cyclic."""
    return two_price(
        dt_s=[3600.0] * 4,
        storage=limits(e_capacity_j=2 * KWH, e_max_j=2 * KWH),
        charging=[[True], [True], [False], [False]],
        tariff=Tariff(buy_eur_per_mwh=[20.0, 30.0, 120.0, 110.0]),
    )


WINDOWS = {"two_price": two_price, "four_hours": four_hours}


def solved(net: Net, temporal: TemporalInputs) -> tuple[HorizonResult, list[SolveInputs]]:
    dt = np.asarray(temporal.dt_s, dtype=float)
    problem = net.problem()
    inputs = [toy_inputs(net)] * dt.size
    horizon = OPFHorizon([problem] * dt.size, list(dt / 3600), coupling=temporal.coupling)
    return horizon.solve(inputs, temporal), inputs


def plan_and_verdict(net: Net, temporal: TemporalInputs) -> tuple[WindowPlan, PlanVerdict]:
    r, inputs = solved(net, temporal)
    problem = net.problem()
    h = len(inputs)
    states = (net.compiled,) * h
    plan = plan_of(r, temporal, problem, start_s=0.0, target_s=np.cumsum(temporal.dt_s),
                   states=states, state_ids=states)  # fmt: skip

    @contextlib.contextmanager
    def hold(k: int) -> Iterator[DssContext]:
        with net.holding(net.compiled, inputs[k]):
            yield net.ctx

    stages = verify_stages(r, [problem.bounds] * h, hold)
    return plan, PlanVerdict(r.status, h, stages, check_plan(plan))


@pytest.mark.parametrize("window", list(WINDOWS))
def test_a_coupled_window_verifies_outside_its_solver(toy: Net, window: str) -> None:
    """Accepted status, every period verified in OpenDSS, every joint check passed; the energy
    rebuilt from the net powers is the planned one; the money is the hand calculation's."""
    plan, verdict = plan_and_verdict(toy, WINDOWS[window]())
    assert verdict.solver_status == SOLVED
    assert verdict.plan_verified, (verdict.stage_reason, verdict.joint and verdict.joint.reason)
    assert verdict.max_dv_pu <= 1e-6
    assert verdict.joint is not None
    rebuilt = verdict.joint.e_rebuilt_j[:, 0] / KWH
    if window == "four_hours":
        assert plan.bess_p_w[:, 0] == pytest.approx([-1e3, -1e3, 1e3, 1e3], abs=1e-2)
        assert rebuilt == pytest.approx([0.0, 1.0, 2.0, 1.0, 0.0], abs=1e-8)
        idle = np.dot([20.0, 30.0, 120.0, 110.0], plan.source_p_w + plan.bess_p_w[:, 0]) / 1e6
        assert idle - np.sum(plan.period_eur) == pytest.approx(0.18, abs=1e-6)
    else:
        assert rebuilt == pytest.approx([0.0, 1.0, 0.0], abs=1e-8)
        idle = np.dot([20.0, 120.0], plan.source_p_w + plan.bess_p_w[:, 0]) / 1e6
        assert idle - np.sum(plan.period_eur) == pytest.approx(0.10, abs=1e-6)


def perturbed(plan: WindowPlan, what: str) -> WindowPlan:
    """``plan`` with one value of its middle period (or of its end) changed."""
    k = MIDDLE

    def at(a: np.ndarray, value: float, row: int = k) -> np.ndarray:
        out = a.copy()
        out[row] = value
        return out

    p = plan.bess_p_w
    rules = plan.rules
    match what:
        case "sign":
            return replace(plan, bess_p_w=at(p, -p[k, 0]))
        case "rating":
            return replace(plan, bess_p_w=at(p, 1.5 * p[k, 0]))
        case "duration":
            return replace(plan, dt_s=at(plan.dt_s, plan.dt_s[k] / 2))
        case "state":
            ids = tuple("other" if i == k else s for i, s in enumerate(plan.state_ids))
            return replace(plan, state_ids=ids)
        case "terminal_requirement":
            lo, hi = rules.terminal_j
            return replace(plan, rules=replace(rules, terminal_j=(lo + 0.5 * KWH, hi + 0.5 * KWH)))
        case "terminal_energy":
            h = plan.horizon
            return replace(plan, e_j=at(plan.e_j, plan.e_j[h, 0] + 0.5 * KWH, h))
        case "simultaneous":
            return replace(plan, p_dis_w=at(plan.p_dis_w, 300.0))
        case "uncharged":  # the charge power dropped, the net power kept
            return replace(plan, p_ch_w=at(plan.p_ch_w, 0.0))
        case "negative":  # the same net power from a negative discharge
            return replace(plan, p_ch_w=at(plan.p_ch_w, 0.0), p_dis_w=at(plan.p_dis_w, p[k, 0]))
        case "direction":  # a consistent discharge in a charging period
            return replace(plan, bess_p_w=at(p, -p[k, 0]), p_ch_w=at(plan.p_ch_w, 0.0),
                           p_dis_w=at(plan.p_dis_w, -p[k, 0]))  # fmt: skip
        case "money":
            return replace(plan, period_eur=at(plan.period_eur, plan.period_eur[k] + 0.01))
    raise AssertionError(what)


@pytest.mark.parametrize(
    ("what", "check", "at"),
    [
        ("sign", "split", MIDDLE),  # the charge power no longer makes up the net power
        ("rating", "rating", MIDDLE),
        ("duration", "duration", MIDDLE),
        ("state", "state", MIDDLE),
        ("terminal_requirement", "terminal", 4),
        ("terminal_energy", "energy", 4),
        ("simultaneous", "exclusive", MIDDLE),
        ("uncharged", "split", MIDDLE),
        ("negative", "split", MIDDLE),
        ("direction", "direction", MIDDLE),
        ("money", "price", MIDDLE),
    ],
)
def test_each_perturbation_fails_at_its_own_check(toy: Net, what: str, check: str, at: int) -> None:
    """One change at a time: the first failure is the check of that change, where it was made;
    the verdict keeps the accepted status and the stage checks, and refuses the plan."""
    plan, verdict = plan_and_verdict(toy, four_hours())
    joint = check_plan(perturbed(plan, what))
    first = joint.first_failure
    assert first is not None
    assert (first.check, first.at) == (check, at), joint.reason
    if check not in ("state", "duration", "price"):
        assert first.item == "Generator.bess_1"
    refused = replace(verdict, joint=joint)
    assert refused.solved
    assert refused.stage_verified
    assert not refused.joint_verified
    assert not refused.plan_verified


def test_a_changed_dispatch_fails_its_stage_in_opendss(toy: Net) -> None:
    """The middle period's storage power reversed in the solver's own result: OpenDSS's voltages
    no longer match the plan's at that period, and only there."""
    temporal = four_hours()
    r, inputs = solved(toy, temporal)
    period = r.periods[MIDDLE]
    flipped = replace(period, bess_p_w=-period.bess_p_w, bess_p_set_w=-period.bess_p_w)
    bad = replace(r, periods=tuple(flipped if k == MIDDLE else p for k, p in enumerate(r.periods)))

    @contextlib.contextmanager
    def hold(k: int) -> Iterator[DssContext]:
        with toy.holding(toy.compiled, inputs[k]):
            yield toy.ctx

    stages = verify_stages(bad, [toy.problem().bounds] * 4, hold)
    assert [s.verified for s in stages] == [True, False, True, True]
    assert stages[MIDDLE].reason is not None
    assert "voltages differ" in stages[MIDDLE].reason
    verdict = PlanVerdict(bad.status, 4, stages, None)
    assert verdict.stage_reason is not None
    assert verdict.stage_reason.startswith("period 1:")
    assert not verdict.plan_verified


def test_no_window_short_of_a_stage_or_a_solve_is_verified(toy: Net) -> None:
    """An unsolved status, a missing stage or a stage that raised refuse the plan, each kept
    apart from the others."""
    _, verdict = plan_and_verdict(toy, four_hours())
    assert verdict.plan_verified
    assert not replace(verdict, solver_status="Maximum_CpuTime_Exceeded").plan_verified
    short = replace(verdict, stages=verdict.stages[:-1])
    assert not short.complete
    assert not short.plan_verified
    assert not PlanVerdict(SOLVED, 4).plan_verified  # nothing checked

    def failing(k: int) -> contextlib.AbstractContextManager[DssContext]:
        raise RuntimeError(f"no context for period {k}")

    r, _ = solved(toy, four_hours())
    stages = verify_stages(r, [toy.problem().bounds] * 4, failing)
    assert [s.reason for s in stages] == [f"RuntimeError: no context for period {k}"
                                          for k in range(4)]  # fmt: skip


def repeated(h: int) -> TemporalInputs:
    """:func:`four_hours` repeated over ``h`` periods (a multiple of 4)."""
    base = four_hours()
    assert base.charging is not None
    return replace(
        base, dt_s=[3600.0] * h, charging=list(base.charging) * (h // 4),
        tariff=Tariff(buy_eur_per_mwh=[20.0, 30.0, 120.0, 110.0] * (h // 4)),
    )  # fmt: skip


def test_the_nlp_grows_affinely_with_the_horizon(toy: Net) -> None:
    """One block per period and a fixed coupling overhead: variables, rows and both derivative
    nonzero counts are affine in ``H``, so H = 8 is predicted from H = 2 and 4 exactly; the
    longer window solves and verifies as the short one, saving twice as much."""
    sizes = {
        h: astuple(OPFHorizon([toy.problem()] * h, [1.0] * h, coupling=four_hours().coupling)
                   .size())
        for h in (2, 4, 8)
    }  # fmt: skip
    per_period = np.subtract(sizes[4], sizes[2]) // 2
    assert np.all(per_period > 0)
    assert np.array_equal(sizes[8], np.add(sizes[4], 4 * per_period))
    plan, verdict = plan_and_verdict(toy, repeated(8))
    assert verdict.plan_verified, (verdict.stage_reason, verdict.joint and verdict.joint.reason)
    idle = np.dot([20.0, 30.0, 120.0, 110.0] * 2, plan.source_p_w + plan.bess_p_w[:, 0]) / 1e6
    assert idle - np.sum(plan.period_eur) == pytest.approx(2 * 0.18, abs=1e-6)
