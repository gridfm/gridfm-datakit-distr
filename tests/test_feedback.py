"""The decision instant of storage feedback, without an engine (B13 F04).

Ticks of 300 s: the tick starting at ``s`` is governed by the command whose window
``[effective, expiry)`` holds ``s``, the latest issued first; with none the unit holds the idle
fallback.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gridfm_datakit_distr.scenarios.storage import StorageLimits
from gridfm_datakit_distr.solve.feedback import (
    IDLE,
    Command,
    DecisionContext,
    Observation,
    idle_commands,
    in_force,
)
from gridfm_datakit_distr.solve.feedback_records import position

UNIT = "Generator.bess_a"
H = 300


def command(
    p: float, seen: float, issue: float, start: float, end: float, unit: str = UNIT
) -> Command:
    return Command(unit, p, 0.0, seen, issue, start, end, "test")


def governing(commands: list[Command], starts: range, unit: str = UNIT) -> list[float | None]:
    """The active power governing each tick start (None: the fallback)."""
    found = [in_force(commands, unit, s) for s in starts]
    return [None if i is None else commands[i].p_w for i in found]


# ------------------------------------------------------------------ the causal invariant


def test_a_measurement_cannot_control_the_interval_that_produced_it() -> None:
    """The observation at the end of the tick (600, 900] cannot govern that tick: a command
    effective before its observation is refused; effective at the observation it governs the
    next tick, (900, 1200], first."""
    with pytest.raises(ValueError, match="cannot control the interval that produced it"):
        command(1.0, 900, 900, 600, 1200)
    ok = command(1.0, 900, 900, 900, 1200)
    assert governing([ok], range(0, 1500, H)) == [None, None, None, 1.0, None]


@pytest.mark.parametrize(
    ("seen", "issue", "start", "end", "match"),
    [
        (900, 600, 900, 1200, "observation <= issue <= effective"),  # issued before observed
        (600, 900, 600, 1200, "observation <= issue <= effective"),  # effective before issue
        (600, 600, 900, 900, "must follow effective"),  # empty window
        (600, 600, 900, 600, "must follow effective"),
        (math.nan, 600, 900, 1200, "finite"),
        (600, 600, 900, math.inf, "finite"),
    ],
)
def test_times_out_of_order_are_refused(
    seen: float, issue: float, start: float, end: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        command(1.0, seen, issue, start, end)


def test_non_finite_powers_are_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        command(math.nan, 0, 0, 0, 300)
    with pytest.raises(ValueError, match="finite"):
        Command(UNIT, 0.0, math.inf, 0, 0, 0, 300, "test")


# ------------------------------------------------------------------ in force


def test_a_step_change_governs_only_its_interval_and_later() -> None:
    """A held 1 kW command, then a 2 kW one issued and effective at 1800 s: the ticks starting
    before 1800 s keep 1 kW, every later one gets 2 kW."""
    held = command(1e3, 0, 0, 0, 3600)
    step = command(2e3, 1800, 1800, 1800, 3600)
    before = governing([held], range(0, 3600, H))
    after = governing([held, step], range(0, 3600, H))
    assert after[:6] == before[:6] == [1e3] * 6
    assert after[6:] == [2e3] * 6


def test_a_delayed_command_takes_effect_at_its_effective_time() -> None:
    """Issued at 900 s on the observation at 900 s, effective at 1500 s: the ticks starting at
    900 and 1200 s hold the previous command, then the delayed one governs."""
    previous = command(1e3, 0, 0, 0, 3600)
    delayed = command(-5e2, 900, 900, 1500, 3600)
    assert governing([previous, delayed], range(600, 2100, H)) == [1e3, 1e3, 1e3, -5e2, -5e2]
    # without the previous command the delay leaves the unit on the fallback
    assert governing([delayed], range(600, 2100, H)) == [None, None, None, -5e2, -5e2]


def test_an_expired_command_reverts_to_the_fallback() -> None:
    expiring = command(1e3, 0, 0, 0, 600)
    assert governing([expiring], range(0, 1200, H)) == [1e3, 1e3, None, None]


def test_the_latest_issued_command_wins_and_units_are_separate() -> None:
    first = command(1e3, 0, 0, 0, 3600)
    second = command(2e3, 0, 0, 0, 3600)
    other = command(9e3, 0, 0, 0, 3600, unit="Generator.bess_b")
    assert governing([first, second, other], range(0, 600, H)) == [2e3, 2e3]
    assert governing([first, second, other], range(0, 600, H), "generator.BESS_B") == [9e3, 9e3]
    assert governing([first], range(0, 600, H), "Generator.bess_c") == [None, None]


# ------------------------------------------------------------------ first decision and fallback


def limits() -> StorageLimits:
    one = np.ones(2)
    return StorageLimits(
        e_capacity_j=36e6 * one, e_min_j=0 * one, e_max_j=36e6 * one, p_ch_max_w=2e3 * one,
        p_dis_max_w=2e3 * one, eta_c=0.9 * one, eta_d=0.9 * one, s_rated_va=2.2e3 * one,
        q_max_var=968 * one,
    )  # fmt: skip


def context(observation: Observation) -> DecisionContext:
    units = (UNIT, "Generator.bess_b")
    return DecisionContext(0, 0, 900, observation, units, limits(), H, 900)


def test_the_idle_fallback_covers_every_unit_until_the_next_decision() -> None:
    """A declared initial estimate (no measurement) is a valid observation; the fallback idles
    every unit from the decision to the next one and names its reason."""
    estimate = Observation(900, False, np.array([18e6, 9e6]), np.zeros(2))
    fallback = idle_commands(context(estimate), "controller failed: boom")
    assert [c.unit for c in fallback] == [UNIT, "Generator.bess_b"]
    for c in fallback:
        assert (c.p_w, c.q_var) == (0.0, 0.0)
        assert c.controller == IDLE
        assert c.fallback
        assert c.fallback_reason == "controller failed: boom"
        assert (c.observation_time_s, c.issue_time_s, c.effective_time_s, c.expiry_time_s) == (
            900, 900, 900, 1800
        )  # fmt: skip


@pytest.mark.parametrize(
    ("end_s", "expected"),
    [(300, (None, 0)), (900, (None, 2)), (1200, (0, 0)), (1800, (0, 2)), (2100, (1, 0))],
)
def test_ticks_map_to_their_interval_and_segment(
    end_s: int, expected: tuple[int | None, int]
) -> None:
    """A 900 s warm-up, then 900 s outputs on 300 s ticks."""
    assert position(end_s, 900, 900, H) == expected
