"""The PV inverters' trip, return and ramp on a QSTS path, without the engine (B13 E01-E02, E04).

Hand-built voltage traces, one value per accepted tick (the highest and the lowest voltage a unit
reads are equal unless stated). A decision taken on the solution of tick ``k`` applies from tick
``k + 1``: the status recorded for tick ``k`` is the one the state machine had before reading
that tick's voltage. Synthetic settings, no compliance claim.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gridfm_datakit_distr.config.temporal import QstsInverter
from gridfm_datakit_distr.scenarios.inverter import (
    CONNECTED,
    RECONNECTING,
    TRIPPED,
    CommandOwners,
    InverterState,
    TripSettings,
    advance,
    p_ceiling,
)

SETTINGS = TripSettings(
    ov_pu=1.10, uv_pu=0.88, ov_delay_s=3.0, uv_delay_s=5.0,
    reconnect_v_min_pu=0.95, reconnect_v_max_pu=1.05, reconnect_delay_s=4.0, ramp_s=4.0,
)  # fmt: skip


def run(
    trace: list[float] | list[tuple[float, float]],
    settings: TripSettings = SETTINGS,
    dt: float = 1.0,
) -> tuple[list[int], list[float], list[str]]:
    """Statuses and ceilings (fraction of the rating) applying at each tick of a one-unit trace,
    and the transition reasons in order."""
    state = InverterState.connected(1)
    rated = np.array([1.0])
    statuses, ceilings, reasons = [], [], []
    for v in trace:
        high, low = v if isinstance(v, tuple) else (v, v)
        statuses.append(int(state.status[0]))
        ceilings.append(float(min(1.0, p_ceiling(state, settings, rated)[0])))
        state, changes = advance(state, settings, np.array([high]), np.array([low]), dt)
        reasons += [c.reason for c in changes]
    return statuses, ceilings, reasons


# ------------------------------------------------------------------------------ E02 · trip


@pytest.mark.parametrize(
    ("level", "delay", "side"),
    [(1.10, 3.0, "ov"), (0.88, 5.0, "uv")],
    ids=["over-voltage", "under-voltage"],
)
@pytest.mark.parametrize("offset", [-1e-9, 0.0, 1e-9], ids=["inside", "on", "beyond"])
@pytest.mark.parametrize("extra", [-1, 0, 1], ids=["delay-1", "delay", "delay+1"])
def test_a_unit_trips_only_beyond_its_threshold_for_its_delay(
    level: float, delay: float, side: str, offset: float, extra: int
) -> None:
    """``delay/h + extra`` ticks at ``level + offset`` (beyond means strictly), then nominal."""
    sign = 1.0 if side == "ov" else -1.0
    ticks = int(delay) + extra
    statuses, ceilings, reasons = run([level + sign * offset] * ticks + [1.0] * 3)
    trips = offset > 0 and extra >= 0
    if trips:  # decided on tick delay-1 (the delay-th tick beyond), out from tick delay
        assert statuses[: int(delay)] == [CONNECTED] * int(delay)
        assert statuses[int(delay)] == TRIPPED
        assert ceilings[int(delay)] == 0.0
        assert reasons[0] == f"trip_{side}"
    else:
        assert set(statuses) == {CONNECTED}
        assert reasons == []


def test_a_short_excursion_resets_the_trip_timer() -> None:
    """Two ticks above, one back inside, two above: never three in a row, no trip; a later run
    of three trips."""
    trace = [1.11, 1.11, 1.09, 1.11, 1.11, 1.0, 1.12, 1.12, 1.12, 1.0]
    statuses, _, reasons = run(trace)
    assert statuses[:9] == [CONNECTED] * 9
    assert statuses[9] == TRIPPED
    assert reasons == ["trip_ov"]


def test_over_and_under_count_separately_and_both_can_trip() -> None:
    """A unit reading 1.12 on one pair and 0.85 on another runs both timers."""
    state = InverterState.connected(1)
    s = TripSettings(1.10, 0.88, 3.0, 3.0, 0.95, 1.05, 4.0, 4.0)
    reasons = []
    for _ in range(3):
        state, changes = advance(state, s, np.array([1.12]), np.array([0.85]), 1.0)
        reasons += [c.reason for c in changes]
    assert reasons == ["trip_ov trip_uv"]
    assert state.tripped.all()


def test_zero_delay_trips_at_the_first_tick_beyond() -> None:
    s = TripSettings(1.10, 0.88, 0.0, 0.0, 0.95, 1.05, 0.0, 0.0)
    statuses, _, _ = run([1.2, 1.0], s)
    assert statuses == [CONNECTED, TRIPPED]


def test_delays_round_up_to_whole_ticks() -> None:
    """At 10 s ticks a 15 s delay needs two ticks beyond (20 s), a 20 s delay too."""
    for delay, ticks in ((15.0, 2), (20.0, 2), (21.0, 3)):
        s = TripSettings(1.10, 0.88, delay, delay, 0.95, 1.05, 30.0, 30.0)
        statuses, _, _ = run([1.2] * 4, s, dt=10.0)
        assert statuses.index(TRIPPED) == ticks


# ------------------------------------------------------------------------ E02 · return


def test_return_needs_a_continuous_dwell_then_ramps() -> None:
    """Trip, dwell broken once by a tick outside the band, a full 4 s dwell, then a 4 s ramp:
    the cap is 1/4, 2/4, 3/4 of the rating, then the unit is connected."""
    trace = [1.12] * 3  # trips, out from tick 3
    trace += [1.08] * 2  # within the thresholds but above the band: no dwell
    trace += [1.0, 1.0, 1.06, 1.0, 1.0, 1.0, 1.0]  # dwell broken at 1.06, then 4 ticks
    trace += [1.0] * 6
    statuses, ceilings, reasons = run(trace)
    returned = 3 + 2 + 3 + 4  # tick 11 is the 4th tick of the dwell: back from tick 12
    assert statuses[3:returned] == [TRIPPED] * (returned - 3)
    assert set(ceilings[3:returned]) == {0.0}
    assert statuses[returned : returned + 3] == [RECONNECTING] * 3
    assert ceilings[returned : returned + 4] == [0.25, 0.5, 0.75, 1.0]
    assert statuses[returned + 3] == CONNECTED
    assert reasons == ["trip_ov", "reconnect", "ramp_done"]


def test_the_band_edges_count_as_inside() -> None:
    s = TripSettings(1.10, 0.88, 1.0, 1.0, 0.95, 1.05, 2.0, 0.0)
    statuses, _, reasons = run([1.2, 1.05, 0.95, 1.0], s)
    assert statuses == [CONNECTED, TRIPPED, TRIPPED, CONNECTED]  # zero ramp: straight back
    assert reasons == ["trip_ov", "reconnect"]


def test_a_unit_can_trip_again_while_it_ramps() -> None:
    trace = [1.12] * 3 + [1.0] * 4 + [1.0, 1.12, 1.12, 1.12, 1.0]
    slow = TripSettings(1.10, 0.88, 3.0, 5.0, 0.95, 1.05, 4.0, 10.0)
    statuses, _, reasons = run(trace, slow)
    assert statuses[7:11] == [RECONNECTING] * 4  # ticks 8-10 above: decided at 10
    assert statuses[11] == TRIPPED
    assert reasons == ["trip_ov", "reconnect", "trip_ov"]


def test_the_extremes_decide_trip_and_return() -> None:
    """A unit's highest voltage trips it; it returns only once its lowest is in the band too."""
    trace = [(1.12, 1.0)] * 3 + [(1.0, 0.93)] * 6 + [(1.0, 1.0)] * 4 + [(1.0, 1.0)]
    statuses, _, _ = run(trace)
    assert statuses[3:13] == [TRIPPED] * 10
    assert statuses[13] == RECONNECTING


def reference(trace: list[float], s: TripSettings, h: float) -> tuple[list[str], list[float]]:
    """An independent scalar implementation with integer tick counters."""
    status, n_over, n_under, n_dwell, back_at = "c", 0, 0, 0, -1
    statuses, ceilings = [], []
    for k, v in enumerate(trace):
        statuses.append(status)
        if status == "t":
            ceilings.append(0.0)
        elif status == "r":
            ceilings.append(min(1.0, (k - back_at) * h / s.ramp_s))
        else:
            ceilings.append(1.0)
        if status in "cr":
            n_over = n_over + 1 if v > s.ov_pu else 0
            n_under = n_under + 1 if v < s.uv_pu else 0
            if (n_over and n_over * h >= s.ov_delay_s) or (n_under and n_under * h >= s.uv_delay_s):
                status, n_over, n_under, n_dwell = "t", 0, 0, 0
            elif status == "r" and (k + 1 - back_at) * h >= s.ramp_s:
                status = "c"
        else:
            n_dwell = n_dwell + 1 if s.reconnect_v_min_pu <= v <= s.reconnect_v_max_pu else 0
            if n_dwell * h >= s.reconnect_delay_s:
                n_dwell, back_at = 0, k
                status = "c" if h >= s.ramp_s else "r"
    return statuses, ceilings


@pytest.mark.parametrize("h", [1.0, 10.0])
def test_the_state_machine_matches_a_hand_coded_trace(h: float) -> None:
    """A long deterministic trace of runs of 1 to 8 ticks at levels on, inside and beyond every
    threshold and band edge."""
    rng = np.random.default_rng(7)
    levels = [0.80, 0.88, 0.90, 0.95, 1.0, 1.05, 1.08, 1.10, 1.13]
    trace: list[float] = []
    while len(trace) < 4000:
        trace += [levels[rng.integers(len(levels))]] * int(rng.integers(1, 9))
    s = TripSettings(1.10, 0.88, 2 * h, 3 * h, 0.95, 1.05, 4 * h, 5 * h)
    names = {TRIPPED: "t", RECONNECTING: "r", CONNECTED: "c"}
    statuses, ceilings, reasons = run(trace, s, dt=h)
    ref_statuses, ref_ceilings = reference(trace, s, h)
    assert [names[x] for x in statuses] == ref_statuses
    np.testing.assert_allclose(ceilings, ref_ceilings, rtol=0, atol=1e-15)
    assert {"trip_ov", "trip_uv", "reconnect", "ramp_done"} <= set(reasons)


def test_units_are_independent_and_deterministic() -> None:
    """Three units on one call give each one's own trace; the same calls repeat exactly."""
    traces = [[1.12] * 6, [0.85] * 6, [1.0] * 6]
    state = InverterState.connected(3)
    for k in range(6):
        v = np.array([t[k] for t in traces])
        state, _ = advance(state, SETTINGS, v, v, 1.0)
    alone = [run([*t, 1.0])[0][-1] for t in traces]
    assert state.status.tolist() == alone == [TRIPPED, TRIPPED, CONNECTED]


def test_bad_inputs_are_refused() -> None:
    state = InverterState.connected(1)
    with pytest.raises(ValueError, match="non-finite"):
        advance(state, SETTINGS, np.array([math.nan]), np.array([1.0]), 1.0)
    with pytest.raises(ValueError, match="dt_s"):
        advance(state, SETTINGS, np.array([1.0]), np.array([1.0]), 0.0)
    with pytest.raises(ValueError, match="strictly inside"):
        TripSettings(1.10, 0.88, 1.0, 1.0, 0.95, 1.12, 1.0, 1.0)
    with pytest.raises(ValueError, match="negative"):
        TripSettings(1.10, 0.88, -1.0, 1.0, 0.95, 1.05, 1.0, 1.0)


def test_settings_from_the_config() -> None:
    timing = QstsInverter()
    s = TripSettings.of((1.10, 0.70), timing)
    assert (s.ov_delay_s, s.uv_delay_s, s.reconnect_delay_s, s.ramp_s) == (2.0, 10.0, 300.0, 300.0)
    assert (s.reconnect_v_min_pu, s.reconnect_v_max_pu) == (0.917, 1.05)
    with pytest.raises(ValueError, match="reconnect_v_min_pu < reconnect_v_max_pu"):
        QstsInverter(reconnect_v_min_pu=1.05, reconnect_v_max_pu=1.0)


# ------------------------------------------------------------------------ E04 · owners


def test_each_unit_has_one_command_owner() -> None:
    owners = CommandOwners()
    owners.claim(["Generator.pv_a", "Generator.pv_b"], "local")
    owners.claim(["Generator.wind_a"], "input")
    assert owners.owner("generator.PV_A") == "local"
    assert owners.owner("Generator.wind_a") == "input"
    assert owners.owner("Generator.other") is None
    with pytest.raises(ValueError, match=r"Generator\.PV_B.*local and input"):
        owners.claim(["Generator.PV_B"], "input")
