"""The storage units' energy transition and its independent ledger (B13 F01-F02, R08).

Hand calculation: a 10 kWh unit at 5 kWh, efficiencies 0.9, charges at 2 kW for 900 s (5.45 kWh)
then discharges at 1.8 kW for 900 s (4.95 kWh, 49.5 %), whole, in 300 s pieces and in finer ticks;
an idle warm-up moves no boundary.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from gridfm_datakit_distr.config.temporal import QstsStorage
from gridfm_datakit_distr.scenarios.storage import (
    J_PER_KWH,
    REASONS,
    StorageLimits,
    float32_tolerance_j,
    float64_tolerance_j,
    q_limit_var,
    reason_names,
    terminal_energies,
    transition,
    verify_energy_ledger,
)

KWH = J_PER_KWH


def unit(**overrides: Any) -> StorageLimits:
    """One 10 kWh unit, 0-10 kWh usable, 5 kW ratings, efficiencies 0.9, 5.5 kVA, 2.42 kvar."""
    values: dict[str, Any] = {
        "e_capacity_j": 10 * KWH, "e_min_j": 0.0, "e_max_j": 10 * KWH, "p_ch_max_w": 5e3,
        "p_dis_max_w": 5e3, "eta_c": 0.9, "eta_d": 0.9, "s_rated_va": 5.5e3, "q_max_var": 2.42e3,
    }  # fmt: skip
    values.update(overrides)
    return StorageLimits(**{k: np.atleast_1d(v) for k, v in values.items()})


def run(limits: StorageLimits, e0: float, schedule: list[tuple[float, float]]) -> list[Any]:
    """The steps of ``(p_req_w, dt_s)`` pieces from ``e0`` (J), committing each one."""
    e, steps = np.array([e0]), []
    for p, dt in schedule:
        step = transition(limits, e, [p], [0.0], dt)
        steps.append(step)
        e = step.e_next_j
    return steps


def boundaries(steps: list[Any], pieces: int) -> list[float]:
    """The energy (kWh) after every ``pieces`` steps."""
    return [float(s.e_next_j[0]) / KWH for s in steps[pieces - 1 :: pieces]]


# ------------------------------------------------------------------ R08 hand calculation


@pytest.mark.parametrize("pieces", [1, 3, 9, 900], ids=["900s", "3x300s", "9x100s", "900x1s"])
def test_hand_calculation(pieces: int) -> None:
    """5 -> 5.45 -> 4.95 kWh (49.5 %) whatever the tick; the delivered powers are the requests."""
    dt = 900 / pieces
    schedule = [(-2e3, dt)] * pieces + [(1.8e3, dt)] * pieces
    steps = run(unit(), 5 * KWH, schedule)
    assert boundaries(steps, pieces) == pytest.approx([5.45, 4.95], rel=1e-12, abs=0)
    assert float(steps[-1].soc_next[0]) == pytest.approx(0.495, rel=1e-12)
    assert all(int(s.reasons[0]) == 0 for s in steps)
    assert [float(s.p_w[0]) for s in steps] == [p for p, _ in schedule]
    assert all(float(s.q_var[0]) == 0.0 for s in steps)
    # charge and discharge are never both positive
    assert all(float(s.p_ch_w[0]) * float(s.p_dis_w[0]) == 0.0 for s in steps)


def test_hand_calculation_whole_interval_is_exact() -> None:
    """One 900 s step each: the boundaries are the hand values to the last bit of float64."""
    steps = run(unit(), 5 * KWH, [(-2e3, 900.0), (1.8e3, 900.0)])
    assert [float(s.e_next_j[0]) for s in steps] == [5.45 * KWH, 4.95 * KWH]


def test_an_idle_warm_up_moves_no_boundary() -> None:
    """Zero requests before the schedule leave every energy bitwise equal."""
    schedule = [(-2e3, 300.0)] * 3 + [(1.8e3, 300.0)] * 3
    plain = run(unit(), 5 * KWH, schedule)
    warm = run(unit(), 5 * KWH, [(0.0, 300.0)] * 7 + schedule)
    assert all(float(s.e_next_j[0]) == 5 * KWH for s in warm[:7])
    assert [float(s.e_next_j[0]) for s in warm[7:]] == [float(s.e_next_j[0]) for s in plain]


@pytest.mark.parametrize("pieces", [1, 3, 900])
def test_the_ledger_rebuilds_the_hand_calculation(pieces: int) -> None:
    """The independent ledger agrees with every recorded step within its declared float64
    tolerance, and with the float32-stored powers within the declared quantisation; a corrupted
    record is found at its step."""
    dt = 900 / pieces
    schedule = [(-2e3, dt)] * pieces + [(1.8e3, dt)] * pieces
    steps = run(unit(), 5 * KWH, schedule)
    p = np.array([float(s.p_w[0]) for s in steps])
    recorded = np.array([float(s.e_next_j[0]) for s in steps])
    dts = np.full(p.size, dt)
    ch, dis = terminal_energies(p, dts)
    tol = float64_tolerance_j(p.size, 10 * KWH, 0.9, 0.9)
    check = verify_energy_ledger(5 * KWH, ch, dis, recorded, eta_c=0.9, eta_d=0.9, tol_j=tol)
    assert check.ok, check
    assert check.max_error_j <= tol
    # from float32 powers (scenarios/der.p_w)
    p32 = p.astype(np.float32).astype(np.float64)
    ch32, dis32 = terminal_energies(p32, dts)
    tol32 = tol + float32_tolerance_j(p, dts, 0.9)
    assert verify_energy_ledger(5 * KWH, ch32, dis32, recorded, eta_c=0.9, eta_d=0.9,
                                tol_j=tol32).ok  # fmt: skip
    # a corrupted record fails at its step
    bad = recorded.copy()
    bad[pieces] += 1.0  # 1 J at the first discharge step
    check = verify_energy_ledger(5 * KWH, ch, dis, bad, eta_c=0.9, eta_d=0.9, tol_j=tol)
    assert check.first_failure == pieces


def test_ledger_inputs_are_checked() -> None:
    with pytest.raises(ValueError, match="steps differ"):
        verify_energy_ledger(0.0, [1.0], [0.0, 0.0], [1.0], eta_c=1, eta_d=1, tol_j=0)
    with pytest.raises(ValueError, match="non-negative"):
        verify_energy_ledger(0.0, [-1.0], [0.0], [1.0], eta_c=1, eta_d=1, tol_j=0)
    with pytest.raises(ValueError, match="finite"):
        verify_energy_ledger(0.0, [math.nan], [0.0], [1.0], eta_c=1, eta_d=1, tol_j=0)


# ------------------------------------------------------------------ edge cases


def test_a_full_unit_cannot_charge_and_an_empty_one_cannot_discharge() -> None:
    full = transition(unit(), [10 * KWH], [-2e3], [0.0], 60.0)
    assert (float(full.p_w[0]), float(full.e_next_j[0])) == (0.0, 10 * KWH)
    assert reason_names(int(full.reasons[0])) == "energy_max"
    assert float(full.p_ch_limit_w[0]) == 0.0
    empty = transition(unit(), [0.0], [2e3], [0.0], 60.0)
    assert (float(empty.p_w[0]), float(empty.e_next_j[0])) == (0.0, 0.0)
    assert reason_names(int(empty.reasons[0])) == "energy_min"
    # the other direction is free
    assert float(transition(unit(), [10 * KWH], [2e3], [0.0], 60.0).p_w[0]) == 2e3
    assert float(transition(unit(), [0.0], [-2e3], [0.0], 60.0).p_w[0]) == -2e3


def test_the_reserve_binds_exactly_at_its_bound() -> None:
    """With 1-9 kWh usable, a request beyond the room delivers exactly the room: the energy lands
    on the bound and the next tick delivers nothing."""
    limits = unit(e_min_j=1 * KWH, e_max_j=9 * KWH)
    up = transition(limits, [8.9 * KWH], [-5e3], [0.0], 900.0)  # 0.1 kWh room in 900 s
    room = 0.1 * KWH / (0.9 * 900)
    assert float(up.p_w[0]) == pytest.approx(-room, rel=1e-12)
    assert float(up.e_next_j[0]) == pytest.approx(9 * KWH, rel=1e-15)
    assert reason_names(int(up.reasons[0])) == "energy_max"
    again = transition(limits, up.e_next_j, [-5e3], [0.0], 900.0)
    assert float(again.p_ch_w[0]) == pytest.approx(0.0, abs=1e-9)
    down = transition(limits, [1.1 * KWH], [5e3], [0.0], 900.0)
    assert float(down.e_next_j[0]) == pytest.approx(1 * KWH, rel=1e-15)
    assert reason_names(int(down.reasons[0])) == "energy_min"


def test_a_partial_last_interval_and_uneven_intervals() -> None:
    """Pieces of 600, 250 and 50 s give the 900 s result; a request that fits for 600 s is
    clipped in a later piece only once the energy room is gone."""
    whole = run(unit(), 5 * KWH, [(-2e3, 900.0)])
    pieces = run(unit(), 5 * KWH, [(-2e3, 600.0), (-2e3, 250.0), (-2e3, 50.0)])
    assert float(pieces[-1].e_next_j[0]) == pytest.approx(float(whole[0].e_next_j[0]), rel=1e-15)
    limits = unit(e_max_j=5.4 * KWH)  # room 0.4 kWh: 2 kW for 800 s at 0.9
    steps = run(limits, 5 * KWH, [(-2e3, 600.0), (-2e3, 300.0)])
    assert int(steps[0].reasons[0]) == 0
    assert reason_names(int(steps[1].reasons[0])) == "energy_max"
    assert float(steps[1].e_next_j[0]) == pytest.approx(5.4 * KWH, rel=1e-15)
    assert float(steps[1].p_ch_w[0]) == pytest.approx(
        (5.4 * KWH - float(steps[0].e_next_j[0])) / (0.9 * 300), rel=1e-12
    )


def test_zero_power_changes_nothing() -> None:
    step = transition(unit(), [3 * KWH], [0.0], [0.0], 3600.0)
    assert float(step.e_next_j[0]) == 3 * KWH
    assert (float(step.p_w[0]), float(step.p_ch_w[0]), float(step.p_dis_w[0])) == (0.0, 0.0, 0.0)
    assert int(step.reasons[0]) == 0


def test_ratings_clip_both_signs() -> None:
    limits = unit(p_ch_max_w=1e3, p_dis_max_w=1.5e3)
    ch = transition(limits, [5 * KWH], [-4e3], [0.0], 60.0)
    dis = transition(limits, [5 * KWH], [4e3], [0.0], 60.0)
    assert (float(ch.p_w[0]), reason_names(int(ch.reasons[0]))) == (-1e3, "charge_rating")
    assert (float(dis.p_w[0]), reason_names(int(dis.reasons[0]))) == (1.5e3, "discharge_rating")
    assert float(ch.e_next_j[0]) == 5 * KWH + 60 * 0.9 * 1e3
    assert float(dis.e_next_j[0]) == 5 * KWH - 60 * 1.5e3 / 0.9


def test_reactive_power_saturates_on_the_limit_or_the_circle() -> None:
    """|Q| <= min(Q_max, sqrt(S^2 - P^2)): at P = 0 the limit binds, at P = 5 kW of 5.5 kVA the
    circle (2.29 kvar < 2.42); active power keeps priority. The OPF's capability is the same
    function."""
    at_zero = transition(unit(), [5 * KWH], [0.0], [-4e3], 60.0)
    assert float(at_zero.q_var[0]) == -2.42e3
    assert reason_names(int(at_zero.reasons[0])) == "reactive_limit"
    at_full = transition(unit(), [5 * KWH], [5e3], [3e3], 60.0)
    circle = math.sqrt(5.5e3**2 - 5e3**2)
    assert float(at_full.p_w[0]) == 5e3
    assert float(at_full.q_var[0]) == pytest.approx(circle, rel=1e-15)
    assert reason_names(int(at_full.reasons[0])) == "capability_circle"
    within = transition(unit(), [5 * KWH], [5e3], [1e3], 60.0)
    assert float(within.q_var[0]) == 1e3
    assert int(within.reasons[0]) == 0
    assert q_limit_var([2.42e3], [5.5e3], [5e3])[0] == pytest.approx(circle, rel=1e-15)


def test_apparent_power_clips_active_power_first() -> None:
    limits = unit(p_dis_max_w=8e3, p_ch_max_w=8e3)
    step = transition(limits, [5 * KWH], [7e3], [1e3], 60.0)
    assert float(step.p_w[0]) == 5.5e3
    assert float(step.q_var[0]) == 0.0
    assert reason_names(int(step.reasons[0])) == "apparent_power+capability_circle"


def test_lossless_round_trip_is_symmetric() -> None:
    """With unit efficiencies, charging x for dt then discharging x for dt returns exactly."""
    limits = unit(eta_c=1.0, eta_d=1.0)
    steps = run(limits, 5 * KWH, [(-2e3, 450.0), (2e3, 450.0), (1.2e3, 77.0), (-1.2e3, 77.0)])
    assert float(steps[1].e_next_j[0]) == 5 * KWH
    assert float(steps[3].e_next_j[0]) == 5 * KWH


def test_several_units_are_independent() -> None:
    limits = StorageLimits.of([2.0, 4.0], [2.2e3, 4.4e3], [968.0, 1936.0], spec())
    step = transition(limits, [5 * KWH, 1 * KWH], [-2e3, 4e3], [0.0, 0.0], 900.0)
    assert float(step.e_next_j[0]) == 5 * KWH + 900 * 0.9 * 2e3
    assert float(step.p_w[1]) == pytest.approx(1 * KWH * 0.9 / 900, rel=1e-15)  # 3.6 kW
    assert reason_names(int(step.reasons[1])) == "energy_min"
    assert int(step.reasons[0]) == 0


@pytest.mark.parametrize("dt", [0.0, -1.0, math.inf, math.nan])
def test_non_positive_or_non_finite_durations_are_refused(dt: float) -> None:
    with pytest.raises(ValueError, match="dt_s"):
        transition(unit(), [5 * KWH], [0.0], [0.0], dt)


@pytest.mark.parametrize(
    ("e", "p", "q"), [(math.nan, 0.0, 0.0), (5 * KWH, math.inf, 0.0), (5 * KWH, 0.0, math.nan)]
)
def test_non_finite_inputs_are_refused(e: float, p: float, q: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        transition(unit(), [e], [p], [q], 60.0)


def test_a_vector_of_the_wrong_length_is_refused() -> None:
    with pytest.raises(ValueError, match="2 values for 1 units"):
        transition(unit(), [5 * KWH, 5 * KWH], [0.0], [0.0], 60.0)


# ------------------------------------------------------------------ F01 · the description


def spec(**overrides: Any) -> QstsStorage:
    values: dict[str, Any] = {"energy_kwh_per_kw": 5.0, "eta_charge": 0.9, "eta_discharge": 0.9,
                              "initial_soc": 0.5}  # fmt: skip
    values.update(overrides)
    return QstsStorage.model_validate(values)


def test_the_description_of_a_unit() -> None:
    """2 kW at 5 kWh/kW: 10 kWh = 3.6e7 J, 1-9 kWh usable, 2 and 1 kW ratings."""
    limits = StorageLimits.of(
        [2.0], [2.2e3], [968.0], spec(soc_min=0.1, soc_max=0.9, discharge_rating=0.5)
    )
    assert limits.e_capacity_j.tolist() == [3.6e7]
    assert limits.e_min_j.tolist() == pytest.approx([3.6e6])
    assert limits.e_max_j.tolist() == pytest.approx([3.24e7])
    assert (limits.p_ch_max_w.tolist(), limits.p_dis_max_w.tolist()) == ([2e3], [1e3])
    assert (limits.eta_c.tolist(), limits.eta_d.tolist()) == ([0.9], [0.9])
    assert (limits.s_rated_va.tolist(), limits.q_max_var.tolist()) == ([2.2e3], [968.0])
    assert limits.check_energy([5 * KWH]).tolist() == [5 * KWH]
    with pytest.raises(ValueError, match="outside its usable range"):
        limits.check_energy([0.5 * KWH])


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"e_capacity_j": 0.0, "e_max_j": 0.0}, "capacity must be positive"),
        ({"e_capacity_j": -1.0, "e_max_j": -1.0}, "capacity must be positive"),
        ({"e_min_j": 6 * KWH, "e_max_j": 4 * KWH}, "must not exceed"),
        ({"e_max_j": 11 * KWH}, r"within \[0, capacity\]"),
        ({"e_min_j": -1.0}, r"within \[0, capacity\]"),
        ({"eta_c": 0.0}, r"eta_c must lie in \(0, 1\]"),
        ({"eta_d": 1.01}, r"eta_d must lie in \(0, 1\]"),
        ({"p_ch_max_w": -1.0}, "p_ch_max_w must not be negative"),
        ({"q_max_var": -1.0}, "q_max_var must not be negative"),
        ({"s_rated_va": math.inf}, "finite"),
    ],
)
def test_invalid_units_are_refused(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        unit(**overrides)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"energy_kwh_per_kw": 0.0}, "greater than 0"),
        ({"eta_charge": 0.0}, "greater than 0"),
        ({"eta_discharge": 1.5}, "less than or equal to 1"),
        ({"charge_rating": -0.1}, "greater than or equal to 0"),
        ({"soc_min": 0.6, "soc_max": 0.4, "initial_soc": 0.5}, "soc_min <= soc_max"),
        ({"soc_min": 0.6}, "outside"),
        ({"initial_soc": [0.5, 1.2]}, "outside"),
        ({"initial_soc": []}, "empty"),
        ({"policy": "scripted"}, "schedule is required"),
        ({"schedule": [0.0]}, "schedule is required"),
        ({"policy": "scripted", "schedule": [1.5]}, r"\[-1, 1\]"),
        ({"strict": True}, "scripted only"),
        ({"eta_charge": math.nan}, "finite"),
    ],
)
def test_invalid_storage_configs_are_refused(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        spec(**overrides)


def test_every_reason_has_a_name() -> None:
    assert reason_names(0) is None
    assert reason_names((1 << len(REASONS)) - 1) == "+".join(REASONS)
