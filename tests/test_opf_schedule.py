"""The storage schedule check shared by the coupled OPF, its verification and the evaluation:
ratings, the capability circle at the planned power, the reactive limit and the energy rebuilt
from the net power, each per unit of its rating or of the capacity. Engine- and CasADi-free."""

from __future__ import annotations

import numpy as np
import pytest

from gridfm_datakit_distr.evaluation.opf import storage_schedule_excess
from gridfm_datakit_distr.opf.constraints import (
    SCHEDULE_CHECKS,
    bess_box_excess,
    storage_schedule_check,
)
from gridfm_datakit_distr.scenarios.storage import J_PER_KWH, StorageLimits, q_limit_var, transition


def unit(**given: float) -> StorageLimits:
    """One 10 kWh unit, 2 kW ratings, efficiencies 0.9, 2 kVA, 1.2 kvar; or as ``given``."""
    values = {
        "e_capacity_j": 10 * J_PER_KWH,
        "e_min_j": 0.0,
        "e_max_j": 10 * J_PER_KWH,
        "p_ch_max_w": 2e3,
        "p_dis_max_w": 2e3,
        "eta_c": 0.9,
        "eta_d": 0.9,
        "s_rated_va": 2e3,
        "q_max_var": 1.2e3,
    }
    return StorageLimits(**(values | given))  # type: ignore[arg-type]


def test_a_reactive_command_feasible_at_zero_power_fails_at_rated_power() -> None:
    """``Q = 1 kvar`` is within ``Q_max`` and within the circle at ``P = 0``; at the rated
    ``P = 2 kW`` the circle leaves nothing: the schedule check, the evaluation and the snapshot's
    fixed-P box at the envelope of that power all refuse it, by the same excess."""
    lim, names = unit(), ("Generator.bess_1",)
    q = np.array([[1e3]])
    at_zero = storage_schedule_check(lim, [5 * J_PER_KWH], [900.0], [[0.0]], q, names)
    assert at_zero.ok
    assert at_zero.reason is None
    rated = storage_schedule_check(lim, [5 * J_PER_KWH], [900.0], [[2e3]], q, names)
    assert not rated.ok
    assert rated.reason is not None
    assert rated.reason.startswith("capability_circle: Generator.bess_1 at 0")
    excess = float(np.hypot(2e3, 1e3) / 2e3 - 1)
    assert rated.excess["capability_circle"][0, 0] == pytest.approx(excess, rel=1e-15)
    assert storage_schedule_excess(lim, [5 * J_PER_KWH], [900.0], [[0.0]], q) == 0.0
    assert storage_schedule_excess(lim, [5 * J_PER_KWH], [900.0], [[2e3]], q) == pytest.approx(
        excess, rel=1e-15
    )
    envelope = q_limit_var(lim.q_max_var, lim.s_rated_va, [0.0, 2e3])
    assert envelope == pytest.approx([1.2e3, 0.0])
    box = bess_box_excess([0.0, 2e3], [1e3, 1e3], [0.0, 2e3], envelope, [2e3, 2e3])
    assert box == pytest.approx([0.0, 0.5])  # 1 kvar beyond an envelope of 0, per 2 kVA


def test_the_schedule_check_reads_ratings_and_the_rebuilt_energy() -> None:
    """The hand calculation: 5 kWh, charge 2 kW then discharge 1.8 kW for 900 s each: 5, 5.45,
    4.95 kWh, as :func:`transition` integrates it, and within every limit. Beyond them: each
    rating, the reactive limit and each energy bound fail on their own check, per unit of the
    rating or of the capacity."""
    lim, names = unit(), ("u",)
    e0, dt = [5 * J_PER_KWH], [900.0, 900.0]
    check = storage_schedule_check(lim, e0, dt, [[-2e3], [1.8e3]], [[0.0], [0.0]], names)
    assert check.ok
    assert check.e_j[:, 0] / J_PER_KWH == pytest.approx([5.0, 5.45, 4.95], rel=1e-15)
    e = np.array(e0)
    for p_w in (-2e3, 1.8e3):
        e = transition(lim, e, [p_w], [0.0], 900.0).e_next_j
    assert check.e_j[-1] == pytest.approx(e, rel=1e-15)
    cases = {
        "charge_rating": ([[-2.2e3]], [[0.0]], unit(s_rated_va=3e3), 0.2e3 / 3e3),
        "discharge_rating": ([[2.2e3]], [[0.0]], unit(s_rated_va=3e3), 0.2e3 / 3e3),
        "reactive_limit": ([[0.0]], [[1.5e3]], unit(), 0.3e3 / 2e3),
        "energy_max": ([[-2e3]], [[0.0]], unit(e_max_j=5.2 * J_PER_KWH), 0.25 / 10),
        "energy_min": ([[2e3]], [[0.0]], unit(e_min_j=4.8 * J_PER_KWH), (0.5 / 0.9 - 0.2) / 10),
    }
    for name, (p, q, limits, excess) in cases.items():
        got = storage_schedule_check(limits, e0, [900.0], p, q, names)
        failed = [k for k in SCHEDULE_CHECKS if np.max(got.excess[k]) > 1e-12]
        assert failed == [name], (name, failed)
        assert np.max(got.excess[name]) == pytest.approx(excess, rel=1e-12)
    with pytest.raises(ValueError, match="schedule of"):
        storage_schedule_check(lim, e0, dt, [[0.0]], [[0.0]], names)
