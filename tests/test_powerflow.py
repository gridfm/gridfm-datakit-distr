"""Tests for the shared branch currents and Z-bus fixed point of ``model/powerflow.py``."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, zip_power
from gridfm_datakit_distr.model.powerflow import (
    BranchSingularityError,
    BranchTable,
    branch_currents,
    node_injections,
    zbus_fixed_point,
)

ZIP_WEIGHTS = (0.4, 0.3, 0.3, 0.2, 0.5, 0.3)
"""``(z_p, i_p, p_p, z_q, i_q, p_q)``: each triple sums to 1, so r = 1 gives the setpoint."""


def table(
    a: Sequence[int],
    b: Sequence[int],
    s: Sequence[complex],
    zip_idx: Sequence[int] = (),
    zip_v0: Sequence[float] = (),
    zip_w: Sequence[Sequence[float]] = (),
) -> BranchTable:
    """A branch table from plain sequences, the ZIP data optional."""
    return BranchTable(
        a=np.asarray(a, dtype=np.int64),
        b=np.asarray(b, dtype=np.int64),
        s=np.asarray(s, dtype=np.complex128),
        zip_idx=np.asarray(zip_idx, dtype=np.int64),
        zip_v0=np.asarray(zip_v0, dtype=np.float64),
        zip_w=np.asarray(zip_w, dtype=np.float64).reshape(-1, 6),
    )


def close(a: complex, b: complex) -> bool:
    """Whether two complex numbers agree to round-off."""
    return bool(abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1.0))


# ---------------------------------------------------------------------------- branch currents


def test_a_constant_power_branch_draws_conj_s_over_dv() -> None:
    t = table([0], [1], [100.0 + 50.0j])
    v = np.array([230.0 + 0.0j, 220.0 - 10.0j])
    (i,) = branch_currents(t, v)
    assert close(i, np.conj((100.0 + 50.0j) / (v[0] - v[1])))


def test_a_grounded_branch_sees_the_node_voltage() -> None:
    t = table([2], [GROUND], [50.0 + 0.0j])
    v = np.array([1.0 + 0.0j, 1.0 + 0.0j, 200.0 + 40.0j])
    (i,) = branch_currents(t, v)
    assert close(i, np.conj(50.0 / v[2]))


def test_a_branch_at_zero_power_draws_no_current_even_shorted() -> None:
    """No 0/0: a unit at zero power draws nothing, whatever the voltage across it (a PV unit at
    night on a dead section)."""
    t = table([1, 0], [1, GROUND], [0.0 + 0.0j, 0.0 + 0.0j])  # the first branch is shorted
    v = np.array([100.0 + 0.0j, 100.0 + 0.0j])
    i = branch_currents(t, v)
    assert (i == 0).all()


def test_a_branch_drawing_power_across_zero_voltage_is_refused() -> None:
    """``conj(s / 0)`` is undefined: refused with the branch named, not divided by zero."""
    t = table([1], [1], [10.0 + 5.0j])  # shorted: no voltage across
    v = np.array([100.0 + 0.0j, 100.0 + 0.0j])
    with pytest.raises(BranchSingularityError, match="no voltage across") as excinfo:
        branch_currents(t, v)
    assert excinfo.value.branch == 0
    assert isinstance(excinfo.value, ValueError)


def test_a_grounded_branch_at_zero_voltage_is_refused() -> None:
    t = table([0], [GROUND], [10.0 + 0.0j])
    with pytest.raises(BranchSingularityError, match="no voltage across"):
        branch_currents(t, np.array([0.0 + 0.0j]))


def test_a_zip_branch_draws_its_zip_power_at_the_voltage_ratio() -> None:
    t = table([0], [1], [100.0 + 40.0j], zip_idx=[0], zip_v0=[200.0], zip_w=[ZIP_WEIGHTS])
    v = np.array([230.0 + 0.0j, 150.0 + 0.0j])  # |dv| = 80 V -> r = 0.4
    (i,) = branch_currents(t, v)
    dv = v[0] - v[1]
    s = zip_power(np.array([100.0 + 40.0j]), np.array([abs(dv) / 200.0]), np.array([ZIP_WEIGHTS]))
    assert close(i, np.conj(s[0] / dv))
    assert not close(i, np.conj((100.0 + 40.0j) / dv))  # not the constant-power current


def test_a_zip_branch_at_its_rated_voltage_draws_its_setpoint() -> None:
    t = table([0], [1], [100.0 + 40.0j], zip_idx=[0], zip_v0=[200.0], zip_w=[ZIP_WEIGHTS])
    v = np.array([200.0 + 0.0j, 0.0 + 0.0j])  # |dv| = 200 V = v0 -> r = 1
    (i,) = branch_currents(t, v)
    assert close(i, np.conj((100.0 + 40.0j) / 200.0))


def test_zip_and_constant_power_branches_share_one_table() -> None:
    t = table(
        [0, 0, 1],
        [1, GROUND, 2],
        [100.0 + 40.0j, 50.0 + 0.0j, 30.0 + 10.0j],
        zip_idx=[0],
        zip_v0=[200.0],
        zip_w=[ZIP_WEIGHTS],
    )
    v = np.array([230.0 + 0.0j, 150.0 + 0.0j, 140.0 + 0.0j])
    i = branch_currents(t, v)
    dv = v[t.a] - np.where(t.b == GROUND, 0.0, v[np.maximum(t.b, 0)])
    assert close(i[1], np.conj((50.0 + 0.0j) / dv[1]))  # constant power
    assert close(i[2], np.conj((30.0 + 10.0j) / dv[2]))  # constant power
    s0 = zip_power(
        np.array([100.0 + 40.0j]), np.array([abs(dv[0]) / 200.0]), np.array([ZIP_WEIGHTS])
    )
    assert close(i[0], np.conj(s0[0] / dv[0]))  # ZIP


def test_a_table_with_mismatched_arrays_is_refused() -> None:
    with pytest.raises(ValueError, match="same length"):
        table([0], [1, 2], [1.0 + 0.0j])
    with pytest.raises(ValueError, match="one row per ZIP branch"):
        table([0], [1], [1.0 + 0.0j], zip_idx=[0], zip_v0=[200.0, 100.0], zip_w=[ZIP_WEIGHTS])


# ---------------------------------------------------------------------------- node injections


def test_node_injections_scatter_the_branch_currents() -> None:
    """``-i`` at ``a``, ``+i`` at ``b``; ground takes none (no wrap-around to the last node)."""
    t = table([0, 0, 1], [1, GROUND, 2], [1.0 + 0.0j, 2.0 + 0.0j, 3.0 + 0.0j])
    v = np.array([10.0 + 0.0j, 5.0 + 0.0j, 2.0 + 0.0j])
    i = branch_currents(t, v)
    out = node_injections(t, i, 3)
    assert close(out[0], -i[0] - i[1])  # both branches draw out of node 0
    assert close(out[1], i[0] - i[2])  # branch 0 delivers into node 1, branch 2 draws out of it
    assert close(out[2], i[2])  # the grounded branch delivers nothing here


# ---------------------------------------------------------------------------- Z-bus fixed point


def test_the_fixed_point_settles_on_a_contracting_power_flow() -> None:
    """One load bus behind a series impedance: ``V = 1 - Z conj(s / V)`` contracts."""
    s, z = 0.3 + 0.1j, 0.02 + 0.08j

    def compute(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return 1.0 - z * np.conj(s / v)

    v, iterations = zbus_fixed_point(
        compute, np.array([1.0 + 0.0j]), tol_pu=1e-13, floor_pu=1e-10, max_iter=200
    )
    assert 1 < iterations < 200
    assert float(np.abs(compute(v) - v).max()) <= 1e-12


def test_the_shared_pieces_solve_a_two_bus_power_flow() -> None:
    """The posseq pattern: the load bus draws through a branch to ground, and the Z-bus step
    adds the injections on the no-load voltage."""
    s, z = 0.3 + 0.1j, 0.02 + 0.08j
    t = table([0], [GROUND], [s])

    def compute(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        i_l = node_injections(t, branch_currents(t, v), 1)
        return 1.0 + z * i_l

    v, iterations = zbus_fixed_point(
        compute, np.array([1.0 + 0.0j]), tol_pu=1e-13, floor_pu=1e-10, max_iter=200
    )
    assert iterations < 200
    assert float(np.abs(compute(v) - v).max()) <= 1e-12
    assert close(v[0], 1.0 - z * np.conj(s / v[0]))


def test_a_diverging_iteration_stops_at_the_first_non_finite_voltage() -> None:
    """NaN steps never settle: bail out at once, do not spin to the cap."""
    calls = 0

    def compute(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        nonlocal calls
        calls += 1
        return np.full(3, 2.0 + 0.0j) if calls == 1 else np.full(3, np.nan + 0.0j)

    with pytest.raises(ValueError, match="non-finite voltages in iteration 2"):
        zbus_fixed_point(
            compute,
            np.ones(3, dtype=np.complex128),
            tol_pu=1e-13,
            floor_pu=1e-8,
            max_iter=500,
        )
    assert calls == 2


def test_a_non_finite_start_is_refused() -> None:
    with pytest.raises(ValueError, match="non-finite initial voltages"):
        zbus_fixed_point(
            lambda v: v,
            np.array([np.nan + 0.0j]),
            tol_pu=1e-13,
            floor_pu=1e-8,
            max_iter=10,
        )


def test_an_iteration_that_never_settles_hits_the_global_cap() -> None:
    def compute(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return v + 1.0  # always finite, never settles, never stalls

    with pytest.raises(ValueError, match="no fixed point in 7 iterations"):
        zbus_fixed_point(
            compute,
            np.zeros(2, dtype=np.complex128),
            tol_pu=1e-13,
            floor_pu=1e-8,
            max_iter=7,
        )


def test_a_step_that_stops_shrinking_below_the_floor_counts_as_settled() -> None:
    """Round-off of the solve: the step no longer shrinks below the floor, so the iteration
    stops instead of spinning to the cap."""

    def compute(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return v + 1e-12

    v, iterations = zbus_fixed_point(
        compute, np.zeros(1, dtype=np.complex128), tol_pu=1e-13, floor_pu=1e-8, max_iter=500
    )
    assert iterations == 2
    assert close(v[0], 2e-12)


def test_the_step_is_measured_per_unit_of_the_base() -> None:
    """A move of 1e-11 V on a 1000 V base is 1e-14 pu: settled at once."""

    def compute(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return v + 1e-11

    _, iterations = zbus_fixed_point(
        compute,
        np.zeros(1, dtype=np.complex128),
        tol_pu=1e-13,
        floor_pu=1e-8,
        max_iter=500,
        base=np.array([1000.0]),
    )
    assert iterations == 1


def test_a_voltage_collapsing_below_the_floor_is_refused() -> None:
    """The posseq guard: a bus voltage collapsing towards 0 would divide the current by it."""

    def compute(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return np.full(2, 1e-9 + 0.0j)

    with pytest.raises(ValueError, match="voltage below 1e-06 pu in iteration 1"):
        zbus_fixed_point(
            compute,
            np.ones(2, dtype=np.complex128),
            tol_pu=1e-13,
            floor_pu=1e-8,
            max_iter=500,
            min_v_pu=1e-6,
        )
