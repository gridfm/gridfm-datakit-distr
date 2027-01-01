"""The sparse constrained Gauss-Newton estimator: its constraint rows against the dense build,
its estimates against exact solutions and a dense least-squares reference, its refusals, its
memory on a 1200-node feeder, and its convergence along a weakly observed phase angle.

Two-wire closed form (see ``test_dsse_observability``): ``{|V_src|, P, Q}`` fixes the state up
to the two roots of the same 1100 W, 220 V and 10 V at the customer; adding the customer's
``|U|`` keeps only the 220 V one; every set without ``Q`` has rank 2 for 3 free variables.
"""

from __future__ import annotations

import itertools
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu

import gridfm_datakit_distr.state_estimation.sparse as sparse_module
from gridfm_datakit_distr.measurements.jacobian import dense_jacobian
from gridfm_datakit_distr.measurements.operators import compile_operators
from gridfm_datakit_distr.measurements.placement import (
    build_measurement_layout,
    enumerate_service_points,
    select_feeder_heads,
)
from gridfm_datakit_distr.measurements.types import (
    ChannelSpec,
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    SensorSpec,
)
from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.state_estimation.constraints import (
    Reference,
    constraint_residual,
    linear_constraints,
)
from gridfm_datakit_distr.state_estimation.sparse import (
    SparseWLSConfig,
    SparseWLSResult,
    solve_wls_sparse,
    sparse_constraint_residual,
    sparse_linear_constraints,
)
from tests.test_dsse_constraints import (
    Z_LINE,
    circuit,
    delta_secondary,
    feeder,
    line,
    load,
    node,
    to_ground,
    unfed_island,
)
from tests.test_dsse_observability import (
    FOUR_WIRE_CHANNELS,
    HEAD_V,
    METER_P,
    METER_Q,
    METER_U,
    NEUTRAL_V,
    V_10,
    V_220,
    V_IDLE,
    four_wire,
    four_wire_point,
)
from tests.test_measurement_operators import channel, layout_of, two_wire

SIGMA_FLOOR = {"V": 0.1, "A": 0.1, "W": 5.0, "var": 5.0}
FOUR_WIRE_FIT = [c for c in FOUR_WIRE_CHANNELS if c.channel_id != "lv/v_n"]
"""Every unit sits phase to neutral at one bus, so the neutral reactor carries no current and
``V(lv.n) = 0``: its magnitude has no derivative at the solution (tested below)."""


def observe(
    model: ElectricalModel,
    channels: Sequence[ChannelSpec],
    v: Sequence[complex] | NDArray[np.complex128],
    *,
    sigma: Sequence[float] | None = None,
    noise_seed: int | None = None,
    layout: MeasurementLayout | None = None,
) -> tuple[MeasurementLayout, ObservationSet]:
    """Exact readings of ``v``; ``sigma`` by default 0.5 % of each reading above a floor; with
    ``noise_seed``, one Gaussian draw of that ``sigma`` added."""
    layout = layout_of(model, list(channels)) if layout is None else layout
    z = compile_operators(model, layout).evaluate(np.asarray(v, dtype=np.complex128))
    floors = [SIGMA_FLOOR[c.unit] for c in layout.channels]
    s = np.maximum(0.005 * np.abs(z), floors) if sigma is None else np.asarray(sigma, float)
    if noise_seed is not None:
        z = z + s * np.random.default_rng(noise_seed).standard_normal(z.size)
    on = np.ones(z.size, dtype=bool)
    return layout, ObservationSet(layout.digest(), layout.channel_ids, z, s, on, on)


def pu_error(model: ElectricalModel, a: NDArray[np.complex128], b: NDArray[np.complex128]) -> float:
    return float((np.abs(a - b) / model.base_v()).max())


def estimate(result: SparseWLSResult) -> NDArray[np.complex128]:
    assert result.status == "ok", (result.status, result.failure_reason)
    assert result.rank_status == "full"
    assert result.v_est is not None
    return result.v_est


def four_wire_truth() -> NDArray[np.complex128]:
    dense = linear_constraints(four_wire(), "source_phase_a")
    return dense.to_complex(dense.project(four_wire_point()))


def least_squares_reference(
    model: ElectricalModel, layout: MeasurementLayout, obs: ObservationSet, start: NDArray[Any]
) -> NDArray[np.complex128]:
    """The dense reference: Levenberg-Marquardt over the orthonormal null-space coordinates of
    :func:`linear_constraints`, analytic Jacobian, tolerances at round-off."""
    dense = linear_constraints(model, layout.reference)
    compiled = compile_operators(model, layout)
    scale = dense.coordinates.v_scale

    def fun(dy: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray((compiled.evaluate(dense.to_complex(dy)) - obs.z) / obs.sigma)

    def jac(dy: NDArray[np.float64]) -> NDArray[np.float64]:
        j, _ = dense_jacobian(compiled, dense.to_complex(dy), v_scale=scale)
        return np.asarray(j @ dense.null_basis / obs.sigma[:, None])

    tol = 1e-15
    fit = least_squares(
        fun, dense.project(start), jac=jac, method="lm", xtol=tol, ftol=tol, gtol=tol
    )
    return dense.to_complex(fit.x)


# ---------------------------------------------------------------- constraints


def shared_neutral() -> ElectricalModel:
    """Two loads on phases a and b share the bus neutral."""
    nodes = [node(0, "s", "a", source=True), node(1, "s", "b", source=True)]
    nodes += [node(2, "ld", "a"), node(3, "ld", "b"), node(4, "ld", "n")]
    z = Z_LINE[np.ix_([0, 1, 3], [0, 1, 3])]
    return circuit(nodes, line("Line.l", [0, 1, GROUND], [2, 3, 4], z),
                   load("Load.a", [2, 4], 1), load("Load.b", [3, 4], 1))  # fmt: skip


CONSTRAINT_CASES: dict[str, Callable[[], ElectricalModel]] = {
    "two_wire": two_wire,
    "shared_neutral": shared_neutral,
    "zero_injection": feeder,
    "grounded_shunt": lambda: feeder(shunts=True),
    "four_wire": four_wire,
}


@pytest.mark.parametrize("reference", ["source_phase_a", "synchronized"])
@pytest.mark.parametrize("name", CONSTRAINT_CASES)
def test_sparse_rows_span_the_dense_constraints(name: str, reference: Reference) -> None:
    model = CONSTRAINT_CASES[name]()
    dense = linear_constraints(model, reference)
    built = sparse_linear_constraints(model, reference)
    c = built.c_eq.toarray()
    # same row space: C annihilates the dense null space, and has the dense rank, row by row
    assert np.abs(c @ dense.null_basis).max() < 1e-12
    assert np.linalg.matrix_rank(c) == c.shape[0] == dense.a_eq.shape[0]
    assert built.n_free_vars == dense.n_free_vars == 2 * model.n_nodes - c.shape[0]
    np.testing.assert_allclose(np.linalg.norm(c, axis=1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(built.left.toarray(), dense.left_null_b, atol=1e-15)
    assert built.ref_node_idx == dense.ref_node_idx
    assert built.n_zero_injection_nodes == dense.n_zero_injection_nodes
    assert built.n_physical_complex_eqs == dense.n_physical_complex_eqs

    rng = np.random.default_rng(3)
    feasible = dense.to_complex(dense.project([1, 1j] @ rng.normal(size=(2, model.n_nodes))))
    for v in (feasible, 230.0 * np.exp(1j * rng.uniform(-3, 3, model.n_nodes))):
        ours, theirs = sparse_constraint_residual(built, v), constraint_residual(dense, v)
        for field in ("max_current_residual_a", "relative_residual"):
            assert getattr(ours, field) == pytest.approx(
                getattr(theirs, field), rel=1e-12, abs=1e-9
            )


def test_the_build_allocates_no_dense_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("dense allocation")

    for cls in (sp.csr_matrix, sp.csc_matrix, sp.coo_matrix, sp.lil_matrix):
        monkeypatch.setattr(cls, "toarray", refuse)
        monkeypatch.setattr(cls, "todense", refuse)
    monkeypatch.setattr(np.linalg, "svd", refuse)
    built = sparse_linear_constraints(four_wire(), "source_phase_a")
    assert sp.issparse(built.c_eq)


# ---------------------------------------------------------------- two-wire closed form


def test_two_channels_are_rank_deficient_before_any_iteration() -> None:
    layout, obs = observe(two_wire(), [HEAD_V, METER_P], V_220, sigma=[1.0, 1.0])
    result = solve_wls_sparse(two_wire(), layout, obs)
    assert (result.status, result.rank_status, result.iterations) == ("rank_deficient",
                                                                      "deficient", 0)  # fmt: skip
    assert result.v_est is None
    assert (result.n_present, result.n_free_vars) == (2, 3)


@pytest.mark.parametrize(
    ("start", "root"),
    [(None, V_220), ([230.0, 125.0 + 3.0j, 104.0 - 2.0j], V_10)],
    ids=["flat_to_220V", "near_10V_to_10V"],
)
def test_three_channels_reach_the_root_of_their_basin(
    start: list[complex] | None, root: list[float]
) -> None:
    layout, obs = observe(two_wire(), [HEAD_V, METER_P, METER_Q], V_220, sigma=[1.0, 1.0, 1.0])
    initial = None if start is None else np.asarray(start, dtype=np.complex128)
    v = estimate(solve_wls_sparse(two_wire(), layout, obs, initial_v=initial))
    np.testing.assert_allclose(v, root, rtol=0, atol=1e-6)


@pytest.mark.parametrize("start", [None, V_10], ids=["flat", "10V"])
def test_the_customer_voltage_selects_the_220V_root(start: list[float] | None) -> None:
    channels = [HEAD_V, METER_P, METER_Q, METER_U]
    layout, obs = observe(two_wire(), channels, V_220, sigma=[0.5, 50.0, 50.0, 0.5])
    initial = None if start is None else np.asarray(start, dtype=np.complex128)
    v = estimate(solve_wls_sparse(two_wire(), layout, obs, initial_v=initial))
    np.testing.assert_allclose(v, V_220, rtol=0, atol=1e-6)


# ---------------------------------------------------------------- four-wire vs dense reference


def test_noiseless_four_wire_recovers_the_truth() -> None:
    model, truth = four_wire(), four_wire_truth()
    layout, obs = observe(model, FOUR_WIRE_FIT, truth)
    v = estimate(solve_wls_sparse(model, layout, obs))
    assert pu_error(model, v, truth) < 1e-8
    reference = least_squares_reference(model, layout, obs, truth)
    assert pu_error(model, v, reference) < 1e-8


@pytest.mark.parametrize("seed", [11, 12])
def test_noisy_four_wire_matches_dense_least_squares(seed: int) -> None:
    model, truth = four_wire(), four_wire_truth()
    layout, obs = observe(model, FOUR_WIRE_FIT, truth, noise_seed=seed)
    result = solve_wls_sparse(model, layout, obs)
    v = estimate(result)
    reference = least_squares_reference(model, layout, obs, truth)
    assert pu_error(model, v, reference) < 1e-8
    assert result.max_constraint_residual_a < 1e-6
    assert pu_error(model, v, truth) > 1e-4  # the noise moved it: not a trivial agreement


def test_measurement_data_and_model_give_the_same_estimate() -> None:
    model, truth = four_wire(), four_wire_truth()
    layout, obs = observe(model, FOUR_WIRE_FIT, truth, noise_seed=11)
    from_model = estimate(solve_wls_sparse(model, layout, obs))
    data = NetworkMeasurementData.from_model(model)
    from_data = estimate(solve_wls_sparse(data, layout, obs))
    assert pu_error(model, from_model, from_data) < 1e-12


# ---------------------------------------------------------------- refusals


def test_a_singular_kkt_is_refused_not_damped_into_an_estimate() -> None:
    """Without ``Q`` the rank is 2 for 3 free variables though the count passes: the undamped
    KKT matrix is singular wherever the iteration ends, and no damped solve stands in."""
    channels = [HEAD_V, METER_P, METER_U]
    layout, obs = observe(two_wire(), channels, V_220, sigma=[1.0, 1.0, 1.0])
    result = solve_wls_sparse(two_wire(), layout, obs)
    assert (result.status, result.rank_status) == ("rank_deficient", "deficient")
    assert result.v_est is None
    assert result.min_pivot_ratio < SparseWLSConfig().pivot_tol


def test_a_failed_factorization_is_rank_deficient(monkeypatch: pytest.MonkeyPatch) -> None:
    def singular(*_: object, **__: object) -> None:
        raise RuntimeError("Factor is exactly singular")

    monkeypatch.setattr(sparse_module, "splu", singular)
    model, truth = four_wire(), four_wire_truth()
    layout, obs = observe(model, FOUR_WIRE_FIT, truth)
    result = solve_wls_sparse(model, layout, obs)
    assert (result.status, result.rank_status, result.min_pivot_ratio) == (
        "rank_deficient",
        "deficient",
        0.0,
    )
    assert result.v_est is None


def test_a_borderline_pivot_ratio_is_inconclusive_never_ok() -> None:
    model, truth = four_wire(), four_wire_truth()
    layout, obs = observe(model, FOUR_WIRE_FIT, truth, noise_seed=11)
    ratio = solve_wls_sparse(model, layout, obs).min_pivot_ratio
    assert 1e-10 < ratio < 1e-2

    unknown = solve_wls_sparse(model, layout, obs, config=SparseWLSConfig(ill_cond_tol=10 * ratio))
    assert (unknown.status, unknown.rank_status, unknown.v_est) == ("ill_conditioned",
                                                                    "unknown", None)  # fmt: skip
    strict = SparseWLSConfig(pivot_tol=10 * ratio, ill_cond_tol=10 * ratio)
    deficient = solve_wls_sparse(model, layout, obs, config=strict)
    assert (deficient.status, deficient.rank_status, deficient.v_est) == (
        "rank_deficient",
        "deficient",
        None,
    )


@pytest.mark.parametrize("name", ["two_wire", "four_wire"])
def test_a_magnitude_at_zero_volts_has_no_derivative(name: str) -> None:
    if name == "two_wire":  # no current: the customer neutral sits at the grounded 0 V
        model, channels, truth = two_wire(), [HEAD_V, METER_P, METER_Q, NEUTRAL_V], V_IDLE
    else:
        model, channels, truth = four_wire(), FOUR_WIRE_CHANNELS, four_wire_truth().copy()
        truth[6] = 0.0 + 0.0j  # exact physical voltage of the zero-current neutral node
    layout, obs = observe(model, channels, truth)
    result = solve_wls_sparse(model, layout, obs)
    assert (result.status, result.rank_status, result.v_est) == ("rank_deficient", "unknown", None)
    assert result.failure_reason is not None
    assert "undefined" in result.failure_reason


def test_the_iteration_cap_ends_unconverged() -> None:
    model, truth = four_wire(), four_wire_truth()
    layout, obs = observe(model, FOUR_WIRE_FIT, truth, noise_seed=11)
    result = solve_wls_sparse(model, layout, obs, config=SparseWLSConfig(max_iter=1))
    assert (result.status, result.iterations, result.v_est) == ("not_converged", 1, None)


def test_a_start_that_overflows_is_invalid() -> None:
    layout, obs = observe(two_wire(), [HEAD_V, METER_P, METER_Q], V_220, sigma=[1.0, 1.0, 1.0])
    start = np.full(3, 1e300, dtype=np.complex128)
    result = solve_wls_sparse(two_wire(), layout, obs, initial_v=start)
    assert (result.status, result.v_est) == ("invalid_result", None)


VRE = channel("meter/vre", "v_re", node_p=1, node_q=GROUND)


def test_a_mirrored_solution_is_flipped_only_when_no_channel_reads_the_sign() -> None:
    model = two_wire()
    mirrored = -np.asarray(V_220, dtype=np.complex128)
    layout, obs = observe(model, [HEAD_V, METER_P, METER_Q], V_220, sigma=[1.0, 1.0, 1.0])
    v = estimate(solve_wls_sparse(model, layout, obs, initial_v=mirrored))
    np.testing.assert_allclose(v, V_220, rtol=0, atol=1e-6)

    channels = [HEAD_V, METER_P, METER_Q, VRE]
    layout, obs = observe(model, channels, mirrored, sigma=[1.0, 1.0, 1.0, 1.0])
    result = solve_wls_sparse(model, layout, obs, initial_v=mirrored)
    assert (result.status, result.v_est) == ("invalid_result", None)
    assert result.failure_reason is not None
    assert "sign" in result.failure_reason


@pytest.mark.parametrize(
    ("model", "status"),
    [(unfed_island(), "unsupported"), (delta_secondary(), "unsupported"),
     (two_wire(), "ambiguous_reference")],
    ids=["unfed_island", "delta_secondary", "no_phase_b_source"],
)  # fmt: skip
def test_unsupported_networks_and_references_are_refused(
    model: ElectricalModel, status: str
) -> None:
    head = channel("head/v", "v_mag", node_p=0, node_q=GROUND)
    layout = layout_of(model, [head])
    on = np.ones(1, dtype=bool)
    obs = ObservationSet(layout.digest(), layout.channel_ids, np.ones(1), np.ones(1), on, on)
    reference = "source_phase_b" if status == "ambiguous_reference" else "source_phase_a"
    result = solve_wls_sparse(model, layout, obs, reference=reference)
    assert (result.status, result.rank_status, result.v_est) == (status, "unknown", None)


@pytest.mark.parametrize("reference", ["", "unsynchronized"])
def test_a_lost_angle_reference_is_ambiguous(reference: str) -> None:
    """As in the dense estimator: a lost synchronized reference is a status, not an error."""
    layout, obs = observe(two_wire(), [HEAD_V, METER_P, METER_Q], V_220, sigma=[1.0, 1.0, 1.0])
    result = solve_wls_sparse(two_wire(), layout, obs, reference=reference)
    assert (result.status, result.rank_status, result.v_est) == (
        "ambiguous_reference", "unknown", None,
    )  # fmt: skip
    assert result.failure_reason


def test_no_present_channel() -> None:
    layout, obs = observe(two_wire(), [HEAD_V, METER_P, METER_Q], V_220, sigma=[1.0, 1.0, 1.0])
    off = np.zeros(3, dtype=bool)
    obs = ObservationSet(layout.digest(), layout.channel_ids, np.zeros(3), obs.sigma, off, off)
    result = solve_wls_sparse(two_wire(), layout, obs)
    assert (result.status, result.v_est, result.n_present) == ("no_measurements", None, 0)


def test_inputs_that_do_not_fit_together_raise() -> None:
    layout, obs = observe(two_wire(), [HEAD_V, METER_P, METER_Q], V_220, sigma=[1.0, 1.0, 1.0])
    other, _ = observe(two_wire(), [HEAD_V, METER_P], V_220, sigma=[1.0, 1.0])
    with pytest.raises(ValueError, match="other channels than the layout"):
        solve_wls_sparse(two_wire(), other, obs)
    with pytest.raises(ValueError, match="unknown reference"):
        solve_wls_sparse(two_wire(), layout, obs, reference="phase_x")
    with pytest.raises(ValueError, match="finite"):
        solve_wls_sparse(two_wire(), layout, obs, initial_v=np.full(3, np.nan, np.complex128))


@pytest.mark.parametrize(
    "changes",
    [{"max_iter": 0}, {"step_tol": 0.0}, {"ftol": 0.0}, {"pivot_tol": np.nan},
     {"damping_init": -1.0}, {"pivot_tol": 1e-8, "ill_cond_tol": 1e-10}, {"loss": "cauchy"}],
)  # fmt: skip
def test_config_validation(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must"):
        SparseWLSConfig(**changes)


# ---------------------------------------------------------------- robust loss


@pytest.mark.parametrize("outlier", ["lv/v_mag", "load_a/v_mag", "mv/v_im"])
def test_huber_resists_a_20_sigma_outlier(outlier: str) -> None:
    model, truth = four_wire(), four_wire_truth()
    layout, clean = observe(model, FOUR_WIRE_FIT, truth, noise_seed=11)
    z = np.array(clean.z)
    k = layout.channel_ids.index(outlier)
    z[k] += 20.0 * clean.sigma[k]
    obs = ObservationSet(layout.digest(), layout.channel_ids, z, clean.sigma,
                         clean.present, clean.sensor_online)  # fmt: skip
    linear = pu_error(model, estimate(solve_wls_sparse(model, layout, obs)), truth)
    huber_cfg = SparseWLSConfig(loss="huber")
    huber = pu_error(model, estimate(solve_wls_sparse(model, layout, obs, config=huber_cfg)), truth)
    baseline = pu_error(model, estimate(solve_wls_sparse(model, layout, clean)), truth)
    assert huber < 0.3 * linear
    assert huber < 1.5 * baseline


# ---------------------------------------------------------------- scale


def radial_feeder(n_buses: int = 300) -> tuple[ElectricalModel, NDArray[np.complex128]]:
    """A binary-tree four-wire feeder of ``n_buses`` buses (``4 n_buses + 3`` nodes): houses on
    every phase of every other bus, the neutral grounded every tenth bus; the power flow of
    constant house currents behind a 0.01 + 0.05j ohm source, reference phase at angle 0."""
    rng = np.random.default_rng(0)
    nodes = [node(k, "src", c, source=True) for k, c in enumerate("abc")]
    nodes += [node(3 + 4 * b + k, f"b{b}", c) for b in range(n_buses) for k, c in enumerate("abcn")]

    def at(b: int) -> list[int]:
        return [3 + 4 * b + k for k in range(4)]

    elements = [line("Line.l0", [0, 1, 2, GROUND], at(0), 0.02 * Z_LINE)]
    elements += [line(f"Line.l{b}", at((b - 1) // 2), at(b), 0.02 * Z_LINE)
                 for b in range(1, n_buses)]  # fmt: skip
    elements += [load(f"Load.h{b}{ph}", [at(b)[k], at(b)[3]], 1)
                 for b in range(0, n_buses, 2) for k, ph in enumerate("abc")]  # fmt: skip
    elements += [to_ground(f"Reactor.g{b}", at(b)[3], complex(0.1), "reactor")
                 for b in range(0, n_buses, 10)]  # fmt: skip
    model = circuit(nodes, *elements)
    y = sp.lil_matrix(model.ybus())
    injection = np.zeros(model.n_nodes, dtype=np.complex128)
    z_source = 0.01 + 0.05j
    for k, angle in enumerate((0.0, -120.0, 120.0)):
        y[k, k] += 1.0 / z_source
        injection[k] += 230.0 * np.exp(1j * np.deg2rad(angle)) / z_source
    for e in model.elements:
        if e.element_class == "load":
            ((p, q),) = unit_branches(model, e)
            angle = {"a": 0.0, "b": -120.0, "c": 120.0}[model.nodes[p].conductor]
            i = rng.uniform(2, 8) * np.exp(1j * np.deg2rad(angle - rng.uniform(5, 35)))
            injection[p] -= i
            injection[q] += i
    v = splu(sp.csc_matrix(y)).solve(injection)
    return model, np.asarray(v * abs(v[0]) / v[0])


def placed_layout(model: ElectricalModel) -> MeasurementLayout:
    heads, _ = select_feeder_heads(model)
    services, _ = enumerate_service_points(model)
    return build_measurement_layout(model, heads=heads, services=services)


def traced(
    request: pytest.FixtureRequest, run: Callable[[], SparseWLSResult]
) -> tuple[SparseWLSResult, float]:
    """The result and the peak traced Python memory (bytes) of ``run``, both recorded in the
    test's user properties (``record_property`` would warn under the xunit2 junit family)."""
    tracemalloc.start()
    try:
        result = run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    for key in ("assembly_time_s", "solve_time_s", "wall_time_s", "iterations"):
        request.node.user_properties.append((key, getattr(result, key)))
    request.node.user_properties.append(("peak_mb", peak / 2**20))
    return result, float(peak)


def test_a_1200_node_feeder_in_sparse_memory(request: pytest.FixtureRequest) -> None:
    model, truth = radial_feeder()
    assert model.n_nodes == 1203
    layout, obs = observe(model, [], truth, layout=placed_layout(model))
    result, peak = traced(request, lambda: solve_wls_sparse(model, layout, obs))
    v = estimate(result)
    assert pu_error(model, v, truth) < 1e-6
    one_dense_kkt_block = (2 * model.n_nodes) ** 2 * 8  # bytes of one (2n, 2n) float64 array
    assert peak < min(100e6, one_dense_kkt_block)


def with_unit_pmus(model: ElectricalModel, layout: MeasurementLayout) -> MeasurementLayout:
    """The layout plus a synchronized ``v_re``/``v_im`` pair at every node of a unit no service
    meter reads (the phase-to-phase and multiphase devices service placement excludes)."""
    metered = {(c.node_p, c.node_q) for c in layout.channels if c.kind == "p_service"}
    nodes = sorted({k for e in model.elements if e.enabled and e.element_class in UNIT_CLASSES
                    for p, q in unit_branches(model, e) or () if (p, q) not in metered
                    for k in (p, q) if k >= 0})  # fmt: skip
    sensors, channels = [], []
    for k in nodes:
        sid = f"pmu:{k}"
        pair = tuple(
            ChannelSpec(f"{sid}/{kind}", sid, kind, "V", reference="source_phase_a",
                        node_p=k, node_q=GROUND)
            for kind in ("v_re", "v_im")
        )  # fmt: skip
        channels += pair
        sensors.append(SensorSpec(sid, "pmu", sid, tuple(c.channel_id for c in pair),
                                  clock_reference="source_phase_a"))  # fmt: skip
    return replace(layout, sensors=layout.sensors + tuple(sensors),
                   channels=layout.channels + tuple(channels))  # fmt: skip


def catalog_feeder(
    network_master: Callable[[str], Path], network_id: str
) -> tuple[ElectricalModel, NDArray[np.complex128]]:
    """A catalog network and its power-flow state, source phase ``a`` at angle 0; skips the
    test without the cache."""
    from gridfm_datakit_distr.networks.catalog import load_catalog
    from gridfm_datakit_distr.networks.prepare import load_network

    network_master(network_id)
    loaded = load_network(load_catalog().network(network_id))
    ctx, model = loaded.ctx, loaded.model
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    (ref,) = [n.idx for n in model.nodes if n.is_source and n.conductor == "a"]
    return model, np.asarray(v * abs(v[ref]) / v[ref], dtype=np.complex128)


@pytest.mark.network_data
@pytest.mark.parametrize(("network_id", "n_nodes"), [("ieee13", 41), ("csiro_enwl/n02_f5", 1236)])
def test_catalog_feeders_are_recovered(
    network_master: Callable[[str], Path],
    request: pytest.FixtureRequest,
    network_id: str,
    n_nodes: int,
) -> None:
    model, truth = catalog_feeder(network_master, network_id)
    assert model.n_nodes == n_nodes
    layout = with_unit_pmus(model, placed_layout(model))
    _, exact = observe(model, [], truth, layout=layout)
    # a magnitude of exactly 0 (an idle conductor) has no derivative: such a reading is withheld
    present = np.array([not (c.kind in ("v_mag", "i_mag") and abs(z) < 1e-6)
                        for c, z in zip(layout.channels, exact.z, strict=True)])  # fmt: skip
    obs = ObservationSet(layout.digest(), layout.channel_ids, np.where(present, exact.z, 0.0),
                         exact.sigma, present, present)  # fmt: skip
    result, _ = traced(request, lambda: solve_wls_sparse(model, layout, obs))
    assert pu_error(model, estimate(result), truth) < 1e-6


# ---------------------------------------------------------------- weakly observed angles


def test_damping_crosses_the_valley_where_gauss_newton_crawls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without phasors, the angles of phases b and c are read only through the coupling of the
    conductors: a long, curved, nearly flat valley. With this noise its floor lies 60 degrees
    from the truth, where the dense reference started at the truth ends too. The residual
    curvature dominates the Gauss-Newton model along it: the undamped step overshoots 30 to 1000
    times, and Gauss-Newton with a line search crawls, still far above the optimum after the
    default 100 iterations. The damped iteration reaches the dense optimum within the default 100,
    and never climbs once feasible."""
    model, truth = radial_feeder(12)
    layout, obs = observe(model, [], truth, layout=placed_layout(model), noise_seed=6)
    reference = least_squares_reference(model, layout, obs, truth)
    feasible: list[float] = []
    check = sparse_module._check

    def spy(p: Any, point: Any) -> Any:
        if sparse_module._feasible(point):
            feasible.append(point.rho)
        return check(p, point)

    monkeypatch.setattr(sparse_module, "_check", spy)
    damped = solve_wls_sparse(model, layout, obs)
    assert pu_error(model, estimate(damped), reference) < 1e-3
    slack = sparse_module.ROUNDOFF_SLACK
    assert all(b <= a + slack * max(1.0, a) for a, b in itertools.pairwise(feasible))

    monkeypatch.setattr(sparse_module, "_adapt", lambda damping, growth, gain: (0.0, growth))
    undamped = solve_wls_sparse(model, layout, obs, config=SparseWLSConfig(max_iter=100))
    assert undamped.status == "not_converged"
    assert undamped.objective > 2 * damped.objective
    assert damped.iterations < undamped.iterations


@pytest.mark.slow
@pytest.mark.network_data
@pytest.mark.parametrize(("pseudo", "seed"), [(False, 3), (True, 4)], ids=["metered", "pseudo"])
def test_a_noisy_catalog_feeder_converges(
    network_master: Callable[[str], Path], request: pytest.FixtureRequest, pseudo: bool, seed: int
) -> None:
    """csiro_enwl/n02_f5 without phasors, every reading noisy (0.5 % meters): every service
    metered, or 70 % of them read only as pseudo-measurements (power to 30 %, at least 50 W or
    var, and no voltage), as a 30 % share with priors. Undamped after its first step, the
    estimator crawled along the angle valley and stopped unconverged at its former cap of 50
    iterations on both."""
    model, truth = catalog_feeder(network_master, "csiro_enwl/n02_f5")
    layout = placed_layout(model)
    _, exact = observe(model, [], truth, layout=layout)
    rng = np.random.default_rng(seed)
    sigma, present = np.array(exact.sigma), np.ones(len(layout.channels), dtype=bool)
    if pseudo:
        sensors = sorted({c.sensor_id for c in layout.channels if c.kind == "p_service"})
        prior = set(rng.permutation(sensors)[: int(0.7 * len(sensors))])
        for k, c in enumerate(layout.channels):
            if c.sensor_id in prior and c.kind in ("p_service", "q_service"):
                sigma[k] = max(0.3 * abs(exact.z[k]), 50.0)
            present[k] = not (c.sensor_id in prior and c.kind == "v_mag")
    z = np.where(present, exact.z + sigma * rng.standard_normal(sigma.size), 0.0)
    obs = ObservationSet(layout.digest(), layout.channel_ids, z, sigma, present, present)
    result, _ = traced(request, lambda: solve_wls_sparse(model, layout, obs))
    error = np.abs(np.abs(estimate(result)) - np.abs(truth)) / model.base_v()
    assert float(error.mean()) < 5e-3
    assert result.iterations <= 60
