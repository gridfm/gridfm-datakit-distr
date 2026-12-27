"""The dense constrained AC WLS estimator: closed-form roots of a two-wire circuit, the exact
linear least-squares solution of a phasor-only problem, round trips on a four-wire feeder, every
failure status, the estimator-safe network input, and observability restored by priors.

Two-wire closed form. With ``V_0 = r`` (the reference) and ``V_1 = a`` (``b = 0``), the
constraint gives ``V_2 = r - a``, the customer sees ``U = 2 a - r`` and draws ``I = r - a``. At
``r = 230 V`` a draw of 1100 W has two roots: ``U = 220 V``, ``V = [230, 225, 5]``, and
``U = 10 V``, ``V = [230, 120, 110]``, either side of the nose ``a = 3 r / 4``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.corruptions import CovarianceBlock, WhiteningTransform
from gridfm_datakit_distr.measurements.jacobian import sparse_jacobian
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
)
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.pairs import pair_nominal_v, pair_voltages, phase_neutral_pairs
from gridfm_datakit_distr.state_estimation.constraints import (
    LinearConstraints,
    linear_constraints,
    model_from_measurement_data,
)
from gridfm_datakit_distr.state_estimation.observability import reduced_weighted_jacobian
from gridfm_datakit_distr.state_estimation.priors import (
    augment_with_priors,
    fit_service_priors_from_samples,
)
from gridfm_datakit_distr.state_estimation.sparse import solve_wls_sparse
from gridfm_datakit_distr.state_estimation.wls import (
    WLSConfig,
    WLSResult,
    solve_wls_dense,
)
from tests.test_dsse_constraints import (
    STIFF_NODE,
    SWITCH_S,
    delta_secondary,
    stiff_switch,
    unfed_island,
)
from tests.test_dsse_observability import HEAD_V, METER_P, METER_Q, METER_U, V_10, V_220
from tests.test_dsse_sparse import placed_layout, with_unit_pmus
from tests.test_measurement_operators import channel, layout_of, two_wire
from tests.test_measurement_placement import four_wire_feeder, solve

SIGMA = {"V": 0.5, "A": 0.5, "W": 30.0, "var": 30.0}
"""Standard deviation of a reading by unit. Power over voltage above ~20 matters on the
two-wire circuit: with tighter powers the 8 V start stalls in a local minimum of the
four-channel fit."""
LOW_START = [230.0, 119.0, 111.0]
"""A feasible start below the nose: 8 V at the customer, nearer the 10 V root."""
HEAD_V_RE = channel("head/v_re", "v_re", node_p=0, node_q=GROUND)


def observe(
    model: ElectricalModel,
    layout: MeasurementLayout,
    v: Sequence[complex] | NDArray[np.complex128],
    *,
    keep: NDArray[np.bool_] | None = None,
    rng: np.random.Generator | None = None,
) -> ObservationSet:
    """The readings of ``layout`` at ``v`` (V), with Gaussian noise of :data:`SIGMA` when
    ``rng`` is given; only the channels of ``keep`` present."""
    sigma = np.array([SIGMA[c.unit] for c in layout.channels])
    z = compile_operators(model, layout).evaluate(np.asarray(v, dtype=np.complex128))
    if rng is not None:
        z = z + sigma * rng.standard_normal(z.size)
    present = np.ones(z.size, dtype=np.bool_) if keep is None else keep
    zeroed = np.where(present, z, 0.0)
    return ObservationSet(layout.digest(), layout.channel_ids, zeroed, sigma, present, present)


def two_wire_case(
    channels: list[ChannelSpec], truth: Sequence[complex] = V_220
) -> tuple[ElectricalModel, MeasurementLayout, ObservationSet]:
    model = two_wire()
    layout = layout_of(model, channels)
    return model, layout, observe(model, layout, truth)


def assert_voltages(
    result: WLSResult, expected: Sequence[complex] | NDArray[np.complex128], atol: float
) -> None:
    assert result.status == "ok", result.failure_reason
    assert result.v_est is not None
    np.testing.assert_allclose(result.v_est, np.asarray(expected, complex), rtol=0, atol=atol)


# ---------------------------------------------------------------- two-wire roots


def test_two_channels_cannot_fix_three_free_variables() -> None:
    model, layout, obs = two_wire_case([HEAD_V, METER_P])
    result = solve_wls_dense(model, layout, obs)
    assert result.status == "rank_deficient"
    assert result.v_est is None
    assert result.observability_start is not None
    assert result.observability_start.rank == 2
    assert result.observability_start.evaluation_point == "flat_start"
    assert result.observability_solution is None
    assert (result.nfev, result.njev, result.iterations) == (0, 0, 0)
    assert math.isnan(result.objective)


@pytest.mark.parametrize(
    ("start", "root"), [(None, V_220), (LOW_START, V_10)], ids=["nominal", "8V_start"]
)
def test_three_channels_converge_to_the_root_on_the_start_side(
    start: list[float] | None, root: list[float]
) -> None:
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q])
    initial = None if start is None else np.asarray(start, dtype=np.complex128)
    result = solve_wls_dense(model, layout, obs, initial_v=initial)
    assert_voltages(result, root, atol=1e-6)
    assert result.v_est is not None
    customer = abs(result.v_est[1] - result.v_est[2])
    assert customer == pytest.approx(root[1] - root[2], abs=1e-6)  # 220 V or 10 V
    assert result.weighted_residual_norm < 1e-8
    assert result.max_constraint_residual_a < 1e-10
    assert result.iterations >= 1
    assert result.observability_solution is not None
    assert result.observability_solution.rank == 3


@pytest.mark.parametrize("start", [None, LOW_START], ids=["nominal", "8V_start"])
def test_the_customer_voltage_picks_the_220V_root_from_either_start(
    start: list[float] | None,
) -> None:
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q, METER_U])
    initial = None if start is None else np.asarray(start, dtype=np.complex128)
    result = solve_wls_dense(model, layout, obs, initial_v=initial)
    assert_voltages(result, V_220, atol=1e-6)
    assert result.weighted_residual_norm < 1e-8


# ---------------------------------------------------------------- four-wire feeder


def feeder_layout(
    model: ElectricalModel,
    synchronized: bool = False,
    reference: str | None = None,
    **channels: tuple[str, ...],
) -> MeasurementLayout:
    heads, _ = select_feeder_heads(model)
    services, _ = enumerate_service_points(model)
    if reference is None:
        reference = "synchronized" if synchronized else "source_phase_a"
    return build_measurement_layout(
        model,
        heads=heads,
        services=services,
        reference=reference,
        synchronized=synchronized,
        **channels,  # type: ignore[arg-type]
    )


def test_a_phasor_only_estimate_is_the_linear_least_squares_solution() -> None:
    """Phasor readings are linear in ``V``, so the fit is ``lstsq(J, (z - h(x0)) / sigma)``
    in ``dy`` exactly, whatever the noise."""
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(
        model, synchronized=True, head_channels=("v_mag", "i_mag"), service_channels=("v_mag",)
    )
    assert {c.kind for c in layout.channels} == {"v_re", "v_im", "i_re", "i_im"}
    obs = observe(model, layout, truth, rng=np.random.default_rng(3))
    result = solve_wls_dense(model, layout, obs)
    constraints = linear_constraints(model, "synchronized")
    compiled = compile_operators(model, layout)
    v0 = constraints.to_complex(np.zeros(constraints.n_free_vars))
    jac, _ = reduced_weighted_jacobian(compiled, constraints, obs, v0, layout=layout)
    rhs = (obs.z - compiled.evaluate(v0)) / obs.sigma
    dy = np.linalg.lstsq(jac, rhs, rcond=None)[0].astype(np.float64)
    assert_voltages(result, constraints.to_complex(dy), atol=1e-10)
    assert result.weighted_residual_norm > 1.0  # the noise is in the fit


@pytest.mark.parametrize("reference", ["source_phase_a", "source_phase_b", "source_phase_c"])
def test_phasors_against_a_source_phase_fit_in_its_frame(reference: str) -> None:
    """Phasors read against a source phase put that phase on the positive real axis: noiseless
    readings of the truth turned into that frame are fitted exactly, the estimate in it."""
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(model, synchronized=True, reference=reference)
    ref = linear_constraints(model, reference).ref_node_idx  # type: ignore[arg-type]
    assert ref is not None
    framed = truth * np.exp(-1j * np.angle(truth[ref]))
    assert abs(np.angle(truth[ref], deg=True)) > 100 or reference == "source_phase_a"
    result = solve_wls_dense(model, layout, observe(model, layout, framed))
    assert result.weighted_residual_norm < 1e-8
    assert_voltages(result, framed, atol=1e-6 * float(model.base_v().max()))


def test_a_noiseless_four_wire_round_trip_recovers_every_conductor() -> None:
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(model)
    result = solve_wls_dense(model, layout, observe(model, layout, truth))
    assert result.status == "ok", result.failure_reason
    assert result.v_est is not None
    error_pu = np.abs(result.v_est - truth) / model.base_v()
    assert error_pu.max() < 1e-6  # phases and neutrals alike
    neutrals = [n.idx for n in model.nodes if n.conductor == "n"]
    assert np.abs(truth[neutrals]).min() > 0.1  # the neutrals are off 0 V and recovered
    assert result.max_constraint_residual_a < 1e-10
    assert result.weighted_residual_norm < 1e-8
    assert result.v_est.flags.writeable is False


def test_a_noisy_four_wire_estimate_beats_the_flat_start() -> None:
    """Phase-to-neutral magnitudes, the scored quantity, against the truth. Magnitudes and
    powers fix the source's phase b and c angles only through the feeder's mutual coupling and
    shared neutral (condition number ~1e5): at this noise they wander by tens of degrees, so the
    complex voltages are not compared. The fit is still the least-squares optimum: below the
    objective of the truth itself."""
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(model)
    obs = observe(model, layout, truth, rng=np.random.default_rng(11))
    result = solve_wls_dense(model, layout, obs)
    assert result.status == "ok", result.failure_reason
    assert result.v_est is not None
    constraints = linear_constraints(model, "source_phase_a")
    flat = constraints.to_complex(np.zeros(constraints.n_free_vars))
    pairs = phase_neutral_pairs(model)
    nominal = pair_nominal_v(model, pairs)

    def magnitude_error(v: NDArray[np.complex128]) -> float:
        u, u_true = (np.abs(pair_voltages(x, pairs)) for x in (v, truth))
        return float((np.abs(u - u_true) / nominal).max())

    assert magnitude_error(result.v_est) < 0.25 * magnitude_error(flat)
    at_truth = observe(model, layout, truth)  # noiseless readings: z - h(truth) is the noise
    noise = (obs.z - at_truth.z) / obs.sigma
    assert result.objective <= 0.5 * float(noise @ noise)
    assert result.objective == pytest.approx(0.5 * result.weighted_residual_norm**2)
    assert result.max_constraint_residual_a < 1e-10
    assert result.weighted_residuals is not None
    assert result.weighted_residuals.shape == (len(layout.channels),)


def test_a_robust_loss_discounts_a_gross_error() -> None:
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(model)
    clean = observe(model, layout, truth)
    bad = layout.channel_ids.index("service_meter@svc:b1.1->b1.4/p_service")
    z = clean.z.copy()
    z[bad] += 50 * clean.sigma[bad]
    obs = dataclasses.replace(clean, z=z)
    errors = {}
    for loss in ("linear", "huber", "soft_l1"):
        result = solve_wls_dense(model, layout, obs, config=WLSConfig(loss=loss))
        assert result.status == "ok", result.failure_reason
        assert result.v_est is not None
        errors[loss] = np.abs(result.v_est - truth).max()
    assert errors["huber"] < 0.5 * errors["linear"]
    assert errors["soft_l1"] < 0.5 * errors["linear"]


# ---------------------------------------------------------------- statuses


def test_no_present_channel() -> None:
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q])
    absent = np.zeros(3, dtype=np.bool_)
    empty = dataclasses.replace(obs, z=np.zeros(3), present=absent, sensor_online=absent)
    result = solve_wls_dense(model, layout, empty)
    assert result.status == "no_measurements"
    assert result.v_est is None
    assert result.observability_start is None


def test_an_iteration_limit_is_not_convergence() -> None:
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q])
    result = solve_wls_dense(model, layout, obs, config=WLSConfig(max_nfev=1))
    assert result.status == "not_converged"
    assert result.v_est is None
    assert result.nfev == 1
    assert result.objective > 1.0  # still at the flat start, drawing nothing
    assert result.observability_solution is not None
    assert result.observability_solution.rank == 3


@pytest.mark.parametrize("model", [unfed_island(), delta_secondary()], ids=["island", "conv"])
def test_an_unsupported_topology(model: ElectricalModel) -> None:
    layout = layout_of(model, [channel("head/v", "v_mag", node_p=0, node_q=GROUND)])
    result = solve_wls_dense(model, layout, observe(model, layout, [230.0] * model.n_nodes))
    assert result.status == "unsupported"
    assert result.v_est is None
    assert result.failure_reason


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"config": WLSConfig(max_dense_nodes=2)}, "size_limit"),
        ({"reference": "source_phase_b"}, "ambiguous_reference"),
        ({"config": WLSConfig(cond_threshold=1.0)}, "ill_conditioned"),
    ],
)
def test_failure_statuses(kwargs: dict[str, object], status: str) -> None:
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q])
    result = solve_wls_dense(model, layout, obs, **kwargs)  # type: ignore[arg-type]
    assert result.status == status
    assert result.v_est is None
    assert result.failure_reason


def test_a_solution_turned_round_is_turned_back() -> None:
    """From ``-V`` magnitudes and powers read the same: the fit lands on ``-V`` and is turned
    back onto the positive real axis."""
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q, METER_U])
    start = -np.asarray(V_220, dtype=np.complex128)
    result = solve_wls_dense(model, layout, obs, initial_v=start)
    assert_voltages(result, V_220, atol=1e-6)
    assert result.observability_start is not None
    assert result.observability_start.evaluation_point == "initial_v"


def test_a_phasor_reading_in_the_other_half_plane_is_ambiguous() -> None:
    """A phasor reading tells ``-V`` from ``V``: a fit with ``Re V_ref < 0`` is not turned."""
    model, layout, obs = two_wire_case(
        [HEAD_V, METER_P, METER_Q, HEAD_V_RE], truth=[-v for v in V_220]
    )
    start = -np.asarray(V_220, dtype=np.complex128)
    result = solve_wls_dense(model, layout, obs, initial_v=start)
    assert result.status == "ambiguous_reference"
    assert result.v_est is None
    assert result.weighted_residual_norm < 1e-8  # the fit itself is exact


def test_invalid_inputs_raise() -> None:
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q])
    with pytest.raises(ValueError, match="digest"):
        solve_wls_dense(model, layout, dataclasses.replace(obs, layout_digest="0" * 64))
    other = layout_of(model, [HEAD_V, METER_P])
    with pytest.raises(ValueError, match="other channels"):
        solve_wls_dense(model, other, obs)
    with pytest.raises(ValueError, match="finite"):
        solve_wls_dense(model, layout, obs, initial_v=np.array([230.0, np.nan, 0.0]))
    with pytest.raises(ValueError, match="unknown reference"):
        solve_wls_dense(model, layout, obs, reference="north")
    for name, value in (
        ("max_nfev", 0), ("ftol", 0.0), ("loss", "cauchy"), ("f_scale", -1.0),
        ("max_dense_nodes", 0), ("max_constraint_residual_a", 0.0),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=name):
            WLSConfig(**{name: value})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exactly when"):
        WLSResult("ok", 0.0)


@pytest.mark.parametrize("reference", ["", "unsynchronized"])
def test_a_lost_angle_reference_is_ambiguous_not_the_layouts(reference: str) -> None:
    """A sample whose synchronized reference was lost passes ``""`` or ``unsynchronized``: the
    estimate must not fall back silently on the layout's reference."""
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q])
    result = solve_wls_dense(model, layout, obs, reference=reference)
    assert (result.status, result.v_est) == ("ambiguous_reference", None)
    assert result.failure_reason


def test_a_full_rank_that_hangs_on_the_cutoff_is_ill_conditioned() -> None:
    """A rank that changes with the cutoff moved tenfold is not trusted, whatever the
    condition number (the observability report's ``near_singular``)."""
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q])
    reference = solve_wls_dense(model, layout, obs)
    assert reference.observability_solution is not None
    s = reference.observability_solution.singular_values
    cfg = WLSConfig(rcond=float(s[-1] / s[0]) / 3.0)  # full rank, lost at 10 times the cutoff
    assert float(s[0] / s[-1]) < cfg.cond_threshold
    result = solve_wls_dense(model, layout, obs, config=cfg)
    assert (result.status, result.v_est) == ("ill_conditioned", None)
    assert result.observability_solution is not None
    assert result.observability_solution.cutoff_sensitive


# ---------------------------------------------------------------- stiff switch


def stiff_switch_case() -> tuple[
    ElectricalModel, MeasurementLayout, ObservationSet, NDArray[np.complex128]
]:
    """:func:`~tests.test_dsse_constraints.stiff_switch` metered at its head and every service,
    read without noise, and its exact solution (V)."""
    model, truth = stiff_switch()
    layout = feeder_layout(model)
    return model, layout, observe(model, layout, truth), truth


def leak_at_switch(monkeypatch: pytest.MonkeyPatch, amps: float) -> None:
    """Every voltage the estimator reads leaves the feasible set: ``amps`` (A) leak at the
    switch's b2 end."""
    to_complex = LinearConstraints.to_complex

    def leaking(self: LinearConstraints, dy: NDArray[np.float64]) -> NDArray[np.complex128]:
        v = to_complex(self, dy)
        v[STIFF_NODE] += amps / SWITCH_S
        return v

    monkeypatch.setattr(LinearConstraints, "to_complex", leaking)


def test_a_stiff_switchs_round_off_is_no_constraint_violation() -> None:
    """IEEE 13's 1e7 S switch: the optimum misses the balances by round-off above the absolute
    1e-6 A, but within the round-off of the terms they sum."""
    model, layout, obs, truth = stiff_switch_case()
    result = solve_wls_dense(model, layout, obs)
    assert result.status == "ok", result.failure_reason
    assert result.v_est is not None
    assert result.max_constraint_residual_a > WLSConfig().max_constraint_residual_a
    assert (np.abs(result.v_est - truth) / model.base_v()).max() < 1e-6


def test_a_current_leaking_at_a_stiff_switch_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    model, layout, obs, _ = stiff_switch_case()
    leak_at_switch(monkeypatch, 1.0)
    result = solve_wls_dense(model, layout, obs)
    assert (result.status, result.v_est) == ("invalid_result", None)
    assert result.max_constraint_residual_a == pytest.approx(1.0, rel=1e-2)
    assert result.failure_reason is not None
    assert result.failure_reason.startswith("constraints missed by 1 A (")
    assert result.failure_reason.endswith(" times the scaled tolerance)")


@pytest.mark.network_data
def test_ieee13_dense_estimate_is_accepted_and_matches_the_sparse_one(
    network_master: Callable[[str], Path],
) -> None:
    """The catalog feeder of the 1e7 S switch, metered as the sparse estimator's catalog test
    meters it (the head, every service, a PMU at each unit no meter reads), without noise:
    the dense estimate is accepted and agrees with the sparse one on every node."""
    from gridfm_datakit_distr.networks.catalog import load_catalog
    from gridfm_datakit_distr.networks.prepare import load_network

    network_master("ieee13")  # skips without the cache
    loaded = load_network(load_catalog().network("ieee13"))
    ctx, model = loaded.ctx, loaded.model
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    (ref,) = [n.idx for n in model.nodes if n.is_source and n.conductor == "a"]
    truth = np.asarray(v * abs(v[ref]) / v[ref], dtype=np.complex128)
    layout = with_unit_pmus(model, placed_layout(model))
    z = compile_operators(model, layout).evaluate(truth)
    # a magnitude of exactly 0 (an idle conductor) has no derivative: such a reading is withheld
    keep = np.array([not (c.kind in ("v_mag", "i_mag") and abs(x) < 1e-6)
                     for c, x in zip(layout.channels, z, strict=True)])  # fmt: skip
    obs = observe(model, layout, truth, keep=keep)
    dense = solve_wls_dense(model, layout, obs)
    sparse = solve_wls_sparse(model, layout, obs)
    assert dense.status == "ok", dense.failure_reason
    assert sparse.status == "ok", sparse.failure_reason
    assert dense.v_est is not None
    assert sparse.v_est is not None
    assert dense.max_constraint_residual_a > WLSConfig().max_constraint_residual_a
    base = model.base_v()
    assert (np.abs(dense.v_est - sparse.v_est) / base).max() < 1e-6
    assert (np.abs(dense.v_est - truth) / base).max() < 1e-6


# ---------------------------------------------------------------- whitening


def pq_indices(layout: MeasurementLayout) -> list[int]:
    """Indices ``[p0, q0, p1, q1, ...]`` of each service meter's P and Q channels."""
    pairs: dict[str, list[int]] = {}
    for i, c in enumerate(layout.channels):
        if c.kind in ("p_service", "q_service"):
            pairs.setdefault(c.sensor_id, []).append(i)
    assert pairs
    assert all(len(p) == 2 for p in pairs.values())
    return [i for p in pairs.values() for i in p]


def covariance_blocks(
    indices: list[int], sigma: NDArray[np.float64], rho: float
) -> tuple[CovarianceBlock, ...]:
    blocks = []
    for a, b in zip(indices[::2], indices[1::2], strict=True):
        sa, sb = sigma[a], sigma[b]
        cov = np.array([[sa * sa, rho * sa * sb], [rho * sa * sb, sb * sb]], dtype=np.float64)
        blocks.append(CovarianceBlock((a, b), cov))
    return tuple(blocks)


@pytest.mark.parametrize("loss", ["linear", "huber", "soft_l1"])
def test_uncorrelated_blocks_weigh_like_no_whitening(loss: str) -> None:
    """Blocks of zero correlation whiten by ``1 / sigma``: the same estimate, residuals and
    status as the plain estimator on the same readings. With this draw some whitened residuals
    exceed ``f_scale``, so the robust losses leave their quadratic part."""
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(model)
    obs = observe(model, layout, truth, rng=np.random.default_rng(17))
    blocks = covariance_blocks(pq_indices(layout), obs.sigma, 0.0)
    w = WhiteningTransform.from_observations(obs.sigma, obs.present, blocks)
    cfg = WLSConfig(loss=loss, max_nfev=1000)  # type: ignore[arg-type]  # Huber: ~250 here
    plain = solve_wls_dense(model, layout, obs, config=cfg)
    whitened = solve_wls_dense(model, layout, obs, config=cfg, whitening=w)
    assert plain.status == whitened.status == "ok", (plain.failure_reason, whitened.failure_reason)
    assert plain.v_est is not None
    assert whitened.v_est is not None
    np.testing.assert_allclose(whitened.v_est, plain.v_est, rtol=0, atol=1e-8)
    assert plain.weighted_residuals is not None
    assert whitened.weighted_residuals is not None
    np.testing.assert_allclose(
        whitened.weighted_residuals, plain.weighted_residuals, rtol=0, atol=1e-8
    )
    assert whitened.objective == pytest.approx(plain.objective, rel=1e-9)


def test_a_correlated_phasor_estimate_is_the_generalized_least_squares_solution() -> None:
    """Phasor readings are linear in ``V``: with correlated errors of covariance ``C`` the fit
    is ``lstsq(W J, W (z - h(x0)))`` in ``dy`` for any ``W`` with ``Wᵀ W = C⁻¹``; here
    ``W = chol(C)⁻¹`` built by hand, the Re and Im parts of each phasor correlated at 0.6."""
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(
        model, synchronized=True, head_channels=("v_mag", "i_mag"), service_channels=("v_mag",)
    )
    obs = observe(model, layout, truth, rng=np.random.default_rng(23))
    pairs: dict[tuple[object, ...], list[int]] = {}
    for i, c in enumerate(layout.channels):
        where = (c.sensor_id, c.kind[0], c.node_p, c.node_q, c.element_idx, c.conductor_pos)
        pairs.setdefault(where, []).append(i)
    indices = [i for p in pairs.values() for i in p]
    assert len(pairs) > 3
    assert all(len(p) == 2 for p in pairs.values())
    blocks = covariance_blocks(indices, obs.sigma, 0.6)
    w = WhiteningTransform.from_observations(obs.sigma, obs.present, blocks)
    result = solve_wls_dense(model, layout, obs, whitening=w)

    cov = np.diag(obs.sigma**2)
    for block in blocks:
        cov[np.ix_(block.channel_indices, block.channel_indices)] = block.covariance
    w_hand = np.linalg.inv(np.linalg.cholesky(cov))
    constraints = linear_constraints(model, "synchronized")
    compiled = compile_operators(model, layout)
    v0 = constraints.to_complex(np.zeros(constraints.n_free_vars))
    jac = sparse_jacobian(compiled, v0, v_scale=constraints.coordinates.v_scale).matrix
    reduced = np.asarray(jac @ constraints.null_basis)
    rhs = obs.z - compiled.evaluate(v0)
    dy = np.linalg.lstsq(w_hand @ reduced, w_hand @ rhs, rcond=None)[0]
    gls = constraints.to_complex(np.asarray(dy, dtype=np.float64))
    assert_voltages(result, gls, atol=1e-9)
    plain = solve_wls_dense(model, layout, obs)
    assert plain.v_est is not None
    assert np.abs(plain.v_est - gls).max() > 1e-3  # the correlation moves the estimate


def test_the_whitening_must_cover_the_present_channels() -> None:
    model, layout, obs = two_wire_case([HEAD_V, METER_P, METER_Q])
    partial = WhiteningTransform.from_observations(obs.sigma, np.array([True, True, False]))
    with pytest.raises(ValueError, match="whitening covers"):
        solve_wls_dense(model, layout, obs, whitening=partial)


# ---------------------------------------------------------------- estimator-safe input


def test_priors_fitted_on_the_network_are_found_from_the_measurement_data() -> None:
    """Service ids read OpenDSS node names (``b1.1``, not ``b1.a``): the services an estimator
    enumerates on the rebuilt model are those the priors were fitted on, none left to the
    population fallback."""
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    rebuilt = model_from_measurement_data(NetworkMeasurementData.from_model(model))
    assert [n.opendss_node for n in rebuilt.nodes] == [n.opendss_node for n in model.nodes]
    services, _ = enumerate_service_points(rebuilt)
    own, _ = enumerate_service_points(model)
    assert [s.service_id for s in services] == [s.service_id for s in own]
    priors = fit_service_priors_from_samples([(model.network_id, model, truth)])
    layout = feeder_layout(model)
    obs = observe(model, layout, truth)
    augmented = augment_with_priors(
        layout, obs, services, priors, network_id=model.network_id, unmetered_only=False
    )
    assert augmented.n_added_services == len(services) > 0
    assert augmented.n_fallback_services == 0


def test_the_measurement_data_input_gives_the_same_estimate_bit_for_bit() -> None:
    """The model rebuilt from :class:`NetworkMeasurementData` has the same constraints and
    operators as the network's own, so the estimate and its diagnostics are identical."""
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(model)
    obs = observe(model, layout, truth, rng=np.random.default_rng(5))
    data = NetworkMeasurementData.from_model(model)
    rebuilt = model_from_measurement_data(data, layout=layout)
    units = {e.name for e in model.elements if not e.is_pd}
    assert units.isdisjoint(e.name for e in rebuilt.elements)  # no unit name reaches it
    own, safe = (linear_constraints(m, "source_phase_a") for m in (model, rebuilt))
    for name in ("a_eq", "left_null_b", "null_basis", "x0"):
        np.testing.assert_array_equal(getattr(own, name), getattr(safe, name))
    assert (own.ref_node_idx, own.n_free_vars) == (safe.ref_node_idx, safe.n_free_vars)
    ops_own = compile_operators(model, layout)
    ops_safe = compile_operators(rebuilt, layout, y_state=data.y_state)
    for name in ("linear", "a", "b", "gather"):
        assert (getattr(ops_own, name) != getattr(ops_safe, name)).nnz == 0
    for name in ("linear_rows", "power_rows", "component", "sign"):
        np.testing.assert_array_equal(getattr(ops_own, name), getattr(ops_safe, name))

    a = solve_wls_dense(model, layout, obs)
    b = solve_wls_dense(data, layout, obs)
    assert a.status == b.status == "ok"
    assert a.v_est is not None
    assert b.v_est is not None
    np.testing.assert_array_equal(a.v_est, b.v_est)
    assert a.weighted_residuals is not None
    assert b.weighted_residuals is not None
    np.testing.assert_array_equal(a.weighted_residuals, b.weighted_residuals)
    for name in ("iterations", "nfev", "njev", "objective", "optimality",
                 "max_constraint_residual_a", "termination_message"):  # fmt: skip
        assert getattr(a, name) == getattr(b, name), name
    assert a.observability_solution is not None
    assert b.observability_solution is not None
    np.testing.assert_array_equal(
        a.observability_solution.singular_values, b.observability_solution.singular_values
    )


# ---------------------------------------------------------------- priors


def test_priors_restore_the_observability_a_lost_service_meter_takes() -> None:
    """A head reading voltages only and three service meters: losing one leaves 9 channels for
    11 free variables; its pseudo-measurements, fitted on other states, restore full rank.
    Eleven readings for eleven unknowns: the estimate meets every reading and the priors'
    means exactly, so the priors' bias (their mean is not the truth's) moves it off the
    truth."""
    model, drawn = four_wire_feeder()
    truth = solve(model, drawn)
    layout = feeder_layout(model, head_channels=("v_mag",))
    lost = np.array(["b1.2" in c.sensor_id for c in layout.channels])
    obs = observe(model, layout, truth, keep=~lost)
    physical = solve_wls_dense(model, layout, obs)
    assert physical.status == "rank_deficient"
    assert physical.v_est is None

    train = [solve(model, {k: s * f for k, s in drawn.items()}) for f in (0.9, 1.0, 1.2)]
    priors = fit_service_priors_from_samples([(model.network_id, model, v) for v in train])
    services, _ = enumerate_service_points(model)
    augmented = augment_with_priors(layout, obs, services, priors, network_id=model.network_id)
    assert augmented.n_added_services == 1
    result = solve_wls_dense(model, augmented.layout, augmented.observation)
    assert result.status == "ok", result.failure_reason
    report = result.observability_solution
    assert report is not None
    assert report.rank_physical < report.n_free_vars == report.rank_with_priors == 11
    assert result.weighted_residual_norm < 1e-8
    assert result.v_est is not None
    assert (np.abs(result.v_est - truth) / model.base_v()).max() > 1e-6


def test_whitening_conditioning_gate_reads_whitened_jacobian() -> None:
    """Rank and conditioning gates in diagnose_observability and solve_wls_dense must inspect
    the whitened Jacobian W Dh N, not the unwhitened diag(1 / sigma) Dh N."""
    from gridfm_datakit_distr.state_estimation.observability import diagnose_observability

    model = two_wire()
    layout = layout_of(model, [HEAD_V, METER_U, METER_P, METER_Q])
    obs = observe(model, layout, V_220)
    unwhitened = solve_wls_dense(model, layout, obs)
    assert unwhitened.status == "ok"
    assert unwhitened.observability_solution is not None
    base_cond = unwhitened.observability_solution.condition_number
    assert base_cond < 1e4

    # A nearly singular 2x2 covariance block between P and Q (channels 2, 3) inflates W and
    # therefore W Dh N, while diag(1 / sigma) stays unchanged.
    s_p, s_q = float(obs.sigma[2]), float(obs.sigma[3])
    rho = 1.0 - 1e-12
    cov = np.array([[s_p * s_p, rho * s_p * s_q], [rho * s_p * s_q, s_q * s_q]], dtype=np.float64)
    whitening = WhiteningTransform.from_observations(
        obs.sigma, obs.present, blocks=(CovarianceBlock(channel_indices=(2, 3), covariance=cov),)
    )
    constraints = linear_constraints(model, "source_phase_a")
    compiled = compile_operators(model, layout)
    diag_plain = diagnose_observability(compiled, constraints, obs, V_220, layout=layout)
    diag_white = diagnose_observability(
        compiled,
        constraints,
        obs,
        V_220,
        layout=layout,
        cond_threshold=1e5,
        whitening=whitening,
    )
    assert diag_white.condition_number > 1e5 * diag_plain.condition_number
    assert diag_white.near_singular

    tight = solve_wls_dense(
        model, layout, obs, whitening=whitening, config=WLSConfig(cond_threshold=1e5)
    )
    assert tight.status == "ill_conditioned"
    assert tight.v_est is None
    assert tight.observability_solution is not None
    assert tight.observability_solution.condition_number > 1e5
