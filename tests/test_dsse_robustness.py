"""Stress-test corruptions of the measurements: parity with the plain simulator, correlated
errors and their whitening, synchronized phasor clocks, fixed biases and gross errors."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.config import MeasurementConfig, NoiseConfig
from gridfm_datakit_distr.measurements.corruptions import (
    CovarianceBlock,
    WhiteningTransform,
    build_pq_covariance_blocks,
    simulate_corrupted_observations,
    validate_phasor_clocks,
)
from gridfm_datakit_distr.measurements.noise import simulate_observations
from gridfm_datakit_distr.measurements.operators import compile_operators
from gridfm_datakit_distr.measurements.types import (
    MeasurementLayout,
    ObservationSet,
    SampleKey,
    SensorSpec,
)
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from tests.test_measurement_noise import clean as service_clean
from tests.test_measurement_noise import config as service_config
from tests.test_measurement_noise import key as service_key
from tests.test_measurement_noise import layout as service_layout
from tests.test_measurement_operators import channel, two_wire

SYNC = "synchronized"
TWO_WIRE_TRUTH = np.array([230.0, 225.0 - 3.0j, 5.0 + 3.0j], dtype=np.complex128)
"""Source at 230 V; 220 V and 5.8 A at the customer, its phase and neutral currents balanced."""


def pq_cov(sp_: float, sq: float, rho: float) -> NDArray[np.float64]:
    return np.array([[sp_ * sp_, rho * sp_ * sq], [rho * sp_ * sq, sq * sq]], dtype=np.float64)


def study(**changes: Any) -> MeasurementConfig:
    return MeasurementConfig.model_validate(
        {"study": "robust", "head": {"selector": "none"}, **changes}
    )


def sample(model: ElectricalModel, s: int) -> SampleKey:
    return SampleKey(model.network_id, 0, s, "robust", 0, 0)


# ---------------------------------------------------------------- parity


@pytest.mark.parametrize("synchronized", [False, True])
def test_without_corruption_the_observations_are_the_plain_ones_bit_for_bit(
    synchronized: bool,
) -> None:
    sync = {"reference": "synchronized", "services": {"synchronized_phasor": True}}
    cfg = service_config(0.6, **(sync if synchronized else {}))  # 30 % sensor outages
    lay = service_layout(cfg, synchronized=synchronized)
    plain, meta = simulate_observations(lay, service_clean(lay), cfg, key=service_key())
    obs, corrupt, whitening = simulate_corrupted_observations(
        lay, service_clean(lay), cfg, key=service_key()
    )
    assert 0 < plain.present.sum() < plain.present.size  # outages: not vacuous
    assert (obs.layout_digest, obs.channel_ids) == (plain.layout_digest, plain.channel_ids)
    for name in ("z", "sigma", "present", "sensor_online"):
        assert getattr(obs, name).tobytes() == getattr(plain, name).tobytes(), name
    assert corrupt.base_noise.tobytes() == meta.noise_values.tobytes()
    assert not corrupt.bad_data_mask.any()
    assert not corrupt.applied_bias.any()
    assert not corrupt.outlier_offsets.any()
    assert corrupt.covariance_blocks == ()
    assert corrupt.sensor_dropped == meta.sensor_dropped
    assert corrupt.phasor_reference_lost is meta.phasor_reference_lost
    assert corrupt.effective_reference == meta.effective_reference
    np.testing.assert_array_equal(whitening.present_indices, np.flatnonzero(plain.present))
    expected = np.diag(1.0 / plain.sigma[plain.present])
    np.testing.assert_array_equal(whitening.whitening_matrix.toarray(), expected)


# ---------------------------------------------------------------- covariance and whitening


def test_a_covariance_block_must_be_strictly_positive_definite() -> None:
    # rho = +-1 with sigmas 3 and 0.7: NumPy's Cholesky accepts it on round-off
    np.linalg.cholesky(pq_cov(3.0, 0.7, 1.0))
    bad = [
        pq_cov(50.0, 30.0, 1.0),
        pq_cov(50.0, 30.0, -1.0),
        pq_cov(3.0, 0.7, 1.0),
        pq_cov(3.0, 0.7, -1.0),
        np.array([[1.0, 0.5], [0.2, 1.0]]),  # not symmetric
        np.array([[1.0, 2.0], [2.0, 1.0]]),  # eigenvalues 3 and -1
        np.array([[1.0, 0.0], [0.0, np.nan]]),
        np.eye(3),  # three rows for two channels
    ]
    for cov in bad:
        with pytest.raises(ValueError, match="covariance block"):
            CovarianceBlock((0, 1), cov)
    for indices in [(), (1, 1), (-1, 2)]:
        with pytest.raises(ValueError, match="distinct indices"):
            CovarianceBlock(indices, np.eye(len(indices)))
    block = CovarianceBlock((3, 5), pq_cov(50.0, 30.0, 0.999))
    assert block.channel_indices == (3, 5)
    assert not block.covariance.flags.writeable


def test_pq_blocks_pair_each_meters_p_and_q() -> None:
    lay = service_layout(service_config(0.3))
    sigma = np.array([{"v": 1.0, "p": 50.0, "q": 30.0}[c.kind[0]] for c in lay.channels])
    blocks = build_pq_covariance_blocks(lay, sigma, -0.4)
    assert len(blocks) == len(lay.sensors) > 0
    for block in blocks:
        p, q = (lay.channels[i] for i in block.channel_indices)
        assert (p.kind, q.kind, p.sensor_id) == ("p_service", "q_service", q.sensor_id)
        np.testing.assert_array_equal(block.covariance, pq_cov(50.0, 30.0, -0.4))
    for rho in (1.0, -1.0, 1.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="pq_correlation"):
            build_pq_covariance_blocks(lay, sigma, rho)


def test_correlated_pq_draws_and_their_whitening() -> None:
    """4000 samples of two meters, sigma_P 50 W, sigma_Q 30 var, correlation 0.8."""
    noise = {"sensor_dropout": 0.0, "pq_correlation": 0.8}
    cfg = service_config(0.1, services={"p_sigma_w": 50.0, "q_sigma_var": 30.0}, noise=noise)
    lay = service_layout(cfg)
    kinds = np.array([c.kind for c in lay.channels])
    p, q = kinds == "p_service", kinds == "q_service"
    assert p.sum() == q.sum() == 2
    eps_p, eps_q, whitened = [], [], []
    for s in range(4000):
        obs, meta, w = simulate_corrupted_observations(
            lay, service_clean(lay), cfg, key=service_key(s=s)
        )
        eps_p.append(meta.base_noise[p] / 50.0)
        eps_q.append(meta.base_noise[q] / 30.0)
        whitened.append(w.whiten_residual(meta.base_noise[obs.present]))
    assert len(meta.covariance_blocks) == 2
    rho = np.corrcoef(np.ravel(eps_p), np.ravel(eps_q))[0, 1]
    assert 0.75 <= rho <= 0.85
    cov = np.cov(np.array(whitened).T)
    assert np.abs(cov - np.eye(cov.shape[0])).max() < 0.06
    # the first channel of a block keeps its independent draw, sigma * eps
    plain_cfg = cfg.with_updates(noise={"sensor_dropout": 0.0})
    _, plain_meta = simulate_observations(lay, service_clean(lay), plain_cfg, key=service_key(s=s))
    np.testing.assert_array_equal(meta.base_noise[p], plain_meta.noise_values[p])
    assert (meta.base_noise[q] != plain_meta.noise_values[q]).all()


def test_whitening_after_an_outage_uses_the_marginal_of_the_survivors() -> None:
    sv, sp_, sq = 2.0, 50.0, 30.0
    sigma = np.array([sv, sp_, sq])
    block = CovarianceBlock((1, 2), pq_cov(sp_, sq, 0.8))
    full = WhiteningTransform.from_observations(sigma, np.ones(3, dtype=np.bool_), [block])
    w = full.whitening_matrix.toarray()
    cov = np.zeros((3, 3))
    cov[0, 0], cov[1:, 1:] = sv**2, block.covariance
    np.testing.assert_allclose(w @ cov @ w.T, np.eye(3), atol=1e-12)
    np.testing.assert_array_equal(w, np.tril(w))
    for present, survivors in [([True, True, False], [sv, sp_]), ([True, False, True], [sv, sq])]:
        part = WhiteningTransform.from_observations(sigma, np.array(present), [block])
        np.testing.assert_array_equal(part.present_indices, np.flatnonzero(present))
        np.testing.assert_array_equal(
            part.whitening_matrix.toarray(), np.diag(1.0 / np.array(survivors))
        )
        raw = np.array([4.0, 75.0])
        np.testing.assert_array_equal(part.whiten_residual(raw), raw / np.array(survivors))
    alone = WhiteningTransform.from_observations(sigma, np.array([True, False, False]), [block])
    np.testing.assert_array_equal(alone.whitening_matrix.toarray(), [[1.0 / sv]])
    jac = np.arange(6.0).reshape(3, 2)
    whitened = full.whiten_jacobian(sp.csr_matrix(jac))
    assert sp.issparse(whitened)
    np.testing.assert_allclose(whitened.toarray(), full.whiten_jacobian(jac), rtol=1e-15)
    np.testing.assert_allclose(full.whiten_jacobian(jac), w @ jac, rtol=1e-15)


def test_whitening_refuses_inconsistent_blocks() -> None:
    sigma, present = np.array([2.0, 50.0, 30.0]), np.ones(3, dtype=np.bool_)
    block = CovarianceBlock((1, 2), pq_cov(50.0, 30.0, 0.5))
    cases = [
        ([block, CovarianceBlock((0, 1), pq_cov(2.0, 50.0, 0.1))], "overlapping"),
        ([CovarianceBlock((2, 3), pq_cov(30.0, 1.0, 0.1))], "out of range"),
        ([CovarianceBlock((1, 2), pq_cov(40.0, 30.0, 0.5))], "disagree"),
    ]
    for blocks, match in cases:
        with pytest.raises(ValueError, match=match):
            WhiteningTransform.from_observations(sigma, present, blocks)
    with pytest.raises(ValueError, match="positive finite sigma"):
        WhiteningTransform.from_observations(np.array([2.0, 0.0, 1.0]), present)
    with pytest.raises(ValueError, match="residuals"):
        WhiteningTransform.from_observations(sigma, present).whiten_residual(np.ones(2))


def test_correlated_whitening_in_the_simulator_follows_the_outages() -> None:
    noise = {"sensor_dropout": 0.3, "pq_correlation": -0.7}
    cfg = service_config(1.0, services={"p_sigma_w": 40.0, "q_sigma_var": 25.0}, noise=noise)
    lay = service_layout(cfg)
    obs, meta, w = simulate_corrupted_observations(lay, service_clean(lay), cfg, key=service_key())
    assert 0 < obs.present.sum() < obs.present.size
    cov = np.diag(obs.sigma**2)
    for block in meta.covariance_blocks:
        cov[np.ix_(block.channel_indices, block.channel_indices)] = block.covariance
    kept = cov[np.ix_(obs.present, obs.present)]
    matrix = w.whitening_matrix.toarray()
    np.testing.assert_allclose(matrix @ kept @ matrix.T, np.eye(kept.shape[0]), atol=1e-12)
    assert not meta.base_noise[~obs.present].any()


# ---------------------------------------------------------------- synchronized phasors


def pmu_layout(clock: str = SYNC, drop: str = "", i_re_reference: str = SYNC) -> MeasurementLayout:
    """A PMU at the two-wire source reading its voltage and head current as phasors, and a
    customer meter's P and Q."""
    source = {"node_p": 0, "node_q": GROUND}
    head = {"element_idx": 0, "terminal": 0, "conductor_pos": 0}
    reads = [("v_re", source, SYNC), ("v_im", source, SYNC), ("i_re", head, i_re_reference),
             ("i_im", head, SYNC)]  # fmt: skip
    phasors = [
        dataclasses.replace(channel(f"pmu/{kind}", kind, **where), reference=reference)
        for kind, where, reference in reads
        if f"pmu/{kind}" != drop
    ]
    meter = [channel(f"meter/{k[0]}", k, node_p=1, node_q=2) for k in ("p_service", "q_service")]
    pmu_ids = tuple(c.channel_id for c in phasors)
    sensors = (
        SensorSpec("pmu", "pmu", "src", pmu_ids, clock_reference=clock),
        SensorSpec("meter", "service_meter", "cust", ("meter/p", "meter/q")),
    )
    model = two_wire()
    return MeasurementLayout(
        model.network_id, model.variant_id, None, SYNC, sensors, (*phasors, *meter)
    )


PMU_SIGMA = np.array([0.5, 0.5, 0.05, 0.05, 20.0, 20.0])


def pmu_config(dropout: float, policy: str = "fail") -> MeasurementConfig:
    noise = {"sensor_dropout": dropout, "phasor_loss_policy": policy}
    return study(reference="synchronized", head={"synchronized_phasor": True}, noise=noise)


def test_synchronized_voltage_and_current_phasors_pass_the_clock_check() -> None:
    lay = pmu_layout()
    validate_phasor_clocks(lay)
    model = two_wire()
    truth = TWO_WIRE_TRUTH * np.exp(0.3j)  # absolute angles: no phase pinned at 0
    clean = compile_operators(model, lay).evaluate(truth)
    obs, meta, w = simulate_corrupted_observations(
        lay, clean, pmu_config(0.0), key=sample(model, 0), sigmas=PMU_SIGMA
    )
    assert (meta.phasor_reference_lost, meta.effective_reference) == (False, "synchronized")
    assert obs.present.all()
    assert w.present_indices.size == len(lay.channels)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"clock": "unsynchronized"}, "no synchronized clock"),
        ({"clock": "source_phase_a"}, "must agree"),
        ({"i_re_reference": "source_phase_a"}, "must agree"),
        ({"drop": "pmu/i_im"}, "not Re \\+ Im"),
        ({"drop": "pmu/v_re"}, "not Re \\+ Im"),
    ],
)
def test_an_inconsistent_phasor_clock_is_refused(changes: dict[str, Any], match: str) -> None:
    lay = pmu_layout(**changes)
    with pytest.raises(ValueError, match=match):
        validate_phasor_clocks(lay)
    with pytest.raises(ValueError, match=match):
        simulate_corrupted_observations(
            lay, np.zeros(len(lay.channels)), pmu_config(0.0), key=sample(two_wire(), 0),
            sigmas=PMU_SIGMA[: len(lay.channels)],
        )  # fmt: skip


@pytest.mark.parametrize(
    ("policy", "effective"), [("fail", ""), ("fallback_unsynchronized", "unsynchronized")]
)
def test_a_lost_phasor_reference_follows_the_policy(policy: str, effective: str) -> None:
    lay, model = pmu_layout(), two_wire()
    clean = compile_operators(model, lay).evaluate(TWO_WIRE_TRUTH)
    obs, meta, w = simulate_corrupted_observations(
        lay, clean, pmu_config(1.0, policy), key=sample(model, 0), sigmas=PMU_SIGMA
    )
    assert not obs.present.any()
    assert (meta.phasor_reference_lost, meta.effective_reference) == (True, effective)
    assert w.present_indices.size == 0
    assert w.whitening_matrix.shape == (0, 0)


# ---------------------------------------------------------------- bias and gross errors


def test_a_fixed_bias_shifts_only_its_channels() -> None:
    cfg = service_config(0.6)
    lay = service_layout(cfg)
    plain, _, _ = simulate_corrupted_observations(lay, service_clean(lay), cfg, key=service_key())
    online = dict(zip(lay.channel_ids, plain.present.tolist(), strict=True))
    on = [s for s in lay.sensors if online[s.channel_ids[0]]]
    off = [s for s in lay.sensors if not online[s.channel_ids[0]]]
    assert len(on) >= 2
    assert off
    bias = {on[0].channel_ids[1]: 7.5, on[1].sensor_id: -3.0, off[0].sensor_id: 11.0}
    noise = {"sensor_dropout": 0.3, "bias_by_sensor": bias}
    obs, meta, _ = simulate_corrupted_observations(
        lay, service_clean(lay), cfg.with_updates(noise=noise), key=service_key()
    )
    expected = np.array(
        [
            bias.get(c.channel_id, 0.0) + (c.sensor_id == on[1].sensor_id) * -3.0
            for c in lay.channels
        ]
    )
    shifted = expected != 0.0
    assert shifted.sum() == 1 + len(on[1].channel_ids)
    np.testing.assert_array_equal(meta.applied_bias, expected)
    np.testing.assert_array_equal(meta.bad_data_mask, shifted)
    np.testing.assert_allclose((obs.z - plain.z)[shifted], expected[shifted], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(obs.z[~shifted], plain.z[~shifted])
    np.testing.assert_array_equal(obs.present, plain.present)
    bad = cfg.model_copy(
        update={"noise": NoiseConfig.model_construct(bias_by_sensor={"x": math.inf})}
    )
    with pytest.raises(ValueError, match="non-finite bias"):
        simulate_corrupted_observations(lay, service_clean(lay), bad, key=service_key())


def test_gross_errors_live_in_the_metadata_and_keep_every_other_draw() -> None:
    cfg = service_config(1.0)  # 20 meters, 60 channels, 30 % outages
    lay = service_layout(cfg)
    plain, _, _ = simulate_corrupted_observations(lay, service_clean(lay), cfg, key=service_key())

    def run(rate: float) -> tuple[ObservationSet, Any, WhiteningTransform]:
        noise = {"sensor_dropout": 0.3, "outlier_rate": rate, "outlier_scale": 15.0}
        return simulate_corrupted_observations(
            lay, service_clean(lay), cfg.with_updates(noise=noise), key=service_key()
        )

    obs, meta, w = run(0.2)
    offsets = meta.outlier_offsets
    hit = offsets != 0.0
    assert 0 < hit.sum() < obs.present.sum()
    np.testing.assert_array_equal(meta.bad_data_mask, hit)
    assert not (hit & ~obs.present).any()
    np.testing.assert_allclose(np.abs(offsets[hit]), 15.0 * obs.sigma[hit], rtol=1e-15)
    assert set(np.sign(offsets[hit]).tolist()) == {-1.0, 1.0}
    np.testing.assert_allclose((obs.z - plain.z)[hit], offsets[hit], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(obs.z[~hit], plain.z[~hit])
    np.testing.assert_array_equal(obs.present, plain.present)  # nothing deleted
    assert not ({"bad_data_mask", "outlier_offsets"} & {f.name for f in dataclasses.fields(obs)})
    np.testing.assert_array_equal(
        w.whitening_matrix.toarray(), np.diag(1.0 / obs.sigma[obs.present])
    )
    fewer = run(0.1)[1].outlier_offsets != 0.0
    assert 0 < fewer.sum() < hit.sum()
    assert not (fewer & ~hit).any()  # an outlier at 0.1 is one at 0.2
