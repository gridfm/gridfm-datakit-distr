"""Stress-test corruptions and robust state estimation: parity with the plain simulator, correlated
errors and their whitening, synchronized phasor clocks, fixed biases and gross errors, Huber against
least squares in the dense estimator, and bad-data detection calibrated on validation samples only.

Closed form behind the correlated test. Two meters read the same ``(P, Q)`` with errors of
covariance ``C± = s² [[1, ±r], [±r, 1]]``. Least squares weighs them equally:
``cov = (C+ + C-) / 4 = s² I / 2``. Generalized least squares (whitened) reaches
``(C+⁻¹ + C-⁻¹)⁻¹ = s² (1 - r²) I / 2``, so the mean squared error of any locally linear function of
the state, node voltages included, shrinks by ``1 - r²`` (0.19 at ``r = 0.9``).
"""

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
from gridfm_datakit_distr.measurements.operators import CompiledOperators, compile_operators
from gridfm_datakit_distr.measurements.types import (
    ChannelSpec,
    MeasurementLayout,
    ObservationSet,
    SampleKey,
    SensorSpec,
)
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.state_estimation.robust import (
    calibrate_bad_data_threshold,
    flag_bad_data,
    precision_recall_f1,
    score_bad_data_detection,
)
from gridfm_datakit_distr.state_estimation.wls import WLSConfig, WLSResult, solve_wls_dense
from tests.test_dsse_constraints import feeder, feeder_currents
from tests.test_dsse_constraints import solve as power_flow
from tests.test_dsse_observability import DUP_P, DUP_Q, HEAD_V, METER_P, METER_Q
from tests.test_dsse_wls import leak_at_switch, stiff_switch_case
from tests.test_measurement_noise import clean as service_clean
from tests.test_measurement_noise import config as service_config
from tests.test_measurement_noise import key as service_key
from tests.test_measurement_noise import layout as service_layout
from tests.test_measurement_operators import channel, layout_of, two_wire

SYNC = "synchronized"
HUBER = WLSConfig(loss="huber")
TWO_WIRE_TRUTH = np.array([230.0, 225.0 - 3.0j, 5.0 + 3.0j], dtype=np.complex128)
"""Source at 230 V; 220 V and 5.8 A at the customer, its phase and neutral currents balanced."""


def pq_cov(sp_: float, sq: float, rho: float) -> NDArray[np.float64]:
    return np.array([[sp_ * sp_, rho * sp_ * sq], [rho * sp_ * sq, sq * sq]], dtype=np.float64)


def rms(error: NDArray[np.complex128]) -> float:
    return float(np.sqrt(np.mean(np.abs(error) ** 2)))


def channel_residuals(fit: WLSResult, obs: ObservationSet) -> NDArray[np.float64]:
    """The whitened residuals of the present channels spread over every channel, 0 elsewhere."""
    assert fit.weighted_residuals is not None
    spread = np.zeros(obs.present.size, dtype=np.float64)
    spread[obs.present] = fit.weighted_residuals
    return spread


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


def test_synchronized_voltage_and_current_phasors_estimate_absolute_angles() -> None:
    lay = pmu_layout()
    validate_phasor_clocks(lay)
    model = two_wire()
    truth = TWO_WIRE_TRUTH * np.exp(0.3j)  # absolute angles: no phase pinned at 0
    clean = compile_operators(model, lay).evaluate(truth)
    obs, meta, w = simulate_corrupted_observations(
        lay, clean, pmu_config(0.0), key=sample(model, 0), sigmas=PMU_SIGMA
    )
    assert (meta.phasor_reference_lost, meta.effective_reference) == (False, "synchronized")
    fit = solve_wls_dense(model, lay, obs, whitening=w, config=HUBER)
    assert fit.status == "ok", fit.failure_reason
    assert fit.v_est is not None
    assert rms(fit.v_est - truth) < 2.0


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
    fit = solve_wls_dense(model, lay, obs, reference=meta.effective_reference, whitening=w)
    assert fit.status == "ambiguous_reference"
    assert fit.v_est is None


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


@pytest.mark.parametrize(
    "noise",
    [{"bias_by_sensor": {"x": math.inf}}, {"sensor_dropout": 1.5}, {"outlier_rate": 2.0},
     {"outlier_scale": -1.0}, {"pq_correlation": 1.0}],
)  # fmt: skip
def test_a_config_that_skipped_validation_is_refused(noise: dict[str, Any]) -> None:
    """``model_construct`` and ``model_copy(update=...)`` skip pydantic's checks: the
    simulator validates the whole config again before drawing anything."""
    cfg = service_config(0.6)
    lay = service_layout(cfg)
    bad = cfg.model_copy(update={"noise": NoiseConfig.model_construct(**noise)})
    with pytest.raises(ValueError, match="noise"):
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


# ---------------------------------------------------------------- robust estimation

FEEDER_SIGMA = {"v": 1.0, "i": 0.5, "p": 50.0, "q": 50.0}


def feeder_layout(model: ElectricalModel) -> MeasurementLayout:
    """29 channels on the 11 free variables of the four-wire feeder: the head reads its phase
    voltages to ground and between phases, every conductor's current and the power sent; bus b1
    its phase-to-neutral voltages and the power on to b2; b2 its line-to-line voltages; each
    phase-to-neutral load is a service meter (voltage, P, Q). Line-to-line voltages pin the
    angles between phases, which the phase-to-neutral readings leave loose."""
    by_sensor: dict[str, list[ChannelSpec]] = {}

    def add(sensor: str, kind: Any, label: str, **location: int) -> None:
        by_sensor.setdefault(sensor, []).append(
            channel(f"{sensor}/{kind}{label}", kind, **location)
        )

    head, mid = "head_scada@s", "head_scada@b1"
    for p, q in ((0, GROUND), (1, GROUND), (2, GROUND), (0, 1), (1, 2), (2, 0)):
        add(head, "v_mag", f"/{p}{q}", node_p=p, node_q=q)
    for c in range(4):
        add(head, "i_mag", f"/c{c}", element_idx=0, terminal=0, conductor_pos=c)
    add(head, "p_terminal", "", element_idx=0, terminal=0)
    add(head, "q_terminal", "", element_idx=0, terminal=0)
    for p, q in ((3, 6), (4, 6), (5, 6), (7, 8), (8, 9), (9, 7)):
        add(mid, "v_mag", f"/{p}{q}", node_p=p, node_q=q)
    add(mid, "p_terminal", "", element_idx=1, terminal=0)
    add(mid, "q_terminal", "", element_idx=1, terminal=0)
    for name, p in (("a", 7), ("b", 8), ("c", 9)):
        for kind in ("v_mag", "p_service", "q_service"):
            add(f"service_meter@{name}", kind, "", node_p=p, node_q=10)
    sensors = tuple(
        SensorSpec(s, "service_meter" if s.startswith("service") else "head_scada", s,
                   tuple(c.channel_id for c in chs))
        for s, chs in by_sensor.items()
    )  # fmt: skip
    channels = tuple(c for chs in by_sensor.values() for c in chs)
    return MeasurementLayout(
        model.network_id, model.variant_id, None, "source_phase_a", sensors, channels
    )


class Feeder:
    """The four-wire feeder, its layout and operators, and a truth state per snapshot."""

    def __init__(self) -> None:
        self.model = feeder()
        self.layout = feeder_layout(self.model)
        self.sigma = np.array([FEEDER_SIGMA[c.kind[0]] for c in self.layout.channels])
        self.compiled: CompiledOperators = compile_operators(self.model, self.layout)

    def truth(self, s: int) -> NDArray[np.complex128]:
        """The unbalanced load currents, each scaled by a factor in [0.6, 1.4]."""
        rng = np.random.default_rng(100 + s)
        return power_flow(self.model, [i * rng.uniform(0.6, 1.4) for i in feeder_currents(False)])

    def observe(
        self, s: int, cfg: MeasurementConfig
    ) -> tuple[NDArray[np.complex128], ObservationSet, Any, WhiteningTransform]:
        truth = self.truth(s)
        clean = self.compiled.evaluate(truth)
        obs, meta, w = simulate_corrupted_observations(
            self.layout, clean, cfg, key=sample(self.model, s), sigmas=self.sigma
        )
        return truth, obs, meta, w

    def estimate(self, obs: ObservationSet, w: WhiteningTransform, loss: Any = "huber") -> Any:
        fit = solve_wls_dense(
            self.model, self.layout, obs, whitening=w, config=WLSConfig(loss=loss)
        )
        assert fit.status == "ok", fit.failure_reason
        return fit


def test_huber_resists_a_gross_error_that_drags_least_squares() -> None:
    """A 15-sigma error on one service voltage, eight snapshots, both losses on the very same
    observations and whitening."""
    net = Feeder()
    target = "service_meter@a/v_mag"
    cfg = study(noise={"bias_by_sensor": {target: 15.0 * FEEDER_SIGMA["v"]}})
    errors = []
    for s in range(8):
        truth, obs, meta, w = net.observe(s, cfg)
        assert np.flatnonzero(meta.bad_data_mask).tolist() == [net.layout.channel_ids.index(target)]
        z = obs.z.copy()
        fits = [net.estimate(obs, w, loss) for loss in ("linear", "huber")]
        np.testing.assert_array_equal(obs.z, z)
        errors.append([rms(f.v_est - truth) for f in fits])
    wls, huber = np.array(errors).T
    assert (huber < wls).all()
    assert huber.mean() < 0.5 * wls.mean()


def test_a_threshold_calibrated_on_validation_flags_test_outliers() -> None:
    """5 % of the readings carry a 15-sigma gross error; the threshold is chosen on 25
    validation snapshots and applied to 25 test snapshots of other states and draws."""
    net = Feeder()
    cfg = study(noise={"outlier_rate": 0.05, "outlier_scale": 15.0})

    def huber_fits(snapshots: range) -> list[tuple[ObservationSet, Any, Any]]:
        out = []
        for s in snapshots:
            _, obs, meta, w = net.observe(s, cfg)
            out.append((obs, channel_residuals(net.estimate(obs, w), obs), meta.bad_data_mask))
        return out

    val, test = huber_fits(range(25)), huber_fits(range(1000, 1025))
    val_args = (
        [np.abs(r) for _, r, _ in val], [o.present for o, _, _ in val], [b for _, _, b in val]
    )  # fmt: skip
    calibrated = calibrate_bad_data_threshold(*val_args)
    assert calibrated.n_val_bad > 10
    totals = np.zeros(4, dtype=np.int64)
    for obs, residuals, bad in test:
        z, present = obs.z.copy(), obs.present.copy()
        flagged = flag_bad_data(residuals, obs.present, threshold=calibrated.threshold)
        assert flagged.shape == present.shape
        assert not (flagged & ~present).any()
        np.testing.assert_array_equal(obs.z, z)  # flags only: nothing changed or deleted
        np.testing.assert_array_equal(obs.present, present)
        assert len(obs.channel_ids) == len(net.layout.channels)
        totals += score_bad_data_detection(flagged, bad, obs.present)
    precision, recall, _ = precision_recall_f1(*map(int, totals[:3]))
    assert totals[0] > 10  # true positives: not vacuous
    assert precision > 0.8
    assert recall > 0.8
    strict = calibrate_bad_data_threshold(*val_args, criterion="fpr", target_fpr=0.01)
    assert strict.val_fpr <= 0.01
    assert strict.criterion == "fpr"


def test_whitened_least_squares_reaches_the_closed_form_gain() -> None:
    """Module doc: two P/Q meters with correlations +0.9 and -0.9; 100 samples."""
    model, rho = two_wire(), 0.9
    lay = layout_of(model, [HEAD_V, METER_P, METER_Q, DUP_P, DUP_Q])
    clean = compile_operators(model, lay).evaluate(TWO_WIRE_TRUTH)
    sigma = np.array([0.01, 50.0, 50.0, 50.0, 50.0])
    blocks = (
        CovarianceBlock((1, 2), pq_cov(50.0, 50.0, rho)),
        CovarianceBlock((3, 4), pq_cov(50.0, 50.0, -rho)),
    )
    plain, whitened = [], []
    for s in range(100):
        obs, _, w = simulate_corrupted_observations(
            lay, clean, study(), key=sample(model, s), sigmas=sigma, extra_blocks=blocks
        )
        for out, whitening in ((plain, None), (whitened, w)):
            fit = solve_wls_dense(model, lay, obs, whitening=whitening)
            assert fit.status == "ok", fit.failure_reason
            assert fit.v_est is not None
            out.append(np.sum(np.abs(fit.v_est - TWO_WIRE_TRUTH) ** 2))
    ratio = np.mean(whitened) / np.mean(plain)
    assert 0.10 < ratio < 0.30, ratio  # 1 - rho² = 0.19


# ---------------------------------------------------------------- solver statuses


def two_wire_observation(
    channels: list[ChannelSpec], present: list[bool] | None = None
) -> tuple[ElectricalModel, MeasurementLayout, ObservationSet]:
    model = two_wire()
    lay = layout_of(model, channels)
    mask = np.ones(len(channels), dtype=np.bool_) if present is None else np.array(present)
    z = np.where(mask, compile_operators(model, lay).evaluate(TWO_WIRE_TRUTH), 0.0)
    sigma = np.ones(len(channels))
    return model, lay, ObservationSet(lay.digest(), lay.channel_ids, z, sigma, mask, mask)


@pytest.mark.parametrize("loss", ["linear", "huber", "soft_l1"])
def test_exact_readings_give_back_the_truth(loss: str) -> None:
    model, lay, obs = two_wire_observation([HEAD_V, METER_P, METER_Q, DUP_P])
    fit = solve_wls_dense(model, lay, obs, config=WLSConfig(loss=loss))  # type: ignore[arg-type]
    assert fit.status == "ok", fit.failure_reason
    assert fit.v_est is not None
    np.testing.assert_allclose(fit.v_est, TWO_WIRE_TRUTH, atol=1e-6)
    assert np.abs(channel_residuals(fit, obs)).max() < 1e-6
    assert fit.max_constraint_residual_a < 1e-9
    assert fit.observability_solution is not None
    assert fit.observability_solution.evaluation_point == "solution"
    assert not fit.v_est.flags.writeable


def test_huber_keeps_a_stiff_switchs_round_off_and_refuses_a_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The robust loss shares the scale-aware constraint check: IEEE 13's 1e7 S switch rounds
    its balances off above 1e-6 A, an estimate is still accepted; 1 A leaking there is not."""
    model, lay, obs, truth = stiff_switch_case()
    fit = solve_wls_dense(model, lay, obs, config=HUBER)
    assert fit.status == "ok", fit.failure_reason
    assert fit.v_est is not None
    assert (np.abs(fit.v_est - truth) / model.base_v()).max() < 1e-6
    leak_at_switch(monkeypatch, 1.0)
    fit = solve_wls_dense(model, lay, obs, config=HUBER)
    assert (fit.status, fit.v_est) == ("invalid_result", None)


def test_failures_are_statuses_not_exceptions() -> None:
    model, lay, obs = two_wire_observation([HEAD_V, METER_P])  # rank 2 < 3: Q lost
    fit = solve_wls_dense(model, lay, obs, config=HUBER)
    assert (fit.status, fit.v_est) == ("rank_deficient", None)
    assert fit.observability_start is not None
    assert fit.observability_start.rank == 2
    model, lay, obs = two_wire_observation([HEAD_V, METER_P, METER_Q], [False, False, False])
    fit = solve_wls_dense(model, lay, obs, config=HUBER)
    assert (fit.status, fit.v_est, fit.weighted_residuals) == ("no_measurements", None, None)
    assert math.isnan(fit.objective)
    model, lay, obs = two_wire_observation([HEAD_V, METER_P, METER_Q])
    assert solve_wls_dense(model, lay, obs, reference="").status == "ambiguous_reference"
    tiny = WLSConfig(loss="huber", max_dense_nodes=2)
    assert solve_wls_dense(model, lay, obs, config=tiny).status == "size_limit"


def test_mismatched_inputs_are_refused() -> None:
    model, lay, obs = two_wire_observation([HEAD_V, METER_P, METER_Q])
    _, other, _ = two_wire_observation([HEAD_V, METER_P, DUP_Q])
    with pytest.raises(ValueError, match="other channels than the layout"):
        solve_wls_dense(model, other, obs)
    partial = WhiteningTransform.from_observations(obs.sigma, np.array([True, True, False]))
    with pytest.raises(ValueError, match="whitening covers"):
        solve_wls_dense(model, lay, obs, whitening=partial)
    for changes in (
        {"loss": "l2"}, {"f_scale": 0.0}, {"ftol": math.nan}, {"max_nfev": 0},
        {"max_dense_nodes": 0},
    ):  # fmt: skip
        with pytest.raises(ValueError, match=next(iter(changes))):
            WLSConfig(**changes)


# ---------------------------------------------------------------- detection and calibration


def test_calibration_picks_the_threshold_by_hand() -> None:
    residuals = [np.array([1.0, 2.0, 3.0, 4.0, 5.0])]
    present = [np.ones(5, dtype=np.bool_)]
    bad = [np.array([False, True, False, False, True])]
    # flag above 1: tp 2, fp 2 -> F1 2/3; above 4: tp 1, fp 0 -> F1 2/3; the larger wins
    f1 = calibrate_bad_data_threshold(residuals, present, bad)
    assert (f1.threshold, f1.val_f1, f1.val_precision, f1.val_recall) == (4.0, 2 / 3, 1.0, 0.5)
    assert (f1.n_val_channels, f1.n_val_bad, f1.val_fpr) == (5, 2, 0.0)
    # fpr: at most 1 of the 3 clean channels flagged; above 2 flags 3 and 4, above 3 only 4
    fpr = calibrate_bad_data_threshold(residuals, present, bad, criterion="fpr", target_fpr=0.34)
    assert (fpr.threshold, fpr.val_fpr) == (3.0, 1 / 3)
    zero = calibrate_bad_data_threshold(residuals, present, bad, criterion="fpr", target_fpr=0.0)
    assert (zero.threshold, zero.val_fpr) == (4.0, 0.0)
    # an absent channel is never counted
    masked = calibrate_bad_data_threshold(
        [np.array([1.0, 2.0, 99.0])],
        [np.array([True, True, False])],
        [np.array([False, True, True])],
    )
    assert (masked.n_val_channels, masked.n_val_bad, masked.threshold) == (2, 1, 1.0)


def test_calibration_refuses_what_it_cannot_score() -> None:
    clean_only = ([np.ones(3)], [np.ones(3, dtype=np.bool_)], [np.zeros(3, dtype=np.bool_)])
    with pytest.raises(ValueError, match="nothing to calibrate"):
        calibrate_bad_data_threshold(*clean_only)
    with pytest.raises(ValueError, match="one residual array"):
        calibrate_bad_data_threshold([], [], [])
    with pytest.raises(ValueError, match="aligned"):
        calibrate_bad_data_threshold(
            [np.ones(3)], [np.ones(3, dtype=np.bool_)], [np.ones(2, dtype=np.bool_)]
        )
    with pytest.raises(ValueError, match="criterion"):
        calibrate_bad_data_threshold(*clean_only, criterion="auc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_fpr"):
        calibrate_bad_data_threshold(*clean_only, criterion="fpr", target_fpr=1.5)


def test_flagging_and_scoring_over_present_channels() -> None:
    residuals = np.array([0.5, -4.0, 9.0, 3.1, 7.0])
    present = np.array([True, True, True, True, False])
    flagged = flag_bad_data(residuals, present, threshold=3.0)
    np.testing.assert_array_equal(flagged, [False, True, True, True, False])
    truth = np.array([False, True, False, True, True])
    assert score_bad_data_detection(flagged, truth, present) == (2, 1, 0, 1)
    assert precision_recall_f1(2, 1, 0) == (2 / 3, 1.0, 0.8)
    assert precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="threshold"):
        flag_bad_data(residuals, present, threshold=-1.0)
    with pytest.raises(ValueError, match="boolean"):
        score_bad_data_detection(flagged, truth.astype(np.int64), present)  # type: ignore[arg-type]
