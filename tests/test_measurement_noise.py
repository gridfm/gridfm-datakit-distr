"""Tests for the measurement noise: paired draws, outages, true zeros and the phasor reference."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.noise import channel_sigmas, simulate_observations
from gridfm_datakit_distr.measurements.placement import build_measurement_layout, select_services
from gridfm_datakit_distr.measurements.types import (
    ChannelSpec,
    MeasurementLayout,
    ObservationSet,
    SampleKey,
    SensorSpec,
)
from gridfm_datakit_distr.model.electrical import ElectricalModel, Node
from gridfm_datakit_distr.model.ids import network_key
from tests.test_measurement_placement import synthetic_services

N_SERVICES = 20
NETWORK = "net_a"
SERVICES = synthetic_services(N_SERVICES)


def model() -> ElectricalModel:
    """The nodes of the synthetic services: phase a and neutral of buses b00, b01, ..."""
    nodes = []
    for k in range(N_SERVICES):
        bus = f"b{k:02d}"
        nodes += [
            Node(2 * k, bus, "a", f"{bus}.1", 0.23),
            Node(2 * k + 1, bus, "n", f"{bus}.4", 0.23),
        ]
    return ElectricalModel(NETWORK, f"{NETWORK}/v0000", nodes, [])


def config(share: float = 0.3, **changes: Any) -> MeasurementConfig:
    data: dict[str, Any] = {
        "study": "noise",
        "seed": 5,
        "head": {"selector": "none"},
        "services": {"share": share},
        "noise": {"sensor_dropout": 0.3},
    }
    for name, value in changes.items():
        data[name] = {**data[name], **value} if isinstance(value, dict) else value
    return MeasurementConfig.model_validate(data)


def layout(cfg: MeasurementConfig, synchronized: bool = False) -> MeasurementLayout:
    """The services ``cfg``'s share meters (a nested choice), read as ``cfg`` asks."""
    chosen, _ = select_services(
        SERVICES,
        share=cfg.services.share,
        seed=cfg.seed,
        network_id=NETWORK,
        variant_idx=0,
        placement_id=cfg.placement_id,
    )
    return build_measurement_layout(
        model(), reference=cfg.reference, services=chosen, synchronized=synchronized
    )


def clean(lay: MeasurementLayout) -> NDArray[np.float64]:
    """Clean readings fixed by channel id (the same for a channel in every layout)."""
    digest = [hashlib.blake2b(cid.encode(), digest_size=4).digest() for cid in lay.channel_ids]
    return np.array([int.from_bytes(d, "big") % 9500 - 500.0 for d in digest])


def key(**changes: Any) -> SampleKey:
    fields: dict[str, Any] = {
        "network_id": NETWORK,
        "variant_idx": 0,
        "s": 3,
        "study_id": "noise",
        "placement_id": 0,
        "replicate": 0,
        **changes,
    }
    return SampleKey(**fields)


def simulate(
    cfg: MeasurementConfig, lay: MeasurementLayout | None = None, **key_changes: Any
) -> tuple[MeasurementLayout, ObservationSet, dict[str, float], dict[str, bool]]:
    """The layout, observations, standardized errors of present channels and outages."""
    lay = layout(cfg) if lay is None else lay
    obs, meta = simulate_observations(lay, clean(lay), cfg, key=key(**key_changes))
    eps = (obs.z - clean(lay)) / obs.sigma
    errors = {c: float(e) for c, e, on in zip(lay.channel_ids, eps, obs.present, strict=True) if on}
    return lay, obs, errors, dict(meta.sensor_dropped)


def test_a_larger_share_keeps_every_common_draw() -> None:
    """0.30 -> 0.60 -> 1.0: the meters nest, and each common sensor drops out (or not) and each
    common channel reads the same standardized error, whatever the other meters."""
    runs = [simulate(config(share)) for share in (0.3, 0.6, 1.0)]
    for (small, _, eps_small, out_small), (large, _, eps_large, out_large) in pairwise(runs):
        assert set(small.channel_ids) < set(large.channel_ids)
        assert {s: out_large[s] for s in out_small} == out_small
        common = eps_small.keys() & eps_large.keys()
        assert common == eps_small.keys()  # a present channel stays present
        for cid in common:
            assert eps_small[cid] == pytest.approx(eps_large[cid], rel=1e-12, abs=1e-12)
    _, obs, _, out = runs[-1]
    assert 0 < sum(out.values()) < len(out)  # some sensors out, some online: not vacuous
    assert 0 < obs.present.sum() < obs.present.size


def test_another_sigma_keeps_the_standardized_errors() -> None:
    base = config(0.6)
    wide = config(0.6, services={"voltage_sigma_v": 7.0, "p_sigma_w": 400.0, "q_sigma_var": 3.0})
    lay, obs, eps, out = simulate(base)
    lay_w, obs_w, eps_w, out_w = simulate(wide)
    assert lay_w == lay
    assert out_w == out
    assert not np.allclose(obs_w.sigma, obs.sigma)
    assert eps_w.keys() == eps.keys()
    for cid, e in eps.items():
        assert eps_w[cid] == pytest.approx(e, rel=1e-12, abs=1e-12)


def test_draws_replay_ignore_the_channel_order_and_follow_the_key() -> None:
    cfg = config(1.0)
    lay, obs, eps, out = simulate(cfg)
    _, again, _, _ = simulate(cfg)
    np.testing.assert_array_equal(again.z, obs.z)
    reversed_layout = replace(lay, sensors=lay.sensors[::-1], channels=lay.channels[::-1])
    _, back, eps_back, out_back = simulate(cfg, reversed_layout)
    assert eps_back == eps
    assert out_back == out
    np.testing.assert_array_equal(back.z, obs.z[::-1])
    for changes in ({"replicate": 1}, {"s": 4}, {"variant_idx": 1}):
        _, _, eps_other, out_other = simulate(cfg, **changes)
        common = eps.keys() & eps_other.keys()
        assert common
        assert all(eps_other[cid] != eps[cid] for cid in common), changes
        assert out_other != out, changes
    # neither the study nor the placement id moves the noise of a sensor that both meter
    _, _, eps_study, _ = simulate(cfg, study_id="other", placement_id=3)
    assert eps_study == eps


def test_the_seed_tree_is_the_documented_one() -> None:
    """Each outage and error is the draw of the module doc's sequence: the sample's network,
    variant, scenario and replicate, the stream's tag, the sensor's or channel's id."""
    cfg = config(1.0, noise={"sensor_dropout": 0.5})
    lay = layout(cfg)
    obs, meta = simulate_observations(
        lay, clean(lay), cfg, key=key(variant_idx=2, s=9, replicate=4)
    )
    net = network_key(NETWORK)

    def draw(stream: str, item: str) -> np.random.Generator:
        tag = int.from_bytes(hashlib.blake2b(stream.encode(), digest_size=4).digest(), "big")
        h = int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8).digest(), "big")
        words = (net >> 32, net & 0xFFFF_FFFF, 2, 9, tag, 4, h >> 32, h & 0xFFFF_FFFF)
        return np.random.default_rng(np.random.SeedSequence(cfg.seed, spawn_key=words))

    for sensor_id, out in meta.sensor_dropped:
        assert out == (draw("dsse_sensor_dropout", sensor_id).random() < 0.5)
    assert any(out for _, out in meta.sensor_dropped)
    for i, channel in enumerate(lay.channels):
        if obs.present[i]:
            eps = draw("dsse_gaussian_noise", channel.channel_id).standard_normal()
            assert meta.noise_values[i] == obs.sigma[i] * eps


def test_a_true_zero_is_present_and_an_absent_channel_reads_zero() -> None:
    """A reading of exactly 0.0 is a measurement (present); an absent channel also reads 0.0,
    and only ``present`` tells them apart."""
    cfg = config(1.0)
    lay = layout(cfg)
    obs, meta = simulate_observations(lay, clean(lay), cfg, key=key())
    zeroed = -meta.noise_values  # clean + noise == 0.0 exactly on present channels
    obs0, meta0 = simulate_observations(lay, zeroed, cfg, key=key())
    np.testing.assert_array_equal(obs0.present, obs.present)
    assert (obs0.z == 0.0).all()
    assert obs0.present.any()
    assert (~obs0.present).any()
    assert (obs0.sigma > 0).all()
    np.testing.assert_array_equal(meta0.noise_values, meta.noise_values)
    absent = ~obs.present
    assert (obs.z[absent] == 0.0).all()
    assert (meta.noise_values[absent] == 0.0).all()
    assert not obs.sensor_online[absent].any()
    assert obs.sensor_online[obs.present].all()
    with pytest.raises(ValueError, match="read-only"):
        meta.clean_values[0] = 1.0


def test_a_full_outage() -> None:
    cfg = config(1.0, noise={"sensor_dropout": 1.0})
    lay, obs, eps, out = simulate(cfg)
    assert not obs.present.any()
    assert not obs.sensor_online.any()
    assert (obs.z == 0.0).all()
    assert (obs.sigma > 0).all()
    assert eps == {}
    assert len(out) == len(lay.sensors) == N_SERVICES
    assert all(out.values())


def test_standardized_errors_and_outages_follow_their_laws() -> None:
    """2,000 samples of one meter: errors of mean 0 and standard deviation 1, uncorrelated
    between channels, and outages at the configured rate, each within four standard errors."""
    p = 0.25
    cfg = config(1.0, noise={"sensor_dropout": p})
    full = layout(cfg)
    meter = full.sensors[0]
    lay = replace(
        full,
        sensors=(meter,),
        channels=tuple(c for c in full.channels if c.sensor_id == meter.sensor_id),
    )
    n_samples = 2000
    eps, out = [], []
    for s in range(n_samples):
        _, _, errors, dropped = simulate(cfg, lay, s=s)
        out.append(dropped[meter.sensor_id])
        if errors:
            eps.append([errors[c] for c in lay.channel_ids])
    e = np.array(eps)
    n = e.size
    assert abs(np.mean(out) - p) < 4 * np.sqrt(p * (1 - p) / n_samples)
    assert abs(e.mean()) < 4 / np.sqrt(n)
    assert abs(e.std() - 1.0) < 4 / np.sqrt(2 * n)
    corr = np.corrcoef(e.T)
    off = corr[~np.eye(len(lay.channels), dtype=bool)]
    assert np.abs(off).max() < 4 / np.sqrt(len(e))


@pytest.mark.parametrize(
    ("policy", "effective"), [("fail", ""), ("fallback_unsynchronized", "unsynchronized")]
)
def test_a_lost_synchronized_reference_follows_the_policy(policy: str, effective: str) -> None:
    sync = {"reference": "synchronized", "services": {"synchronized_phasor": True}}
    online = config(1.0, **sync, noise={"sensor_dropout": 0.0, "phasor_loss_policy": policy})
    lay = layout(online, synchronized=True)
    assert {"v_re", "v_im"} <= {c.kind for c in lay.channels}
    _, meta = simulate_observations(lay, clean(lay), online, key=key())
    assert not meta.phasor_reference_lost
    assert meta.effective_reference == "synchronized"
    dark = online.with_updates(noise={"sensor_dropout": 1.0, "phasor_loss_policy": policy})
    _, meta = simulate_observations(lay, clean(lay), dark, key=key())
    assert meta.phasor_reference_lost
    assert meta.effective_reference == effective
    # an unsynchronized study has no phasor reference to lose
    _, meta = simulate_observations(
        layout(config(1.0)),
        clean(layout(config(1.0))),
        config(1.0, noise={"sensor_dropout": 1.0}),
        key=key(),
    )
    assert not meta.phasor_reference_lost
    assert meta.effective_reference == "source_phase_a"


def test_channel_sigmas_by_meter_and_family() -> None:
    head = SensorSpec("head", "head_scada", "h", ("head/i", "head/p"))
    meter = SensorSpec("m", "service_meter", "s", ("m/v", "m/q"))
    channels = (
        ChannelSpec("head/i", "head", "i_mag", "A", element_idx=0, terminal=0, conductor_pos=1),
        ChannelSpec("head/p", "head", "p_terminal", "W", element_idx=0, terminal=0),
        ChannelSpec("m/v", "m", "v_mag", "V", node_p=0, node_q=1),
        ChannelSpec("m/q", "m", "q_service", "var", node_p=0, node_q=1),
    )
    lay = MeasurementLayout(
        NETWORK, f"{NETWORK}/v0000", None, "source_phase_a", (head, meter), channels
    )
    cfg = config(1.0, head={"selector": "unique", "current_sigma_a": 0.7, "p_sigma_w": 90.0},
                 services={"voltage_sigma_v": 2.0, "q_sigma_var": 11.0})  # fmt: skip
    assert channel_sigmas(lay, cfg).tolist() == [0.7, 90.0, 2.0, 11.0]
    with pytest.raises(ValueError, match="no positive sigma configured for a i_mag channel"):
        channel_sigmas(lay, cfg.with_updates(head={"selector": "unique", "current_sigma_a": None}))
    pseudo = replace(lay, sensors=(head, replace(meter, kind="pseudo")))
    with pytest.raises(ValueError, match="of a pseudo sensor"):
        channel_sigmas(pseudo, cfg)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"noise": {"outlier_rate": 0.1}}, "not simulated yet: outlier_rate"),
        ({"noise": {"pq_correlation": 0.5}}, "not simulated yet: pq_correlation"),
        ({"noise": {"bias_by_sensor": {"x": 1.0}}}, "not simulated yet: bias_by_sensor"),
        ({"reference": "source_phase_b"}, "layout reference"),
    ],
)
def test_settings_that_are_not_simulated_are_refused(change: dict[str, Any], match: str) -> None:
    lay = layout(config(1.0))
    with pytest.raises(ValueError, match=match):
        simulate_observations(lay, clean(lay), config(1.0, **change), key=key())


def test_inputs_are_checked() -> None:
    cfg = config(1.0)
    lay = layout(cfg)
    values = clean(lay)
    with pytest.raises(ValueError, match="clean values"):
        simulate_observations(lay, values[:-1], cfg, key=key())
    with pytest.raises(ValueError, match="clean values"):
        simulate_observations(lay, np.full_like(values, np.nan), cfg, key=key())
    with pytest.raises(ValueError, match="sigmas"):
        simulate_observations(lay, values, cfg, key=key(), sigmas=np.zeros_like(values))
    with pytest.raises(ValueError, match="layout of 'net_a'"):
        simulate_observations(lay, values, cfg, key=key(network_id="net_b"))
    sigmas = np.full_like(values, 3.0)
    obs, _ = simulate_observations(lay, values, cfg, key=key(), sigmas=sigmas)
    assert (obs.sigma == 3.0).all()
