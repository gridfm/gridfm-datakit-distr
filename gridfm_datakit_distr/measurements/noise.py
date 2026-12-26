"""Measurement errors and instrument outages, drawn reproducibly around the clean readings.

Every draw comes from a :class:`numpy.random.SeedSequence` fixed by the sample and by the
instrument it belongs to, never by the order of the work (the seed tree of
:mod:`gridfm_datakit_distr.model.seeds`):

    sensor outage    SeedSequence(seed, spawn_key=(n0, n1, k, s, tag(DROPOUT_STREAM), r, h0, h1))
    channel error    SeedSequence(seed, spawn_key=(n0, n1, k, s, tag(GAUSSIAN_STREAM), r, h0, h1))

``n0``, ``n1`` are the 32-bit words of the network's
:func:`~gridfm_datakit_distr.model.ids.network_key`, ``k`` the variant index, ``s`` the scenario
index, ``r`` the noise replicate, ``tag(t)`` the 32-bit BLAKE2b digest of the stream name and
``h0``, ``h1`` the 32-bit words of the 64-bit BLAKE2b digest of the sensor id (outage) or of the
channel id (error). The ``scenario_id`` is not in the key: merging datasets renumbers it.

So a draw ignores every other sensor and channel, the share of services metered and the
sigmas: two studies that differ only in those give each common sensor the same outage and each
common channel the same standardized error ``eps ~ N(0, 1)``, read as ``z = clean + sigma * eps``.
A sensor out at a dropout probability is out at every larger one (``u < p``, ``u`` fixed).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.config import MeasurementConfig, NoiseConfig
from gridfm_datakit_distr.measurements.types import (
    ChannelSpec,
    MeasurementLayout,
    ObservationSet,
    SampleKey,
)
from gridfm_datakit_distr.model.ids import network_key

GAUSSIAN_STREAM = "dsse_gaussian_noise"
"""Seed stream of the standardized channel errors."""
DROPOUT_STREAM = "dsse_sensor_dropout"
"""Seed stream of the sensor outages."""
OUTLIER_STREAM = "dsse_outlier"
"""Seed stream reserved for gross errors (not simulated yet)."""
UNSYNCHRONIZED = "unsynchronized"


def _tag(stream: str) -> int:
    """The 32-bit BLAKE2b digest of a stream name (as :mod:`gridfm_datakit_distr.model.seeds`)."""
    return int.from_bytes(hashlib.blake2b(stream.encode("utf-8"), digest_size=4).digest(), "big")


def _rng(seed: int, stream: tuple[int, ...], item_id: str) -> Generator:
    """The generator of one sensor or channel, keyed by its id under a sample's stream."""
    h = int.from_bytes(hashlib.blake2b(item_id.encode("utf-8"), digest_size=8).digest(), "big")
    return default_rng(SeedSequence(seed, spawn_key=(*stream, h >> 32, h & 0xFFFF_FFFF)))


def _frozen(values: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.array(values, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def channel_sigmas(layout: MeasurementLayout, config: MeasurementConfig) -> NDArray[np.float64]:
    """Each channel's standard deviation, in layout order: ``config.head``'s for a head meter
    (``head_scada``, ``pmu``), ``config.services``' for a service meter, by the channel's family
    (voltage, current, active, reactive power). ``ValueError`` for a channel without a positive
    finite sigma (a disabled channel, a sensor kind the config does not describe)."""
    head = config.head
    services = config.services
    by_sensor_kind: dict[str, dict[str, float | None]] = {
        "head_scada": {
            "v": head.voltage_sigma_v,
            "i": head.current_sigma_a,
            "p": head.p_sigma_w,
            "q": head.q_sigma_var,
        },
        "service_meter": {
            "v": services.voltage_sigma_v,
            "p": services.p_sigma_w,
            "q": services.q_sigma_var,
        },
    }
    by_sensor_kind["pmu"] = by_sensor_kind["head_scada"]
    sensor_kind = {s.sensor_id: s.kind for s in layout.sensors}
    out = np.empty(len(layout.channels), dtype=np.float64)
    for i, channel in enumerate(layout.channels):
        kind = sensor_kind[channel.sensor_id]
        sigma = by_sensor_kind.get(kind, {}).get(channel.kind[0])
        if sigma is None or not 0.0 < sigma < math.inf:
            raise ValueError(
                f"channel {channel.channel_id!r}: no positive sigma configured for a "
                f"{channel.kind} channel of a {kind} sensor"
            )
        out[i] = sigma
    return out


@dataclass(frozen=True, slots=True, eq=False)
class SimulationMetadata:
    """How a sample's observations were made: evaluator-side provenance, never shown to an
    estimator. Arrays in layout order, read-only copies."""

    clean_values: NDArray[np.float64]
    """The exact readings ``h(V_true)``."""
    noise_values: NDArray[np.float64]
    """The error added to each reading, ``sigma * eps``; 0 on absent channels."""
    sensor_dropped: tuple[tuple[str, bool], ...]
    """``(sensor id, out)`` of every sensor, in layout order."""
    phasor_reference_lost: bool = False
    """With a ``synchronized`` reference: no synchronized voltage phasor survived the outages."""
    effective_reference: str = ""
    """The angle reference the observations carry: the configured one; ``unsynchronized`` after
    a lost synchronized reference with ``fallback_unsynchronized``; empty after one lost with
    ``fail`` (no usable reference)."""

    def __post_init__(self) -> None:
        for name in ("clean_values", "noise_values"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))


def _check_simulated(noise: NoiseConfig) -> None:
    """``ValueError`` on a noise setting this module does not simulate (never ignored)."""
    unsupported = {
        "bias_by_sensor": bool(noise.bias_by_sensor),
        "outlier_rate": noise.outlier_rate > 0.0,
        "pq_correlation": noise.pq_correlation != 0.0,
    }
    named = [name for name, on in unsupported.items() if on]
    if named:
        raise ValueError(f"noise settings not simulated yet: {', '.join(named)}")


def _reference(
    channels: Sequence[ChannelSpec], present: NDArray[np.bool_], config: MeasurementConfig
) -> tuple[bool, str]:
    """``(phasor_reference_lost, effective_reference)`` of a sample."""
    if config.reference != "synchronized":
        return False, config.reference
    pairs: dict[str, set[tuple[int | None, int | None]]] = {"v_re": set(), "v_im": set()}
    for channel, on in zip(channels, present.tolist(), strict=True):
        if on and channel.kind in pairs:
            pairs[channel.kind].add((channel.node_p, channel.node_q))
    if pairs["v_re"] & pairs["v_im"]:
        return False, config.reference
    if config.noise.phasor_loss_policy == "fallback_unsynchronized":
        return True, UNSYNCHRONIZED
    return True, ""


def simulate_observations(
    layout: MeasurementLayout,
    clean_values: NDArray[np.float64],
    config: MeasurementConfig,
    *,
    key: SampleKey,
    sigmas: NDArray[np.float64] | None = None,
) -> tuple[ObservationSet, SimulationMetadata]:
    """The noisy observations of one sample and how they were made.

    Each sensor is out with probability ``config.noise.sensor_dropout``: all its channels are
    then absent (``present`` and ``sensor_online`` False, ``z`` 0.0), their declared sigma kept.
    Each channel of an online sensor reads ``clean + sigma * eps``, present even when that is
    0.0. Draws as in the module doc, keyed by ``config.seed`` and ``key`` (its network, variant,
    scenario and replicate). ``sigmas``: each channel's (:func:`channel_sigmas` if None)."""
    n = len(layout.channels)
    clean = np.array(clean_values, dtype=np.float64, copy=True)
    if clean.shape != (n,) or not np.isfinite(clean).all():
        raise ValueError(f"clean values must be {n} finite readings, got shape {clean.shape}")
    sigma = channel_sigmas(layout, config) if sigmas is None else np.array(sigmas, np.float64)
    if sigma.shape != (n,) or not (np.isfinite(sigma) & (sigma > 0.0)).all():
        raise ValueError(f"sigmas must be {n} positive finite values")
    if key.network_id != layout.network_id:
        raise ValueError(f"sample of {key.network_id!r} with a layout of {layout.network_id!r}")
    if layout.reference != config.reference:
        raise ValueError(f"layout reference {layout.reference!r} != {config.reference!r}")
    _check_simulated(config.noise)
    net = network_key(key.network_id)
    sample = (net >> 32, net & 0xFFFF_FFFF, key.variant_idx, key.s)

    def stream(name: str) -> tuple[int, ...]:
        return (*sample, _tag(name), key.replicate)

    outage, gaussian = stream(DROPOUT_STREAM), stream(GAUSSIAN_STREAM)
    p = config.noise.sensor_dropout
    dropped = {
        s.sensor_id: bool(_rng(config.seed, outage, s.sensor_id).random() < p)
        for s in layout.sensors
    }
    online = np.array([not dropped[c.sensor_id] for c in layout.channels], dtype=np.bool_)
    eps = np.zeros(n, dtype=np.float64)
    for i, channel in enumerate(layout.channels):
        if online[i]:
            eps[i] = _rng(config.seed, gaussian, channel.channel_id).standard_normal()
    noise = sigma * eps
    observation = ObservationSet(
        layout_digest=layout.digest(),
        channel_ids=layout.channel_ids,
        z=np.where(online, clean + noise, 0.0),
        sigma=sigma,
        present=online,
        sensor_online=online,
    )
    lost, effective = _reference(layout.channels, online, config)
    metadata = SimulationMetadata(
        clean_values=clean,
        noise_values=noise,
        sensor_dropped=tuple(dropped.items()),
        phasor_reference_lost=lost,
        effective_reference=effective,
    )
    return observation, metadata
