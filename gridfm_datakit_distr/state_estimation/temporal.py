"""Causal trajectory state estimation: a stateless snapshot estimator and a rolling one, both
fed the same :class:`~gridfm_datakit_distr.measurements.temporal_types.CausalStepFrame`, so the
two compare head to head.

Causal boundary. A frame at query time ``t`` holds only readings that have arrived and whose
interval has ended by ``t``. It is assumed to carry every such reading still of use (at least
those observed within ``max_staleness_s``): the estimators keep no reading of their own. The only
state carried from one step to the next is the last successful estimate (voltages, time and
network). An estimate at ``t`` is therefore a deterministic function of the frames up to ``t``:
changing a later frame changes no earlier estimate, bit for bit.

Snapshot. :class:`CausalSnapshotEstimator` reads only the present instantaneous readings
observed at ``t`` itself (zero delay): a delayed SCADA reading or a smart-meter interval is never
available to it. It keeps nothing between steps.

Rolling. :class:`CausalRollingEstimator` reads, per channel, the most recent present reading
observed within ``max_staleness_s`` of ``t`` (``t - obs_time_s``), its standard deviation
inflated by how far its information lies from ``t``, ``sigma_eff = hypot(sigma, drift * age)``:

- instantaneous: ``age = t - obs_time_s``;
- interval-average power, and aggregated voltage (read onto ``v_mag``): ``age`` from the window's
  midpoint, the instant an average represents; ``sigma`` times ``partial_window_sigma_scale`` on
  a partial window;
- energy: the window's average power, ``E * 3600 / covered_duration_s`` (W from Wh, var from
  varh), its ``sigma`` likewise, then as an interval average.

``drift`` is the channel unit's rate (V/s, A/s, W/s, var/s). One reading per channel: the most
recent effective time wins, then a direct average over an energy of the same window (never
both), then the later reading in the frame.

Memory. The last successful estimate, at most ``max_memory_age_s`` old and of the same network,
variant and node count, warm-starts the solve, and gives temporal priors (``is_prior``) where the
readings leave a service's ``P``, ``Q`` or ``|U|`` unread: the previous estimate's value, read by
the service meter's own operator at the previous state's admittance, with
``sigma = hypot(prior_sigma, drift * dt)`` (a random walk over ``dt``). A failed step leaves the
memory as it was; another network or variant drops it to a flat start.

Training priors. Both estimators append the pseudo-measurements of a fitted
:class:`~gridfm_datakit_distr.state_estimation.priors.PseudoMeasurementModel` to every service
left without a power reading or a temporal prior.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.operators import compile_operators
from gridfm_datakit_distr.measurements.placement import enumerate_service_points
from gridfm_datakit_distr.measurements.temporal_types import (
    INSTANTANEOUS_QUANTITIES,
    CausalStepFrame,
    QuantityKind,
    TemporalKey,
    TemporalReading,
)
from gridfm_datakit_distr.measurements.types import (
    CHANNEL_UNITS,
    ChannelKind,
    ChannelSpec,
    ChannelUnit,
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    SensorSpec,
)
from gridfm_datakit_distr.state_estimation.constraints import model_from_measurement_data
from gridfm_datakit_distr.state_estimation.priors import (
    PseudoMeasurementModel,
    augment_with_priors,
)
from gridfm_datakit_distr.state_estimation.sparse import SparseWLSConfig, solve_wls_sparse
from gridfm_datakit_distr.state_estimation.wls import WLSConfig, WLSStatus, solve_wls_dense

TemporalSolverKind = Literal["dense", "sparse"]
_Source = Literal["fresh", "delayed", "interval", "energy"]

ASSIMILATED_UNITS: dict[QuantityKind, ChannelUnit] = {
    "instantaneous_v": "V",
    "instantaneous_i": "A",
    "instantaneous_w": "W",
    "instantaneous_var": "var",
    "interval_avg_w": "W",
    "interval_avg_var": "var",
    "active_energy_wh": "W",
    "reactive_energy_varh": "var",
    "interval_v_rms": "V",
    "interval_v_mean": "V",
}
"""The unit of the channel each quantity is read onto (an energy as its average power)."""
ENERGY_QUANTITIES: frozenset[QuantityKind] = frozenset({"active_energy_wh", "reactive_energy_varh"})
AGGREGATED_VOLTAGES: frozenset[QuantityKind] = frozenset({"interval_v_rms", "interval_v_mean"})
SECONDS_PER_HOUR = 3600.0
TEMPORAL_SENSOR_PREFIX = "temporal:"
"""Sensor id prefix of a temporal prior, ``temporal:{service_id}``."""
_PRIOR_KINDS = frozenset({"p_pseudo", "q_pseudo"})
_DRIFTS: dict[ChannelUnit, str] = {
    "V": "v_drift_v_per_s",
    "A": "i_drift_a_per_s",
    "W": "p_drift_w_per_s",
    "var": "q_drift_var_per_s",
}


def _check_solver(solver: str) -> None:
    if solver not in get_args(TemporalSolverKind):
        raise ValueError(f"solver must be one of {get_args(TemporalSolverKind)}, not {solver!r}")


@dataclass(frozen=True, slots=True)
class RollingEstimatorConfig:
    """Settings of :class:`CausalRollingEstimator` (module doc): times in s, drifts the
    staleness inflation rates by channel unit, prior sigmas the base process noise of a
    temporal prior."""

    solver: TemporalSolverKind = "sparse"
    max_staleness_s: int = 1800
    max_memory_age_s: int = 1800
    use_temporal_priors: bool = True
    use_warm_start: bool = True
    v_drift_v_per_s: float = 0.005
    i_drift_a_per_s: float = 0.01
    p_drift_w_per_s: float = 1.0
    q_drift_var_per_s: float = 0.5
    temporal_prior_p_sigma_w: float = 300.0
    temporal_prior_q_sigma_var: float = 150.0
    temporal_prior_v_sigma_v: float = 2.0
    partial_window_sigma_scale: float = 1.5
    dense_config: WLSConfig | None = None
    sparse_config: SparseWLSConfig | None = None

    def __post_init__(self) -> None:
        _check_solver(self.solver)
        for name in ("max_staleness_s", "max_memory_age_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in _DRIFTS.values():
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        for unit in ("p_sigma_w", "q_sigma_var", "v_sigma_v"):
            value = getattr(self, f"temporal_prior_{unit}")
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"temporal_prior_{unit} must be finite and > 0, got {value}")
        scale = self.partial_window_sigma_scale
        if not (math.isfinite(scale) and scale >= 1.0):
            raise ValueError(f"partial_window_sigma_scale must be finite and >= 1, got {scale}")


@dataclass(frozen=True, slots=True, eq=False)
class RollingMemory:
    """The strictly-past state a rolling step may carry over: a successful estimate's node
    voltages (V, read-only), its query time (s) and the network it was made on."""

    time_s: int
    v_est: NDArray[np.complex128]
    network: NetworkMeasurementData

    def __post_init__(self) -> None:
        v = np.array(self.v_est, dtype=np.complex128, copy=True)
        if v.shape != (self.network.n_nodes,):
            raise ValueError(f"v_est must have shape ({self.network.n_nodes},), got {v.shape}")
        v.flags.writeable = False
        object.__setattr__(self, "v_est", v)


@dataclass(frozen=True, slots=True)
class RollingAssimilationInfo:
    """What one rolling step read: readings by source, temporal priors added, the effective
    ages (s; NaN without a reading) and whether the previous estimate warm-starts the solve."""

    n_fresh_instantaneous: int
    n_delayed_instantaneous: int
    n_interval_readings: int
    n_energy_converted: int
    n_temporal_priors: int
    max_age_s: float
    mean_age_s: float
    used_warm_start: bool

    @property
    def n_readings(self) -> int:
        """Readings assimilated, one per channel (priors excluded)."""
        return (
            self.n_fresh_instantaneous
            + self.n_delayed_instantaneous
            + self.n_interval_readings
            + self.n_energy_converted
        )


@dataclass(frozen=True, slots=True, eq=False)
class TemporalStepEstimate:
    """One step of a causal trajectory estimate; ``v_est`` (V) only when ``status`` is ``ok``.
    Reading ages are the effective ones of the module doc (NaN without a reading)."""

    key: TemporalKey
    query_time_s: int
    status: WLSStatus
    v_est: NDArray[np.complex128] | None
    wall_time_s: float
    n_used_readings: int
    max_reading_age_s: float
    mean_reading_age_s: float
    used_warm_start: bool
    used_temporal_priors: bool
    failure_reason: str | None = None


def _position(frame: CausalStepFrame, positions: dict[str, int], r: TemporalReading) -> int:
    """The layout position ``r`` is read onto; ``ValueError`` if it does not belong there."""
    if (r.network_id, r.variant_idx, r.trajectory_id) != _trajectory(frame.key)[:3]:
        raise ValueError(f"reading of {r.channel_id!r} belongs to another trajectory")
    i = positions.get(r.channel_id)
    if i is None:
        raise ValueError(f"reading of channel {r.channel_id!r}, not in the frame's layout")
    kind = frame.layout.channels[i].kind
    fits = r.channel_kind == kind and CHANNEL_UNITS[kind] == ASSIMILATED_UNITS[r.quantity_kind]
    if not fits or (r.quantity_kind in AGGREGATED_VOLTAGES and kind != "v_mag"):
        raise ValueError(f"a {r.quantity_kind} reading cannot be read onto {kind} {r.channel_id!r}")
    return i


def _positions(frame: CausalStepFrame) -> dict[str, int]:
    return {cid: i for i, cid in enumerate(frame.layout.channel_ids)}


def _observation(
    layout: MeasurementLayout,
    z: NDArray[np.float64],
    sigma: NDArray[np.float64],
    present: NDArray[np.bool_],
) -> ObservationSet:
    return ObservationSet(
        layout_digest=layout.digest(),
        channel_ids=layout.channel_ids,
        z=np.where(present, z, 0.0),
        sigma=np.where(present, sigma, 0.0),
        present=present,
        sensor_online=present.copy(),
    )


def build_snapshot_observation(
    frame: CausalStepFrame,
) -> tuple[MeasurementLayout, ObservationSet, int]:
    """The frame's layout, the observation of its present instantaneous readings observed at
    the query time itself (the later one in the frame on a repeat), and how many channels they
    fill. Every reading is checked against the layout (``ValueError``)."""
    positions = _positions(frame)
    n = len(positions)
    z, sigma = np.zeros(n), np.zeros(n)
    present = np.zeros(n, dtype=np.bool_)
    for r in frame.arrived_readings:
        i = _position(frame, positions, r)
        now = r.quantity_kind in INSTANTANEOUS_QUANTITIES and r.obs_time_s == frame.query_time_s
        if r.present and now:
            z[i], sigma[i], present[i] = r.value, r.sigma, True
    return frame.layout, _observation(frame.layout, z, sigma, present), int(present.sum())


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A reading as read at the query time: value, inflated sigma, effective age (s)."""

    value: float
    sigma: float
    age_s: float
    source: _Source


def _candidate(
    r: TemporalReading, unit: ChannelUnit, t: int, cfg: RollingEstimatorConfig
) -> _Candidate:
    value, sigma = r.value, r.sigma
    source: _Source
    if r.quantity_kind in INSTANTANEOUS_QUANTITIES:
        age = float(t - r.obs_time_s)
        source = "fresh" if age == 0 else "delayed"
    else:
        age = max(0.0, t - 0.5 * (r.interval_start_s + r.interval_end_s))
        source = "interval"
        if r.quantity_kind in ENERGY_QUANTITIES:
            per_hour = SECONDS_PER_HOUR / r.covered_duration_s
            value, sigma, source = value * per_hour, sigma * per_hour, "energy"
        if r.is_partial:
            sigma *= cfg.partial_window_sigma_scale
    drift: float = getattr(cfg, _DRIFTS[unit])
    return _Candidate(value, math.hypot(sigma, drift * age), age, source)


def _latest(frame: CausalStepFrame, cfg: RollingEstimatorConfig) -> dict[int, _Candidate]:
    """Per layout position, the reading the module doc picks among the fresh-enough ones."""
    positions = _positions(frame)
    best: dict[int, tuple[tuple[float, bool, int], _Candidate]] = {}
    for order, r in enumerate(frame.arrived_readings):
        i = _position(frame, positions, r)
        if not r.present or frame.query_time_s - r.obs_time_s > cfg.max_staleness_s:
            continue
        unit = CHANNEL_UNITS[frame.layout.channels[i].kind]
        c = _candidate(r, unit, frame.query_time_s, cfg)
        rank = (-c.age_s, c.source != "energy", order)
        if i not in best or rank > best[i][0]:
            best[i] = (rank, c)
    return {i: c for i, (_, c) in best.items()}


def _usable(
    frame: CausalStepFrame, prev: RollingMemory | None, cfg: RollingEstimatorConfig
) -> RollingMemory | None:
    """``prev`` if young enough, of the frame's topology and finite; ``ValueError`` if it is
    not strictly before the query time."""
    if prev is None:
        return None
    if prev.time_s >= frame.query_time_s:
        raise ValueError(
            f"causality violation: memory of {prev.time_s} s at query time {frame.query_time_s} s"
        )
    net, old = frame.network, prev.network
    topology = (net.network_id, net.variant_id, net.n_nodes)
    same = (old.network_id, old.variant_id, old.n_nodes) == topology
    young = frame.query_time_s - prev.time_s <= cfg.max_memory_age_s
    return prev if same and young and bool(np.isfinite(prev.v_est).all()) else None


def _read_kinds(
    layout: MeasurementLayout, observation: ObservationSet
) -> set[tuple[str, int | None, int | None]]:
    channels = zip(layout.channels, observation.present.tolist(), strict=True)
    return {(c.kind, c.node_p, c.node_q) for c, on in channels if on}


def _temporal_priors(
    frame: CausalStepFrame,
    layout: MeasurementLayout,
    observation: ObservationSet,
    prev: RollingMemory,
    cfg: RollingEstimatorConfig,
) -> tuple[MeasurementLayout, ObservationSet, int]:
    """``layout`` and ``observation`` with the temporal priors of ``prev`` appended after
    every channel (module doc), and their count."""
    dt = frame.query_time_s - prev.time_s

    def walk(base: float, rate: float) -> float:
        return math.hypot(base, rate * dt)

    wanted: tuple[tuple[str, ChannelKind, float], ...] = (
        ("p_service", "p_pseudo", walk(cfg.temporal_prior_p_sigma_w, cfg.p_drift_w_per_s)),
        ("q_service", "q_pseudo", walk(cfg.temporal_prior_q_sigma_var, cfg.q_drift_var_per_s)),
        ("v_mag", "v_mag", walk(cfg.temporal_prior_v_sigma_v, cfg.v_drift_v_per_s)),
    )
    read = _read_kinds(layout, observation)
    model = model_from_measurement_data(frame.network, layout=layout)
    services, _ = enumerate_service_points(model)
    sensors: list[SensorSpec] = []
    channels: list[ChannelSpec] = []
    sigma: list[float] = []
    for s in services:
        kinds = [
            (kind, sd) for meter, kind, sd in wanted if (meter, s.node_p, s.node_q) not in read
        ]
        if not kinds:
            continue
        sensor_id = f"{TEMPORAL_SENSOR_PREFIX}{s.service_id}"
        added = [
            ChannelSpec(f"{sensor_id}/{kind}", sensor_id, kind, CHANNEL_UNITS[kind],
                        node_p=s.node_p, node_q=s.node_q, is_prior=True)
            for kind, _ in kinds
        ]  # fmt: skip
        sensors.append(
            SensorSpec(sensor_id, "pseudo", s.service_id, tuple(c.channel_id for c in added),
                       multiplicity=s.multiplicity, element_indices=s.all_element_indices,
                       node_p=s.node_p, node_q=s.node_q)
        )  # fmt: skip
        channels += added
        sigma += [sd for _, sd in kinds]
    if not channels:
        return layout, observation, 0
    only = replace(layout, sensors=tuple(sensors), channels=tuple(channels), exclusions=())
    then = model_from_measurement_data(prev.network, layout=only)
    z = compile_operators(then, only, y_state=prev.network.y_state).evaluate(prev.v_est)
    merged = replace(
        layout, sensors=layout.sensors + only.sensors, channels=layout.channels + only.channels
    )
    on = np.ones(len(channels), dtype=np.bool_)
    out = ObservationSet(
        layout_digest=merged.digest(),
        channel_ids=merged.channel_ids,
        z=np.concatenate([observation.z, z]),
        sigma=np.concatenate([observation.sigma, np.array(sigma, dtype=np.float64)]),
        present=np.concatenate([observation.present, on]),
        sensor_online=np.concatenate([observation.sensor_online, on]),
    )
    return merged, out, len(channels)


def build_rolling_observation(
    frame: CausalStepFrame,
    *,
    config: RollingEstimatorConfig,
    prev_state: RollingMemory | None = None,
) -> tuple[MeasurementLayout, ObservationSet, RollingAssimilationInfo]:
    """The layout and observation a rolling step solves (module doc): the frame's channels
    filled from its freshest readings, then the temporal priors of ``prev_state`` when it is
    usable. ``ValueError`` on a reading that does not fit the layout, or a ``prev_state`` not
    strictly before the query time."""
    chosen = _latest(frame, config)
    n = len(frame.layout.channels)
    z, sigma = np.zeros(n), np.zeros(n)
    present = np.zeros(n, dtype=np.bool_)
    for i, c in chosen.items():
        z[i], sigma[i], present[i] = c.value, c.sigma, True
    layout, observation = frame.layout, _observation(frame.layout, z, sigma, present)
    memory = _usable(frame, prev_state, config)
    n_priors = 0
    if memory is not None and config.use_temporal_priors:
        layout, observation, n_priors = _temporal_priors(frame, layout, observation, memory, config)
    ages = [c.age_s for c in chosen.values()]
    counts = Counter(c.source for c in chosen.values())
    info = RollingAssimilationInfo(
        n_fresh_instantaneous=counts["fresh"],
        n_delayed_instantaneous=counts["delayed"],
        n_interval_readings=counts["interval"],
        n_energy_converted=counts["energy"],
        n_temporal_priors=n_priors,
        max_age_s=max(ages) if ages else math.nan,
        mean_age_s=math.fsum(ages) / len(ages) if ages else math.nan,
        used_warm_start=memory is not None and config.use_warm_start,
    )
    return layout, observation, info


def _with_training_priors(
    frame: CausalStepFrame,
    layout: MeasurementLayout,
    observation: ObservationSet,
    priors: PseudoMeasurementModel | None,
) -> tuple[MeasurementLayout, ObservationSet]:
    """The training priors appended to every service without a present power reading or a
    present ``p_pseudo`` / ``q_pseudo`` channel (a temporal prior)."""
    if priors is None:
        return layout, observation
    covered = {(p, q) for kind, p, q in _read_kinds(layout, observation) if kind in _PRIOR_KINDS}
    model = model_from_measurement_data(frame.network, layout=layout)
    services, _ = enumerate_service_points(model)
    open_ = [s for s in services if (s.node_p, s.node_q) not in covered]
    out = augment_with_priors(layout, observation, open_, priors, network_id=layout.network_id)
    return out.layout, out.observation


def _solve(
    frame: CausalStepFrame,
    layout: MeasurementLayout,
    observation: ObservationSet,
    solver: TemporalSolverKind,
    configs: tuple[WLSConfig | None, SparseWLSConfig | None],
    initial_v: NDArray[np.complex128] | None,
) -> tuple[WLSStatus, NDArray[np.complex128] | None, str | None]:
    if solver == "dense":
        d = solve_wls_dense(frame.network, layout, observation, reference=frame.reference,
                            config=configs[0], initial_v=initial_v)  # fmt: skip
        return d.status, d.v_est, d.failure_reason
    s = solve_wls_sparse(frame.network, layout, observation, reference=frame.reference,
                         config=configs[1], initial_v=initial_v)  # fmt: skip
    return s.status, s.v_est, s.failure_reason


_Trajectory = tuple[str, int, int, str, int, int]


def _trajectory(key: TemporalKey) -> _Trajectory:
    """Every field of ``key`` but the step."""
    return (key.network_id, key.variant_idx, key.trajectory_id, key.study_id, key.placement_id,
            key.replicate)  # fmt: skip


def _check_trajectory(frames: Sequence[CausalStepFrame]) -> None:
    """``ValueError`` unless ``frames`` are of one trajectory, in increasing query time."""
    for a, b in pairwise(frames):
        if _trajectory(a.key) != _trajectory(b.key):
            raise ValueError(f"frames of two trajectories: {a.key} and {b.key}")
        if b.query_time_s <= a.query_time_s:
            raise ValueError(
                f"query times must increase along a trajectory: {a.query_time_s} s, "
                f"then {b.query_time_s} s"
            )


@dataclass(frozen=True, slots=True)
class CausalSnapshotEstimator:
    """Stateless WLS of each frame's zero-delay instantaneous readings (module doc), with the
    given solver and its settings."""

    solver: TemporalSolverKind = "sparse"
    dense_config: WLSConfig | None = None
    sparse_config: SparseWLSConfig | None = None

    def __post_init__(self) -> None:
        _check_solver(self.solver)

    def estimate_step(
        self, frame: CausalStepFrame, *, priors: PseudoMeasurementModel | None = None
    ) -> TemporalStepEstimate:
        """The estimate at the frame's query time; solver failures are a status."""
        start = time.perf_counter()
        layout, observation, n_used = build_snapshot_observation(frame)
        layout, observation = _with_training_priors(frame, layout, observation, priors)
        configs = (self.dense_config, self.sparse_config)
        status, v, reason = _solve(frame, layout, observation, self.solver, configs, None)
        age = 0.0 if n_used else math.nan
        return TemporalStepEstimate(
            key=frame.key,
            query_time_s=frame.query_time_s,
            status=status,
            v_est=v,
            wall_time_s=time.perf_counter() - start,
            n_used_readings=n_used,
            max_reading_age_s=age,
            mean_reading_age_s=age,
            used_warm_start=False,
            used_temporal_priors=False,
            failure_reason=reason,
        )

    def estimate_trajectory(
        self, frames: Sequence[CausalStepFrame], *, priors: PseudoMeasurementModel | None = None
    ) -> list[TemporalStepEstimate]:
        """:meth:`estimate_step` on each frame of one trajectory, in increasing query time."""
        _check_trajectory(frames)
        return [self.estimate_step(frame, priors=priors) for frame in frames]


class CausalRollingEstimator:
    """WLS of each frame's freshest readings, carrying the last successful estimate forward as
    warm start and temporal priors (module doc). Steps of one trajectory must come in
    increasing query time; a frame of another trajectory starts afresh."""

    def __init__(self, config: RollingEstimatorConfig | None = None) -> None:
        self.config = config if config is not None else RollingEstimatorConfig()
        self._memory: RollingMemory | None = None
        self._cursor: tuple[_Trajectory, int] | None = None
        """The current trajectory and its last query time."""

    @property
    def memory(self) -> RollingMemory | None:
        """The last successful estimate of the current trajectory, if any."""
        return self._memory

    def reset(self) -> None:
        """Forget the current trajectory."""
        self._memory, self._cursor = None, None

    def estimate_step(
        self, frame: CausalStepFrame, *, priors: PseudoMeasurementModel | None = None
    ) -> TemporalStepEstimate:
        """The estimate at the frame's query time; solver failures are a status and leave the
        memory unchanged. ``ValueError`` on a query time not after the trajectory's last."""
        start = time.perf_counter()
        trajectory = _trajectory(frame.key)
        if self._cursor is None or self._cursor[0] != trajectory:
            self.reset()
        elif frame.query_time_s <= self._cursor[1]:
            raise ValueError(f"query time {frame.query_time_s} s is not after {self._cursor[1]} s")
        cfg, memory = self.config, self._memory
        layout, observation, info = build_rolling_observation(frame, config=cfg, prev_state=memory)
        layout, observation = _with_training_priors(frame, layout, observation, priors)
        initial_v = memory.v_est if info.used_warm_start and memory is not None else None
        configs = (cfg.dense_config, cfg.sparse_config)
        status, v, reason = _solve(frame, layout, observation, cfg.solver, configs, initial_v)
        self._cursor = (trajectory, frame.query_time_s)
        if v is not None:
            self._memory = RollingMemory(frame.query_time_s, v, frame.network)
        return TemporalStepEstimate(
            key=frame.key,
            query_time_s=frame.query_time_s,
            status=status,
            v_est=v,
            wall_time_s=time.perf_counter() - start,
            n_used_readings=info.n_readings,
            max_reading_age_s=info.max_age_s,
            mean_reading_age_s=info.mean_age_s,
            used_warm_start=initial_v is not None,
            used_temporal_priors=info.n_temporal_priors > 0,
            failure_reason=reason,
        )

    def estimate_trajectory(
        self, frames: Sequence[CausalStepFrame], *, priors: PseudoMeasurementModel | None = None
    ) -> list[TemporalStepEstimate]:
        """:meth:`estimate_step` on each frame of one trajectory, in increasing query time,
        from an empty memory."""
        _check_trajectory(frames)
        self.reset()
        return [self.estimate_step(frame, priors=priors) for frame in frames]
