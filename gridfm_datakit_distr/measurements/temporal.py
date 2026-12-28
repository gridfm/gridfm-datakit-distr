"""Causal, asynchronous measurements over the trajectories of a QSTS dataset.

A variant's meters are placed once, never per state or step, and read along each trajectory's
planned outputs (``step_idx`` ascending, ``(elapsed_s - duration_s, elapsed_s]`` each):

- **SCADA** (feeder head sensors): at each eligible step ``k``, an instantaneous reading of
  every head channel at ``t_k = elapsed_s``, delivered at ``t_k + scada_delay_s + jitter``.
- **Smart meters** (service sensors): the trajectory's time from ``t_0 = elapsed_s -
  duration_s`` of its first step is cut into windows ``(t_0 + mW, t_0 + (m + 1)W]`` of
  ``W = smart_meter_window_s``. Each run of contiguous eligible steps of a window gives the
  energy (Wh, varh) and/or interval-average power (W, var) of its P and Q and its aggregated
  voltage magnitude, observed at the window's end ``w_end`` and delivered at ``w_end +
  smart_meter_delay_s + jitter``. A run is never bridged across an ineligible step: a run
  covering the whole window is complete, a shorter one partial (``is_partial``, its own
  interval), emitted only with ``allow_partial_windows``. A window the trajectory's planned
  outputs do not reach the end of is never closed: no reading of it.

Every draw comes from a :class:`numpy.random.SeedSequence` keyed by the trajectory and a time
known when the reading is made, never by the trajectory's length or a later step:

    SCADA outage         (n0, n1, k, r, step_idx, tag(DROPOUT_STREAM), rep, h(sensor))
    SCADA loss, jitter   (n0, n1, k, r, step_idx, tag(SCADA_ARRIVAL_STREAM), rep, h(sensor))
    SCADA error          (n0, n1, k, r, step_idx, tag(GAUSSIAN_STREAM), rep, h(channel))
    meter outage         (n0, n1, k, r, end_s, tag(AMI_DROPOUT_STREAM), rep, h(sensor))
    meter loss, jitter   (n0, n1, k, r, end_s, tag(AMI_ARRIVAL_STREAM), rep, h(sensor))
    meter error          (n0, n1, k, r, end_s, tag(AMI_GAUSSIAN_STREAM), rep, h(channel))

``n0``, ``n1``, ``tag`` and ``h`` as in :mod:`~gridfm_datakit_distr.measurements.noise`, ``k`` the
variant index, ``r`` the trajectory id, ``rep`` the noise replicate, ``end_s`` the end of the
reading's interval. A reading is absent (``present`` False, value 0.0, still delivered as a
marker) when its sensor is out (``noise.sensor_dropout``) or its packet lost
(``packet_drop_rate``). The energy and the average power of one meter channel are one
measurement in two units: they share one standardized error, and the channel id of the layout
(``quantity_kind`` tells them apart), so an estimator reads either onto that channel.
Engine-free.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.random import Generator
from numpy.typing import NDArray

from gridfm_datakit_distr.io.reader import (
    PF_LABEL_STATUS,
    TEMPORAL_META_COLUMNS,
    DatasetReader,
    ScenarioData,
    read_table,
)
from gridfm_datakit_distr.io.sequences import path_outputs
from gridfm_datakit_distr.io.splits import select_scenarios
from gridfm_datakit_distr.measurements.dataset import MeasurementStreamer
from gridfm_datakit_distr.measurements.noise import (
    DROPOUT_STREAM,
    GAUSSIAN_STREAM,
    _check_simulated,
    _rng,
    _tag,
    channel_sigmas,
)
from gridfm_datakit_distr.measurements.operators import align_reference_frame
from gridfm_datakit_distr.measurements.temporal_types import (
    INSTANTANEOUS_QUANTITIES,
    TEMPORAL_QUANTITY_UNITS,
    CausalStepFrame,
    QuantityKind,
    TemporalKey,
    TemporalMeasurementConfig,
    TemporalReading,
    TrajectoryStepInfo,
    VoltageAggregation,
)
from gridfm_datakit_distr.measurements.types import (
    ChannelSpec,
    ExclusionRecord,
    MeasurementLayout,
    NetworkMeasurementData,
    SensorSpec,
    _read_only,
)
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ids import network_key, split_scenario_id, split_variant_id

SCADA_ARRIVAL_STREAM = "dsse_scada_arrival"
"""Seed stream of a SCADA packet's loss and arrival jitter."""
AMI_ARRIVAL_STREAM = "dsse_ami_arrival"
"""Seed stream of a smart meter packet's loss and arrival jitter."""
AMI_GAUSSIAN_STREAM = "dsse_ami_gaussian_noise"
"""Seed stream of a smart meter channel's standardized error."""
AMI_DROPOUT_STREAM = "dsse_ami_sensor_dropout"
"""Seed stream of a smart meter's outage over one interval."""
MIN_TEMPORAL_SCHEMA = (2, 5, 0)
"""The first schema with the temporal columns of ``scenarios/scenario_meta``."""
_META = ("scenario_id", "variant_id", "state_id", "pf_status", "transition_status")
_INSTANT: dict[str, QuantityKind] = {
    "v": "instantaneous_v",
    "i": "instantaneous_i",
    "p": "instantaneous_w",
    "q": "instantaneous_var",
}
_VOLTAGE: dict[VoltageAggregation, QuantityKind] = {
    "instantaneous": "instantaneous_v",
    "rms": "interval_v_rms",
    "arithmetic_mean": "interval_v_mean",
}
_ENERGY: dict[str, QuantityKind] = {"p": "active_energy_wh", "q": "reactive_energy_varh"}
_AVERAGE: dict[str, QuantityKind] = {"p": "interval_avg_w", "q": "interval_avg_var"}


# ------------------------------------------------------------------ aggregation primitives


def _series(
    values: Sequence[float] | NDArray[np.float64], durations_s: Sequence[int] | NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(values, durations)`` as float arrays; ``ValueError`` unless both are 1-D of one
    non-zero length, the values finite and the durations positive integers."""
    v = np.asarray(values, dtype=np.float64)
    raw = np.asarray(durations_s)
    if v.ndim != 1 or raw.shape != v.shape or v.size == 0:
        raise ValueError(f"values {v.shape} and durations {raw.shape}: one non-empty 1-D length")
    if not np.isfinite(v).all():
        raise ValueError("values must be finite")
    if raw.dtype.kind not in "iu" or (raw <= 0).any():
        raise ValueError("durations must be positive integers (seconds)")
    return v, raw.astype(np.float64)


def integrate_energy_wh(
    power_w: Sequence[float] | NDArray[np.float64], durations_s: Sequence[int] | NDArray[np.int64]
) -> float:
    """The energy (Wh) of a piecewise-constant power (W) held ``durations_s`` (s) each:
    ``sum(p * dt) / 3600``. Reactive power (var) gives varh."""
    p, dt = _series(power_w, durations_s)
    return float(np.dot(p, dt) / 3600.0)


def interval_average(
    values: Sequence[float] | NDArray[np.float64], durations_s: Sequence[int] | NDArray[np.int64]
) -> float:
    """The duration-weighted mean ``sum(v * dt) / sum(dt)`` of a piecewise-constant signal."""
    v, dt = _series(values, durations_s)
    return float(np.dot(v, dt) / np.sum(dt))


def aggregate_voltage(
    v_mags: Sequence[float] | NDArray[np.float64],
    durations_s: Sequence[int] | NDArray[np.int64],
    mode: VoltageAggregation,
) -> float:
    """A voltage magnitude over an interval: its last value (``instantaneous``), its
    duration-weighted RMS (``rms``) or mean (``arithmetic_mean``)."""
    v, dt = _series(v_mags, durations_s)
    if mode == "instantaneous":
        return float(v[-1])
    if mode == "rms":
        return math.sqrt(float(np.dot(v * v, dt) / np.sum(dt)))
    if mode == "arithmetic_mean":
        return interval_average(v_mags, durations_s)
    raise ValueError(f"unknown voltage aggregation {mode!r}")


def interval_sigma(
    instantaneous_sigma: float,
    durations_s: Sequence[int] | NDArray[np.int64],
    *,
    is_energy_wh: bool = False,
) -> float:
    """The standard deviation of an aggregate of ``K`` steps whose errors are independent, each
    of ``instantaneous_sigma``: ``sigma * sqrt(sum(w_k^2))`` for the duration-weighted mean,
    ``w_k = dt_k / T`` (``sigma / sqrt(K)`` on uniform steps, ``sigma`` for one), times ``T / 3600``
    for an energy (Wh = W * s / 3600). An RMS voltage takes the mean's to first order.

    Independent per-step errors are an assumption of the benchmark: a meter whose error is a
    fixed fraction of its reading over the whole interval would not average down."""
    if not 0.0 < instantaneous_sigma < math.inf:
        raise ValueError(f"sigma must be positive and finite, got {instantaneous_sigma}")
    _, dt = _series(np.zeros(len(durations_s)), durations_s)
    total = float(np.sum(dt))
    sigma = instantaneous_sigma * math.sqrt(float(np.sum((dt / total) ** 2)))
    return sigma * total / 3600.0 if is_energy_wh else sigma


def _order(r: TemporalReading) -> tuple[int, int, str, str, int]:
    return r.arrival_time_s, r.obs_time_s, r.channel_id, r.quantity_kind, r.interval_start_s


def readings_available_at(
    readings: Sequence[TemporalReading], query_time_s: int, *, include_absent: bool = False
) -> tuple[TemporalReading, ...]:
    """The readings delivered by ``query_time_s`` (arrived, interval ended), present ones only
    unless ``include_absent``, by arrival, observation time, channel id and quantity."""
    chosen = (
        r
        for r in readings
        if r.arrival_time_s <= query_time_s
        and r.interval_end_s <= query_time_s
        and (include_absent or r.present)
    )
    return tuple(sorted(chosen, key=_order))


# ------------------------------------------------------------------------- trajectory records


@dataclass(frozen=True, slots=True, eq=False)
class TrajectoryTruthStep:
    """One step's ground truth, for evaluation only (never in a :class:`CausalStepFrame`): its
    network state, the meters on it, the stored node voltages (V) and the clean instantaneous
    readings ``h(V)`` in layout order (read-only). None on an ineligible step."""

    info: TrajectoryStepInfo
    model: ElectricalModel | None = None
    layout: MeasurementLayout | None = None
    v_true: NDArray[np.complex128] | None = None
    clean_instantaneous: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class TrajectoryTelemetry:
    """Every reading of one trajectory with its fixed placement, and its ground truth."""

    network_id: str
    variant_id: str
    variant_idx: int
    trajectory_id: int
    placement_service_ids: tuple[str, ...]
    """The metered service points, the same at every step."""
    steps: tuple[TrajectoryStepInfo, ...]
    readings: tuple[TemporalReading, ...]
    """SCADA and smart meter readings, absent ones included, by arrival."""
    truth_steps: tuple[TrajectoryTruthStep, ...]
    exclusions: tuple[ExclusionRecord, ...]
    config: TemporalMeasurementConfig

    def causal_frame_at(self, step_idx: int) -> CausalStepFrame:
        """What an estimator knows at step ``step_idx`` (``query_time_s = elapsed_s``): the
        present readings delivered by then, the step's network and meters. ``ValueError`` on an
        ineligible step (no network state) and on a step the trajectory does not plan."""
        truth = next((t for t in self.truth_steps if t.info.step_idx == step_idx), None)
        if truth is None:
            raise ValueError(f"trajectory {self.trajectory_id} plans no step {step_idx}")
        info, model, layout = truth.info, truth.model, truth.layout
        if model is None or layout is None:
            raise ValueError(f"step {step_idx} has no network state ({info.skip_reason})")
        base = self.config.base
        key = (self.network_id, self.variant_idx, self.trajectory_id, step_idx)
        return CausalStepFrame(
            key=TemporalKey(*key, base.study, base.placement_id, base.replicate),
            query_time_s=info.elapsed_s,
            step_duration_s=info.duration_s,
            network=NetworkMeasurementData.from_model(model),
            layout=layout,
            reference=layout.reference,
            arrived_readings=readings_available_at(self.readings, info.elapsed_s),
        )


@dataclass(frozen=True, slots=True)
class _Path:
    """One trajectory's identity and draws (module doc)."""

    network_id: str
    variant_id: str
    variant_idx: int
    trajectory_id: int
    config: TemporalMeasurementConfig

    def rng(self, stream: str, time_key: int, item_id: str) -> Generator:
        net, base = network_key(self.network_id), self.config.base
        key = (net >> 32, net & 0xFFFF_FFFF, self.variant_idx, self.trajectory_id, time_key)
        return _rng(base.seed, (*key, _tag(stream), base.replicate), item_id)

    def delivery(
        self, streams: tuple[str, str], time_key: int, sensor_id: str, jitter_s: int
    ) -> tuple[bool, int]:
        """Whether a sensor's packet arrives (sensor online, packet not lost) and its jitter."""
        outage, arrival = streams
        out = self.rng(outage, time_key, sensor_id).random() < self.config.base.noise.sensor_dropout
        transport = self.rng(arrival, time_key, sensor_id)
        lost = transport.random() < self.config.packet_drop_rate
        jitter = int(transport.integers(0, jitter_s + 1)) if jitter_s else 0
        return not (out or lost), jitter

    def reading(
        self,
        channel: ChannelSpec,
        quantity: QuantityKind,
        *,
        clean: float,
        sigma: float,
        eps: float | None,
        **times: Any,
    ) -> TemporalReading:
        """A reading of ``channel`` as ``quantity``: ``clean + sigma * eps``, absent (0.0)
        when ``eps`` is None; ``times``: its interval, observation, arrival and steps."""
        return TemporalReading(
            network_id=self.network_id,
            variant_id=self.variant_id,
            variant_idx=self.variant_idx,
            trajectory_id=self.trajectory_id,
            sensor_id=channel.sensor_id,
            channel_kind=channel.kind,
            quantity_kind=quantity,
            unit=TEMPORAL_QUANTITY_UNITS[quantity],
            value=0.0 if eps is None else clean + sigma * eps,
            sigma=sigma,
            present=eps is not None,
            **times,
        )


def _sensors(
    layout: MeasurementLayout, *, service: bool
) -> list[tuple[SensorSpec, list[tuple[int, ChannelSpec]]]]:
    """The service meters (or the other sensors) of ``layout``, each with its channels by
    layout position."""
    at = {c.channel_id: (i, c) for i, c in enumerate(layout.channels)}
    return [
        (s, [at[c] for c in s.channel_ids])
        for s in layout.sensors
        if (s.kind == "service_meter") == service
    ]


def _clean(truth: TrajectoryTruthStep) -> NDArray[np.float64]:
    if truth.clean_instantaneous is None:
        raise ValueError(f"step {truth.info.step_idx} has no clean readings")
    return truth.clean_instantaneous


def _skip_reason(row: dict[str, Any]) -> str | None:
    """Why a planned output has no state to read (None if it may have one)."""
    if row["pf_status"] != PF_LABEL_STATUS:
        return "pf_not_converged"
    if row["transition_status"] != "ok":
        return f"transition_{row['transition_status']}"
    return "missing_state" if row["state_id"] is None else None


# ---------------------------------------------------------------------------------- streamer


class TemporalMeasurementStreamer:
    """The causal measurements of a study along a QSTS dataset's trajectories."""

    def __init__(
        self, reader: DatasetReader, config: TemporalMeasurementConfig, *, cache_size: int = 64
    ) -> None:
        """``ValueError`` on a dataset older than :data:`MIN_TEMPORAL_SCHEMA` or without
        trajectories (a snapshot dataset), and on settings this module does not simulate."""
        self._states = MeasurementStreamer(reader, config.base, cache_size=cache_size)
        version = tuple(int(x) for x in reader.manifest.schema_version.split("."))
        missing = [c for c in TEMPORAL_META_COLUMNS if c not in reader.meta.column_names]
        if version < MIN_TEMPORAL_SCHEMA or missing:
            need = ".".join(map(str, MIN_TEMPORAL_SCHEMA))
            raise ValueError(
                f"temporal measurements need a dataset of schema {need}+ with the columns "
                f"{TEMPORAL_META_COLUMNS}, not {reader.manifest.schema_version!r}"
            )
        if not pc.any(pc.is_valid(reader.meta["trajectory_id"])).as_py():
            raise ValueError(
                f"{reader.root}: a snapshot dataset (no trajectory_id): no temporal aggregation "
                "from shuffled snapshots; generate a QSTS dataset"
            )
        base = config.base
        _check_simulated(base.noise)
        if base.reference == "synchronized" or (
            base.services.share > 0.0 and base.services.synchronized_phasor
        ):
            raise ValueError(
                "temporal measurements read a source-phase angle reference and service "
                "magnitudes: no 'synchronized' reference or synchronized service meters"
            )
        self.reader, self.config = reader, config
        meta = read_table(
            reader.root / "scenarios" / "scenario_meta",
            columns=[*_META, *TEMPORAL_META_COLUMNS],
        )
        self._meta = meta.filter(pc.is_valid(meta["trajectory_id"]))
        self._placements: dict[str, tuple[str, ...]] = {}
        """Each variant's channel ids: its meters, the same on every state."""

    def list_trajectories(
        self, *, splits: pa.Table | Path | None = None, split: str | None = None
    ) -> list[tuple[str, int]]:
        """The sorted ``(variant_id, trajectory_id)`` of the dataset; with ``splits`` and/or
        ``split``, those of the outputs :func:`select_scenarios` picks (``one_split``: a QSTS
        dataset needs a temporal split table). ``ValueError`` when a picked trajectory has an
        output in another split of the table: a trajectory lies in one split whole."""
        meta = self._meta
        variants, ids = meta["variant_id"].to_pylist(), meta["trajectory_id"].to_numpy().tolist()
        paths = [(str(v), int(t)) for v, t in zip(variants, ids, strict=True)]
        if splits is None and split is None:
            return sorted(set(paths))
        chosen = set(select_scenarios(self.reader, "pf", splits, split, one_split=True).tolist())
        every = chosen
        if split is not None:
            every = set(select_scenarios(self.reader, "pf", splits, None).tolist())
        sids = meta["scenario_id"].to_pylist()
        picked = {p for sid, p in zip(sids, paths, strict=True) if sid in chosen}
        others = every - chosen
        crossing = {p for sid, p in zip(sids, paths, strict=True) if sid in others}
        if picked & crossing:
            raise ValueError(
                f"trajectories {sorted(picked & crossing)[:3]} have outputs in several splits: "
                "pass a temporal split table (make_temporal_splits)"
            )
        return sorted(picked)

    def simulate_trajectory(self, variant_id: str, trajectory_id: int) -> TrajectoryTelemetry:
        """Every reading of trajectory ``trajectory_id`` of ``variant_id`` (module doc), its
        steps and their ground truth. ``ValueError`` on a trajectory the dataset does not hold."""
        rows = path_outputs(self._meta, variant_id, trajectory_id).to_pylist()
        if not rows:
            raise ValueError(f"no trajectory {trajectory_id} of {variant_id!r} in the dataset")
        _, k, _ = split_scenario_id(rows[0]["scenario_id"])
        path = _Path(split_variant_id(variant_id)[0], variant_id, k, trajectory_id, self.config)
        truth = self._truth(rows, k)
        layout = next((t.layout for t in truth if t.layout is not None), None)
        readings: list[TemporalReading] = []
        if layout is not None:
            readings = [*self._scada(path, layout, truth), *self._smart_meters(path, layout, truth)]
        metered = [] if layout is None else _sensors(layout, service=True)
        return TrajectoryTelemetry(
            network_id=path.network_id,
            variant_id=variant_id,
            variant_idx=k,
            trajectory_id=trajectory_id,
            placement_service_ids=tuple(s.location_id for s, _ in metered),
            steps=tuple(t.info for t in truth),
            readings=tuple(sorted(readings, key=_order)),
            truth_steps=tuple(truth),
            exclusions=() if layout is None else layout.exclusions,
            config=self.config,
        )

    def _truth(self, rows: Sequence[dict[str, Any]], k: int) -> list[TrajectoryTruthStep]:
        """Each planned output's info and, when eligible, its state, meters and clean readings."""
        ids = [r["scenario_id"] for r in rows if _skip_reason(r) is None]
        scenarios = {sc.scenario_id: sc for sc in self.reader.scenarios(ids)} if ids else {}
        out = []
        for r in rows:
            sc = scenarios.get(r["scenario_id"])
            reason, truth = (_skip_reason(r), {}) if sc is None else self._state(sc, k)
            info = TrajectoryStepInfo(
                scenario_id=r["scenario_id"],
                s=split_scenario_id(r["scenario_id"])[2],
                step_idx=r["step_idx"],
                elapsed_s=r["elapsed_s"],
                duration_s=r["duration_s"],
                state_id=r["state_id"],
                pf_status=r["pf_status"],
                transition_status=r["transition_status"],
                eligible=bool(truth),
                skip_reason=reason,
            )
            out.append(TrajectoryTruthStep(info, **truth))
        return out

    def _state(self, sc: ScenarioData, k: int) -> tuple[str | None, dict[str, Any]]:
        """``(skip reason, truth fields)`` of an output that names a state."""
        if sc.v is None:
            return "missing_voltages", {}
        model = self.reader.state_model(sc)
        try:  # phasors read the study's frame; magnitudes and powers ignore the turn
            v_frame = align_reference_frame(model, sc.v, self.config.base.reference)
        except ValueError:
            return "ambiguous_reference", {}
        bundle = self._states.compile_state(model, variant_idx=k, state_id=sc.state_id)
        self._check_placement(bundle.layout)
        return None, {
            "model": model,
            "layout": bundle.layout,
            "v_true": _read_only(sc.v),
            "clean_instantaneous": _read_only(bundle.operators.evaluate(v_frame)),
        }

    def _check_placement(self, layout: MeasurementLayout) -> None:
        """``ValueError`` unless ``layout`` has its variant's meters: the placement is drawn per
        variant (seed, network, variant, placement id), never per state or step."""
        fixed = self._placements.setdefault(layout.variant_id, layout.channel_ids)
        if layout.channel_ids != fixed:
            raise ValueError(f"{layout.variant_id}: the meters changed at state {layout.state_id}")

    def _scada(
        self, path: _Path, layout: MeasurementLayout, truth: Sequence[TrajectoryTruthStep]
    ) -> Iterator[TemporalReading]:
        """Each head channel's instantaneous reading at every eligible step."""
        config, sigmas = self.config, channel_sigmas(layout, self.config.base)
        streams = (DROPOUT_STREAM, SCADA_ARRIVAL_STREAM)
        for t in truth:
            if t.clean_instantaneous is None:
                continue
            step, at, clean = t.info.step_idx, t.info.elapsed_s, t.clean_instantaneous
            for sensor, channels in _sensors(layout, service=False):
                ok, jitter = path.delivery(streams, step, sensor.sensor_id, config.scada_jitter_s)
                for i, channel in channels:
                    eps = path.rng(GAUSSIAN_STREAM, step, channel.channel_id).standard_normal()
                    yield path.reading(
                        channel,
                        _INSTANT[channel.kind[0]],
                        clean=float(clean[i]),
                        sigma=float(sigmas[i]),
                        eps=float(eps) if ok else None,
                        channel_id=channel.channel_id,
                        interval_start_s=at,
                        interval_end_s=at,
                        covered_duration_s=0,
                        is_partial=False,
                        obs_time_s=at,
                        arrival_time_s=at + config.scada_delay_s + jitter,
                        step_indices=(step,),
                    )

    def _runs(self, truth: Sequence[TrajectoryTruthStep]) -> list[tuple[int, list[int]]]:
        """``(window end, positions)`` of each run of contiguous eligible steps within one window
        that the trajectory's planned outputs close. ``ValueError`` on an empty step, one that
        overlaps the previous or crosses a window end."""
        width = self.config.smart_meter_window_s
        t0 = truth[0].info.elapsed_s - truth[0].info.duration_s
        last, runs = truth[-1].info.elapsed_s, []
        run: list[int] | None = None
        previous: tuple[int, int | None] = (t0, None)  # (end, window end) of the previous step
        for n, t in enumerate(truth):
            start, end = t.info.elapsed_s - t.info.duration_s, t.info.elapsed_s
            w_end = t0 + ((start - t0) // width + 1) * width
            if start >= end or start < previous[0] or end > w_end:
                raise ValueError(
                    f"step {t.info.step_idx} ({start}, {end}] s is empty, overlaps the previous "
                    f"or crosses the smart meter window end {w_end} s (smart_meter_window_s must "
                    "align with the output steps)"
                )
            if w_end > last:
                break  # never closed: the meter would still be integrating
            if t.clean_instantaneous is None:
                run = None
            elif run is not None and previous == (start, w_end):
                run.append(n)
            else:
                run = [n]
                runs.append((w_end, run))
            previous = (end, w_end)
        return runs

    def _smart_meters(
        self, path: _Path, layout: MeasurementLayout, truth: Sequence[TrajectoryTruthStep]
    ) -> Iterator[TemporalReading]:
        """Each service meter's readings over every run of :meth:`_runs` it may emit."""
        config, sigmas = self.config, channel_sigmas(layout, self.config.base)
        streams, meters = (AMI_DROPOUT_STREAM, AMI_ARRIVAL_STREAM), _sensors(layout, service=True)
        for w_end, positions in self._runs(truth) if meters else ():
            run = [truth[n].info for n in positions]
            clean = np.stack([_clean(truth[n]) for n in positions])
            start, end = run[0].elapsed_s - run[0].duration_s, run[-1].elapsed_s
            partial = end - start < config.smart_meter_window_s
            if partial and not config.allow_partial_windows:
                continue
            dt = np.array([s.duration_s for s in run], dtype=np.int64)
            steps = tuple(s.step_idx for s in run)
            for sensor, channels in meters:
                ok, jitter = path.delivery(
                    streams, end, sensor.sensor_id, config.smart_meter_jitter_s
                )
                for i, channel in channels:
                    eps = path.rng(AMI_GAUSSIAN_STREAM, end, channel.channel_id).standard_normal()
                    sigma = float(sigmas[i])
                    for quantity, value, s in self._aggregates(channel, clean[:, i], sigma, dt):
                        instant = quantity in INSTANTANEOUS_QUANTITIES
                        yield path.reading(
                            channel,
                            quantity,
                            clean=value,
                            sigma=s,
                            eps=float(eps) if ok else None,
                            channel_id=channel.channel_id,
                            interval_start_s=end if instant else start,
                            interval_end_s=end,
                            covered_duration_s=0 if instant else end - start,
                            is_partial=partial and not instant,
                            obs_time_s=w_end,
                            arrival_time_s=w_end + config.smart_meter_delay_s + jitter,
                            step_indices=steps[-1:] if instant else steps,
                        )

    def _aggregates(
        self, channel: ChannelSpec, series: NDArray[np.float64], sigma: float, dt: NDArray[np.int64]
    ) -> list[tuple[QuantityKind, float, float]]:
        """``(quantity, clean value, sigma)`` of each reading a meter channel gives over ``dt``."""
        config, family = self.config, channel.kind[0]
        if family == "v":
            mode = config.voltage_aggregation
            single = sigma if mode == "instantaneous" else interval_sigma(sigma, dt)
            return [(_VOLTAGE[mode], aggregate_voltage(series, dt, mode), single)]
        out: list[tuple[QuantityKind, float, float]] = []
        if config.smart_meter_emit_energy_wh:
            energy = interval_sigma(sigma, dt, is_energy_wh=True)
            out.append((_ENERGY[family], integrate_energy_wh(series, dt), energy))
        if config.smart_meter_emit_avg_w:
            out.append((_AVERAGE[family], interval_average(series, dt), interval_sigma(sigma, dt)))
        return out
