"""Measurements of a power-flow dataset's stored states: the meters of a study placed on each
network state, read at the stored node voltages in the study's angle reference
(:func:`~.operators.align_reference_frame`) and noised (:mod:`.noise`).

One :class:`ScenarioMeasurementRecord` per scenario asked for. A scenario without a power-flow
label (not converged, an OPF class C scenario, which has a state of its OPF alone) is reported
as ineligible with its reason, never dropped without trace. The placement and the compiled
operators of a network state are built once and cached by ``(variant_id, state_id,
placement digest)``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.io.reader import PF_LABEL_STATUS, DatasetReader, ScenarioData
from gridfm_datakit_distr.io.splits import select_scenarios
from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.noise import SimulationMetadata, simulate_observations
from gridfm_datakit_distr.measurements.operators import (
    CompiledOperators,
    align_reference_frame,
    compile_operators,
)
from gridfm_datakit_distr.measurements.placement import (
    build_measurement_layout,
    enumerate_service_points,
    select_feeder_heads,
    select_services,
)
from gridfm_datakit_distr.measurements.types import (
    ExclusionRecord,
    FeederHead,
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    SampleKey,
    ServicePoint,
)
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ids import split_scenario_id, split_variant_id

MIN_MEASUREMENT_SCHEMA = (2, 4, 0)
"""The first schema that stores every unit a service meter reads: the phases, connection and
output of a network's own PV systems and storage units too."""
_HEAD_NAMES = {"v_re": "v_mag", "v_im": "v_mag", "i_re": "i_mag", "i_im": "i_mag"}
_SERVICE_NAMES = {**_HEAD_NAMES, "p_terminal": "p_service", "q_terminal": "q_service"}
"""The config's channel kinds as the placement names them (a synchronized meter is asked for by
its magnitudes; a service meter reads the power drawn through its pair)."""


def check_measurement_schema(schema_version: str) -> None:
    """``ValueError`` unless a dataset of ``schema_version`` stores what the meters read: major
    version 2, at least :data:`MIN_MEASUREMENT_SCHEMA`."""
    try:
        version = tuple(int(part) for part in schema_version.split("."))
    except ValueError:
        version = ()
    if len(version) != 3 or version[0] != 2 or version < MIN_MEASUREMENT_SCHEMA:
        need = ".".join(map(str, MIN_MEASUREMENT_SCHEMA))
        raise ValueError(
            f"measurements need a dataset of schema 2.x at least {need}, not {schema_version!r}: "
            "an earlier dataset stores no output, phases or connection of the network's PV "
            "systems and storage units, so a service meter would miss them (regenerate it)"
        )


def _layout_kinds(kinds: Sequence[str], names: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(names.get(kind, kind) for kind in kinds))


@dataclass(frozen=True, slots=True, eq=False)
class CompiledStateBundle:
    """A study's meters on one network state and what reads them."""

    layout: MeasurementLayout
    operators: CompiledOperators
    heads: tuple[FeederHead, ...]
    services: tuple[ServicePoint, ...]
    """The metered service points."""
    eligible_services: int
    """Service points the metered ones were chosen from."""
    exclusions: tuple[ExclusionRecord, ...]
    network_data: NetworkMeasurementData


@dataclass(frozen=True, slots=True, eq=False)
class ScenarioMeasurementRecord:
    """One scenario's measurements. ``v_true`` and ``s_drawn`` are ground truth for evaluation
    and audits: a view for an estimator strips them (and ``simulation``)."""

    key: SampleKey
    scenario_id: int
    variant_id: str
    state_id: str | None
    pf_status: str
    eligible: bool
    skip_reason: str | None
    """Why the scenario is ineligible: ``pf_not_converged``, ``missing_state``,
    ``missing_voltages``, ``ambiguous_reference`` (no single source node on the reference
    phase, or its voltage near 0), ``phasor_reference_lost``; None if eligible."""
    bundle: CompiledStateBundle | None = None
    observation: ObservationSet | None = None
    simulation: SimulationMetadata | None = None
    v_true: NDArray[np.complex128] | None = None
    """The stored node voltages (V), a read-only copy."""
    s_drawn: Mapping[int, complex] | None = None
    """Each unit's drawn power at its setpoint (VA, export negative), read-only."""


@dataclass(slots=True)
class StreamSummary:
    """Counts of a stream: every scenario met, eligible or not."""

    scenarios: int = 0
    eligible: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    """Ineligible scenarios by reason."""
    sensors_installed: int = 0
    sensors_online: int = 0
    channels_installed: int = 0
    channels_present: int = 0
    """Sensors and channels over the scenarios with observations."""

    def add(self, record: ScenarioMeasurementRecord) -> None:
        self.scenarios += 1
        self.eligible += record.eligible
        if record.skip_reason is not None:
            self.skipped[record.skip_reason] += 1
        if record.observation is not None and record.simulation is not None:
            self.sensors_installed += len(record.simulation.sensor_dropped)
            self.sensors_online += sum(not out for _, out in record.simulation.sensor_dropped)
            self.channels_installed += len(record.observation.channel_ids)
            self.channels_present += int(record.observation.present.sum())


def _read_only(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
    out = np.array(v, dtype=np.complex128, copy=True)
    out.flags.writeable = False
    return out


class MeasurementStreamer:
    """The measurements of a study over a dataset's stored power-flow states."""

    def __init__(
        self, reader: DatasetReader, config: MeasurementConfig, *, cache_size: int = 64
    ) -> None:
        check_measurement_schema(reader.manifest.schema_version)
        self.reader = reader
        self.config = config
        self.cache: BoundedCache[tuple[str, str | None, str], CompiledStateBundle] = BoundedCache(
            cache_size
        )
        self.summary = StreamSummary()
        """The counts of the current (or last) :meth:`stream`."""
        self._placement = config.placement_digest()

    def compile_state(
        self, model: ElectricalModel, *, variant_idx: int, state_id: str | None
    ) -> CompiledStateBundle:
        """The study's meters on ``model`` (a variant at network state ``state_id``), cached."""
        _, tag = split_variant_id(model.variant_id)
        if tag[1:] != f"{variant_idx:04d}":
            raise ValueError(f"variant index {variant_idx} is not that of {model.variant_id!r}")
        key = (model.variant_id, state_id, self._placement)
        return self.cache.get_or_set(key, lambda: self._compile(model, variant_idx, state_id))

    def _compile(
        self, model: ElectricalModel, variant_idx: int, state_id: str | None
    ) -> CompiledStateBundle:
        config = self.config
        heads, head_exclusions = select_feeder_heads(
            model, selector=config.head.selector, explicit=config.head.explicit
        )
        candidates, service_exclusions = enumerate_service_points(model)
        services, eligible = select_services(
            candidates,
            share=config.services.share,
            seed=config.seed,
            network_id=model.network_id,
            variant_idx=variant_idx,
            placement_id=config.placement_id,
        )
        # one call per meter kind: the head and the services are synchronized apart
        head_part = build_measurement_layout(
            model,
            reference=config.reference,
            heads=heads,
            head_channels=_layout_kinds(config.enabled_head_channels(), _HEAD_NAMES),
            service_channels=(),
            synchronized=config.head.synchronized_phasor,
        )
        service_part = build_measurement_layout(
            model,
            reference=config.reference,
            services=services,
            head_channels=(),
            service_channels=_layout_kinds(config.enabled_service_channels(), _SERVICE_NAMES),
            synchronized=config.services.synchronized_phasor,
        )
        exclusions = (*head_exclusions, *service_exclusions)
        layout = MeasurementLayout(
            network_id=model.network_id,
            variant_id=model.variant_id,
            state_id=state_id,
            reference=config.reference,
            sensors=head_part.sensors + service_part.sensors,
            channels=head_part.channels + service_part.channels,
            exclusions=exclusions,
        )
        return CompiledStateBundle(
            layout=layout,
            operators=compile_operators(model, layout),
            heads=tuple(heads),
            services=tuple(services),
            eligible_services=eligible,
            exclusions=exclusions,
            network_data=NetworkMeasurementData.from_model(model),
        )

    def stream(
        self,
        *,
        splits: pa.Table | Path | None = None,
        split: str | None = None,
        scenario_ids: Sequence[int] | None = None,
        include_ineligible: bool = True,
        batch_size: int = 64,
    ) -> Iterator[ScenarioMeasurementRecord]:
        """The records of the scenarios of ``split`` of ``splits`` (``select_scenarios`` for
        the ``pf`` task: labelled scenarios only), else ``scenario_ids`` (in that order), else
        every scenario of the dataset (by id), read ``batch_size`` at a time. Every scenario
        counts in :attr:`summary`; ``include_ineligible=False`` yields the eligible ones only."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if scenario_ids is not None and (splits is not None or split is not None):
            raise ValueError("give scenario_ids or splits, not both")
        if splits is not None or split is not None:
            ids = select_scenarios(self.reader, "pf", splits, split).tolist()
        elif scenario_ids is not None:
            ids = [int(i) for i in scenario_ids]
        else:
            ids = np.sort(np.asarray(self.reader.meta["scenario_id"].to_numpy(), np.int64)).tolist()
        self.summary = summary = StreamSummary()
        for start in range(0, len(ids), batch_size):
            for scenario in self.reader.scenarios(ids[start : start + batch_size]):
                record = self._record(scenario)
                summary.add(record)
                if record.eligible or include_ineligible:
                    yield record

    def _record(self, scenario: ScenarioData) -> ScenarioMeasurementRecord:
        _, k, s = split_scenario_id(scenario.scenario_id)
        variant_id = scenario.variant.variant_id
        config = self.config
        key = SampleKey(
            network_id=split_variant_id(variant_id)[0],
            variant_idx=k,
            s=s,
            study_id=config.study,
            placement_id=config.placement_id,
            replicate=config.replicate,
        )

        record = partial(
            ScenarioMeasurementRecord,
            key,
            scenario.scenario_id,
            variant_id,
            scenario.state_id,
            scenario.pf_status,
        )
        if scenario.pf_status != PF_LABEL_STATUS:
            return record(False, "pf_not_converged")
        if scenario.state_id is None:
            return record(False, "missing_state")
        if scenario.v is None:
            return record(False, "missing_voltages")
        model = self.reader.state_model(scenario)
        try:  # phasors read the study's frame; magnitudes and powers ignore the turn
            v_frame = align_reference_frame(model, scenario.v, config.reference)
        except ValueError:
            return record(False, "ambiguous_reference")
        bundle = self.compile_state(model, variant_idx=k, state_id=scenario.state_id)
        clean = bundle.operators.evaluate(v_frame)
        observation, simulation = simulate_observations(bundle.layout, clean, config, key=key)
        lost = simulation.phasor_reference_lost and config.noise.phasor_loss_policy == "fail"
        return record(
            not lost,
            "phasor_reference_lost" if lost else None,
            bundle=bundle,
            observation=observation,
            simulation=simulation,
            v_true=_read_only(scenario.v),
            s_drawn=MappingProxyType(dict(scenario.s_drawn)),
        )
