"""Causal state-estimation view of a QSTS dataset: what a trajectory estimator may see, step by
step, and nothing else.

:class:`TemporalStateEstimationDataset` simulates a temporal measurement study
(:class:`~gridfm_datakit_distr.measurements.temporal.TemporalMeasurementStreamer`) along the
trajectories of one split. :meth:`~TemporalStateEstimationDataset.causal_frames` gives each
eligible step of a trajectory, in time order, as a
:class:`~gridfm_datakit_distr.measurements.temporal_types.CausalStepFrame`: its key, network and
meters, and the present readings delivered by its query time. No stored voltage, unit power,
clean reading, source voltage, seed or handle to the dataset reaches a frame; the truth stays
with the evaluator (:meth:`~TemporalStateEstimationDataset.telemetry`).

Splits. The outputs of one trajectory, and of trajectories reading the same source rows, are
correlated: the dataset takes whole the trajectories of one split of a temporal split table
(:func:`~gridfm_datakit_distr.io.temporal_splits.make_temporal_splits`). It refuses a split name
without a table, a table of several splits without a split name, and a trajectory with outputs
in two splits.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import pyarrow as pa

from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.measurements.temporal import (
    TemporalMeasurementStreamer,
    TrajectoryTelemetry,
)
from gridfm_datakit_distr.measurements.temporal_types import (
    TEMPORAL_ASSUMPTIONS,
    CausalStepFrame,
    TemporalMeasurementConfig,
    VoltageAggregation,
)
from gridfm_datakit_distr.views.state_estimation import _sha256, dataset_digest

__all__ = ["TemporalStateEstimationDataset", "TemporalStudyReport"]

_PRIVATE = frozenset({"study_digest", "placement_digest"})
"""The digests over the seed: a low-entropy seed would be found by trial from them."""


@dataclass(frozen=True, slots=True)
class TemporalStudyReport:
    """A temporal study on the trajectories of a split: what fixes it (digests, split, delivery
    settings) and its counts. ``n_readings_total`` counts every reading, absent markers
    included; ``n_partial_readings`` those of a partial smart meter window."""

    study: str
    study_digest: str
    public_study_digest: str
    placement_digest: str
    dataset_manifest_digest: str
    split: str | None
    split_digest: str | None
    scada_delay_s: int
    smart_meter_window_s: int
    smart_meter_delay_s: int
    voltage_aggregation: VoltageAggregation
    allow_partial_windows: bool
    n_trajectories: int
    n_steps_total: int
    n_steps_eligible: int
    n_readings_total: int
    n_partial_readings: int
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["assumptions"] = list(self.assumptions)
        return out

    def public_dict(self) -> dict[str, Any]:
        """:meth:`to_dict` without the digests over the seed (``public_study_digest`` names the
        study)."""
        return {k: v for k, v in self.to_dict().items() if k not in _PRIVATE}


class TemporalStateEstimationDataset:
    """The causal frames of a temporal measurement study over a QSTS dataset (read only): those
    of the trajectories of ``split`` of ``splits``, else of every trajectory. ``cache_size``
    network states are kept. ``ValueError`` on a snapshot dataset, a schema before 2.5.0,
    ``split`` without ``splits``, ``splits`` of several splits without ``split``, and a
    trajectory with outputs in two splits."""

    def __init__(
        self,
        root: Path | str,
        config: TemporalMeasurementConfig,
        splits: pa.Table | Path | None = None,
        *,
        split: str | None = None,
        cache_size: int = 64,
    ) -> None:
        self.reader = DatasetReader(Path(root))
        self.streamer = TemporalMeasurementStreamer(self.reader, config, cache_size=cache_size)
        self.config = config
        self.split = split
        self.dataset_digest = dataset_digest(self.reader.manifest)
        chosen = tuple(self.streamer.list_trajectories(splits=splits, split=split))
        self._trajectories = chosen
        self.split_digest: str | None = None
        if splits is not None:
            self.split_digest = _sha256({"split": split, "trajectories": [list(p) for p in chosen]})
        self._report: TemporalStudyReport | None = None

    def trajectories(self) -> tuple[tuple[str, int], ...]:
        """The sorted ``(variant_id, trajectory_id)`` of the selected trajectories."""
        return self._trajectories

    def causal_frames(self, variant_id: str, trajectory_id: int) -> list[CausalStepFrame]:
        """What an estimator knows at each eligible step of the trajectory, by step index (so by
        query time). ``ValueError`` on a trajectory not selected."""
        telemetry = self.telemetry(variant_id, trajectory_id)
        return [telemetry.causal_frame_at(s.step_idx) for s in telemetry.steps if s.eligible]

    def iter_trajectories(self) -> Iterator[tuple[tuple[str, int], list[CausalStepFrame]]]:
        """Each selected trajectory with its :meth:`causal_frames`, in :meth:`trajectories`
        order."""
        for path in self._trajectories:
            yield path, self.causal_frames(*path)

    def telemetry(self, variant_id: str, trajectory_id: int) -> TrajectoryTelemetry:
        """Every reading of the trajectory with its ground truth: for the evaluator, never for
        an estimator. ``ValueError`` on a trajectory not selected."""
        if (variant_id, trajectory_id) not in self._trajectories:
            raise ValueError(
                f"trajectory {trajectory_id} of {variant_id!r} is not in the selection "
                f"(split {self.split!r})"
            )
        return self.streamer.simulate_trajectory(variant_id, trajectory_id)

    def study_report(self) -> TemporalStudyReport:
        """The study's report (simulating every selected trajectory once, on first call)."""
        if self._report is None:
            self._report = self._make_report()
        return self._report

    def _make_report(self) -> TemporalStudyReport:
        steps = eligible = readings = partial = 0
        for path in self._trajectories:
            telemetry = self.telemetry(*path)
            steps += len(telemetry.steps)
            eligible += sum(s.eligible for s in telemetry.steps)
            readings += len(telemetry.readings)
            partial += sum(r.is_partial for r in telemetry.readings)
        config = self.config
        return TemporalStudyReport(
            study=config.base.study,
            study_digest=config.study_digest(),
            public_study_digest=config.public_study_digest(),
            placement_digest=config.placement_digest(),
            dataset_manifest_digest=self.dataset_digest,
            split=self.split,
            split_digest=self.split_digest,
            scada_delay_s=config.scada_delay_s,
            smart_meter_window_s=config.smart_meter_window_s,
            smart_meter_delay_s=config.smart_meter_delay_s,
            voltage_aggregation=config.voltage_aggregation,
            allow_partial_windows=config.allow_partial_windows,
            n_trajectories=len(self._trajectories),
            n_steps_total=steps,
            n_steps_eligible=eligible,
            n_readings_total=readings,
            n_partial_readings=partial,
            assumptions=TEMPORAL_ASSUMPTIONS,
        )
