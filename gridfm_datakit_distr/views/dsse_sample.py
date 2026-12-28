"""What a state estimator sees of one sample, and the identity of a study's realization.

A :class:`StateEstimationSample` holds an allow-list: the sample's key (an identifier, no
feature), the network an estimator may know (:class:`~gridfm_datakit_distr.measurements.types.
NetworkMeasurementData`: topology, bases, the state's admittances), the layout, the observations,
the channels' prior flags, the angle reference and the assumptions (:data:`ASSUMPTIONS`).

:class:`RealizationDigest` names the observations a study made: a SHA-256 over each sample's
key, layout digest, effective angle reference and observation vectors (``z``, ``sigma``,
``present``, ``sensor_online``), in sample order. It is a function of what a bundle holds alone:
it names the noise draws without giving away the seed that made them, and tells apart two runs
of one study under different seeds, which the seedless study digest does not.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.dataset import ScenarioMeasurementRecord
from gridfm_datakit_distr.measurements.types import (
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    SampleKey,
)

VIEW_VERSION = "1.0.0"
ASSUMPTIONS = ("exact_topology", "exact_line_parameters", "exact_tap_and_capacitor_state")
"""What an estimator is given as exact (all of it in the network state's admittances)."""
KEY_COLUMNS = ("network_id", "variant_idx", "s", "study_id", "placement_id", "replicate")
_REALIZATION_TAG = b"gridfm-dsse-realization/1\n"


def read_only(value: Any, dtype: Any) -> NDArray[Any]:
    """A read-only copy of ``value`` as ``dtype``."""
    out = np.array(value, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


@dataclass(frozen=True, slots=True, eq=False)
class StateEstimationSample:
    """What an estimator sees of one sample (module doc); ``key`` identifies it for the
    estimates and is no feature. ``prior_flags``: per channel, a prior rather than a reading."""

    key: SampleKey
    network: NetworkMeasurementData
    layout: MeasurementLayout
    observation: ObservationSet
    prior_flags: NDArray[np.bool_]
    reference: str
    assumptions: tuple[str, ...] = ASSUMPTIONS

    def __post_init__(self) -> None:
        owner = f"sample {self.key}"
        ids = (self.key.network_id, self.layout.network_id, self.network.network_id)
        if len(set(ids)) != 1 or self.layout.variant_id != self.network.variant_id:
            raise ValueError(f"{owner}: key, layout and network of other networks or variants")
        obs = self.observation
        if obs.channel_ids != self.layout.channel_ids or obs.layout_digest != self.layout.digest():
            raise ValueError(f"{owner}: observations of another layout")
        flags = read_only(self.prior_flags, np.bool_)
        if flags.tolist() != [c.is_prior for c in self.layout.channels]:
            raise ValueError(f"{owner}: prior_flags must be the channels' is_prior")
        object.__setattr__(self, "prior_flags", flags)
        if not self.reference:
            raise ValueError(f"{owner}: empty reference")


def sample_reference(record: ScenarioMeasurementRecord) -> str:
    """The angle reference a record's observations carry (the effective one)."""
    effective = None if record.simulation is None else record.simulation.effective_reference
    layout = None if record.bundle is None else record.bundle.layout.reference
    return effective or layout or ""


def estimator_sample(record: ScenarioMeasurementRecord) -> StateEstimationSample:
    """The allow-listed part of an eligible record (module doc): what an estimator sees."""
    bundle, observation, simulation = record.bundle, record.observation, record.simulation
    if bundle is None or observation is None or simulation is None:
        raise ValueError(f"scenario {record.scenario_id}: no observations")
    layout = bundle.layout
    flags = [c.is_prior for c in layout.channels]
    return StateEstimationSample(
        record.key, bundle.network_data, layout, observation, np.array(flags),
        sample_reference(record),
    )  # fmt: skip


class RealizationDigest:
    """The running SHA-256 of a sequence of samples' public observations (module doc)."""

    def __init__(self) -> None:
        self._hash = hashlib.sha256(_REALIZATION_TAG)

    def add(self, key: SampleKey, reference: str, observation: ObservationSet) -> None:
        """Append one sample: a length-prefixed JSON header (key, layout digest, reference,
        channel count), then ``z`` and ``sigma`` as little-endian float64 and the two masks as
        bytes."""
        head = [*(getattr(key, name) for name in KEY_COLUMNS), observation.layout_digest]
        head += [reference, len(observation.channel_ids)]
        text = json.dumps(head, separators=(",", ":")).encode("utf-8")
        self._hash.update(len(text).to_bytes(8, "little") + text)
        for name in ("z", "sigma"):
            self._hash.update(np.asarray(getattr(observation, name), "<f8").tobytes())
        for name in ("present", "sensor_online"):
            self._hash.update(np.asarray(getattr(observation, name), np.uint8).tobytes())

    def hexdigest(self) -> str:
        return self._hash.hexdigest()
