"""State-estimation references from a measurement study over a dataset: the evaluator's truth of
each eligible sample with the dataset's voltage limits and transformer thermal mode and the angle
reference its observations carry after a lost synchronized phasor (``effective_reference``).
:func:`iter_reference_samples` streams them, a sample at a time, for
:func:`~gridfm_datakit_distr.evaluation.state_estimation.evaluate_dsse`.

Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.state_estimation import ReferenceSample
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.measurements.dataset import ScenarioMeasurementRecord
from gridfm_datakit_distr.opf.support import thermal_mode_of

if TYPE_CHECKING:
    from gridfm_datakit_distr.views.state_estimation import StateEstimationDataset


def reference_sample(
    record: ScenarioMeasurementRecord,
    reader: DatasetReader,
    *,
    present: NDArray[np.bool_] | None = None,
    bad_data_mask: NDArray[np.bool_] | None = None,
) -> ReferenceSample:
    """The truth of an eligible ``record`` of a measurement stream over ``reader``'s dataset: the
    model at its network state, its stored voltages, its layout, the channels delivered (the
    record's own unless ``present``), ``bad_data_mask``, the dataset's voltage limits and
    thermal mode, and the record's effective reference. ``ValueError`` for an ineligible
    record."""
    bundle, observation, simulation = record.bundle, record.observation, record.simulation
    v_true = record.v_true
    if not record.eligible or bundle is None or observation is None or simulation is None:
        raise ValueError(f"scenario {record.scenario_id}: not eligible ({record.skip_reason})")
    if v_true is None:
        raise ValueError(f"scenario {record.scenario_id}: no stored voltages")
    config = reader.manifest.config
    limits = config["networks"]["voltage_limits"]
    return ReferenceSample(
        record.key,
        reader.model_at(record.variant_id, record.state_id),
        v_true,
        bundle.layout,
        observation.present if present is None else present,
        bad_data_mask=bad_data_mask,
        vmin_pu=float(limits["vmin_pu"]),
        vmax_pu=float(limits["vmax_pu"]),
        effective_reference=simulation.effective_reference,
        trafo_thermal_mode=thermal_mode_of(config),
    )


def iter_reference_samples(data: StateEstimationDataset) -> Iterator[ReferenceSample]:
    """:func:`reference_sample` of every eligible sample of ``data``, in its order; the others
    have no observation, and ``data.study_report()`` counts them."""
    for record in data.reference_records():
        if record.eligible:
            yield reference_sample(record, data.reader)
