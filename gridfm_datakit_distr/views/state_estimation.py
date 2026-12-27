"""State-estimation view of a power-flow dataset: what an estimator may see, and nothing else.

A :class:`StateEstimationSample` (:mod:`.dsse_sample`) holds an allow-list: the sample's key,
the network an estimator may know, the layout, the observations, the channels' prior flags, the
angle reference and the assumptions. No stored voltage, unit power, source voltage, clean
reading, noise draw, seed, OPF field or handle to the dataset reaches it; the truth stays with
the evaluator (:meth:`StateEstimationDataset.reference_records`).

:class:`StateEstimationDataset` streams the samples of a study over a dataset; a complete pass in
sample order also gives the :class:`StudyReport` and the realization digest (the observations'
identity, :class:`~gridfm_datakit_distr.views.dsse_sample.RealizationDigest`). Bundles and
estimates files are :mod:`.dsse_bundle`, the PyTorch Geometric form :mod:`.dsse_pyg`; their
public names are importable from here too.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields
from itertools import islice
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa

from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.splits import select_scenarios
from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.dataset import (
    CompiledStateBundle,
    MeasurementStreamer,
    ScenarioMeasurementRecord,
    StreamSummary,
)
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.views.dsse_bundle import (
    BUNDLE_FORMAT_VERSION,
    DIGEST_KEYS,
    ESTIMATE_SCHEMA,
    MANIFEST_FILE,
    OBSERVATION_SCHEMA,
    OBSERVATIONS_FILE,
    ROWS_PER_GROUP,
    EstimateRow,
    export_dsse_bundle,
    iter_dsse_bundle,
    iter_estimates_parquet,
    load_dsse_bundle,
    read_dsse_manifest,
    read_estimates_parquet,
    state_hash,
    write_estimates_parquet,
)
from gridfm_datakit_distr.views.dsse_pyg import CHANNEL_KINDS, graph_arrays, to_pyg_data
from gridfm_datakit_distr.views.dsse_sample import (
    ASSUMPTIONS,
    KEY_COLUMNS,
    VIEW_VERSION,
    RealizationDigest,
    StateEstimationSample,
    estimator_sample,
    sample_reference,
)

__all__ = [
    "ASSUMPTIONS", "BUNDLE_FORMAT_VERSION", "CHANNEL_KINDS", "DIGEST_KEYS", "ESTIMATE_SCHEMA",
    "KEY_COLUMNS", "MANIFEST_FILE", "OBSERVATIONS_FILE", "OBSERVATION_SCHEMA", "ROWS_PER_GROUP",
    "VIEW_VERSION", "EstimateRow", "RealizationDigest", "StateEstimationDataset",
    "StateEstimationSample", "StudyReport", "dataset_digest", "estimator_sample",
    "export_dsse_bundle", "graph_arrays", "iter_dsse_bundle", "iter_estimates_parquet",
    "load_dsse_bundle", "read_dsse_manifest", "read_estimates_parquet", "state_hash",
    "to_pyg_data", "write_estimates_parquet",
]  # fmt: skip

_PRIVATE = frozenset({"seed", "study_digest", "placement_digest"})
"""The seed and the digests over it: a low-entropy seed would be found by trial from them."""


def _sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dataset_digest(manifest: Manifest) -> str:
    """SHA-256 of what fixes a dataset's data: config hash, schema, versions and networks (their
    indices included: a merge renumbers them, and its scenario ids with them)."""
    fixed = ("config_hash", "schema_version", "versions", "networks")
    return _sha256({name: getattr(manifest, name) for name in fixed})


class _Placement(NamedTuple):
    """What the report keeps of a variant's first network state: its counts, not its bundle."""

    state: str
    network_id: str
    eligible_services: int
    installed_services: int
    exclusions: tuple[str, ...]

    @classmethod
    def of(cls, state: str, bundle: CompiledStateBundle) -> _Placement:
        reasons = tuple(e.reason for e in bundle.exclusions)
        layout = bundle.layout
        return cls(state, layout.network_id, bundle.eligible_services, len(bundle.services),
                   reasons)  # fmt: skip


@dataclass(frozen=True, slots=True)
class StudyReport:
    """A study on a dataset: what fixes it (digests, versions, split, seed, placement,
    replicate) and its counts. The services and exclusions are summed over each network's
    variants (one network state each); ``online_rate`` is the share of installed sensors online
    over the samples with observations (NaN without)."""

    study: str
    study_digest: str
    public_study_digest: str
    placement_digest: str
    generator_version: str
    view_version: str
    dataset_manifest_digest: str
    split: str | None
    split_digest: str | None
    seed: int
    placement_id: int
    replicate: int
    reference: str
    assumptions: tuple[str, ...]
    n_total: int
    n_eligible: int
    n_skipped: int
    skip_reasons: dict[str, int]
    eligible_services_by_network: dict[str, int]
    installed_services_by_network: dict[str, int]
    online_rate: float
    exclusions_by_reason: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values, NaN as None."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["assumptions"] = list(self.assumptions)
        if math.isnan(self.online_rate):
            out["online_rate"] = None
        return out

    def public_dict(self) -> dict[str, Any]:
        """:meth:`to_dict` without the seed, which regenerates every noise draw of the study,
        nor the digests over it (``public_study_digest`` names the study)."""
        return {k: v for k, v in self.to_dict().items() if k not in _PRIVATE}


class StateEstimationDataset:
    """The samples of a measurement study over a power-flow dataset (read only): those of
    ``split`` of ``splits`` (``select_scenarios`` for ``pf``), else of every scenario.
    ``batch_size`` scenarios are read at a time; ``cache_size`` network states are kept."""

    def __init__(
        self,
        root: Path | str,
        config: MeasurementConfig,
        splits: pa.Table | Path | None = None,
        *,
        split: str | None = None,
        batch_size: int = 64,
        cache_size: int = 64,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.reader = DatasetReader(Path(root))
        self.streamer = MeasurementStreamer(self.reader, config, cache_size=cache_size)
        self.config = config
        self.batch_size = batch_size
        self.split = split
        manifest = self.reader.manifest
        self.dataset_digest = dataset_digest(manifest)
        self.split_digest: str | None = None
        if splits is None and split is None:
            ids = np.sort(np.asarray(self.reader.meta["scenario_id"].to_numpy(), np.int64))
        else:
            ids = select_scenarios(self.reader, "pf", splits, split)
            names = {int(n["network_idx"]): str(n["network_id"]) for n in manifest.networks}
            keys = sorted(
                (names[i], k, s) for i, k, s in (split_scenario_id(int(sid)) for sid in ids)
            )
            self.split_digest = _sha256({"split": split, "keys": keys})
        self.scenario_ids: tuple[int, ...] = tuple(int(sid) for sid in ids)
        self._report: StudyReport | None = None
        self._realization: str | None = None

    def observations(
        self, *, shuffle: bool = False, shuffle_seed: int = 0
    ) -> Iterator[StateEstimationSample]:
        """The samples of the eligible scenarios, by scenario id or, with ``shuffle``, in an
        order drawn from ``shuffle_seed`` alone (the samples themselves do not change)."""
        for record in self._records(shuffle, shuffle_seed):
            if record.eligible:
                yield estimator_sample(record)

    def iter_batches(
        self, *, batch_size: int | None = None, shuffle: bool = False, shuffle_seed: int = 0
    ) -> Iterator[list[StateEstimationSample]]:
        """:meth:`observations` in lists of ``batch_size`` (the dataset's by default)."""
        size = self.batch_size if batch_size is None else batch_size
        if size < 1:
            raise ValueError(f"batch_size must be >= 1, got {size}")
        samples = self.observations(shuffle=shuffle, shuffle_seed=shuffle_seed)
        while batch := list(islice(samples, size)):
            yield batch

    def reference_records(self) -> Iterator[ScenarioMeasurementRecord]:
        """Every selected scenario's record, eligible or not, truth included: for the
        evaluator, never for an estimator."""
        return self._records(False, 0)

    def study_report(self) -> StudyReport:
        """The study's report (read through the scenarios once if no pass completed yet)."""
        if self._report is None:
            self._complete_pass()
        assert self._report is not None
        return self._report

    @property
    def realization_digest(self) -> str:
        """The digest of the samples' public observations in sample order (unshuffled):
        :class:`~gridfm_datakit_distr.views.dsse_sample.RealizationDigest`, the
        ``realization_digest`` of a bundle of this dataset. Read through the scenarios once if
        no unshuffled pass completed yet."""
        if self._realization is None:
            self._complete_pass()
        assert self._realization is not None
        return self._realization

    def _complete_pass(self) -> None:
        for _ in self._records(False, 0):
            pass

    def _records(self, shuffle: bool, shuffle_seed: int) -> Iterator[ScenarioMeasurementRecord]:
        ids = list(self.scenario_ids)
        if shuffle:
            ids = np.random.default_rng(shuffle_seed).permutation(ids).tolist()
        summary = StreamSummary()
        placements: dict[str, _Placement] = {}  # variant -> its first network state's counts
        realization = None if shuffle else RealizationDigest()
        stream = self.streamer.stream(scenario_ids=ids, batch_size=self.batch_size)
        for record in stream:
            summary.add(record)
            seen = placements.get(record.variant_id)
            state = record.state_id or ""
            if record.bundle is not None and (seen is None or state < seen.state):
                placements[record.variant_id] = _Placement.of(state, record.bundle)
            if realization is not None and record.eligible:
                assert record.observation is not None
                realization.add(record.key, sample_reference(record), record.observation)
            yield record
        self._report = self._make_report(summary, placements.values())
        if realization is not None:
            self._realization = realization.hexdigest()

    def _make_report(self, summary: StreamSummary, placements: Iterable[_Placement]) -> StudyReport:
        config = self.config
        eligible: Counter[str] = Counter()
        installed: Counter[str] = Counter()
        exclusions: Counter[str] = Counter()
        for placement in placements:
            eligible[placement.network_id] += placement.eligible_services
            installed[placement.network_id] += placement.installed_services
            exclusions.update(placement.exclusions)
        sensors = summary.sensors_installed
        return StudyReport(
            study=config.study,
            study_digest=config.study_digest(),
            public_study_digest=config.public_study_digest(),
            placement_digest=config.placement_digest(),
            generator_version=str(self.reader.manifest.versions.get("generator", "")),
            view_version=VIEW_VERSION,
            dataset_manifest_digest=self.dataset_digest,
            split=self.split,
            split_digest=self.split_digest,
            seed=config.seed,
            placement_id=config.placement_id,
            replicate=config.replicate,
            reference=config.reference,
            assumptions=ASSUMPTIONS,
            n_total=summary.scenarios,
            n_eligible=summary.eligible,
            n_skipped=summary.scenarios - summary.eligible,
            skip_reasons=dict(sorted(summary.skipped.items())),
            eligible_services_by_network=dict(sorted(eligible.items())),
            installed_services_by_network=dict(sorted(installed.items())),
            online_rate=summary.sensors_online / sensors if sensors else math.nan,
            exclusions_by_reason=dict(sorted(exclusions.items())),
        )
