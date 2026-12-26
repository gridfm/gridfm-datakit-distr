"""State-estimation view of a power-flow dataset: what an estimator may see, and nothing else.

A :class:`StateEstimationSample` holds an allow-list: the sample's key (an identifier, no
feature), the network an estimator may know (:class:`~gridfm_datakit_distr.measurements.types.
NetworkMeasurementData`: topology, bases, the state's admittances), the layout, the observations,
the channels' prior flags, the angle reference and the assumptions (:data:`ASSUMPTIONS`). No
stored voltage, unit power, source voltage, clean reading, noise draw, seed, OPF field or handle
to the dataset reaches it; the truth stays with the evaluator
(:meth:`StateEstimationDataset.reference_records`).

A bundle (:func:`export_dsse_bundle`, read without the dataset by :func:`load_dsse_bundle`):
``bundle_manifest.json`` (versions, digests, split, keys, state files, the study report without
its seed, which regenerates every noise draw, nor the digests over it); ``states/<hash>.npz`` and
``states/<hash>.layout.json`` per network state (sparse ``y_state``, PD Yprims, node data,
layout); ``observations.parquet``, a row per sample. Estimates come back as one Parquet file
(:func:`write_estimates_parquet`) whose schema metadata names the study (its seedless digest) and
the dataset, so that estimates made for another are refused (:func:`read_estimates_parquet`; a
study run again under another seed alone is not told apart). Every file is
written under a unique temporary name and renamed into place.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.io.manifest import Manifest, tmp_name
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.splits import select_scenarios
from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.dataset import (
    CompiledStateBundle,
    MeasurementStreamer,
    ScenarioMeasurementRecord,
    StreamSummary,
)
from gridfm_datakit_distr.measurements.types import (
    ChannelSpec,
    ExclusionRecord,
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    SampleKey,
    SensorSpec,
)
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.views.factor_schema import CONDUCTOR_CLASSES

BUNDLE_FORMAT_VERSION = "1.1.0"
VIEW_VERSION = "1.0.0"
ASSUMPTIONS = ("exact_topology", "exact_line_parameters", "exact_tap_and_capacitor_state")
"""What an estimator is given as exact (all of it in the network state's admittances)."""
KEY_COLUMNS = ("network_id", "variant_idx", "s", "study_id", "placement_id", "replicate")
MANIFEST_FILE = "bundle_manifest.json"
OBSERVATIONS_FILE = "observations.parquet"
_KEY_FIELDS: list[tuple[str, pa.DataType]] = [
    ("network_id", pa.string()), ("variant_idx", pa.int64()), ("s", pa.int64()),
    ("study_id", pa.string()), ("placement_id", pa.int64()), ("replicate", pa.int64()),
]  # fmt: skip
_FLOATS: pa.DataType = pa.list_(pa.float64())
_BOOLS: pa.DataType = pa.list_(pa.bool_())
OBSERVATION_SCHEMA = pa.schema([
    *_KEY_FIELDS, ("state_hash", pa.string()), ("layout_digest", pa.string()),
    ("reference", pa.string()), ("z", _FLOATS), ("sigma", _FLOATS), ("present", _BOOLS),
    ("sensor_online", _BOOLS),
])  # fmt: skip
ESTIMATE_SCHEMA = pa.schema([
    *_KEY_FIELDS, ("status", pa.string()), ("wall_time_s", pa.float64()),
    ("node_idx", pa.list_(pa.int32())), ("v_re", _FLOATS), ("v_im", _FLOATS),
])  # fmt: skip
_NODE_ARRAYS: dict[str, type[np.generic]] = {
    "base_v": np.float64, "nominal_v": np.float64, "source_nodes": np.int64,
    "grounded_nodes": np.int64, "pd_element_indices": np.int64,
}  # fmt: skip
_OBSERVATION_VECTORS: dict[str, type[np.generic]] = {
    "z": np.float64, "sigma": np.float64, "present": np.bool_, "sensor_online": np.bool_,
}  # fmt: skip
_NAME_FIELDS = ("node_buses", "node_conductors", "node_opendss_names", "pd_element_names",
                "pd_element_classes")  # fmt: skip
_REPORTED = ("study", "public_study_digest", "dataset_manifest_digest", "split", "split_digest",
             "reference")  # fmt: skip
"""The fields of the study report a bundle manifest repeats at its top."""
_PRIVATE = frozenset({"seed", "study_digest", "placement_digest"})
"""The seed and the digests over it: a low-entropy seed would be found by trial from them."""
DIGEST_KEYS = ("public_study_digest", "dataset_manifest_digest")
"""The schema metadata of an estimates file that ties it to a study (all but its seed) and a
dataset."""

EstimateRow = tuple[SampleKey, str, NDArray[np.complex128] | None, float | None]
"""An estimate: key, status, node voltages in V (None unless solved), wall time in s."""


def _sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_only(value: Any, dtype: Any) -> NDArray[Any]:
    out = np.array(value, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def dataset_digest(manifest: Manifest) -> str:
    """SHA-256 of what fixes a dataset's data: config hash, schema, versions and networks (their
    indices included: a merge renumbers them, and its scenario ids with them)."""
    fixed = ("config_hash", "schema_version", "versions", "networks")
    return _sha256({name: getattr(manifest, name) for name in fixed})


def state_hash(variant_id: str, state_id: str | None) -> str:
    """The file stem of a network state in a bundle."""
    return _sha256([variant_id, state_id])[:24]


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
        flags = _read_only(self.prior_flags, np.bool_)
        if flags.tolist() != [c.is_prior for c in self.layout.channels]:
            raise ValueError(f"{owner}: prior_flags must be the channels' is_prior")
        object.__setattr__(self, "prior_flags", flags)
        if not self.reference:
            raise ValueError(f"{owner}: empty reference")


def estimator_sample(record: ScenarioMeasurementRecord) -> StateEstimationSample:
    """The allow-listed part of an eligible record (module doc): what an estimator sees."""
    bundle, observation, simulation = record.bundle, record.observation, record.simulation
    if bundle is None or observation is None or simulation is None:
        raise ValueError(f"scenario {record.scenario_id}: no observations")
    layout, reference = bundle.layout, simulation.effective_reference or bundle.layout.reference
    flags = [c.is_prior for c in layout.channels]
    return StateEstimationSample(
        record.key, bundle.network_data, layout, observation, np.array(flags), reference
    )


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
            for _ in self._records(False, 0):
                pass
        assert self._report is not None
        return self._report

    def _records(self, shuffle: bool, shuffle_seed: int) -> Iterator[ScenarioMeasurementRecord]:
        ids = list(self.scenario_ids)
        if shuffle:
            ids = np.random.default_rng(shuffle_seed).permutation(ids).tolist()
        summary = StreamSummary()
        states: dict[str, tuple[str, CompiledStateBundle]] = {}  # variant -> its first state
        stream = self.streamer.stream(scenario_ids=ids, batch_size=self.batch_size)
        for record in stream:
            summary.add(record)
            seen = states.get(record.variant_id)
            state = record.state_id or ""
            if record.bundle is not None and (seen is None or state < seen[0]):
                states[record.variant_id] = (state, record.bundle)
            yield record
        self._report = self._make_report(summary, [b for _, b in states.values()])

    def _make_report(
        self, summary: StreamSummary, bundles: Sequence[CompiledStateBundle]
    ) -> StudyReport:
        config = self.config
        eligible: Counter[str] = Counter()
        installed: Counter[str] = Counter()
        exclusions: Counter[str] = Counter()
        for bundle in bundles:
            eligible[bundle.layout.network_id] += bundle.eligible_services
            installed[bundle.layout.network_id] += len(bundle.services)
            exclusions.update(e.reason for e in bundle.exclusions)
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


def to_pyg_data(sample: StateEstimationSample) -> Any:
    """``sample`` as a ``torch_geometric.data.Data`` (float64): ``x`` (nominal and base voltage
    in V, one-hot conductor of ``CONDUCTOR_CLASSES``, is source, is grounded), ``edge_index`` and
    ``edge_attr`` (G, B in S) of ``y_state``'s nonzeros, the observation vectors and
    ``prior_flags``; ``sample_key`` apart, as metadata. ``ImportError`` without torch and PyG."""
    try:
        torch = importlib.import_module("torch")
        data_class = importlib.import_module("torch_geometric.data").Data
    except ImportError as error:
        raise ImportError(
            "to_pyg_data needs torch and torch_geometric, which gridfm-datakit-distr does not "
            "depend on: pip install torch torch-geometric"
        ) from error
    net, obs = sample.network, sample.observation
    nodes = np.arange(net.n_nodes)
    onehot = np.array(
        [[c == name for name in CONDUCTOR_CLASSES] for c in net.node_conductors], dtype=np.float64
    ).reshape(net.n_nodes, len(CONDUCTOR_CLASSES))
    flags = (np.isin(nodes, net.source_nodes), np.isin(nodes, net.grounded_nodes))
    x = np.column_stack([net.nominal_v, net.base_v, onehot, *flags]).astype(np.float64)
    coo = net.y_state.tocoo()

    def tensor(values: Any, dtype: Any) -> Any:
        return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype)

    vectors = {name: tensor(getattr(obs, name), torch.float64) for name in ("z", "sigma")}
    vectors |= {
        name: tensor(getattr(obs, name), torch.bool) for name in ("present", "sensor_online")
    }
    data = data_class(
        x=tensor(x, torch.float64),
        edge_index=tensor(np.vstack([coo.row, coo.col]), torch.long),
        edge_attr=tensor(np.column_stack([coo.data.real, coo.data.imag]), torch.float64),
        prior_flags=tensor(sample.prior_flags, torch.bool),
        **vectors,
    )
    data.sample_key = sample.key
    return data


def _atomic(path: Path, write: Callable[[Path], object]) -> Path:
    """``write`` a uniquely named temporary file next to ``path``, renamed over it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(tmp_name(path))
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _write_json(path: Path, payload: Any) -> Path:
    text = json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n"
    return _atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def _write_npz(path: Path, arrays: Mapping[str, NDArray[Any]]) -> Path:
    """An ``.npz`` of ``arrays`` with fixed member dates: the same arrays, the same bytes."""

    def write(tmp: Path) -> None:
        with zipfile.ZipFile(tmp, "w") as archive:
            for name, array in arrays.items():
                info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                with archive.open(info, "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.ascontiguousarray(array))

    return _atomic(path, write)


def _write_state(out: Path, stem: str, sample: StateEstimationSample) -> dict[str, Any]:
    """A network state's files; returns their entry of the bundle manifest."""
    net, layout = sample.network, sample.layout
    y = net.y_state
    arrays: dict[str, NDArray[Any]] = {name: getattr(net, name) for name in _NODE_ARRAYS}
    arrays |= {f"pd_yprim_{i:06d}": yprim for i, yprim in enumerate(net.pd_yprims)}
    arrays |= {"y_state_data": y.data, "y_state_indices": y.indices, "y_state_indptr": y.indptr}
    branches = np.array(net.allowed_device_branches, np.int64)
    arrays["allowed_device_branches"] = branches.reshape(-1, 2)
    names: dict[str, Any] = {name: list(getattr(net, name)) for name in _NAME_FIELDS}
    names |= {
        "network_id": net.network_id,
        "variant_id": net.variant_id,
        "n_nodes": net.n_nodes,
        "pd_terminals": [[list(t) for t in terminals] for terminals in net.pd_terminals],
        "n_pd_yprims": len(net.pd_yprims),
    }
    arrays_file, layout_file = f"states/{stem}.npz", f"states/{stem}.layout.json"
    _write_npz(out / arrays_file, arrays)
    _write_json(
        out / layout_file,
        {"network": names, "layout": asdict(layout), "layout_digest": layout.digest()},
    )
    ids = {"variant_id": layout.variant_id, "state_id": layout.state_id}
    return {**ids, "arrays": arrays_file, "layout": layout_file}


def export_dsse_bundle(dataset: StateEstimationDataset, out_dir: Path | str) -> Path:
    """Write the samples of ``dataset`` as a bundle in ``out_dir`` (module doc); returns it.
    ``FileExistsError`` if ``out_dir`` exists and is not an empty directory. The manifest is
    written last: a directory without it is no bundle."""
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not empty: a bundle is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    columns: dict[str, list[Any]] = {name: [] for name in OBSERVATION_SCHEMA.names}
    states: dict[str, dict[str, Any]] = {}
    for sample in dataset.observations():
        stem = state_hash(sample.layout.variant_id, sample.layout.state_id)
        if stem not in states:
            states[stem] = _write_state(out, stem, sample)
        obs = sample.observation
        for name in KEY_COLUMNS:
            columns[name].append(getattr(sample.key, name))
        columns["state_hash"].append(stem)
        columns["layout_digest"].append(obs.layout_digest)
        columns["reference"].append(sample.reference)
        for name in _OBSERVATION_VECTORS:
            columns[name].append(getattr(obs, name).tolist())
    table = pa.table(columns, schema=OBSERVATION_SCHEMA)
    _atomic(out / OBSERVATIONS_FILE, lambda tmp: pq.write_table(table, tmp))
    report = dataset.study_report()
    keys = [dict(zip(KEY_COLUMNS, row, strict=True)) for row in zip(
        *(columns[name] for name in KEY_COLUMNS), strict=True
    )]  # fmt: skip
    _write_json(
        out / MANIFEST_FILE,
        {
            **{name: getattr(report, name) for name in _REPORTED},
            "bundle_format_version": BUNDLE_FORMAT_VERSION,
            "assumptions": list(ASSUMPTIONS),
            "n_samples": table.num_rows,
            "sample_keys": keys,
            "network_state_files": states,
            "study_report": report.public_dict(),
        },
    )
    return out


def _layout_of(data: Mapping[str, Any]) -> MeasurementLayout:
    """A layout from its ``asdict`` form (JSON lists back to tuples)."""

    def tuples(item: Mapping[str, Any]) -> dict[str, Any]:
        return {k: tuple(v) if isinstance(v, list) else v for k, v in item.items()}

    return MeasurementLayout(
        **{k: data[k] for k in ("network_id", "variant_id", "state_id", "reference")},
        sensors=tuple(SensorSpec(**tuples(s)) for s in data["sensors"]),
        channels=tuple(ChannelSpec(**c) for c in data["channels"]),
        exclusions=tuple(ExclusionRecord(**tuples(e)) for e in data["exclusions"]),
    )


def _load_state(
    root: Path, entry: Mapping[str, Any]
) -> tuple[NetworkMeasurementData, MeasurementLayout]:
    """A network state of a bundle; ``ValueError`` if its layout is not the one written."""
    meta = json.loads((root / entry["layout"]).read_text(encoding="utf-8"))
    layout = _layout_of(meta["layout"])
    if layout.digest() != meta["layout_digest"]:
        raise ValueError(f"{entry['layout']}: the layout does not match its digest")
    names = meta["network"]
    with np.load(root / entry["arrays"], allow_pickle=False) as found:
        a = {name: found[name] for name in found.files}
    n = int(names["n_nodes"])
    stored: dict[str, Any] = {name: _read_only(a[name], t) for name, t in _NODE_ARRAYS.items()}
    stored |= {name: tuple(names[name]) for name in _NAME_FIELDS}
    network = NetworkMeasurementData(
        network_id=names["network_id"],
        variant_id=names["variant_id"],
        n_nodes=n,
        y_state=sp.csr_matrix(
            (a["y_state_data"], a["y_state_indices"], a["y_state_indptr"]), shape=(n, n)
        ),
        pd_terminals=tuple(tuple(tuple(t) for t in e) for e in names["pd_terminals"]),
        pd_yprims=tuple(
            _read_only(a[f"pd_yprim_{i:06d}"], np.complex128) for i in range(names["n_pd_yprims"])
        ),
        allowed_device_branches=tuple(
            (int(p), int(q)) for p, q in a["allowed_device_branches"].tolist()
        ),
        **stored,
    )
    return network, layout


def load_dsse_bundle(bundle_dir: Path | str) -> tuple[dict[str, Any], list[StateEstimationSample]]:
    """The manifest and the samples (in their written order) of a bundle, read from its files
    alone. ``ValueError`` for another format version or files that do not match."""
    root = Path(bundle_dir)
    manifest: dict[str, Any] = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    version = manifest.get("bundle_format_version")
    if version != BUNDLE_FORMAT_VERSION:
        raise ValueError(f"{root}: bundle format {version!r}, this version reads "
                         f"{BUNDLE_FORMAT_VERSION!r}")  # fmt: skip
    states = {h: _load_state(root, e) for h, e in manifest["network_state_files"].items()}
    table = pq.read_table(root / OBSERVATIONS_FILE)
    if table.schema.remove_metadata() != OBSERVATION_SCHEMA:
        raise ValueError(f"{root / OBSERVATIONS_FILE}: not the observation schema")
    assumptions = tuple(manifest["assumptions"])
    samples = []
    for row in table.to_pylist():
        network, layout = states[row["state_hash"]]
        vectors = {name: np.array(row[name], t) for name, t in _OBSERVATION_VECTORS.items()}
        observation = ObservationSet(row["layout_digest"], layout.channel_ids, **vectors)
        key = SampleKey(*(row[name] for name in KEY_COLUMNS))
        flags = np.array([c.is_prior for c in layout.channels], dtype=np.bool_)
        sample = StateEstimationSample(
            key, network, layout, observation, flags, row["reference"], assumptions
        )
        samples.append(sample)
    if len(samples) != manifest["n_samples"]:
        raise ValueError(f"{root}: {len(samples)} samples, the manifest says "
                         f"{manifest['n_samples']}")  # fmt: skip
    return manifest, samples


def write_estimates_parquet(
    estimates: Sequence[EstimateRow],
    path: Path | str,
    *,
    bundle_manifest: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``estimates`` to the Parquet file ``path`` (:data:`ESTIMATE_SCHEMA`); returns it.
    With ``bundle_manifest``, its :data:`DIGEST_KEYS` go to the schema metadata."""
    columns: dict[str, list[Any]] = {name: [] for name in ESTIMATE_SCHEMA.names}
    for key, status, v, wall_time_s in estimates:
        for name in KEY_COLUMNS:
            columns[name].append(getattr(key, name))
        columns["status"].append(status)
        columns["wall_time_s"].append(wall_time_s)
        values = None if v is None else np.asarray(v, dtype=np.complex128).ravel()
        columns["node_idx"].append(None if values is None else list(range(values.size)))
        columns["v_re"].append(None if values is None else values.real.tolist())
        columns["v_im"].append(None if values is None else values.imag.tolist())
    metadata = {} if bundle_manifest is None else {k: str(bundle_manifest[k]) for k in DIGEST_KEYS}
    table = pa.table(columns, schema=ESTIMATE_SCHEMA.with_metadata(metadata))
    return _atomic(Path(path), lambda tmp: pq.write_table(table, tmp))


def read_estimates_parquet(
    path: Path | str,
    *,
    expected_public_study_digest: str | None = None,
    expected_dataset_digest: str | None = None,
) -> list[EstimateRow]:
    """The estimates of a file of :func:`write_estimates_parquet`. ``ValueError`` if its schema
    metadata names another study or dataset than the expected ones, for missing columns, or for
    ``node_idx`` other than each node once."""
    table = pq.read_table(path)
    stored = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}
    wanted = (expected_public_study_digest, expected_dataset_digest)
    expected = dict(zip(DIGEST_KEYS, wanted, strict=True))
    for name, want in expected.items():
        if want is not None and name in stored and stored[name] != want:
            raise ValueError(f"{path}: estimates of {name} {stored[name][:12]}..., not "
                             f"{want[:12]}... (made for another study or dataset)")  # fmt: skip
    missing = [name for name in ESTIMATE_SCHEMA.names if name not in table.column_names]
    if missing:
        raise ValueError(f"{path}: no column {', '.join(missing)}")
    out: list[EstimateRow] = []
    for row in table.select(ESTIMATE_SCHEMA.names).to_pylist():
        key = SampleKey(*(row[name] for name in KEY_COLUMNS))
        v = None
        if row["node_idx"] is not None:
            idx = np.asarray(row["node_idx"], dtype=np.int64)
            sizes = {len(row[name] or ()) for name in ("v_re", "v_im")}
            if sizes != {idx.size} or not np.array_equal(np.sort(idx), np.arange(idx.size)):
                raise ValueError(f"{path}: {key}: node_idx must list each node 0..n-1 once, "
                                 "with one v_re and one v_im each")  # fmt: skip
            v = np.empty(idx.size, dtype=np.complex128)
            v.real[idx] = row["v_re"]
            v.imag[idx] = row["v_im"]
        wall = row["wall_time_s"]
        out.append((key, str(row["status"]), v, None if wall is None else float(wall)))
    return out
