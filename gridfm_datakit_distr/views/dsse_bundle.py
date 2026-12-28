"""A state-estimation bundle: what an estimator may see of a study, read without the dataset; and
the estimates that come back.

A bundle (:func:`export_dsse_bundle`):

- ``bundle_manifest.json``: versions, digests (the study's seedless digest, the dataset's, the
  realization's: :class:`~gridfm_datakit_distr.views.dsse_sample.RealizationDigest`), split,
  sample count, the network states, the study report without its seed (it regenerates every
  noise draw) or the digests over it;
- ``states/<hash>.npz`` and ``states/<hash>.layout.json`` per network state (sparse ``y_state``,
  PD Yprims, node data and unit connections; layout), each named in the manifest with its
  SHA-256;
- ``observations.parquet``: a row per sample, in sample order.

:func:`iter_dsse_bundle` streams the samples (row groups at a time, a bounded cache of network
states) and refuses, after the last one, observations that are not those the manifest names;
:func:`load_dsse_bundle` lists them. Estimates go to one Parquet file
(:func:`write_estimates_parquet`) whose schema metadata holds the three digests, so that
estimates made for another study, dataset or realization are refused
(:func:`iter_estimates_parquet`, :func:`read_estimates_parquet`). Every file is written under a
unique temporary name and renamed into place, Parquet in groups of :data:`ROWS_PER_GROUP` rows:
the same samples, the same bytes, however the dataset was read.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.io.manifest import tmp_name
from gridfm_datakit_distr.io.writer import parquet_options
from gridfm_datakit_distr.measurements.types import (
    ChannelSpec,
    ExclusionRecord,
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    SampleKey,
    SensorSpec,
    decode_unit_connections,
    encode_unit_connections,
)
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.views.dsse_sample import (
    ASSUMPTIONS,
    KEY_COLUMNS,
    RealizationDigest,
    StateEstimationSample,
    read_only,
)

if TYPE_CHECKING:
    from gridfm_datakit_distr.views.state_estimation import StateEstimationDataset

BUNDLE_FORMAT_VERSION = "1.2.0"
MANIFEST_FILE = "bundle_manifest.json"
OBSERVATIONS_FILE = "observations.parquet"
ROWS_PER_GROUP = 256
"""Rows per Parquet row group, and per read: what a reader or writer holds at a time."""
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
DIGEST_KEYS = ("public_study_digest", "dataset_manifest_digest", "realization_digest")
"""The schema metadata of an estimates file that ties it to a study (all but its seed), a
dataset and the observations it was made from."""
_REQUIRED_DIGESTS = frozenset({"realization_digest"})
"""Expected digests an estimates file must hold (the others are checked when it holds them)."""

EstimateRow = tuple[SampleKey, str, NDArray[np.complex128] | None, float | None]
"""An estimate: key, status, node voltages in V (None unless solved), wall time in s."""


def state_hash(variant_id: str, state_id: str | None) -> str:
    """The file stem of a network state in a bundle."""
    text = json.dumps([variant_id, state_id], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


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


@contextmanager
def _parquet_rows(path: Path, schema: pa.Schema) -> Iterator[Callable[[dict[str, Any]], None]]:
    """An ``append(row)`` writing rows to a temporary file :data:`ROWS_PER_GROUP` at a time (one
    row group each), renamed over ``path`` when the block ends without error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(tmp_name(path))
    rows: list[dict[str, Any]] = []
    try:
        with pq.ParquetWriter(tmp, schema, **parquet_options(schema)) as writer:

            def flush() -> None:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                rows.clear()

            def append(row: dict[str, Any]) -> None:
                rows.append(row)
                if len(rows) == ROWS_PER_GROUP:
                    flush()

            yield append
            if rows:
                flush()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _state_files(stem: str) -> tuple[str, str]:
    """The arrays and layout files of network state ``stem``, relative to the bundle."""
    return f"states/{stem}.npz", f"states/{stem}.layout.json"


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
        "unit_connections": encode_unit_connections(net.unit_connections),
    }
    arrays_file, layout_file = _state_files(stem)
    _write_npz(out / arrays_file, arrays)
    _write_json(
        out / layout_file,
        {"network": names, "layout": asdict(layout), "layout_digest": layout.digest()},
    )
    return {
        "variant_id": layout.variant_id,
        "state_id": layout.state_id,
        "arrays_sha256": _sha256_file(out / arrays_file),
        "layout_sha256": _sha256_file(out / layout_file),
    }


def _observation_row(sample: StateEstimationSample, stem: str) -> dict[str, Any]:
    obs = sample.observation
    row: dict[str, Any] = {name: getattr(sample.key, name) for name in KEY_COLUMNS}
    row |= {"state_hash": stem, "layout_digest": obs.layout_digest, "reference": sample.reference}
    return row | {name: getattr(obs, name).tolist() for name in _OBSERVATION_VECTORS}


def export_dsse_bundle(dataset: StateEstimationDataset, out_dir: Path | str) -> Path:
    """Write the samples of ``dataset`` as a bundle in ``out_dir`` (module doc), streaming them;
    returns it. ``FileExistsError`` if ``out_dir`` exists and is not an empty directory. The
    manifest is written last: a directory without it is no bundle."""
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not empty: a bundle is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    states: dict[str, dict[str, Any]] = {}
    realization = RealizationDigest()
    n_samples = 0
    with _parquet_rows(out / OBSERVATIONS_FILE, OBSERVATION_SCHEMA) as append:
        for sample in dataset.observations():
            stem = state_hash(sample.layout.variant_id, sample.layout.state_id)
            if stem not in states:
                states[stem] = _write_state(out, stem, sample)
            realization.add(sample.key, sample.reference, sample.observation)
            append(_observation_row(sample, stem))
            n_samples += 1
    report = dataset.study_report()
    _write_json(
        out / MANIFEST_FILE,
        {
            **{name: getattr(report, name) for name in _REPORTED},
            "bundle_format_version": BUNDLE_FORMAT_VERSION,
            "assumptions": list(ASSUMPTIONS),
            "n_samples": n_samples,
            "realization_digest": realization.hexdigest(),
            "network_state_files": states,
            "study_report": report.public_dict(),
        },
    )
    return out


def read_dsse_manifest(bundle_dir: Path | str) -> dict[str, Any]:
    """The manifest of a bundle; ``ValueError`` for another format version."""
    root = Path(bundle_dir)
    manifest: dict[str, Any] = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    version = manifest.get("bundle_format_version")
    if version != BUNDLE_FORMAT_VERSION:
        raise ValueError(f"{root}: bundle format {version!r}, this version reads "
                         f"{BUNDLE_FORMAT_VERSION!r}")  # fmt: skip
    return manifest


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


def _verified(root: Path, name: str, sha256: str) -> bytes:
    """The bytes of bundle file ``name``; ``ValueError`` unless they hash to ``sha256``."""
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{root / name}: not the file the manifest names (SHA-256 differs)")
    return data


def _load_state(
    root: Path, stem: str, entry: Mapping[str, Any]
) -> tuple[NetworkMeasurementData, MeasurementLayout]:
    """A network state of a bundle; ``ValueError`` if a file is not the one written."""
    if state_hash(entry["variant_id"], entry["state_id"]) != stem:
        raise ValueError(f"{root}: network state {stem} is not that of its manifest entry")
    arrays_file, layout_file = _state_files(stem)
    meta = json.loads(_verified(root, layout_file, entry["layout_sha256"]))
    layout = _layout_of(meta["layout"])
    if layout.digest() != meta["layout_digest"]:
        raise ValueError(f"{layout_file}: the layout does not match its digest")
    names = meta["network"]
    raw = io.BytesIO(_verified(root, arrays_file, entry["arrays_sha256"]))
    with np.load(raw, allow_pickle=False) as found:
        a = {name: found[name] for name in found.files}
    n = int(names["n_nodes"])
    stored: dict[str, Any] = {name: read_only(a[name], t) for name, t in _NODE_ARRAYS.items()}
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
            read_only(a[f"pd_yprim_{i:06d}"], np.complex128) for i in range(names["n_pd_yprims"])
        ),
        allowed_device_branches=tuple(
            (int(p), int(q)) for p, q in a["allowed_device_branches"].tolist()
        ),
        unit_connections=decode_unit_connections(names["unit_connections"]),
        **stored,
    )
    return network, layout


def iter_dsse_bundle(
    bundle_dir: Path | str, *, cache_size: int = 64
) -> Iterator[StateEstimationSample]:
    """The samples of a bundle in their written order, read from its files alone,
    :data:`ROWS_PER_GROUP` rows at a time with at most ``cache_size`` network states held
    (samples of a held state share its network data). ``ValueError`` at once for another
    format version or observation schema; while streaming, for a state file that is not the one
    written; after the last sample, unless the samples are those the manifest counts and names
    (``n_samples``, ``realization_digest``): a consumer that stops early skips that check."""
    root = Path(bundle_dir)
    manifest = read_dsse_manifest(root)
    states: BoundedCache[str, tuple[NetworkMeasurementData, MeasurementLayout]] = BoundedCache(
        cache_size
    )
    rows = pq.ParquetFile(root / OBSERVATIONS_FILE)
    if rows.schema_arrow.remove_metadata() != OBSERVATION_SCHEMA:
        raise ValueError(f"{root / OBSERVATIONS_FILE}: not the observation schema")
    return _bundle_samples(root, manifest, rows, states)


def _bundle_samples(
    root: Path,
    manifest: Mapping[str, Any],
    rows: pq.ParquetFile,
    states: BoundedCache[str, tuple[NetworkMeasurementData, MeasurementLayout]],
) -> Iterator[StateEstimationSample]:
    entries = manifest["network_state_files"]
    assumptions = tuple(manifest["assumptions"])
    realization = RealizationDigest()
    n_samples = 0
    for batch in rows.iter_batches(batch_size=ROWS_PER_GROUP):
        for row in batch.to_pylist():
            stem = row["state_hash"]
            if stem not in entries:
                raise ValueError(f"{root}: observations of network state {stem}, not in the "
                                 "manifest")  # fmt: skip
            network, layout = states.get_or_set(
                stem, partial(_load_state, root, stem, entries[stem])
            )
            vectors = {name: np.array(row[name], t) for name, t in _OBSERVATION_VECTORS.items()}
            observation = ObservationSet(row["layout_digest"], layout.channel_ids, **vectors)
            key = SampleKey(*(row[name] for name in KEY_COLUMNS))
            flags = np.array([c.is_prior for c in layout.channels], dtype=np.bool_)
            realization.add(key, row["reference"], observation)
            n_samples += 1
            yield StateEstimationSample(
                key, network, layout, observation, flags, row["reference"], assumptions
            )
    if n_samples != manifest["n_samples"]:
        raise ValueError(f"{root}: {n_samples} samples, the manifest says "
                         f"{manifest['n_samples']}")  # fmt: skip
    if realization.hexdigest() != manifest["realization_digest"]:
        raise ValueError(f"{root}: the observations are not those the manifest names "
                         "(realization digest differs)")  # fmt: skip


def load_dsse_bundle(bundle_dir: Path | str) -> tuple[dict[str, Any], list[StateEstimationSample]]:
    """The manifest and the samples of a bundle (:func:`iter_dsse_bundle`, every network state
    held: the samples of a state share its network data)."""
    manifest = read_dsse_manifest(bundle_dir)
    size = max(1, len(manifest["network_state_files"]))
    return manifest, list(iter_dsse_bundle(bundle_dir, cache_size=size))


def write_estimates_parquet(
    estimates: Iterable[EstimateRow],
    path: Path | str,
    *,
    bundle_manifest: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``estimates`` (any iterable, streamed) to the Parquet file ``path``
    (:data:`ESTIMATE_SCHEMA`); returns it. With ``bundle_manifest``, its :data:`DIGEST_KEYS`
    go to the schema metadata (``ValueError`` if it lacks one)."""
    metadata: dict[str, str] = {}
    if bundle_manifest is not None:
        missing = [k for k in DIGEST_KEYS if k not in bundle_manifest]
        if missing:
            raise ValueError(f"bundle_manifest has no {', '.join(missing)}")
        metadata = {k: str(bundle_manifest[k]) for k in DIGEST_KEYS}
    out = Path(path)
    with _parquet_rows(out, ESTIMATE_SCHEMA.with_metadata(metadata)) as append:
        for key, status, v, wall_time_s in estimates:
            row: dict[str, Any] = {name: getattr(key, name) for name in KEY_COLUMNS}
            row |= {"status": status, "wall_time_s": wall_time_s}
            values = None if v is None else np.asarray(v, dtype=np.complex128).ravel()
            row["node_idx"] = None if values is None else list(range(values.size))
            row["v_re"] = None if values is None else values.real.tolist()
            row["v_im"] = None if values is None else values.imag.tolist()
            append(row)
    return out


def iter_estimates_parquet(
    path: Path | str,
    *,
    expected_public_study_digest: str | None = None,
    expected_dataset_digest: str | None = None,
    expected_realization_digest: str | None = None,
) -> Iterator[EstimateRow]:
    """The estimates of a file of :func:`write_estimates_parquet`, :data:`ROWS_PER_GROUP` rows
    at a time. ``ValueError`` at once if the schema metadata names another study, dataset or
    realization than an expected one, holds no realization digest when one is expected, or
    misses a column; while streaming, for ``node_idx`` other than each node once."""
    rows = pq.ParquetFile(path)
    schema = rows.schema_arrow
    stored = {k.decode(): v.decode() for k, v in (schema.metadata or {}).items()}
    wanted = (expected_public_study_digest, expected_dataset_digest, expected_realization_digest)
    for name, want in zip(DIGEST_KEYS, wanted, strict=True):
        found = stored.get(name)
        if want is None or (found is None and name not in _REQUIRED_DIGESTS):
            continue
        if found is None:
            raise ValueError(f"{path}: estimates without a {name}: made from observations "
                             "that cannot be told apart")  # fmt: skip
        if found != want:
            raise ValueError(f"{path}: estimates of {name} {found[:12]}..., not {want[:12]}... "
                             "(made for another study, dataset or realization)")  # fmt: skip
    missing = [name for name in ESTIMATE_SCHEMA.names if name not in schema.names]
    if missing:
        raise ValueError(f"{path}: no column {', '.join(missing)}")
    return _estimate_rows(path, rows)


def _estimate_rows(path: Path | str, rows: pq.ParquetFile) -> Iterator[EstimateRow]:
    for batch in rows.iter_batches(batch_size=ROWS_PER_GROUP, columns=ESTIMATE_SCHEMA.names):
        for row in batch.to_pylist():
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
            yield key, str(row["status"]), v, None if wall is None else float(wall)


def read_estimates_parquet(
    path: Path | str,
    *,
    expected_public_study_digest: str | None = None,
    expected_dataset_digest: str | None = None,
    expected_realization_digest: str | None = None,
) -> list[EstimateRow]:
    """:func:`iter_estimates_parquet` as a list."""
    return list(
        iter_estimates_parquet(
            path,
            expected_public_study_digest=expected_public_study_digest,
            expected_dataset_digest=expected_dataset_digest,
            expected_realization_digest=expected_realization_digest,
        )
    )
