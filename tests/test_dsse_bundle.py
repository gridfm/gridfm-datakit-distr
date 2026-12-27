"""Tests for state-estimation bundles and estimates files: streamed reads and writes in bounded
row groups, bytes that do not depend on how the dataset was read, and refusal of files that are
not the ones written."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.measurements.types import SampleKey
from gridfm_datakit_distr.views import dsse_bundle
from gridfm_datakit_distr.views.state_estimation import (
    MANIFEST_FILE,
    OBSERVATIONS_FILE,
    StateEstimationDataset,
    export_dsse_bundle,
    iter_dsse_bundle,
    iter_estimates_parquet,
    load_dsse_bundle,
    read_dsse_manifest,
    write_estimates_parquet,
)
from tests.test_measurement_dataset import NETWORK, STUDY
from tests.test_state_estimation_view import files_of, fingerprint, lv_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return lv_dataset(tmp_path_factory.mktemp("dsse_bundle"))


@pytest.fixture
def small_groups(monkeypatch: pytest.MonkeyPatch) -> int:
    """Row groups of 3 rows: the 12 samples of the dataset take several."""
    monkeypatch.setattr(dsse_bundle, "ROWS_PER_GROUP", 3)
    return 3


def export(dataset: Path, out: Path, **kwargs: Any) -> Path:
    return export_dsse_bundle(StateEstimationDataset(dataset, STUDY, **kwargs), out)


def test_the_bytes_do_not_depend_on_how_the_dataset_is_read(
    dataset: Path, tmp_path: Path, small_groups: int
) -> None:
    one = export(dataset, tmp_path / "one", batch_size=1, cache_size=1)
    many = export(dataset, tmp_path / "many", batch_size=64)
    assert files_of(one) == files_of(many)
    meta = pq.ParquetFile(one / OBSERVATIONS_FILE).metadata
    sizes = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
    assert len(sizes) > 1
    assert max(sizes) == small_groups
    assert sum(sizes) == read_dsse_manifest(one)["n_samples"]


def test_streaming_reads_the_samples_of_the_convenient_load(
    dataset: Path, tmp_path: Path, small_groups: int
) -> None:
    out = export(dataset, tmp_path / "b")
    manifest, samples = load_dsse_bundle(out)
    assert read_dsse_manifest(out) == manifest
    streamed = iter_dsse_bundle(out, cache_size=1)
    assert isinstance(streamed, Iterator)
    assert [fingerprint(s) for s in streamed] == [fingerprint(s) for s in samples]
    shared: dict[tuple[str, str | None], Any] = {}  # load holds every state: samples share it
    for s in samples:
        network = shared.setdefault((s.layout.variant_id, s.layout.state_id), s.network)
        assert s.network is network
    assert len(shared) == len(manifest["network_state_files"]) > 1
    assert all(s.network.unit_connections for s in samples)


def rewrite(path: Path, column: str, change: Callable[[list[Any]], list[Any]]) -> None:
    """Rewrite ``column`` of the Parquet file ``path`` as ``change(values)``."""
    table = pq.read_table(path)
    at = table.schema.get_field_index(column)
    field = table.schema.field(at)
    table = table.set_column(at, field, pa.array(change(table[column].to_pylist()), field.type))
    pq.write_table(table, path)


def nudged(rows: list[Any]) -> list[Any]:
    """The first nonzero reading of the first sample, plus 1e-9 of itself."""
    i = next(i for i, z in enumerate(rows[0]) if z != 0.0)
    rows[0][i] *= 1 + 1e-9
    return rows


def test_a_bundle_that_is_not_the_one_written_is_refused(dataset: Path, tmp_path: Path) -> None:
    out = export(dataset, tmp_path / "b")
    manifest = read_dsse_manifest(out)
    stem = next(iter(manifest["network_state_files"]))

    def drop_last(path: Path) -> None:
        pq.write_table(pq.read_table(path).slice(0, manifest["n_samples"] - 1), path)

    def swap_first(path: Path) -> None:
        table = pq.read_table(path)
        order = [1, 0, *range(2, table.num_rows)]
        pq.write_table(table.take(order), path)

    cases: dict[str, tuple[Callable[[Path], None], str]] = {
        "a reading": (
            lambda root: rewrite(root / OBSERVATIONS_FILE, "z", nudged),
            "realization digest differs",
        ),
        "the order": (lambda root: swap_first(root / OBSERVATIONS_FILE), "realization digest"),
        "a sample": (lambda root: drop_last(root / OBSERVATIONS_FILE), "the manifest says"),
        "a state's arrays": (
            lambda root: (root / "states" / f"{stem}.npz").write_bytes(
                (out / "states" / f"{stem}.npz").read_bytes() + b"\0"
            ),
            "SHA-256 differs",
        ),
        "a state's name": (
            lambda root: rewrite(
                root / OBSERVATIONS_FILE, "state_hash", lambda v: ["0" * 24] * len(v)
            ),
            "not in the manifest",
        ),
    }
    for name, (corrupt, message) in cases.items():
        copy = tmp_path / name.replace(" ", "_").replace("'", "")
        shutil.copytree(out, copy)
        corrupt(copy)
        with pytest.raises(ValueError, match=message):
            load_dsse_bundle(copy)
        with pytest.raises(ValueError, match=message):
            list(iter_dsse_bundle(copy, cache_size=1))
    entry = manifest["network_state_files"][stem]
    renamed = tmp_path / "renamed"
    shutil.copytree(out, renamed)
    moved = {**manifest, "network_state_files": {stem: {**entry, "state_id": "other"}}}
    (renamed / MANIFEST_FILE).write_text(json.dumps(moved))
    with pytest.raises(ValueError, match="not that of its manifest entry"):
        load_dsse_bundle(renamed)


def estimates(n: int) -> Iterator[dsse_bundle.EstimateRow]:
    """``n`` estimates, made one at a time."""
    for s in range(n):
        v = None if s % 4 == 3 else np.arange(3) + 1j * s
        yield SampleKey(NETWORK, 0, s, "stream", 0, 0), "ok", v, float(s)


def test_estimates_stream_in_bounded_groups(tmp_path: Path, small_groups: int) -> None:
    path = write_estimates_parquet(estimates(10), tmp_path / "e.parquet")
    meta = pq.ParquetFile(path).metadata
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [3, 3, 3, 1]
    back = iter_estimates_parquet(path)
    assert isinstance(back, Iterator)
    for (k, st, v, t), (k0, st0, v0, t0) in zip(back, estimates(10), strict=True):
        assert (k, st, t) == (k0, st0, t0)
        assert (v is None and v0 is None) or (v is not None and v.tolist() == v0.tolist())
    assert not list(tmp_path.glob(".*.tmp"))


def test_a_failed_write_leaves_no_file(tmp_path: Path, small_groups: int) -> None:
    def failing() -> Iterator[dsse_bundle.EstimateRow]:
        yield from islice(estimates(10), 5)  # a row group written before the failure
        raise RuntimeError("estimator crashed")

    with pytest.raises(RuntimeError, match="estimator crashed"):
        write_estimates_parquet(failing(), tmp_path / "e.parquet")
    assert list(tmp_path.iterdir()) == []
    previous = write_estimates_parquet(estimates(2), tmp_path / "e.parquet")
    before = previous.read_bytes()
    with pytest.raises(RuntimeError):
        write_estimates_parquet(failing(), previous)
    assert previous.read_bytes() == before  # an earlier file stays as it was
    assert [p.name for p in tmp_path.iterdir()] == ["e.parquet"]
