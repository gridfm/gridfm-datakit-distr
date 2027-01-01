"""``export-posseq``: the positive-sequence view of a dataset in gridfm-datakit's layout.

The view is computed after generation from the stored truth, so that a dataset holds the
three-phase model only. For each network:

1. each variant is read back (``views/stored.py``), its view built and solved for every
   converged scenario (``views/posseq.py``), one chunk at a time;
2. ``views/datakit_layout.py`` writes ``<out>/<network_id>/raw/`` from the solved chunks, in
   ``scenario_id`` order, one partition of scenarios at a time.

With one process the chunks stream straight into ``raw/``; with several, the variants are solved
in parallel processes, each chunk kept in ``<out>/<network_id>/.posseq-work/`` until its turn, and
the working directory is removed.

Next to ``raw/`` (graphkit's ``data_path``) stay ``posseq_scenarios.parquet``, the status of the
view of every scenario whose full model converged (a view that fails is recorded, never dropped),
and ``posseq_mapping.parquet``, the buses of the full model that each bus of
the view aggregates.
"""

from __future__ import annotations

import multiprocessing
import pickle
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest
from gridfm_datakit_distr.io.reader import VARIANTS, check_parts
from gridfm_datakit_distr.io.writer import COMPRESSION, parse_part_key
from gridfm_datakit_distr.networks.catalog import safe_relative_path
from gridfm_datakit_distr.views.datakit_layout import PartitionWriter
from gridfm_datakit_distr.views.posseq import PosSeqView, SolvedBatch, VariantStatic
from gridfm_datakit_distr.views.stored import PosSeqSettings, VariantStore

WORK_DIR = ".posseq-work"
STATUS_FILE = "posseq_scenarios.parquet"
MAPPING_FILE = "posseq_mapping.parquet"


@dataclass(frozen=True, slots=True)
class NetworkExport:
    network_id: str
    raw_dir: Path
    scenarios: int
    """Scenarios written to ``raw_dir``: those whose view converged."""
    statuses: dict[str, int]
    """View status -> scenarios, over every scenario whose full model converged."""


def export_posseq(
    dataset: Path, out: Path, networks: Sequence[str] | None = None, processes: int = 1
) -> list[NetworkExport]:
    """Export the view of ``networks`` (default: every network of the dataset) under ``out``."""
    manifest = Manifest.load(dataset)
    known = {str(n["network_id"]): int(n["network_idx"]) for n in manifest.networks}
    for network_id in known:  # each id becomes a folder under `out`; a dataset is outside input
        try:
            safe_relative_path(network_id)
        except ValueError as exc:
            raise ValueError(f"{dataset / MANIFEST}: {exc}") from exc
    chosen = list(networks) if networks else sorted(known, key=lambda n: known[n])
    unknown = [n for n in chosen if n not in known]
    if unknown:
        raise ValueError(f"not in the dataset: {', '.join(unknown)}")
    # The view is built from the files on disk: a failed or unfinished unit would drop silently.
    with_units = {u.network_id for u in manifest.units.values()}
    unfinished = {u.network_id for u in manifest.units.values() if u.status != "done"}
    incomplete = sorted({n for n in chosen if n in unfinished or n not in with_units})
    if incomplete:
        raise ValueError(
            f"incomplete in the dataset (failed, unfinished or no units; resume generate): "
            f"{', '.join(incomplete)}"
        )
    # the variants and chunks are found by listing these parts (VariantStore checks the rest)
    check_parts(dataset, [VARIANTS, "scenarios/scenario_meta"], manifest, chosen)
    settings = PosSeqSettings.from_manifest(manifest.config)
    return [_network(dataset, out, n, known[n], processes, settings) for n in chosen]


def _network(
    dataset: Path, out: Path, network_id: str, i: int, processes: int, settings: PosSeqSettings
) -> NetworkExport:
    target = out / network_id
    work = target / WORK_DIR
    shutil.rmtree(work, ignore_errors=True)
    writer = PartitionWriter(target / "raw")
    statuses: list[pa.Table] = []
    mappings: list[pa.Table] = []
    variants = _variant_indices(dataset, i)
    try:
        if processes > 1 and len(variants) > 1:
            work.mkdir(parents=True)
            context = multiprocessing.get_context("spawn")
            tasks = [(dataset, work, i, k, settings) for k in variants]
            with ProcessPoolExecutor(min(processes, len(tasks)), mp_context=context) as pool:
                list(pool.map(_variant_task, tasks))
            for k in variants:  # in variant order: scenario_id order
                with (work / f"v{k:04d}-meta.pkl").open("rb") as f:
                    status, mapping, n_batches = pickle.load(f)
                with (work / f"v{k:04d}-batches.pkl").open("rb") as f:
                    for _ in range(n_batches):  # a truncated file raises EOFError
                        static, batch = pickle.load(f)
                        writer.add(static, batch)
                statuses += status
                mappings += mapping
        else:
            for k in variants:
                status, mapping = _solve_variant(dataset, i, k, settings, writer.add)
                statuses += status
                mappings += mapping
    finally:
        shutil.rmtree(work, ignore_errors=True)
    n = writer.close()
    target.mkdir(parents=True, exist_ok=True)  # the writer makes it only with a partition
    status_table = _write(statuses, schema.POSSEQ_SCENARIOS, target / STATUS_FILE)
    _write(mappings, schema.POSSEQ_MAPPING, target / MAPPING_FILE)
    counts = Counter(str(s) for s in status_table.column("view_status").to_pylist())
    return NetworkExport(network_id, writer.raw_dir, n, dict(sorted(counts.items())))


def _variant_indices(dataset: Path, i: int) -> list[int]:
    """Indices of the variants of network ``i`` that the dataset holds."""
    parts = sorted((dataset / "variants/variants").glob(f"part-{i:05d}-*.parquet"))
    return [parse_part_key(p)[1] for p in parts]


def _solve_variant(
    dataset: Path,
    i: int,
    k: int,
    settings: PosSeqSettings,
    emit: Callable[[VariantStatic, SolvedBatch], None],
) -> tuple[list[pa.Table], list[pa.Table]]:
    """Build and solve the view of variant ``k`` of network ``i``, handing each chunk's converged
    scenarios to ``emit`` with the static arrays of the chunk's own states; returns the status of
    every scenario whose full model converged, per chunk, and the view's mapping."""
    store = VariantStore(dataset, i, k, settings)
    if store.first_state() is None:
        return [], []  # no scenario converged: nothing to export
    try:
        view = PosSeqView(store.variant(), settings)
    except Exception as exc:  # e.g. no three-phase backbone: recorded per scenario
        message = f"{type(exc).__name__}: {exc}"
        failed = [
            pa.table(
                {
                    "scenario_id": pa.array(sids, pa.int64()),
                    "variant_id": [store.variant_id] * len(sids),
                    "view_status": ["error"] * len(sids),
                    "view_message": [message] * len(sids),
                },
                schema=schema.POSSEQ_SCENARIOS,
            )
            for _, sids in store.converged()
        ]
        return failed, []
    statuses = []
    for _, scenarios in store.chunks():
        batch, status = view.solve_batch(scenarios)
        statuses.append(status)
        if batch.scenario_id.size:
            # the static of the batch's own states: the view's export cache is bounded, so the
            # static of every state solved so far could miss one this batch needs
            emit(view.static_data(batch.state_id), batch)
    return statuses, [view.mapping_table()]


def _variant_task(task: tuple[Path, Path, int, int, PosSeqSettings]) -> None:
    """Solve variant ``k`` of network ``i`` into ``work``: each chunk's static arrays and batch
    pickled in turn, then its statuses, mapping and number of batches (process entry point)."""
    dataset, work, i, k, settings = task
    n_batches = 0
    with (work / f"v{k:04d}-batches.pkl").open("wb") as f:

        def emit(static: VariantStatic, batch: SolvedBatch) -> None:
            nonlocal n_batches
            pickle.dump((static, batch), f)
            n_batches += 1

        status, mapping = _solve_variant(dataset, i, k, settings, emit)
    with (work / f"v{k:04d}-meta.pkl").open("wb") as f:
        pickle.dump((status, mapping, n_batches), f)


def _write(tables: list[pa.Table], table_schema: pa.Schema, path: Path) -> pa.Table:
    """``tables`` as one file at ``path`` (empty if none)."""
    data = pa.concat_tables(tables) if tables else table_schema.empty_table()
    pq.write_table(data, path, compression=COMPRESSION)
    return data
