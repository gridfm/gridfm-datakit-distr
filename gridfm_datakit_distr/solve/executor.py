"""Dataset generation: work units, worker processes, manifest and resume.

A **unit** is a chunk of scenarios of one variant: ``scenarios [c * chunk_size, ...)`` of variant
``k`` of network ``i``. Its files are named by ``(i, k, c)`` and depend on nothing else (the seed
tree; order-independent scenarios), so the dataset is the same whatever the number of processes
and whatever the order of the units.

Units run in worker processes or, with one process, in the main process. The chunks of one
variant run sequentially on a single worker (variant affinity), so a process keeps the runner and
the OPF labeller of its last variant and consecutive chunks of a variant do not rebuild them;
with fewer variants than workers, units run one at a time, ordered by chunk. What every unit of
a run shares (config, jobs, versions) reaches a worker once, when it starts, and each task
carries only its own network's perturbation targets, never all networks'. Only the main process
writes the manifest: after each unit, its status, appended to a journal and compacted into
``manifest.json`` periodically and at the end.

**Resume.** A matching ``config_hash``, versions and custom circuit fingerprints allow a resume:
``done`` units are skipped, the others (re)run, as is a done unit whose parts are missing (a
copy that lost files: ``io.reader.unit_parts``) and every unit of a variant whose states are
(``io.integrity.missing_states``) or whose ``variants/elements`` part is, which the check needs; a
unit's files are written atomically under fixed names, so a rerun overwrites rather than
duplicates. A failed unit's files are removed. A network
whose units are all done is not loaded again: its row of ``catalog/networks`` is read back. Another
config needs ``settings.overwrite`` (the directory is replaced) or another dataset name.

**Finalisation**, after the units: the state tables are merged with their scenario counts, then
the dataset card is written. (The Croissant metadata are written on demand by ``croissant``; the
positive-sequence view is computed from a dataset by ``export-posseq``: ``views/posseq_export``;
the Kron view by ``views/kron``.)
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from gridfm_datakit_distr import __version__
from gridfm_datakit_distr.config.load import ConfigError, network_catalog, select_networks
from gridfm_datakit_distr.config.schema import GenerationConfig, QstsScenarios, SyntheticLoads
from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.extract.extract_electrical import unit_models
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.card import networks_table, write_card
from gridfm_datakit_distr.io.integrity import missing_states
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest, Unit, UnitStatus, config_hash
from gridfm_datakit_distr.io.model_parquet import ELEMENTS
from gridfm_datakit_distr.io.reader import missing_parts, read_table_or_none
from gridfm_datakit_distr.io.writer import (
    STATE_TABLES,
    VARIANT_PART_TABLES,
    DatasetWriter,
    part_key,
)
from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.networks import cache
from gridfm_datakit_distr.networks.catalog import (
    LOCAL_SOURCE,
    Catalog,
    LocalSource,
    Network,
    load_catalog,
)
from gridfm_datakit_distr.networks.fetch import verify_cached
from gridfm_datakit_distr.networks.prepare import customers_of, load_network, network_record
from gridfm_datakit_distr.scenarios.profiles import profile_issues
from gridfm_datakit_distr.solve.pf_batch import VariantRunner, prepare_options
from gridfm_datakit_distr.solve.qsts_schedule import qsts_range_issues, todo_groups
from gridfm_datakit_distr.solve.tables import chunk_tables, state_tables, variant_tables
from gridfm_datakit_distr.variants.dg import dg_capacity
from gridfm_datakit_distr.variants.generate import VariantResult, generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec
from gridfm_datakit_distr.variants.targets import VariantTargets, collect_targets

if TYPE_CHECKING:  # CasADi and the OPF modules load only with OPF labels; QSTS only with QSTS
    from gridfm_datakit_distr.solve.opf_labeller import OPFLabeller, OPFRow
    from gridfm_datakit_distr.solve.qsts import QstsRunner
    from gridfm_datakit_distr.solve.qsts_opf import QstsOPF


class GenerationError(RuntimeError):
    """A dataset that cannot be generated or resumed as configured."""


@dataclass(frozen=True, slots=True)
class Job:
    """A network of the dataset: its index in the seed tree and the model to load."""

    network_idx: int
    network: Network
    representation: str | None
    dg_kw: float | None = None
    """Capacity of the network's dispatchable generators (kW), computed once by
    :func:`generate`; None: no DG."""
    targets: VariantTargets | None = field(default=None, repr=False)
    """The network's perturbation targets, collected once by :func:`generate`; None: collected
    by the worker."""
    local_source: LocalSource | None = None
    """Provenance read at preflight, shared by resume and the network table."""


@dataclass(frozen=True, slots=True)
class UnitResult:
    key: str
    status: UnitStatus
    message: str | None = None
    peak_rss_mib: float | None = None
    timings: dict[str, float] | None = None
    """A QSTS trajectory's timings (``Unit.timings``)."""


def peak_rss_mib() -> float | None:
    """Peak resident memory of this process so far (MiB), ``None`` where it cannot be read.
    Linux's ``VmHWM`` (KiB): ``ru_maxrss`` keeps the parent's peak across the fork and exec of a
    spawned worker (measured: it grew with the parent's). Windows' ``PeakWorkingSetSize``
    (bytes). Elsewhere ``ru_maxrss``: bytes on macOS, KiB on the other POSIX systems."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS: 7 SIZE_T after the peak
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("rest", ctypes.c_size_t * 7),
            ]

        try:
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            memory_info = kernel32.K32GetProcessMemoryInfo
            memory_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32]
            memory_info.restype = ctypes.c_int
            counters = Counters(cb=ctypes.sizeof(Counters))
            if not memory_info(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return None
        except (OSError, AttributeError):
            return None
        return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)


# ---------------------------------------------------------------------------------------- plan


def jobs_of(config: GenerationConfig, catalog: Catalog) -> list[Job]:
    """The networks of the dataset, in seed-tree order, with their representation's master;
    ``catalog`` need not hold the config's custom networks."""
    catalog = network_catalog(config.networks, catalog)
    jobs = []
    for i, selected in enumerate(select_networks(config.networks, catalog)):
        network = catalog.network(selected.network_id)
        if selected.representation is not None:
            network = network.with_representation(selected.representation)
        jobs.append(
            Job(i, network, selected.representation, local_source=catalog.local.get(network.id))
        )
    return jobs


@dataclass(frozen=True, slots=True)
class Preflight:
    """A generation checked before anything is written (:func:`preflight`)."""

    jobs: list[Job]


def preflight(
    config: GenerationConfig,
    catalog: Catalog,
    root: Path | None = None,
    *,
    jobs: list[Job] | None = None,
    require_fetched: bool = False,
    source: str = "<config>",
) -> Preflight:
    """Every check of a generation that needs no output, each file read once: the jobs (custom
    masters present); with ``require_fetched`` the sources fetched (:class:`GenerationError`
    naming the fetch); their files unchanged
    (:class:`~gridfm_datakit_distr.networks.fetch.FetchError`); the load profile provider serving
    every network (:class:`ConfigError` of ``source``); for QSTS, the trajectories fitting every
    network's source profiles (:func:`qsts_range_issues`). Pass ``jobs`` if already selected with
    :func:`jobs_of` to reuse their local circuit fingerprints."""
    if jobs is None:
        jobs = jobs_of(config, catalog)
    sources = sorted({job.network.source for job in jobs} - {LOCAL_SOURCE})  # nothing cached
    if require_fetched:
        missing = [s for s in sources if not cache.is_fetched(catalog.source(s), root)]
        if missing:
            raise GenerationError(f"run `gridfm_datakit_distr fetch {' '.join(missing)}` first")
    for source_id in sources:  # before anything compiles a cached network
        verify_cached(catalog.source(source_id), root)
    unserved = profile_issues(config.loads, [job.network for job in jobs], root)
    if unserved:  # else every unit of these networks would fail
        raise ConfigError(source, [("loads.provider", r) for r in unserved])
    range_issues = qsts_range_issues(config, jobs, root)
    if range_issues:
        raise ConfigError(source, range_issues)
    return Preflight(jobs)


def plan_units(config: GenerationConfig, jobs: Sequence[Job]) -> list[Unit]:
    """Every unit of the dataset: chunks of ``chunk_size`` scenarios of every variant. With
    QSTS, the parts of each trajectory (its half-open ranges of the trajectory plan: a part never
    spans two paths)."""
    n, size = config.scenarios.n_scenarios_per_variant, config.settings.chunk_size
    if isinstance(config.scenarios, QstsScenarios):
        ranges = list(config.scenarios.plan(size).part_ranges())
    else:
        ranges = [(c, c * size, min((c + 1) * size, n)) for c in range((n + size - 1) // size)]
    return [
        Unit(job.network.id, job.network_idx, k, c, first, stop)
        for job in jobs
        for k in range(config.variants.n_variants)
        for c, first, stop in ranges
    ]


def versions(config: GenerationConfig) -> dict[str, str]:
    """Generator and engine versions (they are part of a dataset's identity); CasADi's, read from
    the package metadata and never imported here, only with OPF labels."""
    found = {"generator": __version__, "opendss": DssContext.new().engine_version()}
    if config.opf is not None:
        found["casadi"] = version("casadi")
    return found


# -------------------------------------------------------------------------------------- driver


def generate(
    config: GenerationConfig,
    out: Path,
    *,
    catalog: Catalog | None = None,
    root: Path | None = None,
    preflight_data: Preflight | None = None,
) -> Manifest:
    """Generate (or resume) the dataset of ``config`` in ``out``; returns its manifest.
    ``preflight_data``: the config's :func:`preflight`, run here when None."""
    catalog = catalog or load_catalog()
    checked = preflight_data or preflight(config, catalog, root)
    manifest, known, replacing = _open(config, out, checked.jobs)
    _reopen_lost(out, manifest)  # before _network_tables: its networks load again
    jobs, networks = _network_tables(config, checked, catalog, root, manifest, known)
    if replacing:  # every network has loaded and can be represented in the dataset
        shutil.rmtree(out)
    manifest.save()  # a new manifest's first write: its networks loaded and checked
    DatasetWriter(out).write_table("catalog/networks", networks, schema.CATALOG_NETWORKS)
    manifest.add_units(plan_units(config, jobs))
    DatasetWriter(out).remove_temporary()  # what a killed run left; no worker runs yet
    todo = todo_groups(config, manifest)
    processes = config.settings.num_processes or os.cpu_count() or 1
    by_idx = {job.network_idx: job for job in jobs}
    try:
        if processes == 1 or not todo:
            # one process: the worker is this process and keeps the jobs' collected targets
            _init_worker(_Worker(config, out, root, manifest.config_hash, by_idx))
            for group in todo:
                _record_group(manifest, run_units(group))
        else:
            # spawned workers get the jobs without their heavy targets (never broadcast to
            # every worker): each task carries its own network's, or the worker collects them
            light = {i: replace(job, targets=None) for i, job in by_idx.items()}
            worker = _Worker(config, out, root, manifest.config_hash, light)
            _run_pool(manifest, worker, todo, processes, by_idx)
    finally:
        _init_worker(None)  # release the last variant's OpenDSS context and OPF problems
        manifest.compact()  # flush the unit journal into manifest.json
    finalise(out, manifest)
    return manifest


def _run_pool(
    manifest: Manifest,
    worker: _Worker,
    todo: Sequence[list[Unit]],
    processes: int,
    jobs: dict[int, Job],
) -> None:
    """Run the groups ``todo`` (:func:`todo_groups`) in ``processes`` spawned workers, each
    given ``worker`` once.

    The groups are bucketed by ``(network_idx, variant_idx)`` and the groups of a variant run
    sequentially on one worker (:func:`run_group`): a worker compiles a variant only when the
    variant changes (~100% ``_SLOT`` reuse instead of every worker compiling the same variant
    concurrently), and a failing chunk 0 never races its sibling chunks. With fewer variants than
    processes the variants would leave workers idle, so groups are submitted alone, ordered by
    ``(first chunk, network_idx, variant_idx)``. Every task carries its own network's targets.
    """
    variants: dict[tuple[int, int], list[list[Unit]]] = {}
    for group in todo:  # todo is in key order: the variants form in (network, variant) order
        variants.setdefault((group[0].network_idx, group[0].variant_idx), []).append(group)
    if len(variants) >= processes:
        tasks = [(groups, jobs[groups[0][0].network_idx].targets) for groups in variants.values()]
    else:
        ordered = sorted(todo, key=lambda g: (g[0].chunk, g[0].network_idx, g[0].variant_idx))
        tasks = [([group], jobs[group[0].network_idx].targets) for group in ordered]
    context = get_context("spawn")
    cancel = context.Event()  # set on interrupt: workers stop between chunks, not mid-chunk
    with ProcessPoolExecutor(
        max_workers=processes,
        mp_context=context,
        initializer=_init_worker,
        initargs=(worker, cancel),
    ) as pool:
        futures = [pool.submit(run_group, units, targets) for units, targets in tasks]
        try:
            for future in as_completed(futures):
                for results in future.result():
                    _record_group(manifest, results)
        except BrokenProcessPool as exc:  # a worker died: the units it ran stay pending
            cancel.set()
            pool.shutdown(cancel_futures=True)
            raise GenerationError(
                "a worker process died before its unit ended. Workers are spawned: each "
                "imports the calling script again, so a script that calls generate() must "
                "protect the call with `if __name__ == '__main__':` (the CLI does). "
                "Otherwise the system may have killed it for memory: see `peak_rss_mib` of "
                "the done units in manifest.json and lower --processes; then resume."
            ) from exc
        except BaseException:  # Ctrl-C: stop, the queued units never run
            cancel.set()  # a running group finishes its current chunk, then stops
            pool.shutdown(cancel_futures=True)
            raise


def _open(
    config: GenerationConfig, out: Path, jobs: Sequence[Job]
) -> tuple[Manifest, dict[str, dict[str, Any]], bool]:
    """The manifest, reusable network rows and whether to replace an existing dataset.
    A local circuit can change without a change to the config, so check its fingerprint
    before deciding to resume. A new manifest stays in memory until its networks load and pass
    their checks (``generate`` saves it): a refused run writes nothing."""
    resolved = config.model_dump(mode="json")
    current = versions(config)
    existing = (out / MANIFEST).exists()
    if existing:
        manifest = Manifest.load(out)
        same = manifest.config_hash == config_hash(resolved) and manifest.versions == current
        reason = (
            f"{out} holds a dataset of another config or version (config_hash "
            f"{manifest.config_hash[:12]}, versions {manifest.versions})"
        )
        if same and manifest.schema_version == schema.SCHEMA_VERSION:
            written = read_table_or_none(out / "catalog" / "networks")
            known = {} if written is None else {r["network_id"]: r for r in written.to_pylist()}
            for job in jobs:
                if job.local_source is None:
                    continue
                row = known.get(job.network.id)
                if row is None and not manifest.units:  # stopped before writing the catalog
                    continue
                if row is None or row["source_sha256"] != job.local_source.manifest_sha256:
                    reason = (
                        f"{job.network.id}: master {job.network.master} or a file it includes "
                        "changed since the dataset was started or its fingerprint is missing"
                    )
                    break
            else:
                return manifest, known, False
        if not config.settings.overwrite:
            raise GenerationError(
                f"{reason}; set settings.overwrite or choose another dataset_name"
            )
    elif out.exists() and any(out.iterdir()):
        raise GenerationError(f"{out} exists and is not a dataset (no {MANIFEST}): not touched")
    networks = [
        {
            "network_id": job.network.id,
            "network_idx": job.network_idx,
            "representation": job.representation,
        }
        for job in jobs
    ]
    return Manifest(out, resolved, config_hash(resolved), current, networks), {}, existing


def _network_tables(
    config: GenerationConfig,
    checked: Preflight,
    catalog: Catalog,
    root: Path | None,
    manifest: Manifest,
    known: dict[str, dict[str, Any]],
) -> tuple[list[Job], pa.Table]:
    """``catalog/networks`` (the networks are loaded once here: a network that does not load
    stops the run before any unit); with ``dg``, the capacity of each network's dispatchable
    generators, recorded in the manifest and carried by its job. A network whose units are all
    done (a resumed dataset) is not loaded: its row is in ``known``, the rest in the manifest."""
    options = prepare_options(config)
    records, ready = [], []
    done = _done_networks(config, checked.jobs, manifest)
    for j, job in enumerate(checked.jobs):
        source = job.local_source or catalog.source_of(job.network)
        if job.network_idx in done and job.network.id in known:
            records.append(known[job.network.id])
            ready.append(job)
            continue
        loaded = load_network(job.network, options, root)
        check_units(job.network.id, loaded.model, loaded.ctx)
        records.append(network_record(loaded, source))
        targets = collect_targets(loaded)
        job = replace(job, targets=targets)  # once, not per worker
        if config.opf is not None:  # the reason a network has no OPF labels, once
            from gridfm_datakit_distr.opf.support import unsupported_reason

            manifest.networks[j]["opf_not_supported"] = unsupported_reason(
                loaded.model, unit_models=unit_models(loaded.ctx)
            )
        if config.dg is not None:
            dg = dg_capacity(targets, customers_of(loaded), config.dg.capacity_scale)
            manifest.networks[j]["dg"] = dg.record()
            job = replace(job, dg_kw=dg.kw)
        ready.append(job)
    return ready, networks_table(records, manifest.networks)


def check_units(network_id: str, model: ElectricalModel, ctx: DssContext | None) -> None:
    """``GenerationError`` for the first enabled unit (load, generator, PV system, storage unit)
    whose branches the dataset cannot store (``unit_branches`` None), which the reader would
    refuse in every scenario; then, given the compiled circuit ``ctx`` of ``model`` (None: the
    connections alone), for the first enabled PV system or storage unit of an OpenDSS ``model``
    other than 1 or with ``balanced=yes``, generator of two or three phases at ``model=2`` or
    ``5``, or three-phase generator of ``model=7`` with ``balanced=yes`` (:func:`unit_models`):
    its power then does not split equally over its branches, so the stored set-point would not
    determine its currents, though its total can meet the set point (``model=2`` and ``5`` when
    its branch voltages average out, ``model=7 balanced=yes`` always: OpenDSS then draws balanced
    currents, and reads ``balanced`` at that model on three phases only). Generators of
    ``model=1``, ``3``, ``4`` or ``7`` with ``balanced=no`` split their power equally (measured
    on every connection). Nothing in the circuit is changed: set ``model=1 balanced=no`` in its
    files."""
    for e in model.elements:
        if e.enabled and e.element_class in UNIT_CLASSES and unit_branches(model, e) is None:
            on = [model.nodes[k] for k in e.terminals[0] if k != GROUND]
            nodes = ["0" if k == GROUND else model.nodes[k].opendss_node.rsplit(".", 1)[1]
                     for k in e.terminals[0]]  # fmt: skip
            bus1 = ".".join([on[0].bus if on else "?", *nodes])
            raise GenerationError(
                f"{network_id}: {e.name} (phases={e.n_phases} "
                f"conn={'delta' if e.is_delta else 'wye'} bus1={bus1}) has a branch the dataset "
                "cannot store: a wye phase on a neutral or ground, a branch between two of them "
                "or from a node to itself"
            )
    if ctx is None:
        return
    found = unit_models(ctx)
    for e in model.elements:
        if not (e.enabled and e.element_class in ("generator", "pvsystem", "storage")):
            continue
        number, balanced = found[e.name.lower()]
        if e.element_class == "generator":
            if number in (2, 5) and (e.n_phases or 1) > 1:
                raise GenerationError(
                    f"{network_id}: {e.name} has model={number} on {e.n_phases} phases: its "
                    "branches' powers follow their voltages, not the equal shares the dataset "
                    "stores; set model=1 in its files"
                )
            if number == 7 and balanced and e.n_phases == 3:
                raise GenerationError(
                    f"{network_id}: {e.name} has model=7 balanced=yes: a three-phase generator "
                    "of model 7 draws balanced currents, not equal powers on its branches as the "
                    "dataset stores it; set balanced=no or model=1 in its files"
                )
        elif number != 1 or balanced:
            raise GenerationError(
                f"{network_id}: {e.name} has model={number} balanced={'yes' if balanced else 'no'}"
                ": a PV system or storage unit needs model=1 balanced=no, whose power splits "
                "equally over its branches as the dataset stores it; set them in its files"
            )


def _done_networks(config: GenerationConfig, jobs: Sequence[Job], manifest: Manifest) -> set[int]:
    """Indices of the networks whose every unit the manifest records as done."""
    pending = {
        u.network_idx
        for u in plan_units(config, jobs)
        if (known := manifest.units.get(u.key)) is None or known.status != "done"
    }
    return {job.network_idx for job in jobs} - pending


def _reopen_lost(out: Path, manifest: Manifest) -> None:
    """Set back to pending the done units of ``manifest`` whose parts ``out`` lacks
    (:func:`missing_parts`), then those of a variant that lacks states (:func:`missing_states`)
    or its ``variants/elements`` part, without which its states cannot be checked: they run
    again, as any unit is deterministic, the whole variant for its states (a unit writes each
    state it meets)."""
    done = [u.key for u in manifest.units.values() if u.status == "done"]
    if not done:  # nothing to check: a new dataset reads no state
        return
    lost = missing_parts(out, done, manifest.config.get("opf") is not None)
    for key, parts in lost.items():
        _reopen(manifest, [key], f"{len(parts)} part(s) missing, e.g. {parts[0]}")
    variants: dict[str, list[str]] = {}
    for u in manifest.units.values():
        variants.setdefault(part_key(u.network_idx, u.variant_idx), []).append(u.key)
    variants = {
        key: chunks
        for key, chunks in variants.items()
        if any(manifest.units[c].status == "done" for c in chunks)
    }
    # shortcut: a unit stopped between its scenario and state parts, or a failed chunk 0 (its
    # files removed), makes its variant run again whole: wasted work, never a wrong dataset
    found = missing_states(out, variants)
    for key, chunks in variants.items():
        elements = f"{ELEMENTS}/part-{key}.parquet"
        if key in found:
            message = f"{len(found[key])} state(s) of its variant missing, e.g. {found[key][0]}"
            _reopen(manifest, chunks, message)
        elif not (out / elements).is_file():
            _reopen(manifest, chunks, f"{elements} missing: the states of its variant unchecked")


def _reopen(manifest: Manifest, keys: Sequence[str], message: str) -> None:
    """Set the done units ``keys`` back to pending, with ``message``."""
    for key in keys:
        unit = manifest.units[key]
        if unit.status == "done":
            unit.status, unit.message = "pending", message


def _record(manifest: Manifest, r: UnitResult) -> None:
    manifest.finish(manifest.units[r.key], r.status, r.message, r.peak_rss_mib, r.timings)


def _record_group(manifest: Manifest, results: Sequence[UnitResult]) -> None:
    """Record a group's outcomes: a single unit alone, the parts of a trajectory (one outcome)
    in one manifest line (:meth:`Manifest.finish_many`)."""
    if len(results) == 1:
        _record(manifest, results[0])
    elif results:
        r = results[0]
        units = [manifest.units[x.key] for x in results]
        manifest.finish_many(units, r.status, r.message, r.peak_rss_mib, r.timings)


def finalise(out: Path, manifest: Manifest) -> None:
    """State tables merged, dataset card."""
    DatasetWriter(out).consolidate_states()
    write_card(out, manifest)


# -------------------------------------------------------------------------------------- worker


@dataclass(frozen=True, slots=True)
class _Worker:
    """What every unit of a run shares, given once to each process."""

    config: GenerationConfig
    out: Path
    root: Path | None
    digest: str
    """The dataset's ``config_hash``."""
    jobs: dict[int, Job]
    """The jobs by network index."""


@dataclass(slots=True)
class _Slot:
    """What a process keeps between units: its last variant's runner and OPF labeller."""

    key: tuple[str, str, int, int]
    """(cache root, config hash, network index, variant index)."""
    variant: VariantResult | None = None
    runner: VariantRunner | None = None
    opf: OPFLabeller | None = None
    qsts: QstsRunner | None = None
    """With QSTS, the variant's live and label contexts (instead of ``runner``)."""
    qsts_opf: QstsOPF | None = None
    """With QSTS and OPF labels, the labeller bound to ``qsts``'s label context."""
    qsts_planner: Any = None
    """With QSTS and ``scenarios.plans``, the variant's cached :class:`WindowPlanner`."""


_WORKER: _Worker | None = None
_SLOT: _Slot | None = None
_TARGETS: dict[tuple[str, str, int], VariantTargets] = {}
"""This worker's perturbation targets by ``(cache root, config hash, network index)``: given by
each task (:func:`run_group`), or collected here once per network and run."""
_CANCEL: Any = None
"""The run's cancellation event, set by the main process on interrupt; a worker stops between
chunks, never mid-chunk (:func:`run_group`)."""


def _init_worker(worker: _Worker | None, cancel: Any = None) -> None:
    """Set the run this process serves (the pool's initializer); None ends it and drops the
    kept variant, its OpenDSS context, OPF problems and collected targets with it."""
    global _WORKER, _SLOT, _TARGETS, _CANCEL
    _WORKER, _SLOT, _TARGETS, _CANCEL = worker, None, {}, cancel


def run_group(
    groups: Sequence[Sequence[Unit]], targets: VariantTargets | None
) -> list[list[UnitResult]]:
    """Run groups of one variant (its chunks or its trajectories, in order) on this worker
    (process entry point), with the network's ``targets`` the submitter collected (None:
    collected here, once per network and run). The groups share the worker's ``_SLOT``: the
    variant is compiled once, not per group, and a failing chunk never races its siblings. Each
    outcome is recorded, never raised."""
    worker = _WORKER
    assert worker is not None, "no run: _init_worker first"
    if targets is not None:
        _TARGETS[(str(worker.root), worker.digest, groups[0][0].network_idx)] = targets
    results = []
    for group in groups:
        if _CANCEL is not None and _CANCEL.is_set():
            break  # the run was interrupted: the remaining groups stay pending for a resume
        results.append(run_units(group))
    return results


def run_units(group: Sequence[Unit]) -> list[UnitResult]:
    """Run one group of :func:`todo_groups`: a snapshot unit (:func:`run_unit`) or the parts of
    a QSTS trajectory (:func:`run_trajectory`)."""
    worker = _WORKER
    assert worker is not None, "no run: _init_worker first"
    if isinstance(worker.config.scenarios, QstsScenarios):
        return run_trajectory(group)
    return [run_unit(unit) for unit in group]


def run_trajectory(units: Sequence[Unit]) -> list[UnitResult]:
    """Run the parts ``units`` of one QSTS trajectory on this worker, in one live control history
    (:func:`~gridfm_datakit_distr.solve.qsts_units.write_trajectory`): all published and done
    together, or none. What an earlier attempt left of the path (parts published but not recorded)
    is removed first: the path is rerun from the variant's compiled state and its warm-up, never
    continued from a stored state, which does not hold the control queue. A failure is recorded
    for every part, never raised, and leaves none of the trajectory's files; the variant's shared
    tables are never removed."""
    worker = _WORKER
    assert worker is not None, "no run: _init_worker first"
    status: UnitStatus = "done"
    message = None
    timings = None
    try:
        from gridfm_datakit_distr.solve.qsts_units import write_trajectory

        job = worker.jobs[units[0].network_idx]
        slot = _slot(job, units[0].variant_idx, worker.config, worker.root, worker.digest)
        if slot.qsts is None:
            assert slot.variant is not None
            status, message = "failed", f"variant failed: {'; '.join(slot.variant.failures)}"
        else:
            assert slot.variant is not None
            for unit in units:  # a partial path of an earlier attempt: rerun from its start
                _remove_unit_files(worker.out, unit, variant_tables=False)
            _remove_plan_files(worker.out, worker.config, units[0])
            if slot.qsts_planner is not None:
                timings = write_trajectory(
                    slot.qsts,
                    slot.variant,
                    units,
                    worker.out,
                    slot.qsts_opf,
                    planner=slot.qsts_planner,
                )
            else:
                timings = write_trajectory(
                    slot.qsts, slot.variant, units, worker.out, slot.qsts_opf
                )
    except Exception as exc:  # recorded, never dropped; no partial trajectory stays
        with suppress(OSError):
            for unit in units:
                _remove_unit_files(worker.out, unit, variant_tables=False)
            _remove_plan_files(worker.out, worker.config, units[0])
        first = str(exc).splitlines()[0] if str(exc) else ""
        status, message = "failed", f"{type(exc).__name__}: {first}"
    rss = peak_rss_mib()
    return [UnitResult(u.key, status, message, rss, timings) for u in units]


def run_unit(unit: Unit) -> UnitResult:
    """Run a unit of the run set by :func:`_init_worker` (process entry point). A failure is
    recorded, never raised, and leaves none of the unit's files."""
    worker = _WORKER
    assert worker is not None, "no run: _init_worker first"
    status: UnitStatus = "done"
    message = None
    try:
        job = worker.jobs[unit.network_idx]
        slot = _slot(job, unit.variant_idx, worker.config, worker.root, worker.digest)
        if slot.runner is None:
            assert slot.variant is not None
            status, message = "failed", f"variant failed: {'; '.join(slot.variant.failures)}"
        else:
            writer = DatasetWriter(worker.out)
            tables = _unit_tables(slot, unit)
            for name, (key, table, expected) in sorted(tables.items()):
                writer.write_part(name, key, table, expected)
    except Exception as exc:  # recorded, never dropped; no partial unit stays
        with suppress(OSError):  # best-effort cleanup: the failure must not be lost with it
            _remove_unit_files(worker.out, unit)
        first = str(exc).splitlines()[0] if str(exc) else ""
        status, message = "failed", f"{type(exc).__name__}: {first}"
    return UnitResult(unit.key, status, message, peak_rss_mib())


_CHUNK_TABLES = (*schema.SCENARIO_TABLES, *STATE_TABLES, *schema.TRAJECTORY_TABLES)
"""The tables a unit writes as chunk parts ``part-{i}-{k}-{c}.parquet``."""


def _remove_plan_files(out: Path, config: GenerationConfig, first_unit: Unit) -> None:
    """Remove any ``plans/*`` parts of the trajectory starting at ``first_unit``."""
    if not isinstance(config.scenarios, QstsScenarios) or config.scenarios.plans is None:
        return
    from gridfm_datakit_distr.io.windows import part_name

    r = first_unit.first // config.scenarios.trajectories.steps
    key = part_name(
        first_unit.network_idx, first_unit.variant_idx, r, config.scenarios.plans.run_id
    )
    for table in schema.WINDOW_TABLES:
        (out / table / f"part-{key}.parquet").unlink(missing_ok=True)


def _remove_unit_files(out: Path, unit: Unit, *, variant_tables: bool = True) -> None:
    """Every file the unit writes, of this attempt or of an earlier one interrupted before the
    manifest recorded it: its chunk parts and, for chunk 0, the variant's own tables. Never the
    variant's merged state parts: they hold the states of its other chunks too. Only the known
    table directories are touched (no scan of the whole dataset, which active sibling workers
    write), and a file already gone is not an error."""
    i, k = unit.network_idx, unit.variant_idx
    chunk = part_key(i, k, unit.chunk)
    for table in _CHUNK_TABLES:
        (out / table / f"part-{chunk}.parquet").unlink(missing_ok=True)
    if unit.chunk == 0 and variant_tables:
        variant = part_key(i, k)
        for table in VARIANT_PART_TABLES:
            (out / table / f"part-{variant}.parquet").unlink(missing_ok=True)


def _slot(job: Job, k: int, config: GenerationConfig, root: Path | None, digest: str) -> _Slot:
    """The process's runner and OPF labeller for variant ``k`` of the job's network, rebuilt
    when the variant changes. Within a run, the network index and the config hash ``digest`` fix
    everything the variant depends on (network, options, DG, trip settings)."""
    global _SLOT
    key = (str(root), digest, job.network_idx, k)
    if _SLOT is not None and _SLOT.key == key:
        return _SLOT
    _SLOT = None  # the previous variant's context goes before the next one compiles
    slot = _Slot(key)
    network, options = job.network, prepare_options(config)
    cache_key = (str(root), digest, job.network_idx)
    targets = job.targets or _TARGETS.get(cache_key)
    if targets is None:  # a resumed run collected none: once per network and process
        targets = _TARGETS[cache_key] = collect_targets(load_network(network, options, root))
    i, seed = job.network_idx, config.settings.seed
    loads, level = config.loads, None
    if isinstance(loads, SyntheticLoads) and network.load_level:
        level = loads.variant_scale
    spec = VariantSpec(
        config.variants, pv=config.pv, wind=config.wind, storage=config.storage, dg_kw=job.dg_kw,
        dg_reactive_fraction=config.dg.reactive_fraction if config.dg else None,
        load_level=level, load_zip=loads.zip,
    )  # fmt: skip
    qsts = isinstance(config.scenarios, QstsScenarios)
    variant = generate_variant(
        network, targets, spec, seed, k, options=options, root=root, keep_prepared=not qsts
    )
    slot.variant = variant
    if variant.status == "ok" and qsts:
        from gridfm_datakit_distr.solve.qsts import QstsRunner

        slot.qsts = QstsRunner(network, variant, config, i, root=root)
        if config.opf is not None:
            from gridfm_datakit_distr.solve.qsts_opf import QstsOPF

            slot.qsts_opf = QstsOPF(slot.qsts, config)
            if isinstance(config.scenarios, QstsScenarios) and config.scenarios.plans is not None:
                from gridfm_datakit_distr.solve.qsts_plan import WindowPlanner

                slot.qsts_planner = WindowPlanner(slot.qsts, slot.qsts_opf)
    elif variant.status == "ok":
        runner = VariantRunner(network, variant, config, i, root=root, prepared=variant.prepared)
        slot.runner = runner
        if config.opf is not None:
            from gridfm_datakit_distr.solve.opf_labeller import OPFLabeller

            slot.opf = OPFLabeller(runner, config)
    _SLOT = slot
    return slot


def _unit_tables(slot: _Slot, unit: Unit) -> dict[str, tuple[str, pa.Table, pa.Schema]]:
    """Every table of a unit: name -> (part key, table, schema)."""
    runner = slot.runner
    assert runner is not None
    assert slot.variant is not None
    runner.begin_unit()
    outcomes = []
    opf_rows: list[OPFRow] = []
    for s in range(unit.first, unit.stop):
        o = runner.run(s)
        outcomes.append(o)
        if slot.opf is not None:  # the runner's context still holds the scenario
            opf_rows.append(slot.opf.label(o))
    i, k = unit.network_idx, unit.variant_idx
    chunk_key, variant_key = part_key(i, k, unit.chunk), part_key(i, k)
    out: dict[str, tuple[str, pa.Table, pa.Schema]] = {}
    found = chunk_tables(runner, outcomes)
    if slot.opf is not None:
        found.update(slot.opf.tables(opf_rows))
    for name, table in found.items():
        out[name] = (chunk_key, table, schema.SCENARIO_TABLES[name])
    for name, table in state_tables(runner.new_states()).items():
        out[name] = (chunk_key, table, schema.TABLES[name])
    if unit.chunk == 0:  # the variant's own tables, once
        source = read_source(runner.ctx, runner.model)
        found_v = variant_tables(slot.variant, source)
        for name, table in found_v.items():
            out[name] = (variant_key, table, schema.TABLES[name])
    return out
