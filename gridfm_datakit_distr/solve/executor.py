"""Dataset generation: work units, worker processes, manifest and resume.

A **unit** is a chunk of scenarios of one variant: ``scenarios [c * chunk_size, ...)`` of variant
``k`` of network ``i``. Its files are named by ``(i, k, c)`` and depend on nothing else (the seed
tree; order-independent scenarios), so the dataset is the same whatever the number of processes
and whatever the order of the units.

Units run one at a time, in key order, in worker processes or, with one process, in the main
process. What every unit of a run shares (config, jobs, versions) reaches a worker once, when it
starts; a process keeps the runner and the views of its last variant, so consecutive units of a
variant do not rebuild them. Only the main process writes the manifest: after each unit, its
status.

**Resume.** A dataset directory with a manifest of the same ``config_hash`` and versions resumes:
``done`` units are skipped, the others (re)run; a unit's files are written atomically under fixed
names, so a rerun overwrites rather than duplicates. A failed unit's files are removed. A network
whose units are all done is not prepared again: its passport is read back. Another config needs
``settings.overwrite`` (the directory is replaced) or another dataset name.

**Finalisation**, after the units: the state tables are merged with their scenario counts, then
the dataset card and the Croissant metadata are written. (The positive-sequence view is computed
from a dataset by ``export-posseq``: ``views/posseq_export``.)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from gridfm_datakit_distr import __version__
from gridfm_datakit_distr.config.load import ConfigError, select_networks
from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.config.value_spec import ValueSpec
from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.card import dataset_card, networks_table
from gridfm_datakit_distr.io.croissant import write_croissant
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest, Unit, UnitStatus, config_hash
from gridfm_datakit_distr.io.model_parquet import source_tables
from gridfm_datakit_distr.io.reader import read_table_or_none
from gridfm_datakit_distr.io.writer import STATE_TABLES, DatasetWriter, part_key
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.networks import cache
from gridfm_datakit_distr.networks.catalog import Catalog, Network, load_catalog
from gridfm_datakit_distr.networks.fetch import verify_cached
from gridfm_datakit_distr.networks.passport import build_passport
from gridfm_datakit_distr.networks.prepare import load_network, prepare_network
from gridfm_datakit_distr.scenarios.profiles import profile_issues
from gridfm_datakit_distr.scenarios.pvgis import missing_series, series_record
from gridfm_datakit_distr.solve.pf_batch import VariantRunner, prepare_options
from gridfm_datakit_distr.solve.tables import (
    chunk_tables,
    kron_ybus_table,
    state_tables,
    variant_tables,
    variant_ybus_table,
)
from gridfm_datakit_distr.variants.dg import dg_capacity
from gridfm_datakit_distr.variants.generate import VariantResult, generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec
from gridfm_datakit_distr.variants.targets import VariantTargets, collect_targets
from gridfm_datakit_distr.variants.upstream import (
    FeederLoads,
    Upstream,
    substation_loads,
    upstream_of,
)
from gridfm_datakit_distr.views.kron import KronView
from gridfm_datakit_distr.views.posseq import PosSeqError, find_backbone

if TYPE_CHECKING:  # CasADi and the OPF modules load only with OPF labels
    from gridfm_datakit_distr.opf.labels import OPFLabeller, OPFRow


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
    upstream: Upstream | None = None
    """The network's substation (``variants.upstream``), read once by :func:`generate`."""
    pv_trip: tuple[ValueSpec, ValueSpec] | None = None
    """(OV, UV) specs of the PV trip thresholds for the network's country (``der.pv.trip``);
    None: no trip."""
    targets: VariantTargets | None = field(default=None, repr=False)
    """The network's perturbation targets, collected once by :func:`generate`; None: collected
    by the worker."""


@dataclass(frozen=True, slots=True)
class UnitResult:
    key: str
    status: UnitStatus
    message: str | None = None
    peak_rss_mib: float | None = None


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
    """The networks of the dataset, in seed-tree order, with their representation's master and,
    with ``der.pv.trip``, the trip settings of their country (:class:`GenerationError` when
    ``national`` has none)."""
    jobs = []
    trip = config.der.pv.trip
    for i, selected in enumerate(select_networks(config.networks, catalog)):
        network = catalog.network(selected.network_id)
        if selected.representation is not None:
            network = network.with_representation(selected.representation)
        settings = None
        if trip.enabled:
            try:
                settings = trip.settings(catalog.source(network.source).country)
            except ValueError as exc:
                raise GenerationError(f"{network.id}: der.pv.trip {exc}") from exc
        jobs.append(Job(i, network, selected.representation, pv_trip=settings))
    return jobs


@dataclass(frozen=True, slots=True)
class Preflight:
    """A generation checked before anything is written (:func:`preflight`)."""

    jobs: list[Job]
    pvgis: dict[str, Any]
    """Each network's PVGIS series record (:func:`series_record`) by network id; empty without
    PVGIS."""
    loads: dict[str, FeederLoads] | None
    """The substations' loads (``variants.upstream``); None without."""


def preflight(
    config: GenerationConfig,
    catalog: Catalog,
    root: Path | None = None,
    *,
    require_fetched: bool = False,
    source: str = "<config>",
) -> Preflight:
    """Every check of a generation that needs no output, each file read once: the jobs; with
    ``require_fetched`` the sources fetched (:class:`GenerationError` naming the fetch); their
    files unchanged (:class:`~gridfm_datakit_distr.networks.fetch.FetchError`); the PVGIS series
    cached (:class:`GenerationError`) and unchanged
    (:class:`~gridfm_datakit_distr.scenarios.pvgis.PVGISError`); the load profile provider
    serving every network (:class:`ConfigError` of ``source``); the substations' loads
    (:class:`GenerationError`)."""
    jobs = jobs_of(config, catalog)
    sources = sorted({job.network.source for job in jobs})
    if require_fetched:
        missing = [s for s in sources if not cache.is_fetched(catalog.source(s), root)]
        if missing:
            raise GenerationError(f"run `gridfm_datakit_distr fetch {' '.join(missing)}` first")
    for source_id in sources:  # before anything compiles a cached network
        verify_cached(catalog.source(source_id), root)
    ids = [job.network.id for job in jobs]
    pvgis: dict[str, Any] = {}
    profile = config.scenarios.pv_profile
    if profile.provider == "pvgis":
        unfetched = missing_series(profile.pvgis, ids, root)
        if unfetched:
            raise GenerationError(
                f"no PVGIS series for {', '.join(unfetched)}: run "
                f"`gridfm_datakit_distr fetch --config {source}` first"
            )
        pvgis = {network_id: series_record(profile.pvgis, network_id, root) for network_id in ids}
    unserved = profile_issues(config.scenarios.profiles, [job.network for job in jobs], root)
    if unserved:  # else every unit of these networks would fail
        raise ConfigError(source, [("scenarios.profiles.provider", r) for r in unserved])
    loads = None
    if config.variants.upstream.enabled:
        try:
            loads = substation_loads(ids, catalog, root)
        except ValueError as exc:
            raise GenerationError(str(exc)) from exc
    return Preflight(jobs, pvgis, loads)


def plan_units(config: GenerationConfig, jobs: Sequence[Job]) -> list[Unit]:
    """Every unit of the dataset: chunks of ``chunk_size`` scenarios of every variant."""
    n, size = config.scenarios.n_scenarios_per_variant, config.settings.chunk_size
    return [
        Unit(job.network.id, job.network_idx, k, c, c * size, min((c + 1) * size, n))
        for job in jobs
        for k in range(config.variants.n_variants)
        for c in range((n + size - 1) // size)
    ]


def versions(config: GenerationConfig) -> dict[str, str]:
    """Generator and engine versions (they are part of a dataset's identity); CasADi's, read from
    the package metadata and never imported here, only with OPF labels."""
    found = {"generator": __version__, "opendss": DssContext.new().engine_version()}
    if config.labels.opf.enabled:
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
    manifest = _open(config, out, checked.jobs)
    writer = DatasetWriter(out)
    passports, jobs = _network_tables(config, checked, catalog, root, writer, manifest)
    manifest.add_units(plan_units(config, jobs))
    todo = sorted((u for u in manifest.units.values() if u.status != "done"), key=lambda u: u.key)
    processes = config.settings.num_processes or os.cpu_count() or 1
    by_idx = {job.network_idx: job for job in jobs}
    worker = _Worker(config, out, root, manifest.config_hash, manifest.versions, by_idx)
    try:
        if processes == 1 or not todo:
            _init_worker(worker)
            for unit in todo:
                _record(manifest, run_unit(unit))
        else:
            _run_pool(manifest, worker, todo, processes)
    finally:
        _init_worker(None)  # release the last variant's OpenDSS context and OPF problems
    finalise(out, manifest, passports)
    return manifest


def _run_pool(manifest: Manifest, worker: _Worker, todo: Sequence[Unit], processes: int) -> None:
    """Run ``todo`` in ``processes`` spawned workers, each given ``worker`` once."""
    with ProcessPoolExecutor(
        max_workers=processes,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(worker,),
    ) as pool:
        futures = [pool.submit(run_unit, unit) for unit in todo]
        try:
            for future in as_completed(futures):
                _record(manifest, future.result())
        except BrokenProcessPool as exc:  # a worker died: the units it ran stay pending
            pool.shutdown(cancel_futures=True)
            raise GenerationError(
                "a worker process died before its unit ended. Workers are spawned: each "
                "imports the calling script again, so a script that calls generate() must "
                "protect the call with `if __name__ == '__main__':` (the CLI does). "
                "Otherwise the system may have killed it for memory: see `peak_rss_mib` of "
                "the done units in manifest.json and lower --processes; then resume."
            ) from exc
        except BaseException:  # Ctrl-C: stop, the queued units never run
            pool.shutdown(cancel_futures=True)
            raise


def _open(config: GenerationConfig, out: Path, jobs: Sequence[Job]) -> Manifest:
    """The manifest of a new dataset or of the one to resume in ``out``."""
    resolved = config.model_dump(mode="json")
    current = versions(config)
    if (out / MANIFEST).exists():
        manifest = Manifest.load(out)
        same = manifest.config_hash == config_hash(resolved) and manifest.versions == current
        if same and manifest.schema_version == schema.SCHEMA_VERSION:
            return manifest
        if not config.settings.overwrite:
            raise GenerationError(
                f"{out} holds a dataset of another config or version (config_hash "
                f"{manifest.config_hash[:12]}, versions {manifest.versions}); set "
                "settings.overwrite or choose another dataset_name"
            )
        shutil.rmtree(out)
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
    return Manifest.create(out, resolved, current, networks)


def _network_tables(
    config: GenerationConfig,
    checked: Preflight,
    catalog: Catalog,
    root: Path | None,
    writer: DatasetWriter,
    manifest: Manifest,
) -> tuple[list[dict[str, Any]], list[Job]]:
    """Passports and ``catalog/networks`` (the networks are loaded once here: a network that
    does not load stops the run before any unit); with ``der.dg``, the capacity of each
    network's dispatchable generators, recorded in the manifest and carried by its job; with
    ``variants.upstream``, its substation (other feeders, customers), recorded and carried
    likewise; with PVGIS, each network's series, recorded in the manifest and the passport (a
    resumed dataset refuses a series other than the one it started with). A network whose
    units are all done (a resumed dataset) is not loaded: its passport is read back, the rest
    is in the manifest."""
    options = prepare_options(config)
    passports, ready = [], []
    done = _done_networks(config, checked.jobs, manifest)
    for j, job in enumerate(checked.jobs):
        record = checked.pvgis.get(job.network.id)
        if record is not None:
            started = manifest.networks[j].get("pvgis", record)
            now, then = (  # one record, or one per orientation class
                ", ".join(r["sha256"] for r in (x if isinstance(x, list) else [x]))
                for x in (record, started)
            )
            if now != then:
                raise GenerationError(
                    f"{job.network.id}: the PVGIS series in the cache ({now}) is "
                    f"not the one this dataset started with ({then})"
                )
        written = writer.root / f"catalog/passports/{job.network.id}.json"
        if job.network_idx in done and written.is_file():
            passports.append(json.loads(written.read_text(encoding="utf-8")))
            ready.append(job)
            continue
        prepared = prepare_network(job.network, options, root)
        targets = collect_targets(prepared)
        job = replace(job, targets=targets)  # once, not per worker
        passport = build_passport(prepared, catalog)
        manifest.networks[j]["country"] = passport["country"]
        if record is not None:
            manifest.networks[j]["pvgis"] = passport["pv_series"] = record
        if job.pv_trip is not None:
            ov, uv = job.pv_trip
            manifest.networks[j]["pv_trip"] = passport["pv_trip"] = {
                "mode": config.der.pv.trip.mode,
                "country": passport["country"],
                "ov_pu": ov.to_config(),
                "uv_pu": uv.to_config(),
            }
        writer.write_json(f"catalog/passports/{job.network.id}.json", passport)
        passports.append(passport)
        if config.labels.opf.enabled:  # the reason a network has no OPF labels, once
            from gridfm_datakit_distr.opf.support import unsupported_reason

            manifest.networks[j]["opf_not_supported"] = unsupported_reason(prepared.model)
        if config.der.dg.enabled:
            vmax = config.networks.voltage_limits.vmax_pu
            try:
                dg = dg_capacity(job.network, targets, vmax, options, root)
            except RuntimeError as exc:  # a bracket that does not reproduce
                raise GenerationError(str(exc)) from exc
            manifest.networks[j]["dg"] = dg.record()
            job = replace(job, dg_kw=dg.kw)
        if config.variants.upstream.enabled:
            try:
                site = upstream_of(job.network, prepared, catalog, root, checked.loads)
            except ValueError as exc:
                raise GenerationError(str(exc)) from exc
            manifest.networks[j]["upstream"] = site.record()
            job = replace(job, upstream=site)
        ready.append(job)
    manifest.save()
    writer.write_table(
        "catalog/networks", networks_table(passports, manifest.networks), schema.CATALOG_NETWORKS
    )
    return passports, ready


def _done_networks(config: GenerationConfig, jobs: Sequence[Job], manifest: Manifest) -> set[int]:
    """Indices of the networks whose every unit the manifest records as done."""
    pending = {
        u.network_idx
        for u in plan_units(config, jobs)
        if (known := manifest.units.get(u.key)) is None or known.status != "done"
    }
    return {job.network_idx for job in jobs} - pending


def _record(manifest: Manifest, r: UnitResult) -> None:
    manifest.finish(manifest.units[r.key], r.status, r.message, r.peak_rss_mib)


def finalise(out: Path, manifest: Manifest, passports: Sequence[dict[str, Any]]) -> None:
    """State tables merged, dataset card, Croissant metadata."""
    writer = DatasetWriter(out)
    writer.consolidate_states()
    meta = read_table_or_none(out / "scenarios" / "scenario_meta", columns=["pf_status"])
    statuses: Counter[str] = Counter()
    if meta is not None:
        statuses.update(str(s) for s in meta.column("pf_status").to_pylist())
    opf = read_table_or_none(out / "opf" / "opf_meta", columns=["opf_status"])
    opf_statuses = (
        None if opf is None else Counter(str(s) for s in opf.column("opf_status").to_pylist())
    )
    writer.write_text("README.md", dataset_card(manifest, passports, statuses, opf_statuses))
    write_croissant(out)


# -------------------------------------------------------------------------------------- worker


@dataclass(frozen=True, slots=True)
class _Worker:
    """What every unit of a run shares, given once to each process."""

    config: GenerationConfig
    out: Path
    root: Path | None
    digest: str
    """The dataset's ``config_hash``."""
    versions: dict[str, str]
    """The dataset's versions (``scenario_meta.engine_versions``)."""
    jobs: dict[int, Job]
    """The jobs by network index."""


@dataclass(slots=True)
class _Slot:
    """What a process keeps between units: its last variant's runner and views."""

    key: tuple[str, str, int, int]
    """(cache root, config hash, network index, variant index)."""
    variant: VariantResult | None = None
    runner: VariantRunner | None = None
    kron: KronView | None = None
    opf: OPFLabeller | None = None
    backbone_owner: dict[str, str] = field(default_factory=dict)
    """The backbone bus of each bus (``variants/nodes.backbone_bus``)."""


_WORKER: _Worker | None = None
_SLOT: _Slot | None = None


def _init_worker(worker: _Worker | None) -> None:
    """Set the run this process serves (the pool's initializer); None ends it and drops the
    kept variant, its OpenDSS context and OPF problems with it."""
    global _WORKER, _SLOT
    _WORKER, _SLOT = worker, None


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
            tables = _unit_tables(slot, unit, worker.digest, worker.versions)
            for name, (key, table, expected) in sorted(tables.items()):
                writer.write_part(name, key, table, expected)
    except Exception as exc:  # recorded, never dropped; no partial unit stays
        _remove_unit_files(worker.out, unit)
        first = str(exc).splitlines()[0] if str(exc) else ""
        status, message = "failed", f"{type(exc).__name__}: {first}"
    return UnitResult(unit.key, status, message, peak_rss_mib())


def _remove_unit_files(out: Path, unit: Unit) -> None:
    """Every file the unit writes, of this attempt or of an earlier one interrupted before the
    manifest recorded it: its chunk parts and, for chunk 0, the variant's own tables. Never the
    variant's merged state parts: they hold the states of its other chunks too."""
    i, k = unit.network_idx, unit.variant_idx
    for path in out.rglob(f"part-{part_key(i, k, unit.chunk)}.parquet"):
        path.unlink()
    if unit.chunk == 0:
        for path in out.rglob(f"part-{part_key(i, k)}.parquet"):
            if path.parent.relative_to(out).as_posix() not in STATE_TABLES:
                path.unlink()


def _slot(job: Job, k: int, config: GenerationConfig, root: Path | None, digest: str) -> _Slot:
    """The process's runner and views for variant ``k`` of the job's network, rebuilt when the
    variant changes. Within a run, the network index and the config hash ``digest`` fix
    everything the variant depends on (network, options, DG, substation, trip settings)."""
    global _SLOT
    key = (str(root), digest, job.network_idx, k)
    if _SLOT is not None and _SLOT.key == key:
        return _SLOT
    _SLOT = None  # the previous variant's context goes before the next one compiles
    slot = _Slot(key)
    network, options = job.network, prepare_options(config)
    targets = job.targets or collect_targets(load_network(network, options, root))
    i, seed = job.network_idx, config.settings.seed
    profiles = config.scenarios.profiles
    level = profiles.provider == "synthetic" and network.load_level
    spec = VariantSpec(
        config.variants,
        der=config.der.pv,
        storage=config.der.storage,
        dg_kw=job.dg_kw,
        upstream=job.upstream,
        load_level=profiles.synthetic.variant_scale if level else None,
        orientation=config.scenarios.pv_profile.pvgis.orientation,
        pv_trip=job.pv_trip,
    )
    variant = generate_variant(
        network, targets, spec, seed, k, options=options, root=root, keep_prepared=True
    )
    slot.variant = variant
    if variant.status == "ok":
        runner = VariantRunner(network, variant, config, i, root=root, prepared=variant.prepared)
        slot.runner = runner
        if config.views.kron:
            slot.kron = KronView(runner, network, variant, root=root)
        if config.labels.opf.enabled:
            from gridfm_datakit_distr.opf.labels import OPFLabeller

            slot.opf = OPFLabeller(runner, config)
        slot.backbone_owner = _backbone_owner(runner.model)
    _SLOT = slot
    return slot


def _unit_tables(
    slot: _Slot, unit: Unit, digest: str, versions: dict[str, str]
) -> dict[str, tuple[str, pa.Table, pa.Schema]]:
    """Every table of a unit: name -> (part key, table, schema)."""
    runner = slot.runner
    assert runner is not None
    assert slot.variant is not None
    runner.begin_unit()
    if slot.kron is not None:
        slot.kron.begin_unit()
    outcomes, kron_pairs = [], []
    opf_rows: list[OPFRow] = []
    for s in range(unit.first, unit.stop):
        o = runner.run(s)
        outcomes.append(o)
        if slot.kron is not None and o.pf_status == "converged":
            state = runner.registry.get(o.state_id or "")
            kron_pairs.append((o, slot.kron.solve(o, state)))
        if slot.opf is not None:  # the runner's context still holds the scenario
            opf_rows.append(slot.opf.label(o))
    i, k = unit.network_idx, unit.variant_idx
    chunk_key, variant_key = part_key(i, k, unit.chunk), part_key(i, k)
    out: dict[str, tuple[str, pa.Table, pa.Schema]] = {}
    found = chunk_tables(runner, outcomes, config_hash=digest, versions=versions)
    if slot.opf is not None:
        found.update(slot.opf.tables(opf_rows))
    for name, table in found.items():
        out[name] = (chunk_key, table, schema.SCENARIO_TABLES[name])
    for name, table in state_tables(runner.new_states(), runner.y_base).items():
        out[name] = (chunk_key, table, schema.TABLES[name])
    if slot.kron is not None:
        out["views/kron/node_results"] = (
            chunk_key, slot.kron.results_table(kron_pairs), schema.KRON_NODE_RESULTS,
        )  # fmt: skip
        ybus = kron_ybus_table(slot.kron.new_states())
        if ybus is not None:
            out["views/kron/ybus"] = (chunk_key, ybus, schema.YBUS_STATE)
    if unit.chunk == 0:  # the variant's own tables, once
        found_v = variant_tables(slot.variant, slot.backbone_owner)
        found_v.update(source_tables(runner.model, read_source(runner.ctx, runner.model)))
        found_v["variants/ybus"] = variant_ybus_table(runner.variant_id, runner.y_base)
        for name, table in found_v.items():
            out[name] = (variant_key, table, schema.TABLES[name])
        if slot.kron is not None:
            out["views/kron/nodes"] = (variant_key, slot.kron.nodes_table(), schema.KRON_NODES)
    return out


def _backbone_owner(model: ElectricalModel) -> dict[str, str]:
    """The backbone bus each bus aggregates to; empty when the network has no three-phase
    backbone from its source (``backbone_bus`` is then null)."""
    try:
        return find_backbone(model).owner
    except PosSeqError:
        return {}
