"""The dataset manifest: resolved config, its hash, versions, networks
and the work units with their status.

``config_hash`` covers what determines the data: the resolved config without the execution
settings (``data_dir``, ``num_processes``, ``overwrite``). A run with another hash is a different
dataset (resume needs the same hash).

A unit's outcome is appended to the :data:`JOURNAL` file (one line per unit, O(1)) instead of
rewriting ``manifest.json`` after every unit (O(U²) bytes over a large run, severe on network
filesystems); the journal is compacted into ``manifest.json`` every :data:`COMPACT_EVERY` units
and on finalisation, and :meth:`Manifest.load` replays any lines a crash left uncompacted.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from gridfm_datakit_distr.io.schema import SCHEMA_VERSION

UnitStatus = Literal["pending", "done", "failed"]
MANIFEST = "manifest.json"
JOURNAL = ".manifest_units.jsonl"
"""Append-only journal of unit outcomes, compacted into ``manifest.json``."""
COMPACT_EVERY = 64
"""Units recorded between journal compactions into ``manifest.json``."""
TIMING_KEYS = ("compile_s", "profile_load_s", "live_solve_s", "label_solve_s", "write_s",
               "live_solves")  # fmt: skip
"""``Unit.timings`` of a QSTS trajectory: compiling its live and label contexts and loading the
input provider (with the first trajectory a worker runs of the variant, else 0), the live tick
solves, the frozen label solves, staging and publishing its files (s), and the live ticks solved
(a count)."""
EXECUTION_ONLY = ("data_dir", "num_processes", "overwrite")


def config_hash(config: dict[str, Any]) -> str:
    """SHA-256 of the resolved config without its execution-only settings."""
    data = config
    if "settings" in config:
        kept = {k: v for k, v in config["settings"].items() if k not in EXECUTION_ONLY}
        data = {**config, "settings": kept}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def tmp_name(path: Path) -> str:
    """A unique temporary name next to ``path`` (PID + UUID): two writers of the same target,
    in one process or in several, never share a temporary file."""
    return f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to a temporary file next to ``path`` and rename it over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(tmp_name(path))
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(slots=True)
class Unit:
    """A chunk of scenarios of one variant: ``scenarios [first, stop)``."""

    network_id: str
    network_idx: int
    variant_idx: int
    chunk: int
    first: int
    stop: int
    status: UnitStatus = "pending"
    message: str | None = None
    peak_rss_mib: float | None = None
    """Peak resident memory of the process that ran the unit, up to its end (MiB)."""
    timings: dict[str, float] | None = None
    """QSTS: the wall times (s) of the unit's trajectory (:data:`TIMING_KEYS`), the same for
    every part of it; None for a snapshot unit."""

    @property
    def key(self) -> str:
        return f"{self.network_idx:05d}-{self.variant_idx:04d}-{self.chunk:05d}"


@dataclass(slots=True)
class Manifest:
    root: Path
    config: dict[str, Any]
    config_hash: str
    versions: dict[str, str]
    networks: list[dict[str, Any]] = field(default_factory=list)
    """``{"network_id", "network_idx", "representation"}`` in network order."""
    units: dict[str, Unit] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    _since_compact: int = field(default=0, repr=False)
    """Unit outcomes appended to the journal since the last compaction (not persisted)."""

    @classmethod
    def create(
        cls,
        root: Path,
        config: dict[str, Any],
        versions: dict[str, str],
        networks: list[dict[str, Any]] | None = None,
    ) -> Manifest:
        """A new manifest, written once with its ``networks`` (a resume reads them)."""
        manifest = cls(root, config, config_hash(config), versions, networks=networks or [])
        manifest.save()
        return manifest

    @classmethod
    def load(cls, root: Path) -> Manifest:
        """The manifest of ``root``, with any unit outcomes a crash left in the journal
        (:data:`JOURNAL`) replayed over the compacted ``manifest.json``."""
        data = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        manifest = cls(
            root=root,
            config=data["config"],
            config_hash=data["config_hash"],
            versions=data["versions"],
            networks=data["networks"],
            units={k: Unit(**u) for k, u in data["units"].items()},
            schema_version=data["schema_version"],
        )
        journal = root / JOURNAL
        if journal.is_file():
            for line in journal.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue  # a crash can leave a torn last line: ignore it
                try:
                    found = json.loads(line)
                    # a line is one unit, or a list of units recorded together (finish_many)
                    units = [Unit(**u) for u in (found if isinstance(found, list) else [found])]
                except (ValueError, TypeError):
                    continue
                for unit in units:
                    manifest.units[unit.key] = unit
                manifest._since_compact += len(units)
        return manifest

    def save(self) -> None:
        """Write the whole manifest atomically and drop the journal (a compaction)."""
        data = {
            "schema_version": self.schema_version,
            "config_hash": self.config_hash,
            "versions": self.versions,
            "config": self.config,
            "networks": self.networks,
            "units": {k: asdict(u) for k, u in sorted(self.units.items())},
        }
        atomic_write_text(self.root / MANIFEST, json.dumps(data, indent=1, sort_keys=False) + "\n")
        (self.root / JOURNAL).unlink(missing_ok=True)
        self._since_compact = 0

    def add_units(self, units: list[Unit]) -> None:
        for u in units:
            self.units.setdefault(u.key, u)
        self.save()

    def finish(
        self,
        unit: Unit,
        status: UnitStatus,
        message: str | None = None,
        peak_rss_mib: float | None = None,
        timings: dict[str, float] | None = None,
    ) -> None:
        """Record a unit's outcome (after its files were renamed into place): one line appended
        to the journal, the whole manifest rewritten only every :data:`COMPACT_EVERY` units."""
        unit.status, unit.message, unit.peak_rss_mib = status, message, peak_rss_mib
        unit.timings = timings
        self.units[unit.key] = unit
        with (self.root / JOURNAL).open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(asdict(unit)) + "\n")
        self._since_compact += 1
        if self._since_compact >= COMPACT_EVERY:
            self.save()

    def finish_many(
        self,
        units: list[Unit],
        status: UnitStatus,
        message: str | None = None,
        peak_rss_mib: float | None = None,
        timings: dict[str, float] | None = None,
    ) -> None:
        """Record the same outcome of several units together (the parts of one trajectory, after
        all its files were published): one journal line holding them all, so a crash leaves
        either every unit recorded or none (a torn line is ignored on load)."""
        for unit in units:
            unit.status, unit.message, unit.peak_rss_mib = status, message, peak_rss_mib
            unit.timings = timings
            self.units[unit.key] = unit
        with (self.root / JOURNAL).open("a", encoding="utf-8") as journal:
            journal.write(json.dumps([asdict(u) for u in units]) + "\n")
        self._since_compact += len(units)
        if self._since_compact >= COMPACT_EVERY:
            self.save()

    def compact(self) -> None:
        """Write the journal into ``manifest.json`` and remove it; called on finalisation, so a
        finished or interrupted run leaves no journal behind."""
        if self._since_compact or (self.root / JOURNAL).exists():
            self.save()
