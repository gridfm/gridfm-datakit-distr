"""Compile a catalog network in an engine context, with its documented recipe.

The recipe of a network is part of the catalog: an optional cut of the master
(``master_stop_before``), OpenDSS commands run after it (``extra_commands``) and the base loads
policy (``base_loads``). Everything is read by the engine; the cut only stops the master
at an exact line, before the commands that run simulations and write files. A local network
compiles from its master where it lies, a catalog network from the cache.
"""

from __future__ import annotations

import errno
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.networks.cache import master_path
from gridfm_datakit_distr.networks.catalog import LOCAL_SOURCE, CatalogError, Network
from gridfm_datakit_distr.normalize.loads import BaseLoads, loads_at_coincident_peak

PREFIX_SUFFIX = ".prefix.dss"
"""Suffix of the cut master, written next to the master so that relative redirects resolve."""


@dataclass(frozen=True, slots=True)
class CompileRecord:
    """How a network was compiled, for ``inspect``."""

    network_id: str
    master: Path
    """The file given to ``Redirect``: the master or its cut."""
    extra_commands: tuple[str, ...]
    load_actions: tuple[str, ...]
    """Actions of ``DssContext.load`` (``CalcVoltageBases`` if some bus had no base)."""
    base_loads: BaseLoads | None


def master_prefix(master: Path, stop_before: str) -> Path:
    """Write (atomically, if missing or different) and return the lines of ``master`` before the
    line ``stop_before``, which must occur exactly once (compared stripped, ignoring case). Safe
    from several threads and processes; an up-to-date cut in a read-only cache is used as it is,
    a missing or stale one there is a :class:`CatalogError`."""
    lines = master.read_bytes().splitlines(keepends=True)
    marker = stop_before.strip().lower()
    hits = [i for i, line in enumerate(lines) if line.decode("latin-1").strip().lower() == marker]
    if len(hits) != 1:
        raise CatalogError(f"{master}: line {stop_before!r} occurs {len(hits)} times, expected 1")
    data = b"".join(lines[: hits[0]])
    path = master.with_name(master.name + PREFIX_SUFFIX)
    if path.is_file() and path.read_bytes() == data:
        return path
    # unique per writer, created with the default permissions (tempfile's are owner-only)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise CatalogError(
                f"{master.parent}: cannot write the cut master {path.name} next to the master "
                f"(the relative redirects need it there): {exc.strerror}"
            ) from exc
        raise
    return path


def compile_network(ctx: DssContext, network: Network, root: Path | None = None) -> CompileRecord:
    """Compile ``network`` (from the cache under ``root``, a local network from its absolute
    master) into ``ctx`` following its catalog recipe."""
    local = network.source == LOCAL_SOURCE
    master = Path(network.master) if local else master_path(network, root)
    if network.master_stop_before is not None:
        master = master_prefix(master, network.master_stop_before)
    load_actions = ctx.load(master, network.extra_commands)
    peak = network.base_loads == "loadshape_coincident_peak"
    base_loads = loads_at_coincident_peak(ctx) if peak else None
    return CompileRecord(
        network_id=network.id,
        master=master,
        extra_commands=tuple(network.extra_commands),
        load_actions=load_actions,
        base_loads=base_loads,
    )
