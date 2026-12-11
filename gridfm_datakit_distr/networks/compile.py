"""Compile a catalog network in an engine context, with its documented recipe.

The recipe of a network is part of the catalog: an optional cut of the master
(``master_stop_before``), OpenDSS commands run after it (``extra_commands``) and the base loads
policy (``base_loads``). Everything is read by the engine; the cut only stops the master
at an exact line, before the commands that run simulations and write files. A local network
compiles from its master where it lies, a catalog network from the cache; a catalog network's cut
is written next to its master in the cache, a local network's in a temporary folder (the user's
folder is never written).
"""

from __future__ import annotations

import codecs
import errno
import os
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.networks.cache import master_path
from gridfm_datakit_distr.networks.catalog import LOCAL_SOURCE, CatalogError, Network, master_cut
from gridfm_datakit_distr.normalize.loads import BaseLoads, loads_at_coincident_peak

PREFIX_SUFFIX = ".prefix.dss"
"""Suffix of a catalog network's cut master, written next to the master so that relative
redirects resolve."""


@dataclass(frozen=True, slots=True)
class CompileRecord:
    """How a network was compiled, for ``inspect``."""

    network_id: str
    master: Path
    """The file given to ``Redirect``: the master or its cut in the cache; a local network's
    master (its cut is temporary)."""
    extra_commands: tuple[str, ...]
    load_actions: tuple[str, ...]
    """Actions of ``DssContext.load`` (``CalcVoltageBases`` if some bus had no base)."""
    base_loads: BaseLoads | None


def master_prefix(master: Path, stop_before: str) -> Path:
    """Write (atomically, if missing or different) and return the lines of ``master`` before the
    line ``stop_before``, which must occur exactly once (compared stripped, ignoring case). Safe
    from several threads and processes; an up-to-date cut in a read-only cache is used as it is,
    a missing or stale one there is a :class:`CatalogError`."""
    data = master_cut(master, stop_before)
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
    stop = network.master_stop_before
    if stop is not None and local:
        load_actions = _load_local_cut(ctx, master, stop, network.extra_commands)
    else:
        if stop is not None:
            master = master_prefix(master, stop)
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


def _load_local_cut(
    ctx: DssContext, master: Path, stop_before: str, extra_commands: Sequence[str]
) -> tuple[str, ...]:
    """Load the cut of a local master from a temporary folder: its first command sets the
    engine's ``DataPath`` to the master's folder, against which the relative paths of the cut
    (``Redirect``, ``Compile``, ``File=``, ``PQCSVFile=``, ``Buscoords``) then resolve."""
    folder = master.resolve().parent
    if '"' in str(folder):
        raise ValueError(f"the OpenDSS parser cannot read a path containing '\"': {folder}")
    header = f'Set DataPath="{folder}"\r\n'.encode()
    data = master_cut(master, stop_before)
    bom = codecs.BOM_UTF8 if data.startswith(codecs.BOM_UTF8) else b""  # read at byte 0 only
    with tempfile.TemporaryDirectory() as tmp:
        cut = Path(tmp) / (master.name + PREFIX_SUFFIX)
        cut.write_bytes(bom + header + data.removeprefix(bom))
        return ctx.load(cut, extra_commands)
