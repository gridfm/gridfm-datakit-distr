"""Merge datasets of one configuration into a new dataset (``merge``; docs/manual/cli.md#merge).

The inputs differ only in their networks, their numbers of variants and of scenarios per variant
(:data:`MERGEABLE`); their union must be what ``generate`` writes for the merged config, every
network with the same variants, every variant with the same scenarios. A variant held by several
inputs is copied whole (variant, state and scenario parts) from the input holding most of its
scenarios, the first of them; every scenario and state is the same in each input that holds it
(draws keyed by seed, network id and indices), so the other copies are only checked against it, on
their ``variants/variants`` row. Networks are renumbered by id: parts are renamed and the network
bits of ``scenario_id`` rewritten; ``chunk_size`` is the inputs' (equal), so every part keeps its
scenarios. ``residual_rel`` stays as generated: its sample is drawn from the scenario id at
generation, so a fresh run of the merged config can sample other scenarios.

QSTS datasets are cut per trajectory (:class:`~gridfm_datakit_distr.io.layout.PartLayout`) and
copy their ``trajectories/paths`` parts (keyed by network and variant id, no ``scenario_id``);
they may differ only by whole paths appended at the end (:mod:`.merge_paths`). The optional
``plans/`` parts of a variant are copied with it, renamed as its other parts, their rows unchanged;
two inputs' parts of one run and trajectory must agree but for their wall-clock timings
(:data:`WALL_CLOCK`). Every input, and the output before it is published, must pass the reader's
publication check (:func:`~gridfm_datakit_distr.io.reader.check_publication`).

Nothing here imports the engine (a test checks it).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import uuid
import warnings
from collections.abc import Collection, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from gridfm_datakit_distr.config.schema import DATASET_NAME
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.card import networks_table, write_card
from gridfm_datakit_distr.io.layout import PartLayout
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest, Unit, config_hash
from gridfm_datakit_distr.io.merge_paths import check_paths, same_paths
from gridfm_datakit_distr.io.model_parquet import ELEMENTS, YPRIM_STATE
from gridfm_datakit_distr.io.reader import (
    OPF_TABLES,
    VARIANT_TABLES,
    VARIANTS,
    check_publication,
    check_version,
    read_table,
    read_table_or_none,
)
from gridfm_datakit_distr.io.writer import DatasetWriter, part_key, read_states
from gridfm_datakit_distr.model.ids import SCENARIO_BITS, VARIANT_BITS

MERGEABLE = (
    ("dataset_name",),
    ("networks", "include"),
    ("networks", "custom"),
    ("variants", "n_variants"),
    ("scenarios", "n_scenarios_per_variant"),
    ("scenarios", "trajectories", "start_indices"),
    ("settings", "data_dir"),
    ("settings", "num_processes"),
    ("settings", "overwrite"),
)
"""The config keys in which the inputs may differ; every other one must be equal. QSTS inputs may
differ in their trajectories only by whole paths appended at the end (:mod:`.merge_paths`)."""
VARIANT_KEYS = ["seed", "perturbation", "perturbation_script_sha1"]
"""The columns of ``variants/variants`` that the copies of a variant must agree on."""
COPIED = [
    *(t for t in schema.TABLES if t != "catalog/networks"),
    *schema.SCENARIO_TABLES,
    *schema.TRAJECTORY_TABLES,
    *schema.WINDOW_TABLES,
]
"""The tables copied per variant: variant, state, scenario and (QSTS) trajectory level, and the
optional planned windows (whose rows carry their own keys)."""
WALL_CLOCK = ["t_build_s", "t_solve_s", "t_verify_s", "t_replay_s"]
"""The wall-clock columns of ``plans/windows``: the only ones in which two runs of one plan may
differ."""
_MISSING = object()


def merge(inputs: Sequence[Path], out: Path, *, overwrite: bool = False) -> Manifest:
    """Merge the datasets ``inputs`` into a new dataset ``out``; returns its manifest. The inputs
    are only read. ``ValueError`` unless the inputs merge (module docstring) and ``out`` is new or
    empty, or a dataset and ``overwrite``, and overlaps no input. The dataset is written next to
    ``out``, which is not touched until it is complete, and then renamed into place:
    :func:`_publish`, also for what a failure there leaves."""
    roots = [Path(p) for p in inputs]
    out = Path(out).resolve()  # its name is the dataset's: not "." or ".."
    _check_out(roots, out, overwrite)
    manifests = [_complete(root) for root in roots]
    _check_compatible(roots, manifests)
    for root, m in zip(roots, manifests, strict=True):
        _check_parts(root, m)
    catalogs = [
        {str(r["network_id"]): r for r in read_table(root / "catalog" / "networks").to_pylist()}
        for root in roots
    ]
    holders: dict[str, list[int]] = {}  # network id -> inputs holding it
    for j, m in enumerate(manifests):
        for n in m.networks:
            holders.setdefault(str(n["network_id"]), []).append(j)
    for network_id, js in holders.items():
        first = js[0]
        for j in js[1:]:
            ours = (_entry(manifests[j], network_id), catalogs[j][network_id])
            theirs = (_entry(manifests[first], network_id), catalogs[first][network_id])
            if [_no_idx(r) for r in ours] != [_no_idx(r) for r in theirs]:
                raise ValueError(
                    f"{network_id} differs between {roots[first]} and {roots[j]} (its "
                    "catalog/networks row or manifest.json networks entry): not the same network"
                )
    source = _sources(roots, manifests)
    n_variants, n_scenarios = _rectangle(manifests, source)

    order = sorted(holders)  # networks are numbered by id
    index = {network_id: i for i, network_id in enumerate(order)}
    networks = [{**_entry(manifests[holders[n][0]], n), "network_idx": index[n]} for n in order]
    config = copy.deepcopy(manifests[0].config)
    config["dataset_name"] = out.name
    config["networks"]["include"] = [
        n["network_id"] if n.get("representation") is None
        else f"{n['network_id']}@{n['representation']}"
        for n in networks
    ]  # fmt: skip
    config["networks"]["custom"] = _custom(roots, manifests)
    config["variants"]["n_variants"] = n_variants
    config["scenarios"]["n_scenarios_per_variant"] = n_scenarios
    if "trajectories" in config["scenarios"]:  # QSTS: the longest list, the others its prefixes
        starts = max((m.config["scenarios"]["trajectories"]["start_indices"] for m in manifests),
                     key=len)  # fmt: skip
        config["scenarios"]["trajectories"]["start_indices"] = list(starts)
    config["settings"]["data_dir"] = str(out.parent)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.merge-{uuid.uuid4().hex[:12]}"
    tmp.mkdir()  # with the umask's mode, as generate's directories (mkdtemp's is 0700)
    try:
        units: dict[str, Unit] = {}
        for (network_id, k), j in sorted(source.items()):
            i_src, i = _idx(manifests[j], network_id), index[network_id]
            _copy_variant(roots[j], tmp, i_src, i, k)
            for other in holders[network_id]:  # their plans of the variant too, none dropped
                if other != j and k < _counts(manifests[other])[0]:
                    _copy_plans(roots[other], tmp, _idx(manifests[other], network_id), i, k)
            for c in range(PartLayout.of(config).n_chunks):  # the source holds all n_scenarios
                moved = replace(manifests[j].units[part_key(i_src, k, c)], network_idx=i)
                units[moved.key] = moved
        writer = DatasetWriter(tmp)
        writer.consolidate_states()  # an input never finalised holds its states in chunk parts
        records = [catalogs[holders[n][0]][n] for n in order]
        writer.write_table(
            "catalog/networks", networks_table(records, networks), schema.CATALOG_NETWORKS
        )
        manifest = Manifest(
            root=tmp,
            config=config,
            config_hash=config_hash(config),
            versions=dict(manifests[0].versions),
            networks=networks,
            units=units,
            schema_version=manifests[0].schema_version,
        )
        write_card(tmp, manifest)
        manifest.save()  # last: a directory without it is not a dataset
        _check_parts(tmp, manifest)
        check_publication(manifest, tmp)
        _check_out(roots, out, overwrite)  # again: something may have been written there since
        _publish(tmp, out, roots)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return Manifest.load(out)


def _publish(tmp: Path, out: Path, roots: Sequence[Path]) -> None:
    """Rename the complete dataset ``tmp`` to ``out``. What ``out`` held is renamed aside, to
    ``.NAME.replaced-*`` next to it, and deleted once the new dataset is in place. If that fails it
    is renamed back; it stays aside if this fails too (the ``OSError`` says where) or if the process
    is killed between the two renames."""
    if not out.exists():
        os.replace(tmp, out)
        return
    old = out.parent / f".{out.name}.replaced-{uuid.uuid4().hex[:12]}"
    try:
        os.replace(out, old)
        for root in roots:
            # an input gone with out is out by another name, as on a file system that ignores
            # case; read, not only looked up: names can be cached
            try:
                (root / MANIFEST).read_bytes()
            except OSError as gone:
                raise ValueError(f"the output {out} overlaps the input {root}") from gone
        os.replace(tmp, out)
    except BaseException as exc:
        if old.exists():
            try:
                os.replace(old, out)
            except OSError as failed:
                raise OSError(
                    f"{exc}; what {out} held could not be put back ({failed}) and is kept in {old}"
                ) from exc
        raise
    try:
        shutil.rmtree(old)
    except OSError as exc:  # the merge is done
        warnings.warn(f"the dataset that {out} replaced is still in {old}: {exc}", stacklevel=3)


def _check_out(roots: Sequence[Path], out: Path, overwrite: bool) -> None:
    """``ValueError`` unless there are two inputs or more, each given once, ``out`` (resolved)
    overlaps none of them and is new, empty, or (``overwrite``) a dataset with some data."""
    if len(roots) < 2:
        raise ValueError(f"merge needs two datasets or more, got {len(roots)}")
    resolved = [r.resolve() for r in roots]
    if len(set(resolved)) < len(resolved):
        raise ValueError("a dataset is given twice")
    if not re.match(DATASET_NAME, out.name):
        raise ValueError(f"{out.name!r} is not a dataset name ({DATASET_NAME}): the output's")
    for root, r in zip(roots, resolved, strict=True):
        if out.is_relative_to(r) or r.is_relative_to(out):
            raise ValueError(f"the output {out} overlaps the input {root}")
    if not out.exists() or (out.is_dir() and not any(out.iterdir())):
        return
    try:
        _check_data(out, _manifest(out))
    except ValueError as exc:
        raise ValueError(f"{exc}: not touched") from exc
    if not overwrite:
        raise ValueError(f"{out} holds a dataset: choose another output or overwrite it")


def _manifest(root: Path) -> Manifest:
    """The manifest of the dataset in ``root``, of any schema; ``ValueError`` unless ``root`` is
    one: a manifest with the keys of ``generate``'s, and a ``catalog/networks`` with its networks,
    one or more, under the same ids and indices, as every release writes them."""
    if not (root / MANIFEST).is_file():
        raise ValueError(f"{root} is not a dataset (no {MANIFEST})")
    try:
        manifest = Manifest.load(root)
        manifest.versions["generator"]  # KeyError or TypeError: not ours
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(
            f"{root} is not a dataset (its {MANIFEST} is not one of gridfm-datakit-distr)"
        ) from exc
    path = root / "catalog" / "networks.parquet"
    if not path.is_file():
        raise ValueError(f"{root} is not a dataset (no catalog/networks.parquet)")
    try:
        rows = pq.read_table(path, columns=["network_id", "network_idx"]).to_pylist()
        listed, ours = (
            sorted((n["network_id"], n["network_idx"]) for n in networks)
            for networks in (rows, manifest.networks)
        )
    except (OSError, pa.ArrowException, KeyError, TypeError) as exc:
        raise ValueError(
            f"{root} is not a dataset (its catalog/networks.parquet is not the table of its "
            f"networks: {type(exc).__name__})"
        ) from exc
    if not ours or listed != ours:
        raise ValueError(
            f"{root} is not a dataset (its catalog/networks.parquet and {MANIFEST} do not list the "
            "same networks)"
        )
    return manifest


def _check_data(root: Path, manifest: Manifest) -> None:
    """``ValueError`` unless ``root`` holds the ``variants/variants`` part of a variant of
    ``manifest``'s units, as every release writes it: the manifest and the catalog alone can be
    copies, next to files of another kind."""
    planned = {
        part_key(u.network_idx, u.variant_idx): f"{u.network_id}/v{u.variant_idx:04d}"
        for u in manifest.units.values()
    }
    for path in sorted((root / VARIANTS).glob("part-*.parquet")):
        key = path.stem.removeprefix("part-")
        if key not in planned:
            continue
        try:
            ids = pq.read_table(path, columns=["variant_id"])["variant_id"].to_pylist()
        except (OSError, pa.ArrowException, KeyError):
            continue
        if ids == [planned[key]]:
            return
    raise ValueError(f"{root} is not a dataset (no {VARIANTS} part of a variant of its {MANIFEST})")


def _part_keys(manifest: Manifest) -> dict[str, list[str]]:
    """The part key of each variant of the dataset and those of its chunks: the units of
    ``solve.executor.plan_units``."""
    n_variants, _ = _counts(manifest)
    chunks = range(PartLayout.of(manifest.config).n_chunks)
    return {
        part_key(int(n["network_idx"]), k): [part_key(int(n["network_idx"]), k, c) for c in chunks]
        for n in manifest.networks
        for k in range(n_variants)
    }


def _complete(root: Path) -> Manifest:
    """The manifest of the dataset in ``root``; ``ValueError`` unless it is a dataset of a
    readable schema whose every unit is done and whose publication is complete
    (:func:`~gridfm_datakit_distr.io.reader.check_publication`, as the reader checks it)."""
    manifest = _manifest(root)
    check_version(manifest, root)
    check_publication(manifest, root)
    planned = [key for chunks in _part_keys(manifest).values() for key in chunks]
    unfinished = [k for k in planned if (u := manifest.units.get(k)) is None or u.status != "done"]
    if unfinished:
        raise ValueError(
            f"{root} is incomplete: {len(unfinished)} unit(s) failed, pending or missing, e.g. "
            f"{unfinished[0]} (resume generate first)"
        )
    return manifest


def _check_parts(root: Path, manifest: Manifest) -> None:
    """``ValueError`` unless ``root`` holds the parts ``generate`` writes for the units of
    ``manifest``, all done: one, if without rows, of each variant table and, per chunk, of each
    scenario table (the OPF ones only with ``opf``); and the states of its scenarios
    (:func:`_missing_states`). The rows of the parts are not checked otherwise."""
    parts = _part_keys(manifest)
    chunks = [key for of_variant in parts.values() for key in of_variant]
    expected = {t: list(parts) for t in VARIANT_TABLES} | {
        t: chunks
        for t in schema.SCENARIO_TABLES
        if t not in OPF_TABLES or manifest.config.get("opf") is not None
    }
    first_chunks = PartLayout.of(manifest.config).path_chunks()  # one paths row per trajectory
    if first_chunks:
        expected |= {
            t: [f"{key}-{c:05d}" for key in parts for c in first_chunks]
            for t in schema.TRAJECTORY_TABLES
        }
    held = {table: {p.name for p in (root / table).glob("part-*.parquet")} for table in expected}
    missing = [
        f"{table}/{name}"
        for table, keys in expected.items()
        for key in keys
        if (name := f"part-{key}.parquet") not in held[table]
    ]
    missing = missing or _missing_states(root, parts)  # which reads those parts
    if missing:
        raise ValueError(
            f"{root} is incomplete: {len(missing)} part(s) or state(s) of its done units missing, "
            f"e.g. {missing[0]} (restore them or generate the dataset again)"
        )


def _stored_columns(path: Path) -> set[str]:
    """The column names of a dataset table stored as one file or as a directory of parts
    (empty: the table has no file)."""
    single = path.with_suffix(".parquet")
    if single.is_file():
        return set(pq.read_schema(single).names)
    parts = sorted(path.glob("*.parquet")) if path.is_dir() else []
    return set(pq.read_schema(parts[0]).names) if parts else set()


def _missing_states(root: Path, parts: dict[str, list[str]]) -> list[str]:
    """The states named in ``scenarios/scenario_meta`` or ``opf/opf_meta.opf_state_id`` (a
    class-C OPF's) that ``states/states`` does not hold;
    without any, the states of ``states/states`` whose tap-dependent Yprims ``states/yprim_state``
    does not hold. The states are compared, not the parts: a run can stop with one table merged per
    variant and the other not. ``parts``: :func:`_part_keys`."""
    meta = read_table(root / "scenarios" / "scenario_meta", columns=["state_id"])
    stored = read_table_or_none(root / "states" / "states", columns=["state_id"])
    named = {str(s) for s in pc.unique(meta["state_id"]).drop_null().to_pylist()}
    opf_path = root / "opf" / "opf_meta"
    if "opf_state_id" in _stored_columns(opf_path):  # schema 2.3.0; read that column alone
        opf = read_table_or_none(opf_path, columns=["opf_state_id"])
        if opf is not None:
            named.update(str(s) for s in pc.unique(opf["opf_state_id"]).drop_null().to_pylist())
    lost = named if stored is None else named.difference(stored["state_id"].to_pylist())
    if lost:
        return [f"states/states of state {s}" for s in sorted(lost)]
    missing: list[str] = []
    for key, chunks in parts.items():
        dependent = pq.read_table(
            root / ELEMENTS / f"part-{key}.parquet",
            columns=["name", "element_class", "enabled"],
            filters=[("is_pd", "=", True), ("is_tap_dependent", "=", True)],
        ).to_pylist()
        columns = ["state_id", "capacitor_states"]
        states = read_states(root, "states/states", columns=columns, key=key) if dependent else None
        if states is None:
            continue
        yprims = read_states(root, YPRIM_STATE, columns=["state_id"], key=key)
        held = set() if yprims is None else set(pc.unique(yprims["state_id"]).to_pylist())
        enabled = {e["name"].lower(): e["element_class"] for e in dependent if e["enabled"]}
        # a transformer always has entries, as with_state_yprims assumes
        if yprims is not None and "transformer" not in enabled.values():
            held |= _zero_states(root, key, chunks, states, enabled.keys())
        missing += [
            f"{YPRIM_STATE} of state {s}" for s in states["state_id"].to_pylist() if s not in held
        ]
    return missing


def _zero_states(
    root: Path, key: str, chunks: list[str], states: pa.Table, enabled: Collection[str]
) -> set[str]:
    """The ``states`` of variant ``key`` that can have no rows in ``states/yprim_state``, which
    stores non-zero entries only, when its ``enabled`` tap-dependent elements are capacitors alone:

    - those with every capacitor open;
    - those whose part is there: a closed capacitor can be of 0 kvar, which no table tells. It is
      the part of a chunk with a scenario in the state, or the one merged per variant if that of
      ``states/states`` has the state. Rows lost from such a part go unnoticed."""
    zero = {
        r["state_id"]
        for r in states.to_pylist()
        if not any(
            f"capacitor.{name}" in enabled and any(steps)
            for name, steps in json.loads(r["capacitor_states"]).items()
        )
    }
    sources = [("states/states", key), *(("scenarios/scenario_meta", c) for c in chunks)]
    for table, part in sources:
        name = f"part-{part}.parquet"
        if not (root / YPRIM_STATE / name).is_file():
            continue  # no yprim part for this source: its states are not excused
        source_part = root / table / name
        if source_part.is_file():
            zero.update(pq.read_table(source_part, columns=["state_id"])["state_id"].to_pylist())
        else:
            # the two state tables lie differently (one consolidated, the other still in chunk
            # parts): read the source as it lies, so the mismatch does not crash the check
            found = read_states(root, table, columns=["state_id"], key=part)
            if found is not None:
                zero.update(str(s) for s in found["state_id"].to_pylist())
    return zero


def _check_compatible(roots: Sequence[Path], manifests: Sequence[Manifest]) -> None:
    """``ValueError`` unless every input has the first's schema, OPF labels or none, versions
    and config but for :data:`MERGEABLE`, QSTS trajectories but for paths appended
    (:func:`~gridfm_datakit_distr.io.merge_paths.check_paths`)."""
    check_paths(roots, manifests)
    first, ref = roots[0], manifests[0]
    fixed = _fixed(ref.config)
    for root, m in zip(roots[1:], manifests[1:], strict=True):
        if m.schema_version != ref.schema_version:
            raise ValueError(
                f"{root} has schema {m.schema_version}, {first} schema {ref.schema_version}"
            )
        if (m.config.get("opf") is None) != (ref.config.get("opf") is None):
            with_opf = root if m.config.get("opf") is not None else first
            raise ValueError(
                f"only {with_opf} has OPF labels: datasets with and without OPF do not merge"
            )
        if m.versions != ref.versions:
            raise ValueError(
                f"{root} and {first} were generated by other versions: {m.versions} and "
                f"{ref.versions}"
            )
        differ = _differences(fixed, _fixed(m.config))
        if differ:
            allowed = ", ".join(".".join(path) for path in MERGEABLE)
            raise ValueError(
                f"{root} and {first} have other configs: {', '.join(differ)} differ (only "
                f"{allowed} may)"
            )


def _sources(roots: Sequence[Path], manifests: Sequence[Manifest]) -> dict[tuple[str, int], int]:
    """Per variant ``(network_id, k)``: the input it is copied from, the first of those with most
    scenarios. ``ValueError`` if another input holds a variant with another ``variants/variants``
    row (:data:`VARIANT_KEYS`) or another state of a ``state_id`` (``states/states``)."""
    source: dict[tuple[str, int], int] = {}
    for j, m in enumerate(manifests):
        n_variants, n_scenarios = _counts(m)
        for n in m.networks:
            for k in range(n_variants):
                key = (str(n["network_id"]), k)
                if key not in source or n_scenarios > _counts(manifests[source[key]])[1]:
                    source[key] = j
    for j, m in enumerate(manifests):
        n_variants, _ = _counts(m)
        for n in m.networks:
            for k in range(n_variants):
                network_id = str(n["network_id"])
                s = source[(network_id, k)]
                if s == j:
                    continue
                if _variant(roots[j], m, network_id, k) != _variant(
                    roots[s], manifests[s], network_id, k
                ):
                    raise ValueError(
                        f"{network_id}/v{k:04d} differs between {roots[s]} and {roots[j]} "
                        f"({', '.join(VARIANT_KEYS)}): not the same variant"
                    )
                ours, theirs = (_states(roots[x], manifests[x], network_id, k) for x in (j, s))
                if any(ours[sid] != theirs[sid] for sid in ours.keys() & theirs.keys()):
                    raise ValueError(
                        f"{network_id}/v{k:04d}: a network state differs between {roots[s]} and "
                        f"{roots[j]} (states/states taps or capacitor_states)"
                    )
                ours_key = part_key(_idx(m, network_id), k)
                theirs_key = part_key(_idx(manifests[s], network_id), k)
                if not same_paths(roots[j], ours_key, roots[s], theirs_key):
                    raise ValueError(
                        f"{network_id}/v{k:04d}: a trajectory differs between {roots[s]} and "
                        f"{roots[j]} (trajectories/paths: inputs, assignments or outcome)"
                    )
    return source


def _rectangle(
    manifests: Sequence[Manifest], source: dict[tuple[str, int], int]
) -> tuple[int, int]:
    """The merged dataset's variants per network and scenarios per variant; ``ValueError``
    unless every network has as many variants and every variant as many scenarios."""
    variants: dict[str, int] = {}
    scenarios = {key: _counts(manifests[j])[1] for key, j in source.items()}
    for network_id, _ in source:
        variants[network_id] = variants.get(network_id, 0) + 1
    n_variants, n_scenarios = max(variants.values()), max(scenarios.values())
    uneven = [f"{n} has {v} variant(s)" for n, v in variants.items() if v != n_variants] + [
        f"{n}/v{k:04d} has {s} scenario(s)" for (n, k), s in scenarios.items() if s != n_scenarios
    ]
    if uneven:
        raise ValueError(
            f"the merged dataset would not have {n_variants} variant(s) of {n_scenarios} "
            f"scenario(s) on every network: {'; '.join(uneven[:4])}"
            + ("; ..." if len(uneven) > 4 else "")
        )
    return n_variants, n_scenarios


def _copy_variant(src: Path, dst: Path, i_src: int, i: int, k: int) -> None:
    """Every part of variant ``k`` of network ``i_src`` in ``src`` into ``dst`` as network ``i``:
    copied as is, but for the network bits of ``scenario_id`` in the scenario tables."""
    old, new = part_key(i_src, k), part_key(i, k)
    shift = (i - i_src) << (VARIANT_BITS + SCENARIO_BITS)
    writer = DatasetWriter(dst)
    for table in COPIED:
        directory = src / table
        for path in [
            *directory.glob(f"part-{old}.parquet"),
            *directory.glob(f"part-{old}-*.parquet"),
        ]:
            key = new + path.stem.removeprefix(f"part-{old}")
            if shift and table in schema.SCENARIO_TABLES:
                data = pq.read_table(path)
                col = data.schema.get_field_index("scenario_id")
                data = data.set_column(col, data.schema.field(col), pc.add(data.column(col), shift))
                full = schema.SCENARIO_TABLES[table]  # a dataset of an earlier schema: its columns
                stored = pa.schema([f for f in full if f.name in data.column_names])
                writer.write_part(table, key, data, stored)
            else:
                target = dst / table / f"part-{key}.parquet"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)


def _copy_plans(src: Path, dst: Path, i_src: int, i: int, k: int) -> None:
    """The ``plans/`` parts of variant ``k`` of network ``i_src`` in ``src`` into ``dst`` as
    network ``i``, beside those already there; ``ValueError`` when a part of the same run and
    trajectory is already there with other rows (but for :data:`WALL_CLOCK`, the copy there
    kept)."""
    old, new = part_key(i_src, k), part_key(i, k)
    for table in schema.WINDOW_TABLES:
        for path in (src / table).glob(f"part-{old}-*.parquet"):
            target = dst / table / f"part-{new}{path.stem.removeprefix(f'part-{old}')}.parquet"
            if target.exists():
                ours, theirs = pq.read_table(target), pq.read_table(path)
                if table == "plans/windows":
                    ours, theirs = ours.drop_columns(WALL_CLOCK), theirs.drop_columns(WALL_CLOCK)
                if not ours.equals(theirs):
                    raise ValueError(f"{table}/{target.name}: two inputs hold different plans of "
                                     "one run and trajectory")  # fmt: skip
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def _counts(manifest: Manifest) -> tuple[int, int]:
    """Variants per network and scenarios per variant of a dataset."""
    config = manifest.config
    return int(config["variants"]["n_variants"]), int(
        config["scenarios"]["n_scenarios_per_variant"]
    )


def _idx(manifest: Manifest, network_id: str) -> int:
    return int(_entry(manifest, network_id)["network_idx"])


def _entry(manifest: Manifest, network_id: str) -> dict[str, Any]:
    """The manifest's ``networks`` entry of ``network_id``."""
    return next(n for n in manifest.networks if n["network_id"] == network_id)


def _no_idx(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "network_idx"}


def _variant(root: Path, manifest: Manifest, network_id: str, k: int) -> list[dict[str, Any]]:
    """The :data:`VARIANT_KEYS` of a variant's ``variants/variants`` row."""
    path = (
        root / "variants" / "variants" / f"part-{part_key(_idx(manifest, network_id), k)}.parquet"
    )
    return pq.read_table(path, columns=VARIANT_KEYS).to_pylist()


def _states(root: Path, manifest: Manifest, network_id: str, k: int) -> dict[str, Any]:
    """A variant's network states: ``state_id`` -> (taps, capacitor_states)."""
    key = part_key(_idx(manifest, network_id), k)
    states = read_states(root, "states/states", key=key)
    if states is None:
        return {}
    rows = states.select(["state_id", "taps", "capacitor_states"]).to_pylist()
    return {r["state_id"]: (r["taps"], r["capacitor_states"]) for r in rows}


def _custom(roots: Sequence[Path], manifests: Sequence[Manifest]) -> list[dict[str, Any]]:
    """The inputs' ``networks.custom``, each id once; ``ValueError`` if two define one
    differently."""
    found: dict[str, dict[str, Any]] = {}
    for root, m in zip(roots, manifests, strict=True):
        for custom in m.config["networks"].get("custom", []):
            if found.setdefault(custom["id"], custom) != custom:
                raise ValueError(
                    f"networks.custom {custom['id']!r} of {root} differs from an earlier input's"
                )
    return list(found.values())


def _fixed(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` without :data:`MERGEABLE`."""
    data = copy.deepcopy(config)
    for *parents, leaf in MERGEABLE:
        node: Any = data
        for key in parents:
            node = node.get(key, {}) if isinstance(node, dict) else {}
        if isinstance(node, dict):
            node.pop(leaf, None)
    return data


def _differences(a: Any, b: Any, path: str = "") -> list[str]:
    """The dotted keys at which ``a`` and ``b`` differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [
            d
            for key in sorted(a.keys() | b.keys())
            for d in _differences(
                a.get(key, _MISSING), b.get(key, _MISSING), f"{path}.{key}" if path else key
            )
        ]
    return [] if a == b else [path or "config"]
