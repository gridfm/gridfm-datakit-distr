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

Nothing here imports the engine (a test checks it).
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import uuid
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq

from gridfm_datakit_distr.config.schema import DATASET_NAME
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.card import networks_table, write_card
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest, Unit, config_hash
from gridfm_datakit_distr.io.reader import check_version, read_table
from gridfm_datakit_distr.io.writer import DatasetWriter, part_key, read_states
from gridfm_datakit_distr.model.ids import SCENARIO_BITS, VARIANT_BITS

MERGEABLE = (
    ("dataset_name",),
    ("networks", "include"),
    ("networks", "custom"),
    ("variants", "n_variants"),
    ("scenarios", "n_scenarios_per_variant"),
    ("settings", "data_dir"),
    ("settings", "num_processes"),
    ("settings", "overwrite"),
)
"""The config keys in which the inputs may differ; every other one must be equal."""
VARIANT_KEYS = ["seed", "perturbation", "perturbation_script_sha1"]
"""The columns of ``variants/variants`` that the copies of a variant must agree on."""
COPIED = [*(t for t in schema.TABLES if t != "catalog/networks"), *schema.SCENARIO_TABLES]
"""The tables copied per variant: variant, state and scenario level."""
_MISSING = object()


def merge(inputs: Sequence[Path], out: Path, *, overwrite: bool = False) -> Manifest:
    """Merge the datasets ``inputs`` into a new dataset ``out``; returns its manifest. The inputs
    are only read. ``ValueError``, with nothing written, unless the inputs merge (module
    docstring) and ``out`` is new or empty, or a dataset and ``overwrite``, and overlaps no
    input. The dataset is written next to ``out`` and renamed into place when complete."""
    roots = [Path(p) for p in inputs]
    out = Path(out).resolve()  # its name is the dataset's: not "." or ".."
    _check_out(roots, out, overwrite)
    manifests = [_complete(root) for root in roots]
    _check_compatible(roots, manifests)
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
    config["settings"]["data_dir"] = str(out.parent)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.merge-{uuid.uuid4().hex[:12]}"
    tmp.mkdir()  # with the umask's mode, as generate's directories (mkdtemp's is 0700)
    try:
        units: dict[str, Unit] = {}
        for (network_id, k), j in sorted(source.items()):
            i_src, i = _idx(manifests[j], network_id), index[network_id]
            _copy_variant(roots[j], tmp, i_src, i, k)
            size = int(config["settings"]["chunk_size"])
            for c in range(-(-n_scenarios // size)):  # the source holds all n_scenarios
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
        if out.is_dir():
            shutil.rmtree(out)  # empty, or a dataset with overwrite (_check_out)
        os.replace(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return Manifest.load(out)


def _check_out(roots: Sequence[Path], out: Path, overwrite: bool) -> None:
    """``ValueError`` unless there are two inputs or more, each given once, ``out`` (resolved)
    overlaps none of them and is new, empty, or (``overwrite``) a dataset."""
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
    if not (out / MANIFEST).is_file():
        raise ValueError(f"{out} exists and is not a dataset (no {MANIFEST}): not touched")
    if not overwrite:
        raise ValueError(f"{out} holds a dataset: choose another output or overwrite it")


def _complete(root: Path) -> Manifest:
    """The manifest of the dataset in ``root``; ``ValueError`` unless it is a dataset of a
    readable schema whose every unit is done."""
    if not (root / MANIFEST).is_file():
        raise ValueError(f"{root} is not a dataset (no {MANIFEST})")
    manifest = Manifest.load(root)
    check_version(manifest, root)
    n_variants, n_scenarios = _counts(manifest)
    size = int(manifest.config["settings"]["chunk_size"])
    planned = [
        part_key(int(n["network_idx"]), k, c)
        for n in manifest.networks
        for k in range(n_variants)
        for c in range(-(-n_scenarios // size))
    ]  # the units of solve.executor.plan_units
    unfinished = [k for k in planned if (u := manifest.units.get(k)) is None or u.status != "done"]
    if unfinished:
        raise ValueError(
            f"{root} is incomplete: {len(unfinished)} unit(s) failed, pending or missing, e.g. "
            f"{unfinished[0]} (resume generate first)"
        )
    return manifest


def _check_compatible(roots: Sequence[Path], manifests: Sequence[Manifest]) -> None:
    """``ValueError`` unless every input has the first's schema, OPF labels or none, versions
    and config but for :data:`MERGEABLE`."""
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
                writer.write_part(table, key, data, schema.SCENARIO_TABLES[table])
            else:
                target = dst / table / f"part-{key}.parquet"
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
