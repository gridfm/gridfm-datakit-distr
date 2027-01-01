"""Reference loader: a dataset's tables as the arrays of a power flow, without OpenDSS.

Per variant (:class:`VariantData`): the model rebuilt from its tables, the source (ideal voltages
behind an admittance) and, for every load and DER element, the branches it draws its power through
(and a ZIP load's voltage dependence).
Per scenario (:class:`ScenarioData`): the network admittance of its state, ``Y_state``, assembled
from the Yprims of the variant and of the state (:meth:`DatasetReader.state_model`), the source
voltage, the setpoints and the stored node voltages; and its OPF label (:class:`OPFData`).
:mod:`gridfm_datakit_distr.validate.closed_loop` solves the power flow from these alone.
Nothing here imports the engine (a test checks it).
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.layout import PartLayout
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest
from gridfm_datakit_distr.io.model_parquet import (
    ELEMENTS,
    NODES,
    TERMINALS,
    YPRIM,
    YPRIM_STATE,
    from_tables,
    source_from_row,
    with_state_yprims,
)
from gridfm_datakit_distr.io.opf_status import is_opf_label, opf_label_mask
from gridfm_datakit_distr.io.parquet_utils import GroupedRows, group_spans
from gridfm_datakit_distr.io.writer import part_key, read_states
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import ZIP, ElectricalModel
from gridfm_datakit_distr.model.extraction import MAX_CACHED_STATES, ExtractionPlan, build_plan
from gridfm_datakit_distr.model.ids import (
    BASE_TAG,
    SCENARIO_BITS,
    VARIANT_BITS,
    split_scenario_id,
    split_variant_id,
)
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.model.source import Source, scenario_e
from gridfm_datakit_distr.model.units import (
    BESS_PREFIX,
    DG_PREFIX,
    PV_PREFIX,
    WIND_PREFIX,
    generator_name,
)

VARIANTS = "variants/variants"
VARIANT_TABLES = (VARIANTS, NODES, ELEMENTS, TERMINALS, YPRIM)
"""The tables of a variant: its row (with its voltage source) and its model (Yprims of the
tap-independent elements)."""
UNIT_TABLES = ("scenarios/loads", "scenarios/der")
"""The scenario tables of the units' set-points: a row per unit of the variant in every scenario
with draws (:func:`unit_rows`)."""
PLACED = {
    PV_PREFIX: "pv_kwp",
    WIND_PREFIX: "wind_kw",
    BESS_PREFIX: "storage_kw",
    DG_PREFIX: "dg_kw",
}
"""The key of a variant's ``perturbation`` that lists the customers of each kind of generator it
places (``variants.perturbation.placed_units``, which imports the engine)."""
LEGACY_UNIT_CLASSES = ("load", "generator")
"""The unit classes of a dataset before schema 2.4.0: it stored no output of a network's own PV
systems and storage units, nor their phases and connection."""
MAX_CACHED_VARIANTS = 8
"""Variants a reader keeps (the most recently read); network states: ``MAX_CACHED_STATES``."""
OPF_TABLES = ("opf/opf_meta", "opf/opf_der", "opf/opf_node_results")
META_COLUMNS = (
    "scenario_id", "variant_id", "state_id", "pf_status", "source_v_pu", "source_u2",
    "source_u2_angle_rad",
)  # fmt: skip
"""The columns of ``scenarios/scenario_meta`` the reader needs."""
TEMPORAL_META_COLUMNS = ("trajectory_id", "step_idx", "elapsed_s", "duration_s")
"""Optional temporal columns of ``scenarios/scenario_meta`` (schema 2.5.0+), loaded when present."""
OPF_META_COLUMNS = (
    "scenario_id", "opf_status", "opf_class", "verified", "controls_hold", "objective",
    "source_p_w", "source_c1", "source_c2", "curtailment_w", "source_c1_export",
    "source_c2_export", "opf_state_id",
)  # fmt: skip
"""The columns of ``opf/opf_meta`` in :class:`OPFData`."""
OPF_DER_COLUMNS = ("element_idx", "p_w", "q_var", "q_max_var", "c1", "c2")
"""The columns of ``opf/opf_der`` in :class:`OPFData` (``der_<column>``)."""
NODE_COLUMNS = ["scenario_id", "node_idx", "v_re", "v_im"]
PF_LABEL_STATUS = "converged"
"""The ``pf_status`` of a scenario with a power-flow label."""


@dataclass(frozen=True, slots=True, eq=False)
class VariantData:
    variant_id: str
    part_key: str
    """The variant's part key (:func:`part_key`)."""
    model: ElectricalModel
    """Nodes, elements and tap-independent Yprims (tap-dependent ones are in each state's Y)."""
    base_v: NDArray[np.float64]
    """Line-to-neutral base voltage of each node (V)."""
    source_nodes: NDArray[np.int64]
    y_s: NDArray[np.complex128]
    """Source admittance (S) between its ideal voltages and :attr:`source_nodes`."""
    e_v: NDArray[np.complex128]
    """Ideal source voltages (V) at 1 pu."""
    branches: dict[int, list[tuple[int, int]]]
    """Per unit (an enabled element of :func:`unit_classes`: load, generator, PV system, storage
    unit): the node pairs it draws its power through, an equal share each (second node may be
    ground, -1)."""
    zip: dict[int, ZIP] = field(default_factory=dict)
    """Per ZIP load element: its voltage dependence (``variants/elements``); a unit not listed
    draws constant power."""


@dataclass(frozen=True, slots=True, eq=False)
class ScenarioData:
    scenario_id: int
    variant: VariantData
    state_id: str | None
    pf_status: str
    source_v_pu: float | None
    source_u2: float | None
    """Negative-sequence ratio of the source (0 or null: balanced)."""
    source_u2_angle_rad: float | None
    y_state: sp.csr_matrix | None
    """Network admittance (S) of the scenario's state, ``Y_state`` in node order: Σ Sᵀ Yprim S
    over the enabled PD elements of :meth:`DatasetReader.state_model`
    (:meth:`~gridfm_datakit_distr.model.electrical.ElectricalModel.ybus`); None without a
    state."""
    s_drawn: dict[int, complex]
    """Per load or DER element: the complex power it draws at its setpoint (VA; DER negative); a
    ZIP load's at its rated voltage (:attr:`VariantData.zip`)."""
    v: NDArray[np.complex128] | None
    """Stored node voltages (V); None if the scenario has no power-flow label."""

    @property
    def source_e(self) -> NDArray[np.complex128] | None:
        """The scenario's ideal source voltages (V), :func:`scenario_e`; None without draws."""
        if self.source_v_pu is None:
            return None
        u2 = self.source_u2 or 0.0
        return scenario_e(self.variant.e_v, self.source_v_pu, u2, self.source_u2_angle_rad)


@dataclass(frozen=True, slots=True, eq=False)
class OPFData:
    """A scenario's OPF label: its ``opf/opf_meta`` row (these columns), the dispatch of its
    controllable DER units (``opf/opf_der``) and its node voltages (``opf/opf_node_results``).
    Without a label (:func:`~gridfm_datakit_distr.io.opf_status.is_opf_label`: ``opf_status``
    ``Solve_Succeeded`` or ``fixed_feasible`` and ``verified``) the ``der_`` arrays are empty and
    :attr:`v` is None, also on a dataset of an earlier version that stored an unverified
    dispatch."""

    scenario_id: int
    opf_status: str
    opf_class: str
    verified: bool | None
    controls_hold: bool | None
    objective: float | None
    source_p_w: float | None
    source_c1: float
    source_c2: float
    curtailment_w: float | None
    source_c1_export: float
    """The source's ``c1`` of export (``opf_meta.source_c1_export``; ``source_c1`` in a dataset
    made before it, schema 2.2.0 and earlier)."""
    source_c2_export: float
    """Its ``c2`` of export (``source_c2`` before schema 2.3.0)."""
    opf_state_id: str | None
    """The network state of the OPF: ``opf_meta.opf_state_id``, else the scenario's
    (``scenario_meta.state_id``, as in a dataset made before schema 2.3.0)."""
    der_element_idx: NDArray[np.int64]
    """The units as stored: the PV units, the wind units, the storage units (active power at
    their set-points), then the dispatchable generators."""
    der_p_w: NDArray[np.float64]
    der_q_var: NDArray[np.float64]
    der_q_max_var: NDArray[np.float64]
    der_c1: NDArray[np.float64]
    der_c2: NDArray[np.float64]
    v: NDArray[np.complex128] | None
    """The OPF's node voltages (V) in node order; None without a label."""


def _version(schema_version: str) -> tuple[int, ...]:
    return tuple(map(int, schema_version.split(".")))


def unit_classes(schema_version: str) -> tuple[str, ...]:
    """The classes whose enabled elements are units in a dataset of ``schema_version``, their
    set-points in ``scenarios/loads`` and ``scenarios/der``: :data:`UNIT_CLASSES` from schema
    2.4.0, before it :data:`LEGACY_UNIT_CLASSES`."""
    return UNIT_CLASSES if _version(schema_version) >= (2, 4) else LEGACY_UNIT_CLASSES


UnitRows = dict[str, dict[int, tuple[str, str]]]
"""Per table of :data:`UNIT_TABLES`, the class and name of each unit with a row there."""


def unit_rows(root: Path, key: str, schema_version: str) -> UnitRows:
    """The units of the variant of part ``key`` (:func:`part_key`) with a row in each of its
    scenarios whose draws were made: its enabled loads in ``scenarios/loads``, its other enabled
    units (:func:`unit_classes`) in ``scenarios/der``, before schema 2.3.0 only the generators
    it placed (its ``perturbation``), the network's own having none. Read from the variant's
    rows of ``variants/elements`` alone, not its model. ``ValueError`` if that table has a null
    or a duplicate ``element_idx``: the units would read misaligned."""
    columns = ["element_idx", "name", "element_class", "enabled"]
    elements = pq.read_table(root / ELEMENTS / f"part-{key}.parquet", columns=columns).to_pydict()
    classes, placed = unit_classes(schema_version), None
    if _version(schema_version) < (2, 3):
        row = pq.read_table(root / VARIANTS / f"part-{key}.parquet", columns=["perturbation"])
        drawn = json.loads(row.column(0)[0].as_py() or "{}")
        placed = {generator_name(prefix, load).lower() for prefix, k in PLACED.items()
                  for load in drawn.get(k) or {}}  # fmt: skip
    out: UnitRows = {table: {} for table in UNIT_TABLES}
    seen: set[int] = set()
    for idx, name, cls, enabled in zip(*(elements[c] for c in columns), strict=True):
        if idx is None or idx in seen:
            raise ValueError(
                f"{root}: variants/elements part {key} has a "
                f"{'null' if idx is None else 'duplicate'} element_idx {idx}"
            )
        seen.add(idx)
        if enabled and cls in classes:
            if cls == "load":
                out[UNIT_TABLES[0]][idx] = (cls, name)
            elif placed is None or name.lower() in placed:
                out[UNIT_TABLES[1]][idx] = (cls, name)
    return out


def check_unit_rows(
    root: Path, table: str, scenario_id: int, expected: UnitRows, found: Iterable[int | None]
) -> list[int]:
    """Exact membership of scenario ``scenario_id``'s rows of ``table``: every unit of
    ``expected[table]`` (:func:`unit_rows`) has exactly one row among ``found`` (their
    ``element_idx``), and no row names another index. Returns the validated indices.
    ``ValueError`` naming the scenario, the table and the offending unit or index otherwise:
    a missing row (a part lost, or rows of it, would read as units that draw nothing), an extra
    one (a null, negative or unknown index, a unit of the other table), or a duplicate (two rows
    of one unit, with the same or with different set-points: a count-preserving duplicate
    replaces another unit's row)."""
    units = expected[table]
    other_table = next(t for t in UNIT_TABLES if t != table)
    other = expected[other_table]
    where = f"{root}: scenario {scenario_id} has a {table} row with"
    seen: set[int] = set()
    validated: list[int] = []
    for raw in found:
        if raw is None:
            raise ValueError(f"{where} a null element_idx")
        idx = int(raw)
        if idx < 0:
            raise ValueError(f"{where} a negative element_idx {idx}")
        if idx in seen:
            raise ValueError(f"{where} a duplicate element_idx {idx} ({units[idx][1]})")
        if idx not in units:
            if idx in other:
                cls, name = other[idx]
                raise ValueError(
                    f"{where} element_idx {idx} ({name}), a {cls} unit that belongs to "
                    f"{other_table}"
                )
            raise ValueError(f"{where} an unknown element_idx {idx} (no unit of its variant)")
        seen.add(idx)
        validated.append(idx)
    missing = sorted(i for i in units if i not in seen)
    if missing:
        classes = "/".join(sorted({units[i][0] for i in missing}))
        raise ValueError(
            f"{root}: scenario {scenario_id} has no {table} row for {len(missing)} {classes} "
            f"unit(s) of its variant, e.g. {units[missing[0]][1]}: the dataset is incomplete"
        )
    return validated


def _variant_n_nodes(root: Path, key: str) -> tuple[str, int]:
    """The ``variant_id`` and node count (``n_nodes``) of the single row of the
    ``variants/variants`` part ``key`` (:func:`part_key`): a variant-level part holds the rows of
    one variant alone, so its ``n_nodes`` is the expected row count of the variant's
    node-results tables, never inferred from their own rows. ``ValueError`` naming the part on
    an unreadable file, a row count other than one, or a null, empty or non-positive value."""
    where = f"{root}: variants/variants part {key}"
    try:
        rows = pq.read_table(
            root / VARIANTS / f"part-{key}.parquet", columns=["variant_id", "n_nodes"]
        ).to_pylist()
    except (OSError, pa.ArrowException) as exc:
        raise ValueError(f"{where}: unreadable ({exc})") from exc
    if len(rows) != 1:
        raise ValueError(f"{where}: {len(rows)} rows, one variant per part expected")
    variant_id, n_nodes = rows[0]["variant_id"], rows[0]["n_nodes"]
    if not isinstance(variant_id, str) or not variant_id:
        raise ValueError(f"{where}: a missing or invalid variant_id {variant_id!r}")
    if not isinstance(n_nodes, int) or n_nodes <= 0:
        raise ValueError(f"{where}: variant {variant_id} has an invalid n_nodes {n_nodes!r}")
    return variant_id, n_nodes


def rows_by_key(table: pa.Table, key: str) -> dict[Any, pa.Table]:
    """The rows of each value of ``key`` (one sort, then slices; rows keep their order); integer
    keys as ``int``, any other as ``str``. ``ValueError`` on a null key: an integer column with
    nulls upcasts to float64 on ``to_numpy()`` and loses int64 precision."""
    return GroupedRows(table, key, where="rows_by_key").tables()


def stored_columns(path: Path) -> set[str]:
    """The column names of a dataset table stored as one file or as a directory of parts
    (empty: the table has no file)."""
    single = path.with_suffix(".parquet")
    if single.is_file():
        return set(pq.read_schema(single).names)
    parts = sorted(path.glob("*.parquet")) if path.is_dir() else []
    return set(pq.read_schema(parts[0]).names) if parts else set()


def labelled_ids(
    root: Path,
    meta: pa.Table,
    task: str,
    *,
    only_labelled: bool = True,
    require_controls_hold: bool = False,
    manifest: Manifest | None = None,
) -> NDArray[np.int64]:
    """The ``scenario_id`` of the scenarios of ``meta`` (its ``scenario_id`` and ``pf_status``
    columns) that ``task`` keeps. With ``only_labelled``, those with a label of ``task``: a
    converged power flow (``pf``: :data:`PF_LABEL_STATUS`), a verified OPF label (``opf``:
    :func:`~gridfm_datakit_distr.io.opf_status.opf_label_mask`, read from ``opf/opf_meta`` at
    ``root``); without it, every scenario of ``meta`` (``pf``) or every row of ``opf/opf_meta``
    (``opf``). With ``require_controls_hold`` (``opf`` only), not the scenarios whose
    ``opf_meta.controls_hold`` is False: those without controls (null) and those whose controls
    hold stay, and a dataset before schema 2.3.0 has no ``controls_hold`` column, so none is
    left out then. ``ValueError`` on an unknown ``task``, on ``require_controls_hold`` with
    ``pf``, or if a done unit's ``opf/opf_meta`` part is missing (:func:`check_parts`);
    ``FileNotFoundError`` when OPF labels are asked of a dataset without ``opf/opf_meta``
    (:meth:`DatasetReader.labelled_ids` turns it into a ``ValueError``)."""
    if task not in ("pf", "opf"):
        raise ValueError(f"task must be 'pf' or 'opf', not {task!r}")
    if require_controls_hold and task != "opf":
        raise ValueError("require_controls_hold applies to task 'opf' alone")
    if task == "pf":
        if not only_labelled:
            return np.asarray(meta.column("scenario_id").to_numpy(), dtype=np.int64)
        done = meta.filter(pc.equal(meta["pf_status"], pa.scalar(PF_LABEL_STATUS)))
        return np.asarray(done.column("scenario_id").to_numpy(), dtype=np.int64)
    if manifest is not None or (root / MANIFEST).is_file():
        check_parts(root, ["opf/opf_meta"], manifest)
    columns = ["scenario_id", "opf_status", "verified"]
    path = root / "opf" / "opf_meta"
    if require_controls_hold and "controls_hold" in stored_columns(path):
        columns.append("controls_hold")  # schema 2.3.0: older 2.x datasets lack the column
    opf = read_table(path, columns=columns)
    if only_labelled:
        opf = opf.filter(opf_label_mask(opf))
    if "controls_hold" in opf.column_names:  # null: no controls, nothing to hold
        hold = opf["controls_hold"]
        opf = opf.filter(pc.or_kleene(pc.is_null(hold), hold))
    return np.asarray(opf.column("scenario_id").to_numpy(), dtype=np.int64)


def voltage_block(rows: pa.Table | None, n_nodes: int, where: str) -> NDArray[np.complex128]:
    """One scenario's node voltages (V) in node order, from its rows of a node-results table:
    exactly one row per node ``0..n_nodes-1``, placed by ``node_idx`` (the rows in any order).
    ``ValueError`` naming ``where`` on no rows (``rows`` None or empty), a wrong row count, a
    node without a row or with several, a null ``node_idx``, ``v_re`` or ``v_im``, or a negative
    or out-of-range ``node_idx``."""
    if rows is None or rows.num_rows == 0:
        raise ValueError(f"{where}: no row for any of the {n_nodes} nodes")
    for name in ("node_idx", "v_re", "v_im"):
        if rows.column(name).null_count:
            raise ValueError(f"{where}: a null {name}")
    idx = np.asarray(rows.column("node_idx").to_numpy(), dtype=np.int64)
    outside = idx[(idx < 0) | (idx >= n_nodes)]
    if outside.size:
        raise ValueError(f"{where}: node_idx {outside[:5].tolist()} outside 0..{n_nodes - 1}")
    if idx.size != n_nodes:
        raise ValueError(f"{where}: {idx.size} rows for {n_nodes} nodes, one per node expected")
    per_node = np.bincount(idx, minlength=n_nodes)
    missing = np.flatnonzero(per_node == 0).tolist()
    duplicated = np.flatnonzero(per_node > 1).tolist()
    if missing or duplicated:
        raise ValueError(
            f"{where}: nodes {missing[:5]} without a row, nodes {duplicated[:5]} with several"
        )
    v = np.empty(n_nodes, dtype=np.complex128)
    v[idx] = np.asarray(rows.column("v_re").to_numpy(), dtype=np.float64) + 1j * np.asarray(
        rows.column("v_im").to_numpy(), dtype=np.float64
    )
    return v


def _voltages(
    nodes: pa.Table, expected: Mapping[int, int], where: str
) -> dict[int, NDArray[np.complex128]]:
    """The node voltages (V) of each scenario of ``expected`` (scenario_id -> its variant's node
    count), in node order, from the rows of the node-results table ``where`` names:
    :func:`voltage_block` of each, so a label has exactly one row per node before indexing. Rows
    of scenarios without a label of this table (absent from ``expected``) are ignored."""
    if not expected:
        return {}
    found = rows_by_key(nodes, "scenario_id")
    return {
        sid: voltage_block(found.get(sid), n, f"{where}: scenario {sid}")
        for sid, n in expected.items()
    }


class VariantTables:
    """A variant's model rebuilt from its stored tables, at any of its network states."""

    def __init__(self, root: Path, key: str, schema_version: str | None = None) -> None:
        """``key``: the variant's part key (:func:`part_key`); its ``states/yprim_state`` rows
        are read when a state is first asked for. ``schema_version``: the dataset's, read from
        its manifest when needed (a unit without its phases and connection) and not given."""
        self.root, self.key, self.schema_version = root, key, schema_version
        self.tables = {name: _part(root, name, key) for name in VARIANT_TABLES}
        self.variant_id = str(self.tables[VARIANTS].column("variant_id")[0].as_py())
        self._base: ElectricalModel | None = None
        self._states_read = False
        self._state_rows: dict[str, pa.Table] | None = None
        """Each state's ``states/yprim_state`` rows; None until read, or with none stored."""

    def _rows_of(self, yprim_state: pa.Table) -> dict[str, pa.Table]:
        # cut once per variant: filtering per state is quadratic
        mine = yprim_state.filter(pc.equal(yprim_state["variant_id"], pa.scalar(self.variant_id)))
        return rows_by_key(mine, "state_id")

    def source(self) -> Source:
        """The variant's voltage source (its ``variants/variants`` row)."""
        return source_from_row(self.tables[VARIANTS].to_pylist()[0])

    def model(self, state_id: str | None = None) -> ElectricalModel:
        """The model at ``state_id``, with the tap-dependent Yprims of that state; without a state
        (or without a stored ``states/yprim_state``) the tap-dependent elements have none.
        Rebuilt from the tables once; a state only replaces the tap-dependent Yprims."""
        if self._base is None:
            base = from_tables(self.tables, self.variant_id)
            lost = [
                e
                for e in base.elements
                if e.enabled and e.element_class in UNIT_CLASSES and e.n_phases is None
            ]
            if lost:  # from its nodes only before 2.2.0, where an open delta reads closed
                version = self.schema_version or Manifest.load(self.root).schema_version
                classes = unit_classes(version) if _version(version) >= (2, 2) else ()
                missing = [e.name for e in lost if e.element_class in classes]
                if missing:
                    raise ValueError(
                        f"{self.variant_id}: {missing[0]} has no phases and connection in a "
                        f"dataset of schema {version} (variants/elements is incomplete)"
                    )
            self._base = base
        if state_id is None:
            return self._base
        if not self._states_read:
            self._states_read = True
            stored = read_states(self.root, YPRIM_STATE, key=self.key)
            self._state_rows = None if stored is None else self._rows_of(stored)
        # always through with_state_yprims: without stored rows it still validates the
        # tap-dependent transformers (ValueError) and zero-fills open capacitors, so an
        # all-open capacitor-only variant does not crash ybus() on a missing Yprim
        rows = None if self._state_rows is None else self._state_rows.get(state_id)
        return with_state_yprims(self._base, rows, state_id)


class StatePlanCache:
    """A variant's model and extraction plan at its network states, the most recent
    :data:`MAX_CACHED_STATES`: the plan is built once, then given each state's tap-dependent
    blocks (its rows and other blocks are the same at every state)."""

    def __init__(self, stored: VariantTables) -> None:
        self.stored = stored
        self._first: ExtractionPlan | None = None
        self._cache: BoundedCache[str, tuple[ElectricalModel, ExtractionPlan]] = BoundedCache(
            MAX_CACHED_STATES
        )

    def __len__(self) -> int:
        return len(self._cache)

    def at_state(self, state_id: str) -> tuple[ElectricalModel, ExtractionPlan]:
        return self._cache.get_or_set(state_id, lambda: self._build(state_id))

    def _build(self, state_id: str) -> tuple[ElectricalModel, ExtractionPlan]:
        model = self.stored.model(state_id)
        if self._first is None:
            self._first = build_plan(model)
            return model, self._first
        return model, self._first.at_state(model)


def node_voltages(
    nodes: pa.Table, n_nodes: int, where: object
) -> tuple[NDArray[np.int64], NDArray[np.complex128]]:
    """The scenarios of a ``scenarios/node_results`` part and their node voltages (V), one row
    per scenario: the part as written, one block of ``n_nodes`` rows per scenario in node order
    (``ValueError`` naming ``where`` otherwise: a wrong row count, rows not in node order, a
    null ``scenario_id``, ``node_idx``, ``v_re`` or ``v_im``, or two blocks of one scenario)."""
    for name in ("scenario_id", "node_idx", "v_re", "v_im"):
        if nodes.column(name).null_count:
            raise ValueError(f"{where}: a null {name}")
    if nodes.num_rows % n_nodes:
        raise ValueError(f"{where}: {nodes.num_rows} rows for {n_nodes} nodes")
    n_scen = nodes.num_rows // n_nodes
    sids = nodes.column("scenario_id").to_numpy().reshape(n_scen, n_nodes)
    idx = nodes.column("node_idx").to_numpy().reshape(n_scen, n_nodes)
    if not ((idx == np.arange(n_nodes)).all() and (sids == sids[:, :1]).all()):
        raise ValueError(f"{where}: rows are not one block per scenario in node order")
    if np.unique(sids[:, 0]).size != n_scen:
        raise ValueError(f"{where}: two blocks of one scenario")
    v = nodes.column("v_re").to_numpy() + 1j * nodes.column("v_im").to_numpy()
    return sids[:, 0], v.reshape(n_scen, n_nodes)


def _source(path: Path) -> Path | None:
    """The file of the dataset table at ``path`` (without suffix): its single file, else its
    directory of parts; None if it has neither."""
    single = path.with_suffix(".parquet")
    if single.exists():
        return single
    return path if path.is_dir() and any(path.glob("*.parquet")) else None


def unit_parts(key: str, opf: bool) -> list[str]:
    """The parts ``generate`` writes for unit ``key`` (a chunk's :func:`part_key`), from the
    dataset root: one, if without rows, of each scenario table (the OPF ones only with ``opf``)
    and, for chunk 0, one of each variant table. The states it meets are merged per variant
    (``consolidate_states``): not listed. Every schema-2 dataset holds these for its done units."""
    variant, chunk = key.rsplit("-", 1)
    own = [f"{t}/part-{variant}.parquet" for t in VARIANT_TABLES] if int(chunk) == 0 else []
    tables = (t for t in schema.SCENARIO_TABLES if opf or t not in OPF_TABLES)
    return [*own, *(f"{t}/part-{key}.parquet" for t in tables)]


def missing_parts(
    root: Path, keys: Iterable[str], opf: bool, tables: Collection[str] | None = None
) -> dict[str, list[str]]:
    """Per unit of ``keys`` that lacks some of its parts (:func:`unit_parts`) in ``root``: those
    missing, of ``tables`` alone if given. Each table's directory is listed once (a merge or a
    resume checks every unit)."""
    tables = (*VARIANT_TABLES, *schema.SCENARIO_TABLES) if tables is None else tuple(tables)
    held = {f"{t}/{p.name}" for t in tables for p in (root / t).glob("part-*.parquet")}
    found = {
        key: [p for p in unit_parts(key, opf) if p.rpartition("/")[0] in tables and p not in held]
        for key in keys
    }
    return {key: parts for key, parts in found.items() if parts}


def check_parts(
    root: Path,
    tables: Collection[str],
    manifest: Manifest | None = None,
    networks: Collection[str] | None = None,
) -> None:
    """``ValueError`` (:func:`lost_part`) if ``root`` lacks a part of ``tables`` that a done unit
    of its manifest (of ``networks`` alone if given) wrote: read whole, or by listing its parts, a
    table would take that unit's rows as none. A unit not done is expected to have written
    nothing, so an unfinished dataset reads as far as it goes. ``manifest``: the dataset's, read
    when not given."""
    manifest = manifest if manifest is not None else Manifest.load(root)
    done = [
        key
        for key, u in manifest.units.items()
        if u.status == "done" and (networks is None or u.network_id in networks)
    ]
    lost = missing_parts(root, done, manifest.config.get("opf") is not None, tables)
    if lost:
        raise lost_part(root, min(min(parts) for parts in lost.values()))


def lost_part(root: Path, rel: str) -> ValueError:
    """The error for a part of a unit (:func:`unit_parts`) that ``root`` lacks: reading on would
    take its rows as none (a copy of the dataset that lost files)."""
    return ValueError(
        f"{root} is incomplete: {rel} is missing (restore it or generate the dataset again)"
    )


def read_table(path: Path, filters: Any = None, columns: list[str] | None = None) -> pa.Table:
    """A dataset table at ``path`` (without suffix), stored as one file or as parts; ``filters``
    and ``columns`` as for :func:`pyarrow.parquet.read_table`. Reads only: creates nothing."""
    source = _source(path)
    if source is None:
        raise FileNotFoundError(path)
    return pq.read_table(source, filters=filters, columns=columns)


def read_table_or_none(path: Path, columns: list[str] | None = None) -> pa.Table | None:
    """:func:`read_table`, None if the table has no file."""
    return None if _source(path) is None else read_table(path, columns=columns)


def check_version(manifest: Manifest, root: Path) -> None:
    """``ValueError`` unless the dataset's schema has this package's major version: another
    major version stores other tables (no reader of older layouts is kept)."""
    stored = manifest.schema_version.split(".")[0]
    if stored != schema.SCHEMA_VERSION.split(".")[0]:
        raise ValueError(
            f"{root}: a dataset of schema {manifest.schema_version}; this gridfm-datakit-distr "
            f"reads schema {schema.SCHEMA_VERSION} (major version {stored} is not readable: "
            "regenerate the dataset, or read it with the package version that wrote it, "
            "manifest.json versions.generator)"
        )


def check_publication(manifest: Manifest, root: Path) -> None:
    """``ValueError`` unless a QSTS dataset is completely published: no unit pending, and the
    parts of ``scenarios/scenario_meta`` and of ``trajectories/paths``, ``events`` and ``storage``
    exactly those of its done units (a trajectory's files are renamed into place before its units
    are recorded done, so a crash in between leaves parts the manifest does not vouch for). A
    snapshot dataset is not checked: its units are independent."""
    scenarios = manifest.config.get("scenarios", {})
    if scenarios.get("mode") != "qsts":
        return
    pending = sorted(k for k, u in manifest.units.items() if u.status == "pending")
    if pending:
        raise ValueError(
            f"{root}: incomplete publication: {len(pending)} unit(s) pending ({pending[0]}, ...); "
            "resume the generation first"
        )
    steps = int(scenarios["trajectories"]["steps"])
    done = [u for u in manifest.units.values() if u.status == "done"]
    firsts = {u.key for u in done if u.first % steps == 0}
    for table, keys in (
        ("scenarios/scenario_meta", {u.key for u in done}),
        ("trajectories/paths", firsts),
        ("trajectories/events", firsts),
        ("trajectories/storage", firsts),
    ):
        found = {p.stem.removeprefix("part-") for p in (root / table).glob("part-*.parquet")}
        if found != keys:
            extra, missing = sorted(found - keys), sorted(keys - found)
            raise ValueError(
                f"{root}: incomplete publication of {table}: parts {extra} are not recorded "
                f"done, parts {missing} of done units are missing; resume the generation"
            )
    plans = scenarios.get("plans")
    if isinstance(plans, dict) and plans.get("run_id"):
        run_id = str(plans["run_id"])
        expected_plans = {
            f"{part_key(u.network_idx, u.variant_idx)}-r{u.first // steps:05d}-{run_id}"
            for u in done
            if u.first % steps == 0
        }
        suffix = f"-{run_id}"
        for table in schema.WINDOW_TABLES:
            found = {
                p.stem.removeprefix("part-") for p in (root / table).glob(f"part-*{suffix}.parquet")
            }
            if found != expected_plans:
                extra = sorted(found - expected_plans)
                missing = sorted(expected_plans - found)
                raise ValueError(
                    f"{root}: incomplete publication of {table}: parts {extra} are not recorded "
                    f"done, parts {missing} of done units are missing; resume the generation"
                )


def published_manifest(root: Path) -> Manifest:
    """The manifest of the dataset at ``root``, checked as every reader of it checks it: a
    readable schema (:func:`check_version`) and a complete publication (:func:`check_publication`).
    ``ValueError`` otherwise."""
    manifest = Manifest.load(root)
    check_version(manifest, root)
    check_publication(manifest, root)
    return manifest


def _meta_columns(path: Path) -> list[str]:
    """``META_COLUMNS`` plus whichever of ``TEMPORAL_META_COLUMNS`` the stored schema holds."""
    stored = stored_columns(path)
    return [*META_COLUMNS, *(c for c in TEMPORAL_META_COLUMNS if c in stored)]


class DatasetReader:
    """Read a generated dataset. Each read opens the parts its keys name; the most recent
    variants and network states (model and ``Y_state``) are cached (:data:`MAX_CACHED_VARIANTS`,
    :data:`MAX_CACHED_STATES`). ``ValueError`` if a done unit's ``scenarios/scenario_meta`` part
    is missing (:func:`check_parts`)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifest = manifest = published_manifest(root)
        check_parts(root, ["scenarios/scenario_meta"], manifest)
        meta_path = root / "scenarios" / "scenario_meta"
        self.meta = read_table(meta_path, columns=_meta_columns(meta_path))
        self.chunk_size = int(manifest.config["settings"]["chunk_size"])
        self.layout = PartLayout.of(manifest.config)
        """Which chunk part holds a scenario (per trajectory in a QSTS dataset)."""
        self._variants: BoundedCache[str, VariantData] = BoundedCache(MAX_CACHED_VARIANTS)
        self._ybus: BoundedCache[tuple[str, str], sp.csr_matrix] = BoundedCache(MAX_CACHED_STATES)
        self._tables: BoundedCache[str, VariantTables] = BoundedCache(MAX_CACHED_VARIANTS)
        self._models: BoundedCache[tuple[str, str], ElectricalModel] = BoundedCache(
            MAX_CACHED_STATES
        )
        self._unit_rows: BoundedCache[str, UnitRows] = BoundedCache(MAX_CACHED_STATES)
        """:func:`unit_rows` by part key: cheap to keep, so that a check costs no rebuilt model."""
        self._variant_rows: BoundedCache[str, tuple[str, int]] = BoundedCache(MAX_CACHED_VARIANTS)
        """(variant_id, node count) by part key (:func:`_variant_n_nodes`): the expected rows of
        a node-results table, read once per part from its single ``variants/variants`` row."""
        drawn = self.meta.filter(pc.is_valid(self.meta["source_v_pu"]))["scenario_id"]
        self._drawn = np.sort(np.asarray(drawn.to_numpy(), dtype=np.int64))
        """The scenarios whose draws were made (``source_v_pu`` not null), sorted."""
        sids = np.asarray(self.meta.column("scenario_id").to_numpy(), dtype=np.int64)
        self._meta_order = np.argsort(sids, kind="stable").astype(np.intp, copy=False)
        self._meta_sids = sids[self._meta_order]
        """The scenario_id index of ``meta``: the sorted ids and their rows in it, so a lookup
        is a binary search (:meth:`meta_rows`), not a scan of the table."""
        self._network_idx = {str(n["network_id"]): int(n["network_idx"]) for n in manifest.networks}
        """The network index of each network id (``manifest.networks``), for the O(1) variant
        lookup of :meth:`_part_key_of`."""
        self._variant_keys = set(np.unique(self._meta_sids >> SCENARIO_BITS).tolist())
        """The variants with scenarios in ``meta``, each as ``(i << VARIANT_BITS) | k`` (its
        scenario_ids without the scenario bits), for :meth:`_part_key_of`."""

    def meta_rows(self, ids: Sequence[int]) -> NDArray[np.intp]:
        """The rows of ``self.meta`` of the scenarios ``ids``, in that order: a binary search
        on the index built at init, not a scan of the table. ``KeyError`` naming the ids that
        are no scenario of the dataset."""
        rows, found = self._meta_rows_or_missing(ids)
        if not found.all():
            missing = np.asarray(ids, dtype=np.int64)[~found][:5].tolist()
            raise KeyError(f"{self.root}: not scenarios of the dataset: {missing}")
        return rows

    def _meta_rows_or_missing(
        self, ids: Sequence[int]
    ) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
        """:meth:`meta_rows` without the check: the rows (``-1`` where an id is no scenario of
        the dataset) and the mask of the ids found."""
        want = np.asarray([int(i) for i in ids], dtype=np.int64)
        at = np.searchsorted(self._meta_sids, want).astype(np.intp, copy=False)
        found = at < self._meta_sids.size
        found[found] = self._meta_sids[at[found]] == want[found]
        rows = np.full(want.shape, -1, dtype=np.intp)
        rows[found] = self._meta_order[at[found]]
        return rows, found

    def labelled_ids(
        self, task: str, *, only_labelled: bool = True, require_controls_hold: bool = False
    ) -> NDArray[np.int64]:
        """The scenarios with a label of ``task`` (:func:`labelled_ids` of this module, on this
        dataset's ``meta``), with ``require_controls_hold`` leaving out the OPF labels whose
        controls would move. ``ValueError`` on a dataset without ``opf/opf_meta`` when OPF
        labels are asked (the module function lets the ``FileNotFoundError`` through, for the
        callers that read the table themselves)."""
        try:
            return labelled_ids(
                self.root,
                self.meta,
                task,
                only_labelled=only_labelled,
                require_controls_hold=require_controls_hold,
                manifest=self.manifest,
            )
        except FileNotFoundError:
            raise ValueError(f"{self.root}: no OPF labels (no opf/opf_meta)") from None

    def variant(self, variant_id: str) -> VariantData:
        return self._variants.get_or_set(variant_id, lambda: self._variant(variant_id))

    def state_model(self, scenario: ScenarioData) -> ElectricalModel:
        """The model of a scenario at its network state, with the tap-dependent Yprims of that
        state (the variant's model, :attr:`VariantData.model`, has none); the variant's model
        without a state. Cached as the variants and states are."""
        return self._state_model(scenario.variant, scenario.state_id)

    def model_at(self, variant_id: str, state_id: str | None) -> ElectricalModel:
        """:meth:`state_model` by ids: the model of ``variant_id`` at network state
        ``state_id``."""
        return self._state_model(self.variant(variant_id), state_id)

    def _state_model(self, variant: VariantData, state_id: str | None) -> ElectricalModel:
        if state_id is None:
            return variant.model
        stored = self._tables.get_or_set(  # variant()'s, unless dropped since
            variant.variant_id,
            lambda: VariantTables(self.root, variant.part_key, self.manifest.schema_version),
        )
        return self._models.get_or_set(
            (variant.variant_id, state_id), lambda: stored.model(state_id)
        )

    def _part_key_of(self, variant_id: str) -> str:
        """The part key of ``variant_id`` (:func:`part_key`), resolved in O(1) from the
        manifest's networks and the id's own tag — no scan of ``scenario_meta``. ``KeyError``
        on an unknown variant (no scenario of it in the dataset) or a malformed id; a network
        the manifest does not list, or a tag (``base``) that encodes no variant index, falls
        back to the scan of ``meta``."""
        try:
            network_id, tag = split_variant_id(variant_id)
        except ValueError:
            raise KeyError(f"{self.root}: no scenario of variant {variant_id!r}") from None
        i = self._network_idx.get(network_id)
        if i is not None and tag != BASE_TAG:
            k = int(tag[1:])
            if ((i << VARIANT_BITS) | k) in self._variant_keys:
                return part_key(i, k)
        mine = self.meta.filter(pc.equal(self.meta["variant_id"], pa.scalar(variant_id)))
        if not mine.num_rows:
            raise KeyError(f"{self.root}: no scenario of variant {variant_id!r}")
        i, k, _ = split_scenario_id(int(mine.column("scenario_id")[0].as_py()))
        return part_key(i, k)

    def _variant(self, variant_id: str) -> VariantData:
        key = self._part_key_of(variant_id)
        # shared with state_model, which reads the states on first use
        stored = self._tables.get_or_set(
            variant_id, lambda: VariantTables(self.root, key, self.manifest.schema_version)
        )
        model = stored.model()
        source = stored.source()
        branches = {}
        classes = unit_classes(self.manifest.schema_version)
        for e in model.elements:
            if e.enabled and e.element_class in classes:
                found = unit_branches(model, e)
                if found is None:
                    raise ValueError(f"{variant_id}: {e.name} has a connection the reader omits")
                branches[e.idx] = found
        return VariantData(
            variant_id=variant_id,
            part_key=key,
            model=model,
            base_v=model.base_v(),
            source_nodes=source.nodes,
            y_s=source.y_s,
            e_v=source.e_v,
            branches=branches,
            zip={e.idx: e.zip for e in model.elements if e.idx in branches and e.zip is not None},
        )

    def _y_state(self, variant: VariantData, state_id: str) -> sp.csr_matrix:
        """``Y_state`` (:attr:`ScenarioData.y_state`), assembled once per state."""
        return self._ybus.get_or_set(
            (variant.variant_id, state_id), lambda: self._state_model(variant, state_id).ybus()
        )

    def rows(self, table: str, ids: Sequence[int], columns: list[str] | None = None) -> pa.Table:
        """The rows of scenario table ``table`` for ``ids``, read from the chunk parts that hold
        them (``part_key`` of each id's network, variant and chunk, :class:`PartLayout`);
        ``ValueError`` if a done unit's part is missing (:func:`lost_part`). A nullable column of
        this schema that a dataset of an earlier one lacks is read as nulls. For a table of
        :data:`UNIT_TABLES`, ``ValueError`` unless each scenario of ``ids`` whose draws were made
        has exactly the rows of its variant's units (:func:`check_unit_rows`)."""
        by_key: dict[str, list[int]] = {}
        for sid in ids:
            i, k, s = split_scenario_id(int(sid))
            by_key.setdefault(part_key(i, k, self.layout.chunk(s)), []).append(int(sid))
        pieces = []
        full = schema.SCENARIO_TABLES[table]
        opf = self.manifest.config.get("opf") is not None
        wanted = columns if columns is not None else full.names
        read = wanted
        if table in UNIT_TABLES:  # with the columns of the check
            read = list(dict.fromkeys(["scenario_id", "element_idx", *wanted]))
        for key, mine in by_key.items():
            rel = f"{table}/part-{key}.parquet"
            path = self.root / rel
            if not path.exists():
                unit = self.manifest.units.get(key)
                if unit is not None and unit.status == "done" and rel in unit_parts(key, opf):
                    raise lost_part(self.root, rel)
                continue  # no done unit writes it (an id of none, OPF without opf): no rows
            stored = pq.read_schema(path).names
            piece = pq.read_table(path, filters=[("scenario_id", "in", mine)],
                                  columns=[c for c in read if c in stored])  # fmt: skip
            pieces.append(_with_nulls(piece, full, read))
        found = pa.concat_tables(pieces) if pieces else full.empty_table().select(read)
        if table in UNIT_TABLES:
            self._check_unit_rows(table, ids, found)
        return found.select(wanted)

    def _check_unit_rows(self, table: str, ids: Sequence[int], rows: pa.Table) -> None:
        """:func:`check_unit_rows` of each scenario of ``ids`` whose draws were made
        (``source_v_pu`` not null: every labelled one), on its ``rows`` of ``table``."""
        found = rows_by_key(rows.select(["scenario_id", "element_idx"]), "scenario_id")
        sids = np.array([int(i) for i in ids], dtype=np.int64)
        at = np.searchsorted(self._drawn, sids)  # a binary search, not a pass over the meta
        version = self.manifest.schema_version
        for sid, n in zip(sids.tolist(), at.tolist(), strict=True):
            if n == self._drawn.size or self._drawn[n] != sid:
                continue
            i, k, _ = split_scenario_id(sid)
            key = part_key(i, k)
            expected = self._unit_rows.get_or_set(key, partial(unit_rows, self.root, key, version))
            have = found.get(sid)
            idx = [] if have is None else have["element_idx"].to_pylist()
            check_unit_rows(self.root, table, sid, expected, idx)

    def _n_nodes(self, sid: int, variant_id: str | None = None) -> int:
        """The node count of the variant of scenario ``sid``, from the cached ``variants/variants``
        row of its part (:func:`_variant_n_nodes`; ``sid`` names the part, :func:`part_key`):
        the expected rows of a node-results table are never inferred from its own rows.
        ``variant_id`` (the scenario's in ``scenarios/scenario_meta``), when given, must be the
        row's own: ``ValueError`` on a missing, unreadable or invalid row, or on a mismatch."""
        i, k, _ = split_scenario_id(sid)
        key = part_key(i, k)
        stored_id, n_nodes = self._variant_rows.get_or_set(
            key, partial(_variant_n_nodes, self.root, key)
        )
        if variant_id is not None and stored_id != variant_id:
            raise ValueError(
                f"{self.root}: scenario {sid} names variant {variant_id}, but its "
                f"variants/variants part {key} holds {stored_id}"
            )
        return n_nodes

    def opf(self, ids: Sequence[int]) -> dict[str, pa.Table]:
        """The OPF tables of scenarios ``ids`` (a dataset with ``opf``):
        ``opf/opf_meta`` for each, ``opf/opf_der`` and ``opf/opf_node_results`` for the labels
        (verified; earlier versions also stored unverified dispatches there); per scenario as
        arrays: :meth:`opf_scenarios`."""
        return {name: self.rows(name, ids) for name in OPF_TABLES}

    def opf_voltages(
        self, ids: Sequence[int], variants: Mapping[int, str] | None = None
    ) -> dict[int, NDArray[np.complex128]]:
        """The stored OPF node voltages (V) of the scenarios ``ids``, in node order, from
        ``opf/opf_node_results``: exactly one row per node of each scenario's variant
        (:func:`voltage_block`), ``ValueError`` naming the table and the scenario otherwise.
        ``ids`` already hold a verified OPF label
        (:func:`~gridfm_datakit_distr.io.opf_status.is_opf_label`), so no ``opf/opf_meta`` row is
        read here. ``variants`` (scenario_id -> its ``variant_id`` in
        ``scenarios/scenario_meta``), when given, is checked against the variant's own part
        (:meth:`_n_nodes`); a scenario absent from it is validated against its part alone."""
        sids = list(dict.fromkeys(int(i) for i in ids))
        expected = {
            sid: self._n_nodes(
                sid, None if variants is None or sid not in variants else str(variants[sid])
            )
            for sid in sids
        }
        return _voltages(
            self.rows("opf/opf_node_results", sids, NODE_COLUMNS),
            expected,
            f"{self.root}: opf/opf_node_results",
        )

    def scenarios(self, ids: Sequence[int], *, opf_state: bool = False) -> Iterator[ScenarioData]:
        """The scenarios ``ids`` (in that order); with ``opf_state``, each at the network state
        of its OPF (:attr:`OPFData.opf_state_id`; a dataset with ``opf``), which a class-C
        scenario without a state of its own has apart (:attr:`ScenarioData.state_id`,
        :attr:`ScenarioData.y_state`). ``ValueError`` for a converged scenario without exactly
        one ``scenarios/node_results`` row per node of its variant (:func:`voltage_block`); the
        rows of a scenario without a converged power flow are ignored."""
        rows = self.meta_rows(ids)  # KeyError: an id that is no scenario of the dataset
        meta = self.meta.take(rows).to_pydict()  # by column: no dict per row, in the order asked
        opf_states: dict[int, str] = {}
        if opf_state:
            found = self.rows("opf/opf_meta", ids, ["scenario_id", "opf_state_id"]).to_pydict()
            opf_states = {sid: st for sid, st in zip(found["scenario_id"], found["opf_state_id"],
                                                     strict=True) if st is not None}  # fmt: skip
        sids, idx, s = [], [], []
        for name, sign in (("scenarios/loads", 1.0), ("scenarios/der", -1.0)):
            t = self.rows(name, ids, ["scenario_id", "element_idx", "p_w", "q_var"])
            z = np.empty(t.num_rows, np.complex128)
            z.real, z.imag = t["p_w"].to_numpy(), t["q_var"].to_numpy()
            sids.append(t["scenario_id"].to_numpy())
            idx.append(t["element_idx"].to_numpy())
            s.append(sign * z)
        # per scenario: its loads, then its DER units, each in stored order
        order, spans = group_spans(np.concatenate(sids))
        idx_all, s_all = np.concatenate(idx)[order].tolist(), np.concatenate(s)[order].tolist()
        drawn = {
            sid: dict(zip(idx_all[span], s_all[span], strict=True)) for sid, span in spans.items()
        }
        # a converged power flow expects one row per node ("converged" is the status the writer
        # stores node results for, solve/tables.py); the rows of any other scenario are ignored
        expected = {
            int(sid): self._n_nodes(int(sid), str(meta["variant_id"][n]))
            for n, sid in enumerate(meta["scenario_id"])
            if meta["pf_status"][n] == "converged"
        }
        stored = _voltages(
            self.rows("scenarios/node_results", ids, NODE_COLUMNS),
            expected,
            f"{self.root}: scenarios/node_results",
        )
        for n, sid in enumerate(int(i) for i in ids):
            variant = self.variant(meta["variant_id"][n])
            state = opf_states.get(sid, meta["state_id"][n])
            yield ScenarioData(
                scenario_id=sid,
                variant=variant,
                state_id=state,
                pf_status=meta["pf_status"][n],
                source_v_pu=meta["source_v_pu"][n],
                source_u2=meta["source_u2"][n],
                source_u2_angle_rad=meta["source_u2_angle_rad"][n],
                y_state=None if state is None else self._y_state(variant, state),
                s_drawn=drawn.get(sid, {}),
                v=stored.get(sid),
            )

    def opf_scenarios(self, ids: Sequence[int]) -> Iterator[OPFData]:
        """The OPF labels of scenarios ``ids`` (in that order; a dataset with ``opf``), one per
        scenario, labelled or not. ``ValueError`` for a scenario without an ``opf/opf_meta``
        row, and for a labelled scenario without exactly one ``opf/opf_node_results`` row per
        node of its variant (:func:`voltage_block`); the rows of a scenario without a verified
        label (an earlier version's unverified dispatch) are ignored."""
        ids = [int(i) for i in ids]
        meta = self.rows("opf/opf_meta", ids, list(OPF_META_COLUMNS)).to_pydict()
        row = {sid: n for n, sid in enumerate(meta["scenario_id"])}
        missing = [sid for sid in ids if sid not in row]
        if missing:
            raise ValueError(f"{self.root}: no opf/opf_meta row for scenarios {missing[:5]}")
        der = self.rows("opf/opf_der", ids, ["scenario_id", *OPF_DER_COLUMNS])
        order, spans = group_spans(der["scenario_id"].to_numpy())
        idx = der["element_idx"].to_numpy()[order].astype(np.int64)
        p, q, q_max, c1, c2 = (der[c].to_numpy()[order].astype(np.float64)
                               for c in OPF_DER_COLUMNS[1:])  # fmt: skip
        rows, present = self._meta_rows_or_missing(ids)
        found = (
            self.meta.take(rows[present])
            .select(["scenario_id", "state_id", "variant_id"])
            .to_pydict()
        )
        state = dict(zip(found["scenario_id"], found["state_id"], strict=True))
        variant = dict(zip(found["scenario_id"], found["variant_id"], strict=True))
        # a verified OPF label expects one row per node, validated even when scenario_meta
        # unexpectedly lacks the scenario (the count then comes from its variant's part alone);
        # the rows of any other scenario are ignored
        labelled = [
            sid
            for sid in dict.fromkeys(ids)
            if is_opf_label(meta["opf_status"][row[sid]], meta["verified"][row[sid]])
        ]
        # a verified label carries opf/opf_der rows (one per control unit of its variant): a
        # missing chunk part would otherwise read silently as units that draw nothing. Parts are
        # written atomically, so a present part holds its scenario's rows whole; what must be
        # refused is a label with no rows at all.
        for sid in labelled:
            if sid not in spans:
                raise ValueError(
                    f"{self.root}: scenario {sid} has a verified OPF label but no opf/opf_der row"
                )
        stored = self.opf_voltages(labelled, variant)
        for sid in ids:
            n = row[sid]
            label = is_opf_label(meta["opf_status"][n], meta["verified"][n])
            span = spans.get(sid, slice(0, 0)) if label else slice(0, 0)
            fields = {c: meta[c][n] for c in OPF_META_COLUMNS[1:]}
            # before schema 2.3.0: one quadratic for import and export, the scenario's state
            for c in ("c1", "c2"):
                if fields[f"source_{c}_export"] is None:
                    fields[f"source_{c}_export"] = fields[f"source_{c}"]
            if fields["opf_state_id"] is None:
                fields["opf_state_id"] = state.get(sid)
            yield OPFData(
                scenario_id=sid,
                **fields,
                der_element_idx=idx[span],
                der_p_w=p[span],
                der_q_var=q[span],
                der_q_max_var=q_max[span],
                der_c1=c1[span],
                der_c2=c2[span],
                v=stored.get(sid) if label else None,
            )


def _with_nulls(table: pa.Table, full: pa.Schema, columns: Sequence[str]) -> pa.Table:
    """``table`` with each of ``columns`` it lacks added as nulls (a nullable column of ``full``,
    the current schema, that an earlier one did not have), in the order of ``columns``."""
    for c in columns:
        if c not in table.column_names:
            field = full.field(c)
            if not field.nullable:
                raise ValueError(f"column {c} missing from a stored table")
            table = table.append_column(field, pa.nulls(table.num_rows, field.type))
    return table.select(list(columns))


def _part(root: Path, table: str, key: str) -> pa.Table:
    """A variant-level table's part ``key``: the rows of that variant alone (written by its
    first chunk)."""
    return pq.read_table(root / table / f"part-{key}.parquet")
