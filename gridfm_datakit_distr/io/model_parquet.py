"""Parquet (de)serialisation of the electrical model (outputs.md §4 and §5).

A model is split into the variant-level tables (nodes, elements, element terminals, Yprim of
tap-independent PD elements) and, if it has tap-dependent elements, the state-level table of
their Yprims (``states/yprim_state``, keyed by ``state_id``). Yprims are stored as their
non-zero entries; ratings are stored as float32 (outputs.md §4), so they round-trip exactly only
when representable in float32. When reading, an enabled PD element without stored entries gets
an all-zero Yprim (a tap-dependent one when its state is given); PC elements, disabled PD
elements and tap-dependent elements read without their state get ``None``. The voltage source
(:class:`~gridfm_datakit_distr.model.source.Source`) is stored in the variant's row of
``variants/variants`` (:func:`source_columns`, :func:`source_from_row`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.model.electrical import (
    ZIP,
    ComplexMatrix,
    ElectricalModel,
    Element,
    Node,
)
from gridfm_datakit_distr.model.ground import conventional_zones
from gridfm_datakit_distr.model.ids import split_variant_id
from gridfm_datakit_distr.model.source import Source, vsource_of

NODES = "variants/nodes"
ELEMENTS = "variants/elements"
TERMINALS = "variants/element_terminals"
YPRIM = "variants/yprim"
YPRIM_STATE = "states/yprim_state"


def _nodes_table(model: ElectricalModel) -> pa.Table:
    nodes = model.nodes
    convention = {i for zone in conventional_zones(model) for i in zone}
    return pa.table(
        {
            "variant_id": [model.variant_id] * len(nodes),
            "node_idx": [n.idx for n in nodes],
            "bus": [n.bus for n in nodes],
            "conductor": [n.conductor for n in nodes],
            "opendss_node": [n.opendss_node for n in nodes],
            "kv_base_ln": [n.kv_base_ln for n in nodes],
            "kv_nominal_ln": [n.kv_nominal_ln for n in nodes],
            "is_grounded": [n.is_grounded for n in nodes],
            "r_ground_ohm": [n.r_ground_ohm for n in nodes],
            "x_ground_ohm": [n.x_ground_ohm for n in nodes],
            "is_source": [n.is_source for n in nodes],
            "ground_by_convention": [n.idx in convention for n in nodes],
        },
        schema=schema.NODES,
    )


def _elements_table(model: ElectricalModel) -> pa.Table:
    els = model.elements
    zips = [(e.zip.v_rated_v, *e.zip.weights) if e.zip else (None,) * 7 for e in els]
    return pa.table(
        {
            "variant_id": [model.variant_id] * len(els),
            "element_idx": [e.idx for e in els],
            "name": [e.name for e in els],
            "element_class": [e.element_class for e in els],
            "is_pd": [e.is_pd for e in els],
            "n_terminals": [e.n_terminals for e in els],
            "n_conductors": [e.n_conductors for e in els],
            "enabled": [e.enabled for e in els],
            "is_tap_dependent": [e.is_tap_dependent for e in els],
            "rating_a": [e.rating_a for e in els],
            "rating_va": [e.rating_va for e in els],
            **{c: [z[k] for z in zips] for k, c in enumerate(schema.ZIP_COLUMNS)},
            "n_phases": [e.n_phases for e in els],
            "is_delta": [e.is_delta for e in els],
        },
        schema=schema.ELEMENTS,
    )


def _terminals_table(model: ElectricalModel) -> pa.Table:
    element_idx: list[int] = []
    terminal: list[int] = []
    position: list[int] = []
    node_idx: list[int] = []
    for e in model.elements:
        for t, nodes in enumerate(e.terminals):
            for p, node in enumerate(nodes):
                element_idx.append(e.idx)
                terminal.append(t)
                position.append(p)
                node_idx.append(node)
    return pa.table(
        {
            "variant_id": [model.variant_id] * len(node_idx),
            "element_idx": element_idx,
            "terminal": terminal,
            "position": position,
            "node_idx": node_idx,
        },
        schema=schema.ELEMENT_TERMINALS,
    )


def _yprim_columns(variant_id: str, elements: list[Element]) -> dict[str, np.ndarray | list[str]]:
    element_idx, rows, cols, values = [], [], [], []
    for e in elements:
        if e.yprim is None:
            continue
        r, c = np.nonzero(e.yprim)
        element_idx.append(np.full(r.size, e.idx, dtype=np.int32))
        rows.append(r.astype(np.int16))
        cols.append(c.astype(np.int16))
        values.append(e.yprim[r, c])
    v = np.concatenate(values) if values else np.zeros(0, dtype=np.complex128)
    n = v.size
    return {
        "variant_id": [variant_id] * n,
        "element_idx": np.concatenate(element_idx) if element_idx else np.zeros(0, np.int32),
        "row": np.concatenate(rows) if rows else np.zeros(0, np.int16),
        "col": np.concatenate(cols) if cols else np.zeros(0, np.int16),
        "g": v.real.astype(np.float64),
        "b": v.imag.astype(np.float64),
    }


def variant_level_tables(model: ElectricalModel) -> dict[str, pa.Table]:
    """Nodes, elements, terminals and the tap-independent Yprims of ``model``; the tap-dependent
    Yprims belong to network states (:func:`state_table`)."""
    pd = [e for e in model.elements if e.is_pd]
    return {
        NODES: _nodes_table(model),
        ELEMENTS: _elements_table(model),
        TERMINALS: _terminals_table(model),
        YPRIM: pa.table(
            _yprim_columns(model.variant_id, [e for e in pd if not e.is_tap_dependent]),
            schema=schema.YPRIM,
        ),
    }


def state_table(model: ElectricalModel, state_id: str) -> pa.Table | None:
    """``states/yprim_state`` rows of ``model`` at ``state_id``: the Yprims of its tap-dependent
    PD elements; None if it has none."""
    dependent = [e for e in model.elements if e.is_pd and e.is_tap_dependent]
    if not dependent:
        return None
    columns = _yprim_columns(model.variant_id, dependent)
    return pa.table(
        {"state_id": [state_id] * len(columns["g"]), **columns}, schema=schema.YPRIM_STATE
    )


def _select(table: pa.Table, column: str, value: str) -> pa.Table:
    return table.filter(pc.equal(table[column], pa.scalar(value)))


def _yprims(table: pa.Table, sizes: Mapping[int, int]) -> dict[int, ComplexMatrix]:
    out: dict[int, ComplexMatrix] = {}
    idx = table["element_idx"].to_numpy()
    rows = table["row"].to_numpy()
    cols = table["col"].to_numpy()
    values = table["g"].to_numpy() + 1j * table["b"].to_numpy()
    order = np.argsort(idx, kind="stable")  # one pass over the rows, not one per element
    idx, rows, cols, values = idx[order], rows[order], cols[order], values[order]
    elements, starts = np.unique(idx, return_index=True)
    ends = np.append(starts[1:], idx.size) if idx.size else starts
    for element, lo, hi in zip(elements, starts, ends, strict=True):
        k = int(element)
        matrix = np.zeros((sizes[k], sizes[k]), dtype=np.complex128)
        matrix[rows[lo:hi], cols[lo:hi]] = values[lo:hi]
        out[k] = matrix
    return out


def from_tables(
    tables: Mapping[str, pa.Table], variant_id: str, state_id: str | None = None
) -> ElectricalModel:
    """Rebuild the model of ``variant_id`` (and ``state_id`` for tap-dependent Yprims; a state
    without stored rows is an error unless all its tap-dependent Yprims can be zero). ``tables``
    holds the variant-level tables (:func:`variant_level_tables`) and optionally
    ``states/yprim_state``; other tables are ignored. ``variants/elements`` of an earlier schema
    reads without what it lacks (:func:`with_earlier_columns`): 2.0.0 at constant power, before
    2.2.0 without the units' phases and connection."""
    tables = {**tables, ELEMENTS: with_earlier_columns(tables[ELEMENTS])}
    for name in (NODES, ELEMENTS, TERMINALS, YPRIM):
        schema.check_schema(tables[name], schema.TABLES[name], name)
    nodes_t = _select(tables[NODES], "variant_id", variant_id).sort_by("node_idx")
    elements_t = _select(tables[ELEMENTS], "variant_id", variant_id).sort_by("element_idx")
    terms_t = _select(tables[TERMINALS], "variant_id", variant_id).sort_by(
        [("element_idx", "ascending"), ("terminal", "ascending"), ("position", "ascending")]
    )
    nodes = [
        Node(
            idx=row["node_idx"],
            bus=row["bus"],
            conductor=row["conductor"],
            opendss_node=row["opendss_node"],
            kv_base_ln=row["kv_base_ln"],
            is_grounded=row["is_grounded"],
            r_ground_ohm=row["r_ground_ohm"],
            x_ground_ohm=row["x_ground_ohm"],
            is_source=row["is_source"],
            kv_nominal_ln=row["kv_nominal_ln"],
        )
        for row in nodes_t.to_pylist()
    ]
    terminals: dict[int, list[list[int]]] = {}
    for row in terms_t.to_pylist():
        per_element = terminals.setdefault(row["element_idx"], [])
        if row["terminal"] == len(per_element):
            per_element.append([])
        per_element[row["terminal"]].append(row["node_idx"])
    rows = elements_t.to_pylist()
    for r in rows:  # a unit's phases and connection are checked against its declared size
        found = [len(t) for t in terminals.get(r["element_idx"], [])]
        if r["n_phases"] is not None and found != [r["n_conductors"]] * r["n_terminals"]:
            raise ValueError(
                f"{variant_id}: {r['name']} declares {r['n_terminals']} terminal(s) of "
                f"n_conductors {r['n_conductors']}, its terminal rows have {found}"
            )
    sizes = {r["element_idx"]: r["n_terminals"] * r["n_conductors"] for r in rows}
    yprims = _yprims(_select(tables[YPRIM], "variant_id", variant_id), sizes)

    def yprim_of(r: dict[str, Any]) -> ComplexMatrix | None:
        k = r["element_idx"]
        if k in yprims:
            return yprims[k]
        if r["is_pd"] and r["enabled"] and not r["is_tap_dependent"]:
            # all entries were zero: e.g. a switched capacitor with every step open (IEEE 8500)
            return np.zeros((sizes[k], sizes[k]), dtype=np.complex128)
        return None  # PC element, disabled PD element, or tap-dependent (set by its state)

    elements = [
        Element(
            idx=r["element_idx"],
            name=r["name"],
            element_class=r["element_class"],
            is_pd=r["is_pd"],
            enabled=r["enabled"],
            terminals=terminals[r["element_idx"]],
            yprim=yprim_of(r),
            is_tap_dependent=r["is_tap_dependent"],
            rating_a=r["rating_a"],
            rating_va=r["rating_va"],
            zip=None if r["zip_zp"] is None else ZIP(*(r[c] for c in schema.ZIP_COLUMNS)),
            n_phases=r["n_phases"],
            is_delta=r["is_delta"],
        )
        for r in rows
    ]
    network_id, _ = split_variant_id(variant_id)
    base = ElectricalModel(
        network_id=network_id, variant_id=variant_id, nodes=nodes, elements=elements
    )
    if YPRIM_STATE not in tables:
        return base
    if state_id is None:
        raise ValueError("state-level Yprims given without a state_id")
    state = _select(_select(tables[YPRIM_STATE], "state_id", state_id), "variant_id", variant_id)
    return with_state_yprims(base, state, state_id)


def with_earlier_columns(
    elements: pa.Table,
    groups: tuple[tuple[str, ...], ...] = (schema.ZIP_COLUMNS, schema.CONNECTION_COLUMNS),
) -> pa.Table:
    """``variants/elements`` with each group of columns a schema added, null, where it has none
    of the group: the ZIP columns (schema 2.0.0: constant power), the connection columns (before
    2.2.0: the branches follow the nodes). A group in part stays so, for the schema check."""
    for group in groups:
        if not any(c in elements.column_names for c in group):
            for c in group:
                field = schema.ELEMENTS.field(c)
                elements = elements.append_column(field, pa.nulls(elements.num_rows, field.type))
    return elements


def with_zip_columns(elements: pa.Table) -> pa.Table:
    """Release 2.2.0's helper: :func:`with_earlier_columns` for the ZIP columns alone."""
    return with_earlier_columns(elements, (schema.ZIP_COLUMNS,))


def with_state_yprims(
    base: ElectricalModel, state: pa.Table | None, state_id: str
) -> ElectricalModel:
    """``base`` (:func:`from_tables` without a state) with the tap-dependent Yprims of
    ``state_id`` from ``state``, its ``states/yprim_state`` rows (None: none stored), as
    :func:`from_tables` would rebuild it at that state; the other elements are shared."""
    if state is None:
        state = schema.YPRIM_STATE.empty_table()
    schema.check_schema(state, schema.YPRIM_STATE, YPRIM_STATE)
    if not state.num_rows and any(
        e.element_class == "transformer" and e.is_tap_dependent and e.enabled for e in base.elements
    ):  # a transformer's Yprim is never all zero: the state is not in the tables
        raise ValueError(f"{base.variant_id}: no stored Yprim for state {state_id!r}")
    yprims = _yprims(state, {e.idx: e.n_positions for e in base.elements})

    def at_state(e: Element) -> Element:
        y = yprims.get(e.idx)
        if y is None and e.is_pd and e.enabled and e.is_tap_dependent:
            y = np.zeros((e.n_positions, e.n_positions), dtype=np.complex128)  # all zero
        return e if y is None else replace(e, yprim=y)

    return ElectricalModel(
        base.network_id, base.variant_id, list(base.nodes), [at_state(e) for e in base.elements]
    )


def source_columns(model: ElectricalModel, source: Source) -> dict[str, Any]:
    """The ``source_*`` columns of the variant's ``variants/variants`` row (outputs.md §4): the
    Vsource, the position and node of each conductor of its terminal 1 with its ideal voltage,
    and the non-zero entries of ``Y_s`` by position."""
    vs = vsource_of(model)
    positions = np.array([vs.terminals[0].index(int(n)) for n in source.nodes], dtype=np.int8)
    rows, cols = np.nonzero(source.y_s)
    y = source.y_s[rows, cols]
    return {
        "source_element_idx": vs.idx,
        "source_positions": positions.tolist(),
        "source_node_idx": source.nodes.tolist(),
        "source_e_re": source.e_v.real.tolist(),
        "source_e_im": source.e_v.imag.tolist(),
        "source_yprim_row": positions[rows].tolist(),
        "source_yprim_col": positions[cols].tolist(),
        "source_yprim_g": y.real.tolist(),
        "source_yprim_b": y.imag.tolist(),
    }


def source_from_row(row: Mapping[str, Any]) -> Source:
    """The :class:`Source` of a variant's ``variants/variants`` row (:func:`source_columns`)."""
    position = {p: k for k, p in enumerate(row["source_positions"])}
    y_s = np.zeros((len(position), len(position)), dtype=np.complex128)
    for r, c, g, b in zip(
        row["source_yprim_row"], row["source_yprim_col"], row["source_yprim_g"],
        row["source_yprim_b"], strict=True,
    ):  # fmt: skip
        y_s[position[r], position[c]] = complex(g, b)
    return Source(
        nodes=np.asarray(row["source_node_idx"], dtype=np.int64),
        y_s=y_s,
        e_v=np.asarray(row["source_e_re"]) + 1j * np.asarray(row["source_e_im"]),
    )
