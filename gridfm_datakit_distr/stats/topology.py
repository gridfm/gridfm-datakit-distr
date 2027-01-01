"""Topological and electrical summary of each network of a dataset, from the stored variant tables.

Per network, of its first variant (the lowest variant index stored; no OpenDSS, no network state,
so a tap-dependent transformer has no Yprim here):

- ``n_nodes``, ``n_buses``, ``n_elements``, ``n_lines`` (class ``line``), ``n_transformers``;
- ``neutral_representation`` (``catalog/networks``);
- ``n_galvanic_zones``: the buses joined galvanically by the enabled power-delivery elements, a
  transformer's windings apart (:func:`~gridfm_datakit_distr.model.topology.galvanic_zones`);
- ``cyclomatic_number``: ``E - V + C`` of the undirected bus graph, ``V`` the buses, ``E`` the
  distinct bus pairs joined by an enabled, closed line, switch or transformer (a multi-terminal
  element joins its first terminal's bus to each other's; parallel elements count once, so a
  double circuit is not a mesh), ``C`` its connected components; ``is_meshed``: ``E - V + C > 0``;
- ``r_over_x``: the 10th, 50th and 90th percentiles of the lines' :func:`line_r_over_x`, and
  ``n_lines_r_over_x`` the lines that have one.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import VARIANT_TABLES, VariantTables, check_parts, read_table
from gridfm_datakit_distr.io.writer import parse_part_key, part_key
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.topology import UnionFind, galvanic_zones, is_open
from gridfm_datakit_distr.model.units import PHASE_LABELS

GRAPH_CLASSES = frozenset({"line", "switch", "transformer"})
RESISTIVE = 1e-9
"""A series impedance with ``X <= RESISTIVE · |Z|`` is taken as purely resistive: no R/X."""


def line_r_over_x(element: Element, conductor: Sequence[str]) -> float | None:
    """R/X of a line's series impedance ``Z = (-Y_12)^-1`` over its phase conductors
    (``conductor``: each node's label), ``Y_12`` the off-diagonal block of its Yprim between the
    phase positions of its two terminals: the inverse of the phase block of the series admittance
    is the Kron-reduced impedance (neutral grounded at both ends). Of three phases, the positive
    sequence's ``z1 = mean(diag Z) - mean(offdiag Z)``; otherwise the mean self-impedance. None
    without a Yprim or two terminals, without a phase conductor, with a zero, non-finite or
    singular series admittance (an open line), or when ``X <= RESISTIVE · |Z|`` (purely
    resistive or capacitive)."""
    y = element.yprim
    if y is None or element.n_terminals != 2:
        return None
    n = element.n_conductors
    phase = [
        k
        for k, node in enumerate(element.terminals[0])
        if node != GROUND and conductor[node] in PHASE_LABELS
    ]
    if not phase:
        return None
    ys = -np.asarray(y)[np.ix_(phase, [n + k for k in phase])]
    if not (np.isfinite(ys).all() and np.abs(ys).max() > 0):
        return None
    try:
        z = np.linalg.inv(ys)
    except np.linalg.LinAlgError:
        return None
    d = len(phase)
    diag = complex(np.trace(z)) / d
    z1 = diag - (complex(z.sum()) - diag * d) / (d * (d - 1)) if d == 3 else diag
    if not (np.isfinite(z1) and z1.imag > RESISTIVE * abs(z1)):
        return None
    return z1.real / z1.imag


def _cyclomatic(model: ElectricalModel, buses: list[str]) -> int:
    bus_of = [n.bus for n in model.nodes]
    edges: set[tuple[str, str]] = set()
    for e in model.elements:
        if not e.enabled or e.element_class not in GRAPH_CLASSES or is_open(e):
            continue
        ends = [sorted({bus_of[k] for k in t if k != GROUND}) for t in e.terminals]
        ends = [t for t in ends if t]
        for other in ends[1:]:
            a, b = ends[0][0], other[0]
            if a != b:
                edges.add((min(a, b), max(a, b)))
    graph = UnionFind[str](buses)
    for a, b in edges:
        graph.union(a, b)
    return len(edges) - len(buses) + len(graph.groups())


def network_topology(model: ElectricalModel) -> dict[str, Any]:
    """The summary of one variant's model (without ``neutral_representation``)."""
    buses = sorted({n.bus for n in model.nodes})
    conductor = [n.conductor for n in model.nodes]
    classes = [e.element_class for e in model.elements]
    enabled = [e for e in model.elements if e.enabled]
    rx = [
        r
        for e in enabled
        if e.element_class == "line" and (r := line_r_over_x(e, conductor)) is not None
    ]
    cyclomatic = _cyclomatic(model, buses)
    q = np.percentile(rx, [10, 50, 90]).tolist() if rx else [None] * 3
    return {
        "n_nodes": len(model.nodes),
        "n_buses": len(buses),
        "n_elements": len(model.elements),
        "n_lines": classes.count("line"),
        "n_transformers": classes.count("transformer"),
        "n_galvanic_zones": len(galvanic_zones([n.bus for n in model.nodes], enabled)),
        "cyclomatic_number": cyclomatic,
        "is_meshed": cyclomatic > 0,
        "n_lines_r_over_x": len(rx),
        "r_over_x": dict(zip(("p10", "p50", "p90"), q, strict=True)),
    }


def topology_summary(root: Path) -> dict[str, dict[str, Any]]:
    """Network id -> the summary of its first variant, for the networks with a stored variant;
    ``ValueError`` if a done unit's variant part is missing."""
    manifest = Manifest.load(root)
    check_parts(root, VARIANT_TABLES, manifest)
    catalog = read_table(
        root / "catalog" / "networks",
        columns=["network_idx", "network_id", "neutral_representation"],
    ).to_pylist()
    by_idx = {int(r["network_idx"]): r for r in catalog}
    first: dict[int, int] = {}
    for part in sorted((root / "variants" / "variants").glob("part-*.parquet")):
        i, k = parse_part_key(part)[:2]
        first.setdefault(i, k)
    out: dict[str, dict[str, Any]] = {}
    for i, k in first.items():
        row = by_idx[i]
        model = VariantTables(root, part_key(i, k), manifest.schema_version).model()
        out[str(row["network_id"])] = {
            **network_topology(model),
            "neutral_representation": row["neutral_representation"],
        }
    return dict(sorted(out.items()))
