"""Bus-level projection of a factor graph: each bus's conductors in four slots ``a, b, c, n``.

For networks of phases ``a``, ``b``, ``c`` and neutral ``n`` (the CSIRO and EDP four-wire feeders,
IEEE 13, 34, 37, 123): node arrays ``(N, ...)`` become ``(B, 4, ...)`` (:meth:`BusGraph.gather`,
zero in a slot the bus lacks; :meth:`BusGraph.scatter` back), and ``Y_state`` per unit becomes 4 x 4
blocks: one per bus (:attr:`BusGraph.y_self_pu`) and one per ordered pair of coupled buses
(:attr:`BusGraph.y_edge_pu`). A reindexing of :class:`~gridfm_datakit_distr.views.factor_graph.
FactorGraphStatic`'s arrays: nothing is recomputed, and ``Y_state`` is the sum of its blocks.

Refused (``ValueError``): split-phase conductors (``s1``, ``s2``: the slots hold four
conductors) and an element joining more than two buses (a three-winding transformer between three
buses), whose coupling is no branch between two buses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.views.factor_graph import (
    CONDUCTOR_CLASSES,
    ComplexArray,
    FactorGraphStatic,
    IntArray,
)

BUS_SLOTS = ("a", "b", "c", "n")


@dataclass(frozen=True, slots=True, eq=False)
class BusGraph:
    node: IntArray
    """``(B, 4)``: the node in each slot of :data:`BUS_SLOTS`, -1 where the bus has none."""
    edge_index: IntArray
    """``(2, E)``: ordered pairs of distinct buses with a nonzero block of ``Y_state``."""
    y_edge_pu: ComplexArray
    """``(E, 4, 4)``: their blocks, rows the first bus's slots."""
    y_self_pu: ComplexArray
    """``(B, 4, 4)``: each bus's diagonal block."""
    device_bus: IntArray
    """The bus of each device's terminal."""

    @property
    def mask(self) -> NDArray[np.bool_]:
        """``(B, 4)``: the slots holding a node."""
        return np.asarray(self.node >= 0, dtype=bool)

    def gather(self, x: NDArray[Any]) -> NDArray[Any]:
        """Per-node ``x`` ``(N, ...)`` as ``(B, 4, ...)``, zero in empty slots."""
        x = np.asarray(x)
        n = int(self.mask.sum())
        if x.ndim == 0 or x.shape[0] != n:
            raise ValueError(f"gather: expected ({n}, ...) per node, got shape {x.shape}")
        out = np.zeros((*self.node.shape, *x.shape[1:]), dtype=x.dtype)
        out[self.mask] = x[self.node[self.mask]]
        return out

    def scatter(self, x: NDArray[Any]) -> NDArray[Any]:
        """``(B, 4, ...)`` back to ``(N, ...)``: the inverse of :meth:`gather`."""
        x = np.asarray(x)
        if x.shape[:2] != self.node.shape:
            b, slots = self.node.shape
            raise ValueError(f"scatter: expected ({b}, {slots}, ...), got shape {x.shape}")
        mask = self.mask
        out = np.zeros((int(mask.sum()), *x.shape[2:]), dtype=x.dtype)
        out[self.node[mask]] = x[mask]
        return out


def to_bus_graph(static: FactorGraphStatic) -> BusGraph:
    """The bus-level projection of ``static`` (module docstring)."""
    c, pd = static.conductors, static.pd_elements
    label = np.array(CONDUCTOR_CLASSES)[c.conductor]
    split = np.isin(label, ("s1", "s2"))
    if split.any():
        buses = sorted({c.bus_names[b] for b in c.bus_idx[split]})
        raise ValueError(f"{static.variant_id}: split-phase conductors (s1, s2) at buses "
                         f"{buses[:3]}: a bus graph holds a, b, c, n only")  # fmt: skip
    on = pd.position_node != GROUND
    spans = np.unique(np.stack([pd.position_element[on], c.bus_idx[pd.position_node[on]]]), axis=1)
    elements, count = np.unique(spans[0], return_counts=True)
    wide = elements[count > 2]
    if wide.size:
        names = [pd.names[k] for k in wide[:3]]
        raise ValueError(f"{static.variant_id}: elements joining more than two buses: {names}")
    n_bus = len(c.bus_names)
    slot = np.array([BUS_SLOTS.index(x) for x in label], dtype=np.int64)
    node = np.full((n_bus, len(BUS_SLOTS)), -1, dtype=np.int64)
    node[c.bus_idx, slot] = np.arange(label.size)
    y = static.y_state_pu.tocoo()
    bi, bj, si, sj = c.bus_idx[y.row], c.bus_idx[y.col], slot[y.row], slot[y.col]
    y_self = np.zeros((n_bus, 4, 4), dtype=np.complex128)
    same = bi == bj
    np.add.at(y_self, (bi[same], si[same], sj[same]), y.data[same])
    pairs, at = np.unique(bi[~same] * n_bus + bj[~same], return_inverse=True)
    y_edge = np.zeros((pairs.size, 4, 4), dtype=np.complex128)
    np.add.at(y_edge, (at, si[~same], sj[~same]), y.data[~same])
    dev = static.devices
    found, first = np.unique(dev.terminal_device, return_index=True)
    assert found.size == dev.kind.size  # every device has a node: unit_branches, the source
    return BusGraph(
        node=node,
        edge_index=np.stack([pairs // n_bus, pairs % n_bus]).astype(np.int64),
        y_edge_pu=y_edge,
        y_self_pu=y_self,
        device_bus=c.bus_idx[dev.terminal_node[first]],
    )
