"""Topology helpers on terminal maps: galvanic groups and zones, node reachability.

Pure functions on node bus names and elements, usable before the model is assembled.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from typing import Generic, TypeVar

from gridfm_datakit_distr.model.electrical import GROUND, Element

T = TypeVar("T", str, int)


class UnionFind(Generic[T]):
    """Disjoint sets over bus names or node indices."""

    def __init__(self, items: Iterable[T]) -> None:
        self.parent: dict[T, T] = {item: item for item in items}

    def find(self, item: T) -> T:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: T, b: T) -> None:
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> list[list[T]]:
        """Sorted groups, sorted by their first member."""
        out: dict[T, list[T]] = {}
        for item in self.parent:
            out.setdefault(self.find(item), []).append(item)
        return sorted(sorted(group) for group in out.values())


def is_open(element: Element) -> bool:
    """Whether a two-terminal element's Yprim leaves its terminals uncoupled: an open switch or
    line (OpenDSS zeroes an open conductor's coupling; the closed end keeps its shunt)."""
    if element.yprim is None or element.n_terminals != 2:
        return False
    n = element.n_conductors
    return not element.yprim[:n, n:].any()


def galvanic_groups(element: Element) -> list[list[int]]:
    """Local positions the element joins galvanically: all of them, but each terminal of a
    transformer (its windings couple magnetically) or of an open element on its own, merged with
    the terminals it shares a node with (the centre tap of a split-phase secondary)."""
    if element.element_class != "transformer" and not is_open(element):
        return [list(range(element.n_positions))]
    n = element.n_conductors
    groups: list[tuple[set[int], list[int]]] = []
    for k, terminal in enumerate(element.terminals):
        nodes, positions = set(terminal) - {GROUND}, list(range(k * n, (k + 1) * n))
        for shared in [g for g in groups if g[0] & nodes]:
            groups.remove(shared)
            nodes, positions = nodes | shared[0], shared[1] + positions
        groups.append((nodes, positions))
    return [sorted(positions) for _, positions in groups]


def galvanic_zones(bus_of_node: Sequence[str], elements: Iterable[Element]) -> list[list[str]]:
    """Buses joined by the :func:`galvanic_groups` of enabled PD elements (sorted groups)."""
    zones = UnionFind[str](sorted(set(bus_of_node)))
    for element in elements:
        if not element.is_pd or not element.enabled:
            continue
        local = element.local_nodes()
        for group in galvanic_groups(element):
            nodes = [local[k] for k in group if local[k] != GROUND]
            for k in nodes[1:]:
                zones.union(bus_of_node[nodes[0]], bus_of_node[k])
    return zones.groups()


def reachable_nodes(n_nodes: int, sources: Iterable[int], elements: Iterable[Element]) -> set[int]:
    """Nodes reachable from ``sources`` through enabled PD elements (transformers included, an
    open element's terminals apart)."""
    neighbours: list[set[int]] = [set() for _ in range(n_nodes)]
    for element in elements:
        if not element.is_pd or not element.enabled:
            continue
        local = element.local_nodes()
        groups = galvanic_groups(element) if is_open(element) else [list(range(len(local)))]
        for group in groups:
            nodes = [local[k] for k in group if local[k] != GROUND]
            for k in nodes:
                neighbours[k].update(nodes)
    seen = set(sources)
    queue = deque(seen)
    while queue:
        for nxt in neighbours[queue.popleft()] - seen:
            seen.add(nxt)
            queue.append(nxt)
    return seen
