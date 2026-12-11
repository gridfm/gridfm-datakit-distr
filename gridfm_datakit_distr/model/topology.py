"""Topology helpers on terminal maps: galvanic groups and zones, node reachability, switching.

Pure functions on node bus names and elements, usable before the model is assembled.
:class:`SwitchingGraph` reads which nodes the source energises and which switches and lines can
change state without changing that: tie switches (open, both ends energised: closing one forms a
loop) and the closed branches on a loop, by block (biconnected component) of the bus graph: two
branches lie on a common loop if and only if they share a block. A bus-level loop is
necessary, not sufficient, for an opening to keep every node fed (a three-phase line in parallel
with a single-phase one): callers compare :meth:`SwitchingGraph.energized` before and after.
Energised is stricter than :func:`reachable_nodes`, which joins every node of a closed element: a
series element (line, switch, reactor, capacitor between buses) joins each conductor's ends only,
a transformer all its nodes, and a shunt nothing; the roots are the nodes of the source buses
(their neutral included).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element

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


SWITCHABLE = frozenset({"line", "switch"})
"""Classes a topology edit opens or closes."""


@dataclass(frozen=True, slots=True)
class Branch:
    """An enabled PD element as switching sees it."""

    name: str
    element_class: str
    terminals: tuple[tuple[int, ...], ...]
    """Node indices of each terminal, :data:`GROUND` for node 0."""
    closed: bool
    """Whether its terminals are coupled as compiled (not :func:`is_open`)."""


State = Mapping[str, bool]
"""Branch name -> closed, overriding the compiled state of the branches it names."""


@dataclass(frozen=True, slots=True)
class SwitchingGraph:
    """The enabled PD elements of a model over its nodes."""

    nodes: tuple[str, ...]
    """OpenDSS name of each node, ``<bus>.<node>``."""
    sources: tuple[int, ...]
    branches: tuple[Branch, ...]
    """In element order."""

    @classmethod
    def of(cls, model: ElectricalModel) -> SwitchingGraph:
        branches = tuple(
            Branch(e.name, e.element_class, tuple(map(tuple, e.terminals)), not is_open(e))
            for e in model.elements
            if e.is_pd and e.enabled
        )
        sources = tuple(int(k) for k in model.source_nodes())
        return cls(tuple(n.opendss_node for n in model.nodes), sources, branches)

    def _closed(self, branch: Branch, state: State) -> bool:
        return state.get(branch.name, branch.closed)

    def _buses(self, branch: Branch) -> list[str]:
        """The distinct buses of ``branch``, in terminal order."""
        buses = (self.nodes[k].rsplit(".", 1)[0] for k in _nodes(branch) if k != GROUND)
        return list(dict.fromkeys(buses))

    def energized(self, state: State | None = None) -> frozenset[str]:
        """Names of the nodes joined to a source bus through closed branches: each conductor of a
        series element, every node of a transformer."""
        state = state or {}
        neighbours: list[set[int]] = [set() for _ in self.nodes]
        for b in self.branches:
            if not self._closed(b, state):
                continue
            series = b.element_class != "transformer"
            links = zip(*b.terminals, strict=True) if series else [_nodes(b)]
            for link in links:
                kept = [k for k in link if k != GROUND]
                for k in kept:
                    neighbours[k].update(kept)
        buses = {self.nodes[k].rsplit(".", 1)[0] for k in self.sources}
        seen = {k for k, name in enumerate(self.nodes) if name.rsplit(".", 1)[0] in buses}
        queue = deque(seen)
        while queue:
            for nxt in neighbours[queue.popleft()] - seen:
                seen.add(nxt)
                queue.append(nxt)
        return frozenset(self.nodes[k] for k in seen)

    def ties(self, state: State | None = None) -> list[str]:
        """Open switches between two buses whose every node is energised: closing one forms a
        loop. In element order."""
        state = state or {}
        live = self.energized(state)
        return [
            b.name
            for b in self.branches
            if b.element_class == "switch"
            and len(b.terminals) == 2
            and not self._closed(b, state)
            and len(self._buses(b)) == 2
            and all(self.nodes[k] in live for k in _nodes(b) if k != GROUND)
        ]

    def loops(self, state: State | None = None) -> dict[str, int]:
        """Closed two-terminal lines and switches between two energised buses that lie on a loop
        of the bus graph, each with the label of its block: opening one keeps every bus connected
        to the source, and two share a label if and only if a loop passes through both."""
        state = state or {}
        index: dict[str, int] = {}
        edges: list[tuple[int, int, str]] = []
        for b in self.branches:
            if not self._closed(b, state):
                continue
            buses = [index.setdefault(bus, len(index)) for bus in self._buses(b)]
            edges += [(buses[0], other, b.name) for other in buses[1:]]
        adjacency: list[list[tuple[int, int]]] = [[] for _ in index]
        for e, (u, v, _) in enumerate(edges):
            adjacency[u].append((v, e))
            adjacency[v].append((u, e))
        roots = {index[self.nodes[k].rsplit(".", 1)[0]] for k in self.sources}
        candidates = {
            b.name
            for b in self.branches
            if b.element_class in SWITCHABLE and len(b.terminals) == 2 and len(self._buses(b)) == 2
        }
        return {
            edges[e][2]: label
            for label, block in enumerate(_blocks(adjacency, sorted(roots)))
            if len(block) > 1  # one edge: a bridge
            for e in block
            if edges[e][2] in candidates
        }


def _nodes(branch: Branch) -> list[int]:
    return [k for t in branch.terminals for k in t]


def _blocks(
    adjacency: Sequence[Sequence[tuple[int, int]]], roots: Iterable[int]
) -> list[list[int]]:
    """The blocks (biconnected components, as edge ids) reached from ``roots`` of a multigraph
    given as ``vertex -> [(neighbour, edge id)]``, by Hopcroft and Tarjan's edge stack
    (iterative): parallel edges share a block, a bridge is a block of its own."""
    order = [-1] * len(adjacency)
    low = [0] * len(adjacency)
    blocks: list[list[int]] = []
    pending_edges: list[int] = []
    clock = 0
    for root in roots:
        if order[root] >= 0:
            continue
        order[root] = low[root] = clock
        clock += 1
        stack = [(root, -1, iter(adjacency[root]))]
        while stack:
            v, via, pending = stack[-1]
            for w, e in pending:
                if e == via:
                    continue
                if order[w] < 0:  # a tree edge
                    pending_edges.append(e)
                    order[w] = low[w] = clock
                    clock += 1
                    stack.append((w, e, iter(adjacency[w])))
                    break
                if order[w] < order[v]:  # a back edge (from its lower end only)
                    pending_edges.append(e)
                    low[v] = min(low[v], order[w])
            else:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[v])
                    if low[v] >= order[u]:  # u separates v's subtree: a block ends at ``via``
                        block: list[int] = []
                        while not block or block[-1] != via:
                            block.append(pending_edges.pop())
                        blocks.append(block)
    return blocks
