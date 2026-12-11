"""Topology edits of the variants (``variants.topology``): the switching graph, tie-switch swaps
and N-1 outages, their realisation in OpenDSS and every consumer of a switched variant."""

from __future__ import annotations

import dataclasses
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import TopologyPerturbation, Variants
from gridfm_datakit_distr.model.seeds import variant_rng
from gridfm_datakit_distr.model.topology import SwitchingGraph, _blocks, is_open
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.networks.prepare import load_network
from gridfm_datakit_distr.variants.generate import (
    EDIT_TOL,
    VariantError,
    generate_variant,
    physics_failures,
    readback_mismatches,
)
from gridfm_datakit_distr.variants.perturbation import (
    VariantSpec,
    check_edits,
    edit_script,
    sample_perturbation,
)
from gridfm_datakit_distr.variants.targets import VariantTargets, collect_targets
from tests.circuits import VARIANT_FEEDER, write_circuit
from tests.test_seeds import VARIANT_STREAMS, _tag

SEED = 7

# 11 kV, three wires. A ring sub-a-b-c-e-d-sub held open at the tie switch c-e (s1 and s2 are
# the closed switches on it); two parallel lines e-f; and a trap: a three-phase line a-g in
# parallel with a single-phase one (phase 1), a three-phase load at g. Opening t3 keeps bus g
# connected but leaves g.2 and g.3 unfed.
MESHED = {
    "master.dss": """\
Clear
New Circuit.mesh basekv=11 pu=1.0 phases=3 bus1=sub MVAsc3=100 MVAsc1=100
New Linecode.lc3 nphases=3 units=km r1=0.3 x1=0.4 r0=0.6 x0=1.2 c1=10 c0=5
New Linecode.lc1 nphases=1 units=km r1=0.5 x1=0.4 r0=0.5 x0=0.4 c1=0 c0=0
New Line.f1 bus1=sub.1.2.3 bus2=a.1.2.3 phases=3 linecode=lc3 length=1
New Line.f2 bus1=a.1.2.3 bus2=b.1.2.3 phases=3 linecode=lc3 length=1
New Line.s1 bus1=b.1.2.3 bus2=c.1.2.3 phases=3 switch=yes
New Line.g1 bus1=sub.1.2.3 bus2=d.1.2.3 phases=3 linecode=lc3 length=1
New Line.s2 bus1=d.1.2.3 bus2=e.1.2.3 phases=3 switch=yes
New Line.tie bus1=c.1.2.3 bus2=e.1.2.3 phases=3 switch=yes
Open Line.tie term=1
New Line.p1 bus1=e.1.2.3 bus2=f.1.2.3 phases=3 linecode=lc3 length=0.5
New Line.p2 bus1=e.1.2.3 bus2=f.1.2.3 phases=3 linecode=lc3 length=0.6
New Line.t3 bus1=a.1.2.3 bus2=g.1.2.3 phases=3 linecode=lc3 length=0.4
New Line.t1 bus1=a.1 bus2=g.1 phases=1 linecode=lc1 length=0.4
New Load.la bus1=a.1.2.3 phases=3 kV=11 kW=200 kvar=60 model=1
New Load.lc bus1=c.1.2.3 phases=3 kV=11 kW=300 kvar=90 model=1
New Load.le bus1=e.1.2.3 phases=3 kV=11 kW=200 kvar=60 model=1
New Load.lf bus1=f.2 phases=1 kV=6.351 kW=100 kvar=30 model=1
New Load.lg bus1=g.1.2.3 phases=3 kV=11 kW=150 kvar=50 model=1
Set VoltageBases=[11]
CalcVoltageBases
""",
}
RING = {"Line.f1", "Line.f2", "Line.s1", "Line.tie", "Line.s2", "Line.g1"}
SAFE_OUTAGES = {"Line.p1", "Line.p2", "Line.t1"}


def meshed_catalog(root: Path) -> Catalog:
    write_circuit(root / "src" / "mesh", MESHED)
    write_circuit(root / "src" / "radial", VARIANT_FEEDER)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    networks = {
        "t/mesh": Network(id="t/mesh", source="src", master="mesh/master.dss"),
        "t/radial": Network(id="t/radial", source="src", master="radial/master.dss"),
    }
    return Catalog(sources={"src": source}, networks=networks)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory: pytest.TempPathFactory) -> tuple[Network, Path, VariantTargets]:
    root = tmp_path_factory.mktemp("mesh")
    network = meshed_catalog(root).network("t/mesh")
    return network, root, collect_targets(load_network(network, root=root))


def spec(**topology: Any) -> VariantSpec:
    return VariantSpec(Variants.model_validate({"topology": topology}))


def graph_of(targets: VariantTargets) -> SwitchingGraph:
    assert targets.switching is not None
    return targets.switching


# ------------------------------------------------------------------------------- graph


def _simple_cycles(edges: list[tuple[int, int]]) -> set[frozenset[int]]:
    """Every simple cycle of a small multigraph, as a set of edge ids (brute force)."""
    cycles: set[frozenset[int]] = set()
    for start, (u, v) in enumerate(edges):
        paths = [(v, {v}, [start])]
        while paths:
            at, seen, used = paths.pop()
            for e, (a, b) in enumerate(edges):
                if e in used or at not in (a, b):
                    continue
                w = b if a == at else a
                if w == u:
                    cycles.add(frozenset([*used, e]))
                elif w not in seen:
                    paths.append((w, seen | {w}, [*used, e]))
    return cycles


def test_blocks_are_the_classes_of_edges_on_a_common_loop() -> None:
    """Two edges share a block if and only if a simple cycle passes through both, and an edge on
    no cycle is a block of its own, on random multigraphs (parallel edges, several components)."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 7))
        edges = []
        for _ in range(int(rng.integers(1, 9))):
            u, v = (int(x) for x in rng.choice(n, size=2, replace=False))
            edges.append((u, v))
        adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for e, (u, v) in enumerate(edges):
            adjacency[u].append((v, e))
            adjacency[v].append((u, e))
        blocks = _blocks(adjacency, [0])
        label = {e: i for i, block in enumerate(blocks) for e in block}
        reached = {0} | {w for e in label for w in edges[e]}
        assert set(label) == {e for e, (u, _) in enumerate(edges) if u in reached}
        cycles = _simple_cycles([edges[e] for e in sorted(label)])
        ids = sorted(label)
        on_cycle = {ids[i] for cycle in cycles for i in cycle}
        for e, f in itertools.combinations(ids, 2):
            together = any({ids.index(e), ids.index(f)} <= cycle for cycle in cycles)
            assert (label[e] == label[f]) == together, (edges, e, f)
        for e in ids:
            assert (len(blocks[label[e]]) > 1) == (e in on_cycle)


def test_ties_loops_and_the_per_conductor_supply(
    mesh: tuple[Network, Path, VariantTargets],
) -> None:
    graph = graph_of(mesh[2])
    assert graph.ties() == ["Line.tie"]
    base = graph.loops()
    assert set(base) == {"Line.p1", "Line.p2", "Line.t3", "Line.t1"}  # the ring is open
    assert base["Line.p1"] == base["Line.p2"] != base["Line.t3"] == base["Line.t1"]
    closed = graph.loops({"Line.tie": True})
    ring = {name for name in closed if closed[name] == closed["Line.tie"]}
    assert ring == RING  # a block per loop: the pairs touching the ring at a and e stay apart
    live = graph.energized()
    assert len(live) == 3 * 8  # every phase of the eight buses
    kept = {name for name in base if graph.energized({name: False}) == live}
    assert kept == SAFE_OUTAGES
    assert live - graph.energized({"Line.t3": False}) == {"g.2", "g.3"}
    assert graph.energized({"Line.s1": False}) == live - {"c.1", "c.2", "c.3"}


def test_a_radial_network_without_tie_switches_draws_nothing(tmp_path: Path) -> None:
    network = meshed_catalog(tmp_path).network("t/radial")
    targets = collect_targets(load_network(network, root=tmp_path))
    graph = graph_of(targets)
    assert any(b.element_class == "switch" for b in graph.branches)  # closed, on no loop
    assert graph.ties() == []
    assert graph.loops() == {}
    off = sample_perturbation(VariantSpec(), targets, SEED, 0, 0)
    on = sample_perturbation(spec(switch_reconfigurations=3, n_minus_1_outages=3), targets,
                             SEED, 0, 0)  # fmt: skip
    assert (on.topology_closed, on.topology_opened) == ((), ())
    assert on == off
    assert edit_script(on, targets) == edit_script(off, targets)
    assert "topology" not in json.loads(on.to_json())


# ---------------------------------------------------------------------------- sampling


def test_topology_is_off_by_default_and_one_swap_with_defaults() -> None:
    assert Variants().topology is None
    assert Variants.model_validate({"topology": {}}).topology == TopologyPerturbation(
        switch_reconfigurations=1, n_minus_1_outages=0
    )


def test_a_swap_closes_the_tie_and_opens_a_switch_on_its_loop(
    mesh: tuple[Network, Path, VariantTargets],
) -> None:
    targets = mesh[2]
    graph = graph_of(targets)
    live = graph.energized()
    opened: Counter[str] = Counter()
    for k in range(40):
        p = sample_perturbation(spec(), targets, SEED, 0, k)
        assert p.topology_closed == ("Line.tie",)
        (switch,) = p.topology_opened
        opened[switch] += 1
        state = {"Line.tie": True, switch: False}
        assert graph.energized(state) == live
        assert not set(graph.loops(state)) & RING  # radial again
    assert set(opened) == {"Line.s1", "Line.s2"}
    assert min(opened.values()) >= 10
    more = sample_perturbation(spec(switch_reconfigurations=5), targets, SEED, 0, 0)
    assert len(more.topology_closed) == 1 == len(more.topology_opened)  # a switch moves once


def test_outages_open_only_lines_whose_loss_keeps_every_node_fed(
    mesh: tuple[Network, Path, VariantTargets],
) -> None:
    targets = mesh[2]
    seen: set[str] = set()
    for k in range(30):
        p = sample_perturbation(spec(switch_reconfigurations=0, n_minus_1_outages=1), targets,
                                SEED, 0, k)  # fmt: skip
        assert p.topology_closed == ()
        (line,) = p.topology_opened
        seen.add(line)
    assert seen == SAFE_OUTAGES  # never t3
    for k in range(10):  # after one of p1, p2 the other is a bridge; t3 never qualifies
        p = sample_perturbation(spec(switch_reconfigurations=0, n_minus_1_outages=4), targets,
                                SEED, 0, k)  # fmt: skip
        assert len(p.topology_opened) == 2
        assert "Line.t1" in p.topology_opened
        assert len({"Line.p1", "Line.p2"} & set(p.topology_opened)) == 1


def test_topology_draws_from_its_own_streams(mesh: tuple[Network, Path, VariantTargets]) -> None:
    targets = mesh[2]
    perturbing = {"line_length_scale": {"distribution": "uniform", "low": 0.9, "high": 1.1}}
    off = VariantSpec(Variants.model_validate(perturbing))
    on = VariantSpec(Variants.model_validate({**perturbing, "topology": {"n_minus_1_outages": 1}}))
    a, b = (sample_perturbation(s, targets, SEED, 0, 3) for s in (off, on))
    assert b.topology_closed
    assert b.topology_opened
    assert dataclasses.replace(b, topology_closed=(), topology_opened=()) == a
    assert json.loads(b.to_json())["topology"] == {
        "closed": list(b.topology_closed),
        "opened": list(b.topology_opened),
    }
    assert "topology" not in json.loads(a.to_json())
    names = ("topology_switch", "topology_outage")
    tags = {_tag(variant_rng(SEED, 0, 0, t)) for t in (*VARIANT_STREAMS, *names)}
    assert len(tags) == len(VARIANT_STREAMS) + len(names)


# ------------------------------------------------------------------------- realisation


def test_the_edits_are_realised_and_read_back(mesh: tuple[Network, Path, VariantTargets]) -> None:
    """A swap and two outages with every line's length drawn: the opened lines are open, the
    tie closed, the other lines' Yprims as drawn, every node fed, C1 and C2 pass."""
    network, root, targets = mesh
    variants = Variants.model_validate(
        {
            "line_length_scale": {"distribution": "uniform", "low": 0.9, "high": 1.1},
            "topology": {"switch_reconfigurations": 1, "n_minus_1_outages": 2},
        }
    )
    result = generate_variant(
        network, targets, VariantSpec(variants), SEED, 0, root=root, keep_prepared=True
    )
    assert result.status == "ok", result.failures
    p, model, prepared = result.perturbation, result.model, result.prepared
    assert p is not None
    assert model is not None
    assert prepared is not None
    assert p.topology_closed == ("Line.tie",)
    assert len(p.topology_opened) == 3
    lengths = {t.element for t in targets.lines}
    assert set(p.topology_opened) & lengths & set(p.line_length)  # opened and length-scaled
    assert result.script[-4:-3] == ("Close Line.tie term=2",)
    assert result.script[-3:] == tuple(f"Open {name} term=1" for name in p.topology_opened)
    elements = {e.name: e for e in model.elements}
    assert not is_open(elements["Line.tie"])
    assert all(is_open(elements[name]) for name in p.topology_opened)
    assert check_edits(p, targets, model) <= EDIT_TOL
    unskipped = dataclasses.replace(p, topology_opened=())
    assert check_edits(unskipped, targets, model) > 1e-3  # an open line is no pi section
    assert readback_mismatches(p, targets, prepared) == []
    assert physics_failures(prepared) == []
    assert SwitchingGraph.of(model).energized() == graph_of(targets).energized()


def test_the_readback_catches_a_wrong_state_and_an_unfed_node(
    mesh: tuple[Network, Path, VariantTargets],
) -> None:
    network, root, targets = mesh
    p = sample_perturbation(spec(switch_reconfigurations=0), targets, SEED, 0, 0)
    starved = dataclasses.replace(p, topology_opened=("Line.t3",))
    prepared = load_network(network, root=root, edits=edit_script(starved, targets))
    assert readback_mismatches(starved, targets, prepared) == [
        "topology: 2 nodes without supply, e.g. g.2"
    ]
    claimed = dataclasses.replace(p, topology_closed=("Line.tie",), topology_opened=("Line.p1",))
    assert readback_mismatches(claimed, targets, prepared) == [
        "Line.tie: not closed",
        "Line.p1: not open",
        "topology: 2 nodes without supply, e.g. g.2",
    ]


def test_an_edit_that_is_not_realised_raises(
    mesh: tuple[Network, Path, VariantTargets], monkeypatch: pytest.MonkeyPatch
) -> None:
    network, root, targets = mesh
    from gridfm_datakit_distr.variants import generate

    def without_opens(p: Any, t: Any, window: Any = (0.6, 1.5)) -> list[str]:
        return [c for c in edit_script(p, t, window) if not c.startswith("Open ")]

    monkeypatch.setattr(generate, "edit_script", without_opens)
    with pytest.raises(VariantError, match="not open"):
        generate_variant(network, targets, spec(), SEED, 0, root=root)


# --------------------------------------------------------------------------- consumers


def test_a_switched_dataset_runs_every_consumer(tmp_path: Path) -> None:
    """Power flow, OPF, closed loop, Kron view, stats and the positive-sequence export on
    variants of the meshed feeder with a swap and an outage each, and a no-op on the radial
    feeder."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.io.reader import DatasetReader, read_table
    from gridfm_datakit_distr.opf.labels import LABEL_STATUSES
    from gridfm_datakit_distr.solve.executor import generate
    from gridfm_datakit_distr.stats.physics import physics
    from gridfm_datakit_distr.validate.closed_loop import closed_loop
    from gridfm_datakit_distr.views.kron import kron_solve
    from gridfm_datakit_distr.views.posseq_export import export_posseq
    from tests.test_opf_labels import config

    cfg = config(
        **{
            "networks.include": ["t/mesh", "t/radial"],
            "variants.n_variants": 2,
            "variants.topology": {"n_minus_1_outages": 1},
            "pv.penetration": 0.5,
            "pv.kwp": 20.0,
            "scenarios.n_scenarios_per_variant": 4,
        }
    )
    out = tmp_path / "out"
    generate(cfg, out, catalog=meshed_catalog(tmp_path), root=tmp_path)
    table = read_table(out / "variants" / "variants").to_pylist()
    records = {r["variant_id"]: json.loads(r["perturbation"]) for r in table}
    switched = [r["topology"] for vid, r in records.items() if vid.startswith("t/mesh")]
    assert len(switched) == 2
    for topology in switched:
        assert topology["closed"] == ["Line.tie"]
        assert len(set(topology["opened"]) & {"Line.s1", "Line.s2"}) == 1
        assert len(set(topology["opened"]) & SAFE_OUTAGES) == 1
    assert not any("topology" in r for vid, r in records.items() if vid.startswith("t/radial"))
    reader = DatasetReader(out)
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    scenarios = list(reader.scenarios(reader.meta["scenario_id"].to_pylist()))
    assert max(closed_loop(sc).max_dv_pu for sc in scenarios) <= 1e-6
    assert all(kron_solve(sc).max_dv_pu is not None for sc in scenarios)
    opf = read_table(out / "opf" / "opf_meta").to_pylist()
    assert len(opf) == len(scenarios) == 16
    assert all(r["opf_status"] in LABEL_STATUSES and r["verified"] for r in opf)
    assert {k: s.scenarios for k, s in physics(out, 0.94, 1.10).items()} == {
        "t/mesh": 8,
        "t/radial": 8,
    }
    for result in export_posseq(out, tmp_path / "x"):
        assert result.statuses == {"converged": result.scenarios}
