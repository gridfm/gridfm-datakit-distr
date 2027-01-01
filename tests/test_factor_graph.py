"""The factor-graph view (``views.factor_graph``, ``views.bus_graph``, ``views.torch_graph``):
the per-unit arrays of a stored scenario reproduce the reader's model, Kirchhoff's law holds on
them at the labels, and they go back exactly to the evaluation's inputs."""

from __future__ import annotations

import shutil
import subprocess
import sys
import types
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sp

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import OPFScenarioSpec, dispatch_error, make_splits
from gridfm_datakit_distr.evaluation.factor_graph import (
    denormalize_opf_dispatch,
    evaluate_opf,
    evaluate_pf,
)
from gridfm_datakit_distr.evaluation.splits import write_splits
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.electrical import GROUND, zip_power
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.opf.support import is_opf_label
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import fixed_point
from gridfm_datakit_distr.views import factor_graph as fg
from gridfm_datakit_distr.views.bus_graph import to_bus_graph
from gridfm_datakit_distr.views.factor_graph import (
    BOUNDED_PAIR,
    BRANCH_P,
    BRANCH_Q,
    CONDUCTOR_CLASSES,
    CONNECTIONS,
    DEVICE_KINDS,
    EDGE_FEATURES,
    Y_SOURCE,
    Y_STATE,
    FactorGraph,
    FactorGraphDataset,
    denormalize_v,
    kcl_residual,
    opf_objective,
    source_power_pu,
)
from tests.circuits import (
    DELTA_DELTA,
    DG_FEEDER,
    LATERAL,
    SPLIT_PHASE,
    VARIANT_FEEDER,
    write_circuit,
)
from tests.test_executor import REGULATED
from tests.test_zip_loads import DEVICES

# DELTA_DELTA without its own generator: the variants' units only
FLOATING_ZONE = {
    "master.dss": "\n".join(
        row
        for row in DELTA_DELTA["master.dss"].splitlines()
        if "Generator.pv_x" not in row and not row.startswith("~ vminpu")
    )
    + "\n"
}
# DELTA_DELTA's own generator renamed: a native generator whose name has the placed-PV prefix
NATIVE = {"master.dss": DELTA_DELTA["master.dss"].replace("Generator.pv_x", "Generator.pv_native")}
CIRCUITS = {
    "devices": DEVICES,  # every load connection: wye to ground, wye to neutral, delta, p2p
    "split": SPLIT_PHASE,  # split phase through a three-winding centre-tap transformer
    "feeder": VARIANT_FEEDER,  # four-wire, switch, grounding reactor, single-phase lateral
    "lateral": LATERAL,  # three-wire, wye to ground
    "floating": FLOATING_ZONE,  # a ground_by_convention zone behind a delta-delta transformer
    "reg": REGULATED,  # regulators: several network states per variant
    "dg": DG_FEEDER,
    "native": NATIVE,  # its own test: a generator without set-points breaks Kirchhoff's check
}
DER: dict[str, Any] = {
    "loads": {"zip": {}},
    "pv": {"penetration": 0.6},
    "wind": {"penetration": 0.3},
    "storage": {"share": 0.5},
    "dg": {},
}
PF_CONFIG: dict[str, Any] = {
    "dataset_name": "fg",
    "networks": {"include": [f"t/{n}" for n in CIRCUITS if n not in ("dg", "native")]},
    "variants": {"n_variants": 2},
    **DER,
    "scenarios": {
        "n_scenarios_per_variant": 4,
        "controls": {"tap_jitter_steps": 1},
        "source_unbalance": {"distribution": "uniform", "low": 0.0, "high": 0.02},
    },
    "settings": {"seed": 3, "chunk_size": 2, "num_processes": 1},
}
OPF_CONFIG: dict[str, Any] = {
    **PF_CONFIG,
    "networks": {"include": ["t/dg", "t/reg"]},
    "scenarios": {**PF_CONFIG["scenarios"], "n_scenarios_per_variant": 6},
    "opf": {"costs": {"preset": "sampled"}},
    "settings": {"seed": 11, "chunk_size": 2, "num_processes": 1},
}


NATIVE_CONFIG: dict[str, Any] = {
    **PF_CONFIG,
    "networks": {"include": ["t/native"]},
    "variants": {"n_variants": 1},
    "pv": {"penetration": 1.0},
    "scenarios": {"n_scenarios_per_variant": 1},
}


def catalog(root: Path) -> Catalog:
    for name, files in CIRCUITS.items():
        write_circuit(root / "src" / name, files)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    networks = {
        f"t/{n}": Network(id=f"t/{n}", source="src", master=f"{n}/master.dss") for n in CIRCUITS
    }
    return Catalog(sources={"src": source}, networks=networks)


def generated(root: Path, config: dict[str, Any]) -> Path:
    generate(
        GenerationConfig.model_validate(config), root / "out", catalog=catalog(root), root=root
    )
    return root / "out"


@pytest.fixture(scope="module")
def pf_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generated(tmp_path_factory.mktemp("fg_pf"), PF_CONFIG)


@pytest.fixture(scope="module")
def pf(pf_root: Path) -> FactorGraphDataset:
    return FactorGraphDataset(pf_root)


@pytest.fixture(scope="module")
def pf_graphs(pf: FactorGraphDataset) -> list[FactorGraph]:
    return list(pf)


@pytest.fixture(scope="module")
def opf_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("casadi")
    return generated(tmp_path_factory.mktemp("fg_opf"), OPF_CONFIG)


@pytest.fixture(scope="module")
def opf(opf_root: Path) -> FactorGraphDataset:
    return FactorGraphDataset(opf_root, task="opf")


def complex_v(v_pu: np.ndarray) -> np.ndarray:
    return v_pu[:, 0] + 1j * v_pu[:, 1]


def pairs(v: np.ndarray) -> np.ndarray:
    return np.stack([v.real, v.imag], axis=-1)


# ----------------------------------------------------------------------------- the arrays


def test_the_fixture_covers_every_case(pf_graphs: list[FactorGraph]) -> None:
    """The PF dataset holds every connection, device kind and topology the adapter maps."""
    connections, kinds, conductors = Counter(), Counter(), Counter()
    windings, convention, zips, unbalanced = set(), 0, 0, 0
    for g in pf_graphs:
        st = g.static
        connections.update(CONNECTIONS[c] for c in st.devices.connection)
        kinds.update(DEVICE_KINDS[k] for k in st.devices.kind)
        conductors.update(CONDUCTOR_CLASSES[c] for c in st.conductors.conductor)
        windings.update(
            st.pd_elements.n_terminals[
                st.pd_elements.element_class == fg.PD_ELEMENT_CLASSES.index("transformer")
            ].tolist()
        )
        convention += int(st.conductors.ground_by_convention.sum())
        zips += int((st.devices.zip_weights != fg.CONSTANT_POWER).any(axis=1).sum())
        unbalanced += g.source_u2 > 0
    assert set(connections) == set(CONNECTIONS)
    # the network's own generators, PV systems and storage units: tests/test_native_pv_storage.py
    assert set(kinds) == set(DEVICE_KINDS) - {"generator", "pvsystem", "storage"}
    assert set(conductors) == set(CONDUCTOR_CLASSES)
    assert {2, 3} <= windings
    assert convention
    assert zips
    assert unbalanced
    assert len({g.static.state_id for g in pf_graphs if g.static.network_id == "t/reg"}) > 2


def test_the_arrays_are_the_readers_model_per_unit(
    pf: FactorGraphDataset, pf_graphs: list[FactorGraph]
) -> None:
    """Nodes, devices, branches, Yprims, ``Y_state`` and the source, per unit, are the reader's
    (``D Y D / S_b``), and the per-unit Yprims go back to the stored ones."""
    for g in pf_graphs[::3]:
        st, sc = g.static, pf.scenario(g)
        model = pf.reader.state_model(sc)
        s_base = st.s_base_va
        assert s_base == pf.s_base_va(st.network_id) > 0
        assert np.array_equal(st.base_v, sc.variant.base_v)
        c = st.conductors
        assert [CONDUCTOR_CLASSES[k] for k in c.conductor] == [n.conductor for n in model.nodes]
        assert [c.bus_names[b] for b in c.bus_idx] == [n.bus for n in model.nodes]
        d = sp.diags(st.base_v)
        ref = d @ sc.y_state @ d / s_base
        assert abs(st.y_state_pu - ref).max() <= 1e-14 * abs(ref).max()
        # branches: unit_branches of each unit, the source's nodes
        dev = st.devices
        for k, idx in enumerate(dev.element_idx[:-1]):
            mine = list(zip(dev.branch_p[dev.branch_device == k],
                            dev.branch_q[dev.branch_device == k], strict=True))  # fmt: skip
            assert mine == unit_branches(model, model.elements[idx])
        assert DEVICE_KINDS[dev.kind[-1]] == "vsource"
        assert np.array_equal(dev.terminal_node[dev.terminal_device == dev.kind.size - 1],
                              sc.variant.source_nodes)  # fmt: skip
        b_s = st.base_v[st.source_nodes]
        assert np.allclose(st.y_s_pu * s_base / np.outer(b_s, b_s), sc.variant.y_s, rtol=1e-15)
        assert np.allclose(g.e_s_pu * b_s, sc.source_e, rtol=1e-14, atol=0)
        # every enabled PD element, its Yprim back in S
        pd = st.pd_elements
        assert pd.names == tuple(e.name for e in model.pd_elements())
        for k, e in enumerate(model.pd_elements()):
            at = np.flatnonzero(pd.position_element == k)
            assert np.array_equal(pd.position_node[at], e.local_nodes())
            entry = np.isin(pd.yprim_row, at)
            r, col = pd.yprim_row[entry] - at[0], pd.yprim_col[entry] - at[0]
            y = np.zeros((at.size, at.size), dtype=complex)
            b = pd.position_base_v[at]
            y[r, col] = pd.yprim_pu[entry] * s_base / (b[r] * b[col])
            assert e.yprim is not None
            assert np.allclose(y, e.yprim, rtol=1e-14, atol=0)


def test_placed_units_come_from_the_perturbation() -> None:
    perturbation = (
        '{"attempt": 0, "pv_kwp": {"Load.X": 3.0}, "wind_kw": {"Load.w": 2.0}, '
        '"storage_kw": {"Load.b": 1.0}, "dg_kw": {"Load.d": 5.0}, "line_length_scale": {}}'
    )
    assert fg.placed_units(perturbation) == {
        "generator.pv_x": "pv", "generator.wind_w": "wind", "generator.bess_b": "bess",
        "generator.dg_d": "dg",
    }  # fmt: skip
    assert fg.placed_units('{"attempt": 0}') == fg.placed_units(None) == {}


def test_a_native_generator_is_no_placed_unit(tmp_path_factory: pytest.TempPathFactory) -> None:
    """A generator of the network's own files is ``generator`` though its name has the placed-PV
    prefix (``Generator.pv_native``); the variant's PV units, from its perturbation, are ``pv``.
    It is read at its stored set-point, so the scenario satisfies the KCL check."""
    out = generated(tmp_path_factory.mktemp("fg_native"), NATIVE_CONFIG)
    g = FactorGraphDataset(out)[0]
    dev = g.static.devices
    kinds = {name.lower(): DEVICE_KINDS[k] for name, k in zip(dev.names, dev.kind, strict=True)}
    assert kinds["generator.pv_native"] == "generator"
    row = read_table(out / "variants" / "variants", columns=["perturbation"]).to_pylist()[0]
    placed = fg.placed_units(row["perturbation"])
    assert "pv" in placed.values()
    unit_kinds = {kind for kind, _, _ in fg.PLACED}
    assert {name: kind for name, kind in kinds.items() if kind in unit_kinds} == placed
    der = read_table(out / "scenarios" / "der").to_pylist()
    own = next(r for r in der if r["der_type"] == "generator")
    i = dev.names.index("Generator.pv_native")
    assert dev.element_idx[i] == own["element_idx"]
    s_base = g.static.s_base_va
    assert -s_base * complex(g.p0_pu[i], g.q0_pu[i]) == pytest.approx(
        complex(own["p_w"], own["q_var"]), rel=1e-6
    )
    assert own["p_w"] > 0
    assert kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu).backward() <= 1e-6


def test_a_ground_position_takes_its_terminals_base(pf_graphs: list[FactorGraph]) -> None:
    """A Yprim position on ground has the base of its terminal's first position on a node (the
    element's first if the whole terminal is on ground): a delta-delta transformer's 0.48 kV
    winding keeps its 0.48 kV base on its ground position."""
    other_winding = 0
    for g in pf_graphs[::2]:
        pd, base = g.static.pd_elements, g.static.base_v
        for p in np.flatnonzero(pd.position_node == GROUND):
            mine = (pd.position_element == pd.position_element[p]) & (pd.position_node != GROUND)
            terminal = np.flatnonzero(mine & (pd.position_terminal == pd.position_terminal[p]))
            first = np.flatnonzero(mine)[0]
            expected = base[pd.position_node[terminal[0] if terminal.size else first]]
            assert pd.position_base_v[p] == expected
            other_winding += bool(expected != base[pd.position_node[first]])
    assert other_winding


def test_scenarios_sharing_a_state_share_its_arrays(
    pf: FactorGraphDataset, pf_graphs: list[FactorGraph]
) -> None:
    """One ``FactorGraphStatic`` per ``(variant_id, state_id)``, devices shared by the states of
    a variant, built once while cached; the states of a regulated variant differ in their
    transformers' Yprims. The conductors' ``v_limit_mask`` is per state (a switched grounded
    capacitor can toggle a zone's ground reference), the other conductor fields are shared."""
    by_key: dict[tuple[str, str], list[FactorGraph]] = {}
    for g in pf_graphs:
        by_key.setdefault((g.static.variant_id, g.static.state_id), []).append(g)
    assert any(len(v) > 1 for v in by_key.values())
    for (variant, state), graphs in by_key.items():
        assert all(g.static is graphs[0].static for g in graphs)
        assert pf.static(variant, state) is graphs[0].static
    reg = [v[0].static for (variant, _), v in by_key.items() if variant == "t/reg/v0000"]
    assert len(reg) > 1
    # devices are state-independent: shared across the variant's states
    assert all(s.devices is reg[0].devices for s in reg)
    # conductors: the state-independent fields match, v_limit_mask may differ per state
    for s in reg:
        c0, c = reg[0].conductors, s.conductors
        assert np.array_equal(c0.bus_idx, c.bus_idx)
        assert np.array_equal(c0.conductor, c.conductor)
        assert np.array_equal(c0.kv_base_ln, c.kv_base_ln)
        assert np.array_equal(c0.is_source, c.is_source)
        assert np.array_equal(c0.is_grounded, c.is_grounded)
        assert np.array_equal(c0.ground_by_convention, c.ground_by_convention)
    assert any(abs(s.y_state_pu - reg[0].y_state_pu).max() > 0 for s in reg[1:])
    again = pf.load([g.scenario_id for g in by_key[next(iter(by_key))]])
    assert again[0].static is by_key[next(iter(by_key))][0].static


def test_a_batch_reads_as_its_scenarios_one_by_one(
    pf: FactorGraphDataset, pf_graphs: list[FactorGraph]
) -> None:
    ids = [g.scenario_id for g in pf_graphs]
    assert ids == sorted(ids) == pf.scenario_ids.tolist()
    for i in (0, 5, len(pf) - 1):
        one = pf[i]
        assert one.scenario_id == ids[i]
        for name in ("p0_pu", "q0_pu", "v_pf_pu", "e_s_pu"):
            assert np.array_equal(getattr(one, name), getattr(pf_graphs[i], name))
    shuffled = pf.load(ids[::-1][:7])
    assert [g.scenario_id for g in shuffled] == ids[::-1][:7]
    with pytest.raises(ValueError, match="not scenarios"):
        pf.load([max(ids) + 1])


# ------------------------------------------------------------------- per unit and back


def test_the_voltages_go_back_to_the_label_exactly(
    pf: FactorGraphDataset, pf_graphs: list[FactorGraph]
) -> None:
    """``denormalize_v`` returns the stored voltages (to float64 round-off: v / V_b · V_b) and
    ``evaluate_pf_scenario`` measures no error on them, the same violations as the label's."""
    worst = 0.0
    for g in pf_graphs:
        sc = pf.scenario(g)
        assert sc.v is not None
        worst = max(
            worst, float(np.max(np.abs(denormalize_v(g, g.v_pf_pu) - sc.v) / g.static.base_v))
        )
    assert worst <= 1e-15  # measured 2.5e-16
    for g in pf_graphs[::4]:
        e = evaluate_pf(pf, g, g.v_pf_pu)
        assert e.all_v_complex.max(initial=0.0) <= 1e-15
        assert e.all_vm.max(initial=0.0) <= 1e-15
        assert e.predicted == e.actual
        off = evaluate_pf(pf, g, g.v_pf_pu * 1.01)  # a falsifier: 1 % off is seen as such
        assert off.all_vm.max() > 5e-3
    with pytest.raises(ValueError, match="voltages"):
        denormalize_v(pf_graphs[0], pf_graphs[0].v_pf_pu[1:])


def test_kirchhoff_holds_on_the_labels_per_unit(
    pf: FactorGraphDataset, pf_graphs: list[FactorGraph]
) -> None:
    """On every label (wye to ground and to neutral, delta, p2p, split phase, ZIP loads, an
    unbalanced source) the per-unit current balance is met to the precision of the float32
    set-points, source nodes included; at the reader's fixed point to round-off; 1 % off the
    label, not at all."""
    worst: dict[str, float] = {}
    for g in pf_graphs:
        k = kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu)
        net = g.static.network_id
        worst[net] = max(worst.get(net, 0.0), k.backward())
    assert max(worst.values()) <= 1e-6, worst  # measured 2.4e-8 (float32 set-points)
    for g in pf_graphs[::5]:
        v, _ = fixed_point(pf.scenario(g))
        solved = pairs(v / g.static.base_v)
        assert kcl_residual(g, solved, g.p0_pu, g.q0_pu).backward() <= 1e-12  # measured 8e-15
        assert kcl_residual(g, g.v_pf_pu * 1.01, g.p0_pu, g.q0_pu).backward() > 1e-4


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_kirchhoff_does_not_hide_nonfinite_values(pf_graphs: list[FactorGraph], bad: float) -> None:
    g = pf_graphs[0]
    for column in range(3):
        inputs = [a.copy() for a in (g.v_pf_pu, g.p0_pu, g.q0_pu)]
        inputs[column].flat[0] = bad
        with np.errstate(all="ignore"), pytest.raises(ValueError, match="finite"):
            kcl_residual(g, *inputs).backward()
    # Even a residual below the gross-current cutoff must be finite.
    with pytest.raises(ValueError, match="finite"):
        fg.KCLResidual(np.array([0j, bad]), np.array([1.0, 1e-15])).backward()


def test_kirchhoff_on_idle_nodes() -> None:
    idle = fg.KCLResidual(np.zeros(2, dtype=complex), np.zeros(2))
    assert idle.backward() == 0.0
    with pytest.raises(ValueError, match="floor"):
        idle.backward(floor=np.nan)


def test_kirchhoff_from_the_edges_alone(pf_graphs: list[FactorGraph]) -> None:
    """The node features and edge lists (no index outside an ``edge_index``, ground a flag) carry
    everything ``kcl_residual`` reads: the current balance rebuilt from them alone agrees."""
    for g in pf_graphs[::3]:
        x, e = fg.node_features(g), fg.edges(g)
        v = complex_v(g.v_pf_pu)
        col = {name: k for k, name in enumerate(fg.DEVICE_FEATURES)}
        dev = x["device"]
        (yi, ya), (si, sa) = e[Y_STATE], e[Y_SOURCE]
        r = np.zeros(v.size, dtype=complex)
        np.add.at(r, yi[0], (ya[:, 0] + 1j * ya[:, 1]) * v[yi[1]])
        cond = {name: k for k, name in enumerate(fg.CONDUCTOR_FEATURES)}
        e_s = x["conductor"][:, cond["e_s_re"]] + 1j * x["conductor"][:, cond["e_s_im"]]
        np.add.at(r, si[0], (sa[:, 0] + 1j * sa[:, 1]) * (v[si[1]] - e_s[si[1]]))
        (pi, _), (qi, qa) = e[BRANCH_P], e[BRANCH_Q]
        assert np.array_equal(pi[1], qi[1])
        d = pi[1]
        dv = v[pi[0]] - np.where(qa[:, 0] == 1, 0.0, v[qi[0]])
        s0 = (dev[d, col["p0_pu"]] + 1j * dev[d, col["q0_pu"]]) / dev[d, col["n_branches"]]
        w = dev[d][:, [col[c] for c in ("z_p", "i_p", "p_p", "z_q", "i_q", "p_q")]]
        s = zip_power(s0, np.abs(dv) / dev[d, col["v_rated_pu"]], w)
        i = np.where(s == 0, 0.0, np.conj(s / np.where(s == 0, 1.0, dv)))
        np.add.at(r, pi[0], i)
        np.subtract.at(r, qi[0][qa[:, 0] == 0], i[qa[:, 0] == 0])
        assert np.allclose(r, kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu).r_pu, atol=1e-12)


def test_features_and_edges_have_their_declared_shapes(pf_graphs: list[FactorGraph]) -> None:
    sizes = {"conductor": 0, "pd_element": 0, "device": 0}
    columns = {"conductor": fg.CONDUCTOR_FEATURES, "pd_element": fg.PD_ELEMENT_FEATURES,
               "device": fg.DEVICE_FEATURES}  # fmt: skip
    for g in pf_graphs[::7]:
        x = fg.node_features(g)
        for kind, m in x.items():
            assert m.shape[1] == len(columns[kind])
            assert np.isfinite(m).all()
            sizes[kind] = m.shape[0]
        for key, (index, attr) in fg.edges(g).items():
            src, _, dst = key
            assert index.shape == (2, attr.shape[0])
            assert attr.shape[1] == len(EDGE_FEATURES[key])
            assert index.dtype == np.int64
            assert (index >= 0).all()
            assert (index[0] < sizes[src]).all()
            assert (index[1] < sizes[dst]).all()
        pair = fg.edges(g)[BOUNDED_PAIR]
        ground = pair[1][:, 0] == 1
        assert np.array_equal(pair[0][0][ground], pair[0][1][ground])
        st = g.static
        lo = st.pair_vmin_pu * st.base_v[st.bounded_pairs[:, 0]]
        assert np.all(lo > 0)
        assert np.all(st.pair_vmax_pu > st.pair_vmin_pu)
        y_source = fg.edges(g)[Y_SOURCE][1]
        assert y_source.shape[0] == np.count_nonzero(st.y_s_pu)
        assert (y_source != 0).any(axis=1).all()
    y_s = g.static.y_s_pu.copy()
    y_s[0, 1] = 0.0  # an exact zero of Y_s is no edge
    h = replace(g, static=replace(g.static, y_s_pu=y_s))
    assert fg.edges(h)[Y_SOURCE][1].shape[0] == np.count_nonzero(y_s) == y_s.size - 1


def test_ground_by_convention_nodes_have_no_bounds_to_ground(pf_graphs: list[FactorGraph]) -> None:
    """Behind a delta-delta transformer the voltage to ground is a convention: no ``vmin_pu``,
    ``vmax_pu`` there (``v_limit_mask`` off); its phases are bounded pairwise instead."""
    st = next(g.static for g in pf_graphs if g.static.network_id == "t/floating")
    c = st.conductors
    zone = c.ground_by_convention
    assert zone.any()
    assert not c.v_limit_mask[zone].any()
    assert not c.vmin_pu[zone].any()
    assert not c.vmax_pu[zone].any()
    phase = c.conductor != CONDUCTOR_CLASSES.index("n")
    assert np.array_equal(c.v_limit_mask, phase & ~zone)
    assert (c.vmin_pu[c.v_limit_mask] > 0).all()
    pairs_in_zone = st.bounded_pairs[zone[st.bounded_pairs[:, 0]]]
    assert pairs_in_zone.size
    assert (pairs_in_zone[:, 1] != GROUND).all()
    assert zone[pairs_in_zone[:, 1]].all()


# ------------------------------------------------------------------------------ selection


def test_splits_select_the_scenarios(pf_root: Path, tmp_path: Path) -> None:
    """``split`` and ``splits`` (a table, a written file, ``make_splits`` by default) select the
    labelled scenarios of each split, disjoint and together all; a scenario without a label of
    the task is refused."""
    everything = FactorGraphDataset(pf_root)
    table = make_splits(pf_root, "held_out_variants", task="pf")
    path = write_splits(table, tmp_path / "splits.parquet")
    chosen = {}
    for split in ("train", "val", "test"):
        chosen[split] = set(FactorGraphDataset(pf_root, split=split, splits=path).scenario_ids)
        from_table = FactorGraphDataset(pf_root, split=split, splits=table).scenario_ids
        assert set(from_table) == chosen[split]
        rows = table.filter(pc.equal(table["split"], split))
        assert chosen[split] == set(rows.column("scenario_id").to_pylist())
    assert set.union(*chosen.values()) == set(everything.scenario_ids)
    assert sum(map(len, chosen.values())) == len(everything)
    default = make_splits(pf_root, task="pf")
    train = default.filter(pc.equal(default["split"], "train")).column("scenario_id")
    assert set(FactorGraphDataset(pf_root, split="train").scenario_ids) == set(train.to_pylist())
    meta = read_table(pf_root / "scenarios" / "scenario_meta", columns=["scenario_id", "pf_status"])
    failed = [s for s, st in zip(*meta.to_pydict().values(), strict=True) if st != "converged"]
    if failed:
        with pytest.raises(ValueError, match="without a pf label"):
            FactorGraphDataset(pf_root, scenario_ids=failed[:1])
    first = [int(everything.scenario_ids[0])]
    with pytest.raises(ValueError, match="not both"):
        FactorGraphDataset(pf_root, scenario_ids=first, split="train")
    with pytest.raises(ValueError, match="not both"):
        FactorGraphDataset(pf_root, scenario_ids=first, splits=table)
    with pytest.raises(ValueError, match="split must be one of"):
        FactorGraphDataset(pf_root, split="dev")
    with pytest.raises(ValueError, match="no OPF labels"):
        FactorGraphDataset(pf_root, task="opf")
    with pytest.raises(ValueError, match="task must be"):
        FactorGraphDataset(pf_root, task="se")  # type: ignore[arg-type]


def test_the_labelled_scenarios_of_each_task(pf_root: Path, opf_root: Path) -> None:
    """``DatasetReader.labelled_ids``, which the factor graph and the evaluation share: the
    converged power flows, the verified OPF labels, in stored order; ``ValueError`` without OPF
    tables."""
    for root in (pf_root, opf_root):
        reader = DatasetReader(root)
        converged = [r["scenario_id"] for r in reader.meta.to_pylist()
                     if r["pf_status"] == "converged"]  # fmt: skip
        assert reader.labelled_ids("pf").tolist() == converged
    opf = read_table(opf_root / "opf" / "opf_meta").to_pylist()
    labels = [r["scenario_id"] for r in opf if is_opf_label(r["opf_status"], r["verified"])]
    assert labels
    assert DatasetReader(opf_root).labelled_ids("opf").tolist() == labels
    with pytest.raises(ValueError, match="no OPF labels"):
        DatasetReader(pf_root).labelled_ids("opf")


def test_a_split_table_is_checked_whole(pf_root: Path, tmp_path: Path) -> None:
    """A test scenario also in train, a row whose key is not that of its ``scenario_id`` and an
    unknown split name are refused whatever the split asked for, in a table as in a file; fewer
    rows are not."""
    table = make_splits(pf_root, task="pf")
    i = table["split"].to_pylist().index("test")
    row = table.slice(i, 1)

    def changed(column: str, value: object) -> pa.Table:
        field = table.schema.field(column)
        other = row.set_column(
            table.schema.get_field_index(column), field, pa.array([value], field.type)
        )
        return pa.concat_tables([table.slice(0, i), other, table.slice(i + 1)])

    again = "[Mm]ake the splits again"
    cases = [
        ("more than one split", pa.concat_tables([changed("split", "train"), row])),
        ("unknown split names", changed("split", "dev")),
        (again, changed("network_id", "t/none")),
        (again, changed("variant_idx", 99)),  # keys no other row has
        (again, changed("s", 99)),
    ]
    for match, wrong in cases:
        pq.write_table(wrong, tmp_path / "wrong.parquet")
        for splits in (wrong, tmp_path / "wrong.parquet"):
            for split in (None, "train", "val", "test"):
                with pytest.raises(ValueError, match=match):
                    FactorGraphDataset(pf_root, splits=splits, split=split)
    assert (
        FactorGraphDataset(pf_root, splits=row).scenario_ids.tolist()
        == row["scenario_id"].to_pylist()
    )


def test_loading_a_scenario_without_a_power_flow_says_so(
    monkeypatch: pytest.MonkeyPatch, pf_root: Path
) -> None:
    """``load`` of a scenario whose power flow did not converge names its ``pf_status`` (the
    selection never holds one; ``load`` takes any id)."""
    ds = FactorGraphDataset(pf_root)
    sid = int(ds.scenario_ids[1])
    meta = ds.reader.meta
    status = pc.if_else(pc.equal(meta["scenario_id"], sid), "diverged", meta["pf_status"])
    failed = meta.set_column(meta.schema.get_field_index("pf_status"), "pf_status", status)
    monkeypatch.setattr(ds.reader, "meta", failed)
    with pytest.raises(ValueError, match=rf"pf_status\): \[\({sid}, 'diverged'\)\]"):
        ds.load([int(ds.scenario_ids[0]), sid])
    assert ds.load([int(ds.scenario_ids[0])])[0].scenario_id == ds.scenario_ids[0]


def test_a_power_base_override_scales_every_array(
    pf_root: Path, pf_graphs: list[FactorGraph]
) -> None:
    """``s_base_va`` changes the per-unit values, not the physics: powers and admittances scale
    with it, voltages and the current balance do not."""
    g = pf_graphs[0]
    h = FactorGraphDataset(pf_root, s_base_va=1e3, scenario_ids=[g.scenario_id])[0]
    ratio = g.static.s_base_va / 1e3
    assert np.allclose(h.p0_pu, g.p0_pu * ratio, rtol=1e-14)
    assert (
        abs(h.static.y_state_pu - g.static.y_state_pu * ratio).max()
        <= 1e-12 * abs(h.static.y_state_pu).max()
    )
    assert np.array_equal(h.v_pf_pu, g.v_pf_pu)
    assert kcl_residual(h, h.v_pf_pu, h.p0_pu, h.q0_pu).backward() <= 1e-6


# ------------------------------------------------------------------------------ bus graph


def test_the_bus_graph_reindexes_four_wire_networks(pf_graphs: list[FactorGraph]) -> None:
    """On a, b, c, n networks the bus graph is a reindexing: gather and scatter are inverse and
    ``Y_state`` is the sum of its blocks; split phase and a three-bus element are refused."""
    seen = set()
    for g in pf_graphs:
        st = g.static
        if st.network_id == "t/split":
            with pytest.raises(ValueError, match="split-phase"):
                to_bus_graph(st)
            continue
        bus = to_bus_graph(st)
        seen.add(st.network_id)
        n_bus = len(st.conductors.bus_names)
        assert bus.node.shape == (n_bus, 4)
        v = bus.gather(g.v_pf_pu)
        assert v.shape == (n_bus, 4, 2)
        assert np.array_equal(bus.scatter(v), g.v_pf_pu)
        assert not v[~bus.mask].any()
        with pytest.raises(ValueError, match="gather: expected"):
            bus.gather(g.v_pf_pu[1:])
        with pytest.raises(ValueError, match="scatter: expected"):
            bus.scatter(v[1:])
        with pytest.raises(ValueError, match="scatter: expected"):
            bus.scatter(g.v_pf_pu)
        y = np.zeros((st.n_nodes, st.n_nodes), dtype=complex)
        m = bus.mask
        for b in range(n_bus):
            idx = bus.node[b][m[b]]
            y[np.ix_(idx, idx)] += bus.y_self_pu[b][np.ix_(m[b], m[b])]
        for e, (i, j) in enumerate(bus.edge_index.T):
            y[np.ix_(bus.node[i][m[i]], bus.node[j][m[j]])] += bus.y_edge_pu[e][np.ix_(m[i], m[j])]
        assert np.array_equal(y, st.y_state_pu.toarray())
        assert bus.device_bus.size == st.devices.kind.size
    assert {"t/devices", "t/feeder", "t/reg", "t/floating"} <= seen
    st = next(g.static for g in pf_graphs if g.static.network_id == "t/feeder")
    pd = st.pd_elements
    line = int(np.flatnonzero(pd.n_terminals == 2)[0])
    at = np.flatnonzero(pd.position_element == line)
    other = np.flatnonzero(
        ~np.isin(st.conductors.bus_idx, st.conductors.bus_idx[pd.position_node[at]])
    )[0]
    node = pd.position_node.copy()
    node[at[-1]] = other  # its last position on a third bus
    with pytest.raises(ValueError, match="more than two buses"):
        to_bus_graph(replace(st, pd_elements=replace(pd, position_node=node)))


# ------------------------------------------------------------------------------------- OPF


def test_the_opf_labels_go_back_feasible(opf: FactorGraphDataset) -> None:
    """The per-unit dispatch of each label, back through ``denormalize_opf_dispatch``, is the
    label of ``OPFScenarioSpec.from_dataset`` (PV, wind, storage and DG in its order) and evaluates
    feasible at the label's objective; Kirchhoff holds at the OPF's voltages with the dispatch;
    costs scaled by ``S_b`` and ``S_b²`` give the stored objective."""
    graphs = list(opf)
    assert len({(g.static.network_id, g.static.state_id) for g in graphs}) >= 4
    assert len({g.static.state_id for g in graphs if g.static.network_id == "t/reg"}) >= 2
    kinds = Counter()
    for g in graphs:
        o = g.opf
        assert o is not None
        dev = g.static.devices
        kinds.update(DEVICE_KINDS[k] for k in dev.kind[o.unit_device])
        spec = OPFScenarioSpec.from_dataset(opf.reader, [g.scenario_id])[g.scenario_id]
        names = [dev.names[d] for d in o.unit_device]
        assert tuple(names) == spec.names
        d = denormalize_opf_dispatch(g, o.p_pu, o.q_pu)
        err = dispatch_error(d, spec.label_dispatch)
        assert max(err.p_max_w, err.q_max_var) <= 1e-9  # float64 round-off of float32 values
        for kind in ("pv", "wind", "bess", "dg"):
            for name in (f"{kind}_p_w", f"{kind}_q_var"):
                label = getattr(spec.label_dispatch, name)
                assert np.allclose(getattr(d, name), label, rtol=1e-15, atol=0)
        e = evaluate_opf(opf, g, o.p_pu, o.q_pu)
        assert e.feasible, e
        assert abs(e.objective_gap_rel) <= 1e-5  # measured 3e-7
        k = kcl_residual(g, o.v_pu, *g.opf_device_power())
        assert k.backward() <= 1e-6  # measured 2.2e-8
        stored = o.source_c1_pu * o.source_p_pu + o.source_c2_pu * o.source_p_pu**2
        stored += float(o.c1_pu @ o.p_pu + o.c2_pu @ o.p_pu**2)
        assert stored == pytest.approx(o.objective, rel=1e-6)  # measured 1.5e-7
        # the source's power from the voltages: within the float32 rounding of source_v_pu
        assert abs(source_power_pu(g, o.v_pu) - o.source_p_pu) <= 1e-4 * max(
            abs(o.source_p_pu), 1.0
        )
        assert opf_objective(g, o.v_pu, o.p_pu, o.q_pu) == pytest.approx(o.objective, rel=1e-3)
        bess = dev.kind[o.unit_device] == DEVICE_KINDS.index("bess")
        assert np.all(o.p_pu[~bess] >= -1e-9)
        assert np.all(o.p_pu[~bess] <= o.p_avail_pu[~bess] + 1e-9)
        assert np.array_equal(o.p_pu[bess], o.p_avail_pu[bess])  # at its set-point
        assert np.all(np.abs(o.q_pu) <= o.q_max_pu * (1 + 1e-6) + 1e-9)
    assert set(kinds) == {"pv", "wind", "bess", "dg"}
    g = graphs[0]
    beyond = g.opf.p_avail_pu * 1.5 + 0.5  # type: ignore[union-attr]
    assert not evaluate_opf(opf, g, beyond, g.opf.q_pu).feasible  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="controls"):
        denormalize_opf_dispatch(g, beyond[1:], g.opf.q_pu)  # type: ignore[union-attr]


def test_an_opf_dataset_reads_for_either_task(opf_root: Path, opf: FactorGraphDataset) -> None:
    """``task="pf"`` reads every converged scenario without OPF targets; ``task="opf"`` only the
    labelled ones, with the PF label too."""
    pf = FactorGraphDataset(opf_root, task="pf")
    assert set(opf.scenario_ids) < set(pf.scenario_ids)
    g = pf.load([int(opf.scenario_ids[0])])[0]
    assert g.opf is None
    with pytest.raises(ValueError, match="no OPF targets"):
        g.opf_device_power()
    assert np.array_equal(g.v_pf_pu, opf[0].v_pf_pu)
    splits = make_splits(opf_root, task="opf", allow_empty=True)  # a few labels
    test = FactorGraphDataset(opf_root, task="opf", split="test", splits=splits)
    rows = splits.filter(pc.equal(splits["split"], "test"))
    assert set(test.scenario_ids) == set(rows.column("scenario_id").to_pylist())


def with_opf_meta(root: Path, out: Path, edit: Any) -> Path:
    """A copy of the dataset ``root`` whose ``opf/opf_meta`` rows ``edit`` changed in place (by
    scenario id, each part rewritten where it was); every other table, ``opf_der`` and
    ``opf_node_results`` included, as is."""
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    from gridfm_datakit_distr.io import schema

    shutil.copytree(root, out)
    for part in sorted((out / "opf" / "opf_meta").glob("part-*.parquet")):
        rows = {r["scenario_id"]: r for r in pq.read_table(part).to_pylist()}
        edit(rows)
        pq.write_table(pa.Table.from_pylist(list(rows.values()), schema=schema.OPF_META), part)
    return out


def test_only_verified_labels_are_read(opf_root: Path, tmp_path: Path) -> None:
    """A labelled status whose dispatch is not verified is no label to any reader, even with its
    dispatch still stored (as datasets of earlier versions stored it): the splits, the factor
    graphs, the OPF specs, the evaluation, the reader and the statistics leave it out.
    ``controls_hold`` reaches the targets, the specs and the metrics, and
    ``require_controls_hold`` leaves out only the labels whose controls would move."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from gridfm_datakit_distr.evaluation import evaluate_predictions
    from gridfm_datakit_distr.io.reader import DatasetReader
    from gridfm_datakit_distr.opf.support import is_opf_label
    from gridfm_datakit_distr.stats.compute import ACTIVE_COUNTS, summary

    meta = read_table(opf_root / "scenarios" / "scenario_meta").to_pylist()
    network = {r["scenario_id"]: r["network_id"] for r in meta}
    opf = {r["scenario_id"]: r for r in read_table(opf_root / "opf" / "opf_meta").to_pylist()}
    labels = sorted(sid for sid, r in opf.items() if is_opf_label(r["opf_status"], r["verified"]))
    # the label the statistics would count most: its curtailment and active limits stay stored
    unverified = max(labels, key=lambda sid: abs(opf[sid]["curtailment_w"]))
    assert abs(opf[unverified]["curtailment_w"]) > 1.0
    reg = [sid for sid in labels if network[sid] == "t/reg" and sid != unverified]
    free = [sid for sid in labels if network[sid] == "t/dg" and sid != unverified]  # no controls
    assert len(reg) >= 2
    assert free
    moved = reg[0]
    hold = dict.fromkeys(reg, True) | {moved: False} | dict.fromkeys(free)

    def edit(rows: dict[int, dict[str, Any]]) -> None:
        if unverified in rows:  # its curtailment, n_*_active and dispatch kept
            rows[unverified] |= {"verified": False, "verify_reason": "forced"}
        for sid, value in hold.items():
            if sid in rows:
                rows[sid]["controls_hold"] = value

    root = with_opf_meta(opf_root, tmp_path / "copy", edit)
    kept = sorted(set(labels) - {unverified})
    held = sorted(set(kept) - {moved})
    # splits
    labelled = make_splits(root, task="opf", allow_empty=True)  # a few labels
    assert set(labelled.column("scenario_id").to_pylist()) == set(kept)
    chosen = make_splits(root, task="opf", require_controls_hold=True, allow_empty=True)
    assert set(chosen.column("scenario_id").to_pylist()) == set(held)
    # factor graphs
    graphs = FactorGraphDataset(root, task="opf")
    assert graphs.scenario_ids.tolist() == kept
    with pytest.raises(ValueError, match="without a opf label"):
        FactorGraphDataset(root, task="opf", scenario_ids=[unverified])
    assert (
        FactorGraphDataset(root, task="opf", require_controls_hold=True).scenario_ids.tolist()
        == held
    )
    by_split = FactorGraphDataset(root, task="opf", splits=chosen, require_controls_hold=True)
    assert by_split.scenario_ids.tolist() == held
    with pytest.raises(ValueError, match="require_controls_hold"):
        FactorGraphDataset(root, require_controls_hold=True)
    other = next(sid for sid in held if network[sid] == "t/reg")
    for g in graphs.load([moved, other, free[0]]):
        assert g.opf is not None
        assert g.opf.controls_hold is hold[g.scenario_id]
    # specs, reader
    reader = DatasetReader(root)
    with pytest.raises(ValueError, match="no OPF label"):
        OPFScenarioSpec.from_dataset(reader, [unverified])
    specs = OPFScenarioSpec.from_dataset(reader, [moved, other, free[0]])
    assert {sid: spec.controls_hold for sid, spec in specs.items()} == {
        sid: hold[sid] for sid in specs
    }
    stored, label = reader.opf_scenarios([unverified, other])
    assert reader.rows("opf/opf_der", [unverified]).num_rows > 0  # stored, not read
    assert (stored.verified, stored.der_p_w.size, stored.v) == (False, 0, None)
    assert label.der_p_w.size > 0
    assert label.v is not None
    # evaluation of the stored dispatches as predictions
    predictions = tmp_path / "predictions.parquet"
    pq.write_table(read_table(root / "opf" / "opf_der"), predictions)
    with pytest.raises(ValueError, match=f"no opf label for scenarios \\[{unverified}\\]"):
        evaluate_predictions(root, predictions, "opf")
    rows = read_table(root / "opf" / "opf_der")
    pq.write_table(rows.filter(pc.is_in(rows["scenario_id"], pa.array(held))), predictions)
    metrics = evaluate_predictions(root, predictions, "opf").metrics
    assert metrics.n_scenarios == len(held)
    assert (metrics.controls_hold_true, metrics.controls_hold_false) == (len(reg) - 1, 0)
    pq.write_table(rows.filter(pc.is_in(rows["scenario_id"], pa.array(kept))), predictions)
    metrics = evaluate_predictions(root, predictions, "opf").metrics
    assert (metrics.controls_hold_true, metrics.controls_hold_false) == (len(reg) - 1, 1)
    # statistics: the labels' curtailment and active limits alone
    found = summary(root).opf
    mine = network[unverified]
    counted = [opf[sid] for sid in labels if network[sid] == mine and sid != unverified]
    total = sum(r["curtailment_w"] for r in counted)
    assert found[mine].curtailment_total_w == pytest.approx(total, abs=1e-2)
    assert found[mine].active_constraints == {
        k: sum(r[c] > 0 for r in counted) for k, c in ACTIVE_COUNTS.items()
    }
    assert found[mine].verified_false == 1
    o = found["t/reg"]
    assert (o.controls_hold_true, o.controls_hold_false) == (len(reg) - 1, 1)


# ---------------------------------------------------------------------- PyTorch Geometric


class FakeHeteroData:
    """A dict of stores, as ``HeteroData`` indexes them (node type or edge-type triple)."""

    def __init__(self) -> None:
        self.stores: dict[Any, SimpleNamespace] = {}

    def __getitem__(self, key: Any) -> SimpleNamespace:
        return self.stores.setdefault(key, SimpleNamespace())


def fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = types.ModuleType("torch")
    torch.long, torch.float32, torch.float64 = np.int64, np.float32, np.float64  # type: ignore[attr-defined]
    torch.as_tensor = lambda x, dtype=None: np.array(x, dtype=dtype)  # type: ignore[attr-defined]
    pyg, data = types.ModuleType("torch_geometric"), types.ModuleType("torch_geometric.data")
    data.HeteroData = FakeHeteroData  # type: ignore[attr-defined]
    for name, module in (("torch", torch), ("torch_geometric", pyg),
                         ("torch_geometric.data", data)):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, module)


def test_the_hetero_data_holds_the_arrays(
    monkeypatch: pytest.MonkeyPatch, pf_graphs: list[FactorGraph], opf: FactorGraphDataset
) -> None:
    """With stand-ins for torch and PyG: every node type, edge type and label, as typed arrays,
    the OPF's per-control values scattered to their devices."""
    from gridfm_datakit_distr.views.torch_graph import TorchFactorGraphDataset, to_hetero_data

    fake_torch(monkeypatch)
    g = opf[0]
    data = to_hetero_data(g)
    x, e = fg.node_features(g), fg.edges(g)
    for kind, m in x.items():
        assert data[kind].x.dtype == np.float32
        assert np.array_equal(data[kind].x, m.astype(np.float32))
        assert data[kind].num_nodes == m.shape[0]
    for key, (index, attr) in e.items():
        assert data[key].edge_index.dtype == np.int64
        assert np.array_equal(data[key].edge_index, index)
        assert data[key].edge_attr.shape == attr.shape
    assert np.array_equal(data["conductor"].y, g.v_pf_pu.astype(np.float32))
    assert data["conductor"].v_label_mask.dtype == bool
    o = g.opf
    assert o is not None
    dev = data["device"]
    assert np.array_equal(np.flatnonzero(dev.opf_mask), np.sort(o.unit_device))
    assert np.array_equal(dev.p_opf_pu[o.unit_device], o.p_pu.astype(np.float32))
    assert not dev.p_opf_pu[~dev.opf_mask].any()
    assert data.objective.tolist() == [np.float32(o.objective)]
    assert data.scenario_id.tolist() == [g.scenario_id]
    exact = to_hetero_data(g, dtype="float64")
    assert np.array_equal(exact["conductor"].y, g.v_pf_pu)
    pf_data = to_hetero_data(pf_graphs[0])
    assert not hasattr(pf_data["device"], "opf_mask")
    wrapped = TorchFactorGraphDataset(opf, transform=lambda d: (d, "seen"))
    assert len(wrapped) == len(opf)
    assert wrapped[1][1] == "seen"
    assert wrapped[1][0].scenario_id.tolist() == [int(opf.scenario_ids[1])]


def same_hetero_data(a: FakeHeteroData, b: FakeHeteroData) -> None:
    assert a.stores.keys() == b.stores.keys()
    for key in a.stores:
        assert vars(a.stores[key]).keys() == vars(b.stores[key]).keys()
        for name, value in vars(a.stores[key]).items():
            assert np.array_equal(value, getattr(b.stores[key], name)), (key, name)
    assert vars(a).keys() == vars(b).keys()
    for name, value in vars(a).items():
        if name != "stores":
            assert np.array_equal(value, getattr(b, name)), name


def test_a_loader_batch_is_one_load(
    monkeypatch: pytest.MonkeyPatch, pf: FactorGraphDataset
) -> None:
    """``__getitems__`` (PyTorch's batch hook) reads a batch with one ``load`` and gives what
    ``__getitem__`` gives item by item."""
    from gridfm_datakit_distr.views.torch_graph import TorchFactorGraphDataset

    fake_torch(monkeypatch)
    wrapped = TorchFactorGraphDataset(pf, dtype="float64", transform=lambda d: d)
    indices = [5, 0, len(pf) - 1, 3, -2]
    one_by_one = [wrapped[i] for i in indices]
    calls: list[list[int]] = []
    load = pf.load
    monkeypatch.setattr(pf, "load", lambda ids: calls.append(list(ids)) or load(ids))
    batch = wrapped.__getitems__(indices)
    assert calls == [[int(pf.scenario_ids[i]) for i in indices]]
    assert len(batch) == len(one_by_one)
    for a, b in zip(batch, one_by_one, strict=True):
        same_hetero_data(a, b)


def test_without_torch_the_conversion_names_the_install(
    monkeypatch: pytest.MonkeyPatch, pf: FactorGraphDataset
) -> None:
    from gridfm_datakit_distr.views.torch_graph import TorchFactorGraphDataset, to_hetero_data

    g = pf[0]
    monkeypatch.setitem(sys.modules, "torch", None)  # an import of it raises
    with pytest.raises(ImportError, match="pip install torch torch-geometric"):
        to_hetero_data(g)
    with pytest.raises(ImportError, match="pip install torch torch-geometric"):
        TorchFactorGraphDataset(pf)


def test_pyg_batches_offset_every_index(
    monkeypatch: pytest.MonkeyPatch, pf: FactorGraphDataset, pf_graphs: list[FactorGraph]
) -> None:
    """With PyG installed: each graph validates, a batch of two offsets every edge type's indices,
    and PyG's loader batches the dataset, one ``load`` per batch (``__getitems__``)."""
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch
    from torch_geometric.loader import DataLoader

    from gridfm_datakit_distr.views.torch_graph import TorchFactorGraphDataset, to_hetero_data

    a, b = pf_graphs[0], pf_graphs[-1]
    data_a, data_b = to_hetero_data(a), to_hetero_data(b)
    assert data_a.validate()
    batch = Batch.from_data_list([data_a, data_b])
    n_a = {kind: m.shape[0] for kind, m in fg.node_features(a).items()}
    for key, (index, _) in fg.edges(b).items():
        src, _, dst = key
        tail = batch[key].edge_index[:, -index.shape[1] :].numpy() if index.size else index
        assert np.array_equal(tail, index + np.array([[n_a[src]], [n_a[dst]]]))
    calls: list[list[int]] = []
    load = pf.load
    monkeypatch.setattr(pf, "load", lambda ids: calls.append(list(ids)) or load(ids))
    loader = DataLoader(TorchFactorGraphDataset(pf), batch_size=8)
    first = next(iter(loader))
    assert calls == [pf.scenario_ids[:8].tolist()]
    assert first.scenario_id.tolist() == pf.scenario_ids[:8].tolist()
    assert first["conductor"].y.shape == (sum(g.static.n_nodes for g in pf_graphs[:8]), 2)
    expected = Batch.from_data_list([to_hetero_data(g) for g in pf_graphs[:8]])
    for key in (*fg.edges(a), "conductor"):
        for name in ("edge_index", "edge_attr", "x", "y"):
            if hasattr(expected[key], name):
                assert (getattr(first[key], name) == getattr(expected[key], name)).all()


def test_the_adapter_imports_no_engine_casadi_or_torch() -> None:
    code = (
        "import sys\n"
        "for name in ('casadi', 'opendssdirect', 'dss'):\n"
        "    sys.modules[name] = None  # an import of it raises\n"
        "import gridfm_datakit_distr.views.factor_graph\n"
        "import gridfm_datakit_distr.views.bus_graph\n"
        "import gridfm_datakit_distr.views.torch_graph\n"
        "bad = [m for m in sys.modules if m.startswith('gridfm_datakit_distr.engine')\n"
        "       or m.split('.')[0] in ('torch', 'torch_geometric')]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=False)  # fmt: skip
    assert done.returncode == 0, done.stderr


def test_kcl_rejects_mismatched_shapes(pf_graphs: list[FactorGraph]) -> None:
    g = pf_graphs[0]
    with pytest.raises(ValueError, match="device powers"):
        kcl_residual(g, g.v_pf_pu, g.p0_pu[1:], g.q0_pu[1:])
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        kcl_residual(g, complex_v(g.v_pf_pu), g.p0_pu, g.q0_pu)  # type: ignore[arg-type]
    assert GROUND == -1


# --------------------------------------------------------------------------- Bug 7 regression


def test_dg_capability_circle_derated_by_availability() -> None:
    """Bug 7: OPFTargets.s_rated_pu for a DG is the derated capability circle
    (inverter_kva_per_kw * p_avail), not the rating at availability 1."""
    # The fix in _opf_targets adjusts s_rated for DG devices using the config's
    # inverter_kva_per_kw. Verify the formula matches OPFScenarioSpec.from_dataset.

    import inspect

    from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset

    source = inspect.getsource(FactorGraphDataset._opf_targets)
    assert "inverter_kva_per_kw" in source, (
        "_opf_targets must derate the DG capability circle by availability"
    )
    assert "dg_mask" in source or '"dg"' in source, (
        "_opf_targets must identify DG devices for the derating"
    )


def test_v_limit_mask_computed_per_state() -> None:
    """Bug 7: v_limit_mask/vmin_pu/vmax_pu are computed per (variant_id, state_id), not
    cached from the first state read."""
    import inspect

    from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset

    source = inspect.getsource(FactorGraphDataset._build)
    assert "_state_conductors" in source, (
        "_build must compute state-dependent conductors via _state_conductors"
    )
    # _variant_arrays must NOT take state_id (it caches state-independent parts only)
    sig = inspect.signature(FactorGraphDataset._variant_arrays)
    assert "state_id" not in sig.parameters, (
        "_variant_arrays must not depend on state_id (v_limit_mask is per-state)"
    )


def test_torch_graph_exports_opf_metadata() -> None:
    """Bug 7: to_hetero_data exports cq_pu, zip_objective, source_power_at, controls_hold."""
    import inspect

    from gridfm_datakit_distr.views.torch_graph import to_hetero_data

    source = inspect.getsource(to_hetero_data)
    for field in ("cq_pu", "zip_objective", "source_power_at", "controls_hold"):
        assert field in source, f"to_hetero_data must export {field}"


def test_an_earlier_schema_without_controls_hold(opf_root: Path, tmp_path: Path) -> None:
    """A dataset before schema 2.3.0 has no ``opf_meta.controls_hold`` column: the factor graphs
    and the splits read the OPF labels without it, and ``require_controls_hold`` leaves none out
    (the missing column reads as null: no controls, nothing to hold)."""
    import shutil

    import pyarrow.parquet as pq

    from gridfm_datakit_distr.evaluation.splits import make_splits
    from gridfm_datakit_distr.opf.support import is_opf_label

    root = tmp_path / "old"
    shutil.copytree(opf_root, root)
    for part in sorted((root / "opf" / "opf_meta").glob("part-*.parquet")):
        pq.write_table(pq.read_table(part).drop_columns(["controls_hold"]), part)
    rows = pq.read_table(root / "opf" / "opf_meta").to_pylist()
    labels = sorted(
        int(r["scenario_id"]) for r in rows if is_opf_label(r["opf_status"], r["verified"])
    )
    assert labels
    chosen = make_splits(root, task="opf", allow_empty=True)
    assert sorted(chosen.column("scenario_id").to_pylist()) == labels
    held = make_splits(root, task="opf", require_controls_hold=True, allow_empty=True)
    assert sorted(held.column("scenario_id").to_pylist()) == labels  # none left out
    assert sorted(FactorGraphDataset(root, task="opf").scenario_ids.tolist()) == labels
    graphs = FactorGraphDataset(root, task="opf", require_controls_hold=True)
    assert sorted(graphs.scenario_ids.tolist()) == labels


def test_a_copy_that_lost_an_opf_part_is_refused(opf_root: Path, tmp_path: Path) -> None:
    """A done unit's ``opf/opf_meta`` part missing: the OPF reads refuse rather than drop its
    labels; the PF splits do not read it."""
    copy = shutil.copytree(opf_root, tmp_path / "d")
    lost = "opf/opf_meta/part-00000-0000-00000.parquet"
    (copy / lost).unlink()
    for read in (lambda: make_splits(copy, task="opf", allow_empty=True),
                 lambda: DatasetReader(copy).labelled_ids("opf"),
                 lambda: FactorGraphDataset(copy, task="opf")):  # fmt: skip
        with pytest.raises(ValueError, match=f"incomplete: {lost} is missing"):
            read()
    assert make_splits(copy, allow_empty=True).equals(make_splits(opf_root, allow_empty=True))
