"""Tests for the PyTorch Geometric form of a state-estimation sample: each channel's kind and
location, the element terminal map and the angle reference read back from its arrays alone,
ground and masks kept, and every index offset by PyG's batching."""

from __future__ import annotations

import sys
import types
from collections import Counter
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.measurements.types import (
    CHANNEL_UNITS,
    ChannelSpec,
    MeasurementLayout,
    ObservationSet,
    SensorSpec,
)
from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.views.dsse_pyg import (
    CHANNEL_ELEMENT,
    CHANNEL_KINDS,
    CHANNEL_P,
    CHANNEL_Q,
    EdgeArrays,
    NodeArrays,
)
from gridfm_datakit_distr.views.factor_schema import PD_TERMINAL, Y_STATE
from gridfm_datakit_distr.views.state_estimation import (
    StateEstimationDataset,
    StateEstimationSample,
    graph_arrays,
    to_pyg_data,
)
from tests.test_measurement_dataset import STUDY
from tests.test_state_estimation_view import lv_dataset

LOCATION = ("node_p", "node_q", "element_idx", "terminal", "conductor_pos")


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory) -> list[StateEstimationSample]:
    root = lv_dataset(tmp_path_factory.mktemp("dsse_pyg"))
    return list(StateEstimationDataset(root, STUDY).observations())


def probe(
    sample: StateEstimationSample, reference: str = "source_phase_a"
) -> StateEstimationSample:
    """``sample``'s network read by every channel family: voltages and nodal powers to ground
    and between nodes, a current and a terminal power of a two-terminal PD element, a prior;
    every other channel absent, one of them on an online sensor."""
    net = sample.network
    pos = next(i for i, t in enumerate(net.pd_terminals) if len(t) == 2 and len(t[1]) >= 2)
    e = int(net.pd_element_indices[pos])
    p, q = _two(net, pos)
    specs: list[tuple[str, dict[str, Any]]] = [
        ("v_mag", {"node_p": p, "node_q": GROUND}),
        ("v_re", {"node_p": p, "node_q": q, "reference": reference}),
        ("i_im", {"element_idx": e, "terminal": 1, "conductor_pos": 1}),
        ("p_terminal", {"element_idx": e, "terminal": 0}),
        ("q_service", {"node_p": q, "node_q": GROUND, "sign": -1.0}),
        ("p_pseudo", {"node_p": p, "node_q": q, "is_prior": True}),
    ]
    channels = tuple(
        ChannelSpec(f"c{i}", "s", kind, CHANNEL_UNITS[kind], **kw)
        for i, (kind, kw) in enumerate(specs)
    )
    ids = tuple(c.channel_id for c in channels)
    layout = MeasurementLayout(
        net.network_id, net.variant_id, "probe", reference,
        sensors=(SensorSpec("s", "pmu", "here", ids),), channels=channels,
    )  # fmt: skip
    present = np.arange(len(ids)) % 2 == 0
    z = np.where(present, np.arange(len(ids)) + 1.0, 0.0)
    obs = ObservationSet(layout.digest(), ids, z, np.full(len(ids), 0.5), present, present)
    flags = np.array([c.is_prior for c in channels])
    return StateEstimationSample(sample.key, net, layout, obs, flags, reference)


def _two(net: Any, pos: int) -> tuple[int, int]:
    """Two distinct nodes of terminal 1 of PD element position ``pos``."""
    a, b = [n for n in net.pd_terminals[pos][1] if n != GROUND][:2]
    return int(a), int(b)


def read_channels(nodes: NodeArrays, edges: EdgeArrays) -> list[dict[str, Any]]:
    """Each channel's kind, sign, prior flag and location, read from the arrays alone (a second
    node on ground as ``GROUND``, a terminal power's conductor as None)."""
    ch = nodes["channel"]
    out: list[dict[str, Any]] = [
        {"kind": CHANNEL_KINDS[k], "sign": s, "is_prior": bool(f)}
        for k, s, f in zip(ch["kind"], ch["sign"], ch["is_prior"], strict=True)
    ]
    (nodes_p, at_p), _ = edges[CHANNEL_P]
    (nodes_q, at_q), ground = edges[CHANNEL_Q]
    assert at_p.tolist() == at_q.tolist()  # one channel order for both nodes
    for c, p, q, g in zip(at_p, nodes_p, nodes_q, ground[:, 0], strict=True):
        out[c] |= {"node_p": int(p), "node_q": GROUND if g else int(q)}
    (element, at_e), where = edges[CHANNEL_ELEMENT]
    element_idx = nodes["pd_element"]["element_idx"]
    for c, i, (t, j) in zip(at_e, element, where, strict=True):
        out[c] |= {"element_idx": int(element_idx[i]), "terminal": int(t)}
        out[c]["conductor_pos"] = None if j < 0 else int(j)
    return out


def expected_channels(sample: StateEstimationSample, offset: int = 0) -> list[dict[str, Any]]:
    """The layout's channels as :func:`read_channels` gives them, node indices plus
    ``offset`` (ground stays ground)."""
    out = []
    for c in sample.layout.channels:
        item = {"kind": c.kind, "sign": c.sign, "is_prior": c.is_prior}
        item |= {name: getattr(c, name) for name in LOCATION if getattr(c, name) is not None}
        for name in ("node_p", "node_q"):
            if name in item and item[name] != GROUND:
                item[name] += offset
        if c.element_idx is not None:
            item.setdefault("conductor_pos", None)
        out.append(item)
    return out


def check_indices(nodes: NodeArrays, edges: EdgeArrays) -> None:
    """Every edge index a node of its type: none negative, none past the type's count."""
    counts = {kind: len(next(iter(arrays.values()))) for kind, arrays in nodes.items()}
    for (source, _, target), (index, attr) in edges.items():
        assert index.dtype == np.int64
        assert attr.shape[0] == index.shape[1]
        if index.size:
            assert index.min() >= 0
            assert index[0].max() < counts[source]
            assert index[1].max() < counts[target]


def collate(graphs: list[tuple[NodeArrays, EdgeArrays]]) -> tuple[NodeArrays, EdgeArrays]:
    """PyG's batching of ``HeteroData``: node attributes concatenated, each ``edge_index``
    offset by the counts of its source and target node types in the graphs before it."""
    stacked: dict[str, dict[str, list[Any]]] = {}
    edges: dict[Any, tuple[list[Any], list[Any]]] = {}
    offsets: Counter[str] = Counter()
    for nodes, graph_edges in graphs:
        for (source, rel, target), (index, attr) in graph_edges.items():
            shift = np.array([[offsets[source]], [offsets[target]]])
            parts = edges.setdefault((source, rel, target), ([], []))
            parts[0].append(index + shift)
            parts[1].append(attr)
        for kind, arrays in nodes.items():
            for name, array in arrays.items():
                stacked.setdefault(kind, {}).setdefault(name, []).append(array)
            offsets[kind] += len(next(iter(arrays.values())))
    out_nodes = {k: {n: np.concatenate(a) for n, a in v.items()} for k, v in stacked.items()}
    return out_nodes, {k: (np.hstack(i), np.vstack(a)) for k, (i, a) in edges.items()}


def test_every_channel_is_read_back_from_the_arrays(samples: list[StateEstimationSample]) -> None:
    for sample in (samples[0], probe(samples[0])):
        nodes, edges = graph_arrays(sample)
        check_indices(nodes, edges)
        assert read_channels(nodes, edges) == expected_channels(sample)
        obs, ch = sample.observation, nodes["channel"]
        for name in ("z", "sigma", "present", "sensor_online"):
            assert ch[name].tolist() == getattr(obs, name).tolist()
        assert ch["is_prior"].tolist() == sample.prior_flags.tolist()
    kinds = {c.kind for c in samples[0].layout.channels}
    assert {"v_mag", "i_mag", "p_terminal", "p_service"} <= kinds  # nodes and elements both


def test_ground_and_masks_in_the_probe(samples: list[StateEstimationSample]) -> None:
    sample = probe(samples[0])
    nodes, edges = graph_arrays(sample)
    (_, at_q), ground = edges[CHANNEL_Q]
    on_ground = {int(c) for c, g in zip(at_q, ground[:, 0], strict=True) if g}
    assert on_ground == {0, 4}  # v_mag and q_service, both to ground
    (nodes_p, at_p), _ = edges[CHANNEL_P]
    (nodes_q, _), _ = edges[CHANNEL_Q]
    for c in on_ground:  # the second node repeats the first: no -1 to offset
        k = at_p.tolist().index(c)
        assert nodes_q[k] == nodes_p[k]
    ch = nodes["channel"]
    assert ch["present"].tolist() == [True, False, True, False, True, False]
    assert (ch["z"][~ch["present"]] == 0.0).all()
    assert ch["is_prior"].tolist() == [False] * 5 + [True]
    assert ch["sign"].tolist() == [1.0, 1.0, 1.0, 1.0, -1.0, 1.0]


def test_the_element_terminal_map(samples: list[StateEstimationSample]) -> None:
    """``pd_terminal`` maps each element position on a node to it: a current channel's node is
    found through it; positions on ground have no edge."""
    sample = probe(samples[0])
    net = sample.network
    nodes, edges = graph_arrays(sample)
    (node, element), where = edges[PD_TERMINAL]
    ports = {
        (int(i), int(t), int(j)): int(n) for n, i, (t, j) in zip(node, element, where, strict=True)
    }
    expected = {
        (i, t, j): n
        for i, terminals in enumerate(net.pd_terminals)
        for t, terminal in enumerate(terminals)
        for j, n in enumerate(terminal)
        if n != GROUND
    }
    assert ports == expected
    current = next(c for c in sample.layout.channels if c.kind == "i_im")
    pos = int(np.flatnonzero(nodes["pd_element"]["element_idx"] == current.element_idx)[0])
    assert ports[(pos, 1, 1)] == net.pd_terminals[pos][1][1]
    (y_index, y_attr) = edges[Y_STATE]
    coo = net.y_state.tocoo()
    assert y_index.tolist() == [coo.row.tolist(), coo.col.tolist()]
    assert (y_attr[:, 0] + 1j * y_attr[:, 1]).tolist() == coo.data.tolist()
    classes = nodes["pd_element"]["x"]
    assert (classes.sum(axis=1) == 1).all()


def test_the_angle_reference(samples: list[StateEstimationSample]) -> None:
    net = samples[0].network
    source = set(net.source_nodes.tolist())
    for reference in ("source_phase_a", "source_phase_b", "synchronized"):
        nodes, _ = graph_arrays(probe(samples[0], reference))
        marked = set(np.flatnonzero(nodes["conductor"]["angle_reference"]).tolist())
        phase = reference.removeprefix("source_phase_")
        expected = {k for k in source if net.node_conductors[k] == phase}
        assert marked == expected
        assert len(marked) == (reference != "synchronized")


def test_batching_offsets_every_index(samples: list[StateEstimationSample]) -> None:
    """Two graphs batched as PyG batches them read back as each graph's own channels, its nodes
    offset by the nodes before it: no index hides outside an ``edge_index``."""
    first, second = probe(samples[0]), probe(samples[-1], "source_phase_b")
    assert first.network.variant_id != second.network.variant_id
    graphs = [graph_arrays(first), graph_arrays(second)]
    nodes, edges = collate(graphs)
    check_indices(nodes, edges)
    n = first.network.n_nodes
    assert read_channels(nodes, edges) == expected_channels(first) + expected_channels(second, n)
    marked = np.flatnonzero(nodes["conductor"]["angle_reference"]).tolist()
    each = [np.flatnonzero(g[0]["conductor"]["angle_reference"]) for g in graphs]
    assert marked == [*each[0].tolist(), *(each[1] + n).tolist()]
    assert len(marked) == 2


def test_the_pyg_form_holds_the_arrays(
    samples: list[StateEstimationSample], monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = probe(samples[0])
    monkeypatch.setitem(sys.modules, "torch", None)  # not installed
    with pytest.raises(ImportError, match="pip install torch torch-geometric"):
        to_pyg_data(sample)

    class HeteroData:
        def __init__(self) -> None:
            self.stores: dict[Any, types.SimpleNamespace] = {}

        def __getitem__(self, key: Any) -> types.SimpleNamespace:
            return self.stores.setdefault(key, types.SimpleNamespace())

    geometric = types.ModuleType("torch_geometric.data")
    geometric.HeteroData = HeteroData  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(as_tensor=np.asarray))
    monkeypatch.setitem(sys.modules, "torch_geometric", types.ModuleType("torch_geometric"))
    monkeypatch.setitem(sys.modules, "torch_geometric.data", geometric)
    data = to_pyg_data(sample)
    nodes, edges = graph_arrays(sample)
    assert set(data.stores) == {*nodes, *edges}
    for kind, arrays in nodes.items():
        store = vars(data[kind])
        assert store.pop("num_nodes") == len(next(iter(arrays.values())))
        assert sorted(store) == sorted(arrays)
        for name, array in arrays.items():
            assert store[name].dtype == array.dtype
            np.testing.assert_array_equal(store[name], array)
    for key, (index, attr) in edges.items():
        np.testing.assert_array_equal(data[key].edge_index, index)
        np.testing.assert_array_equal(data[key].edge_attr, attr)
    assert (data.reference, data.sample_key) == (sample.reference, sample.key)


def test_an_unknown_element_is_refused(samples: list[StateEstimationSample]) -> None:
    sample = probe(samples[0])
    channels = list(sample.layout.channels)
    channels[2] = ChannelSpec("c2", "s", "i_im", "A", element_idx=10**6, terminal=0,
                              conductor_pos=0)  # fmt: skip
    layout = MeasurementLayout(**{**{f: getattr(sample.layout, f) for f in (
        "network_id", "variant_id", "state_id", "reference", "sensors", "exclusions")},
        "channels": tuple(channels)})  # fmt: skip
    obs = sample.observation
    observation = ObservationSet(layout.digest(), obs.channel_ids, obs.z, obs.sigma, obs.present,
                                 obs.sensor_online)  # fmt: skip
    broken = StateEstimationSample(
        sample.key, sample.network, layout, observation, sample.prior_flags, sample.reference
    )
    with pytest.raises(ValueError, match="is no PD element"):
        graph_arrays(broken)
