"""PyTorch Geometric form of a state-estimation sample: a heterogeneous graph of the network's
conductors, its PD elements and the measurement channels.

Neither PyTorch nor PyTorch Geometric is a dependency of the package: :func:`to_pyg_data`
imports them when it runs. :func:`graph_arrays` gives the same content as NumPy arrays.

Node types (``num_nodes`` set on each):

- ``conductor``, the network's nodes: ``x`` (nominal and base voltage in V, one-hot conductor
  of :data:`CONDUCTOR_CLASSES`, is source, is grounded) and ``angle_reference`` (the source
  node(s) of the reference phase of a ``source_phase_x`` reference; none for a ``synchronized``
  or ``unsynchronized`` one, given by the graph's ``reference``);
- ``pd_element``: ``x`` (one-hot class of :data:`PD_ELEMENT_CLASSES`) and ``element_idx`` (the
  model's element index, as the layout's channels name it);
- ``channel``, in layout order: ``kind`` (index in :data:`CHANNEL_KINDS`), ``sign``, ``z``,
  ``sigma``, ``present``, ``sensor_online``, ``is_prior``.

Edge types (``edge_index``, ``edge_attr``):

- :data:`Y_STATE` (g, b in S): the nonzeros of ``y_state``, diagonal included;
- :data:`PD_TERMINAL` (terminal, position): each PD element position on a node (a position on
  ground has none);
- :data:`CHANNEL_P` (no attribute) and :data:`CHANNEL_Q` (is ground): the two nodes of each
  voltage or nodal power channel, in the same channel order; a second node on ground (0 V)
  repeats the first;
- :data:`CHANNEL_ELEMENT` (terminal, position): the element terminal a current or terminal
  power channel reads; position -1 for terminal power (every conductor of the terminal).

Every node index is in an ``edge_index`` and none is negative, so PyG's batching offsets all of
them. The graph also holds ``reference`` (the effective angle reference) and ``sample_key``,
batched as lists.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.types import (
    CHANNEL_UNITS,
    NODAL_POWER_KINDS,
    VOLTAGE_KINDS,
)
from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.views.factor_schema import (
    CONDUCTOR_CLASSES,
    PD_ELEMENT_CLASSES,
    PD_TERMINAL,
    Y_STATE,
    EdgeType,
)

if TYPE_CHECKING:
    from gridfm_datakit_distr.views.dsse_sample import StateEstimationSample

CHANNEL_KINDS: tuple[str, ...] = tuple(CHANNEL_UNITS)
"""The channel kinds, in the order ``channel.kind`` indexes them."""
CHANNEL_P: EdgeType = ("conductor", "channel_p", "channel")
CHANNEL_Q: EdgeType = ("conductor", "channel_q", "channel")
CHANNEL_ELEMENT: EdgeType = ("pd_element", "channel_element", "channel")
NodeArrays = dict[str, dict[str, NDArray[Any]]]
EdgeArrays = dict[EdgeType, tuple[NDArray[np.int64], NDArray[np.float64]]]


def _one_hot(values: tuple[str, ...], classes: tuple[str, ...], what: str) -> NDArray[np.float64]:
    unknown = sorted(set(values) - set(classes))
    if unknown:
        raise ValueError(f"unknown {what} {unknown}; one of {classes}")
    index = np.array([classes.index(v) for v in values], dtype=np.int64)
    return np.eye(len(classes), dtype=np.float64)[index].reshape(len(values), len(classes))


def _edges(
    pairs: list[tuple[int, int]], attrs: list[tuple[float, ...]], width: int
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """``(edge_index (2, E), attributes (E, width))`` of ``(source, target)`` pairs."""
    index = np.array(pairs, dtype=np.int64).reshape(len(pairs), 2).T.copy()
    return index, np.array(attrs, dtype=np.float64).reshape(len(pairs), width)


def graph_arrays(sample: StateEstimationSample) -> tuple[NodeArrays, EdgeArrays]:
    """The node and edge arrays of :func:`to_pyg_data` (module doc), as fresh NumPy arrays."""
    net, obs, channels = sample.network, sample.observation, sample.layout.channels
    nodes = np.arange(net.n_nodes)
    conductors = np.array(net.node_conductors, dtype=object)
    is_source = np.isin(nodes, net.source_nodes)
    ref = sample.reference
    phase = ref.removeprefix("source_phase_") if ref.startswith("source_phase_") else None
    angle_reference = is_source & (conductors == phase)
    x = np.column_stack([
        net.nominal_v, net.base_v, _one_hot(net.node_conductors, CONDUCTOR_CLASSES, "conductor"),
        is_source, np.isin(nodes, net.grounded_nodes),
    ]).astype(np.float64)  # fmt: skip
    position = {int(e): i for i, e in enumerate(net.pd_element_indices.tolist())}
    ports = [
        (node, i, (t, j))
        for i, terminals in enumerate(net.pd_terminals)
        for t, terminal in enumerate(terminals)
        for j, node in enumerate(terminal)
        if node != GROUND
    ]
    p_pairs: list[tuple[int, int]] = []
    q_pairs: list[tuple[int, int]] = []
    q_ground: list[tuple[float, ...]] = []
    e_pairs: list[tuple[int, int]] = []
    e_attrs: list[tuple[float, ...]] = []
    for c, ch in enumerate(channels):
        if ch.kind in VOLTAGE_KINDS or ch.kind in NODAL_POWER_KINDS:
            assert ch.node_p is not None
            assert ch.node_q is not None
            ground = ch.node_q == GROUND
            p_pairs.append((ch.node_p, c))
            q_pairs.append((ch.node_p if ground else ch.node_q, c))
            q_ground.append((float(ground),))
            continue
        assert ch.element_idx is not None
        assert ch.terminal is not None
        if ch.element_idx not in position:
            raise ValueError(
                f"channel {ch.channel_id!r}: element {ch.element_idx} is no PD element"
            )
        conductor = -1 if ch.conductor_pos is None else ch.conductor_pos
        e_pairs.append((position[ch.element_idx], c))
        e_attrs.append((float(ch.terminal), float(conductor)))
    y = net.y_state.tocoo()
    edges: EdgeArrays = {
        Y_STATE: (
            np.vstack([y.row, y.col]).astype(np.int64),
            np.column_stack([y.data.real, y.data.imag]).astype(np.float64),
        ),
        PD_TERMINAL: _edges([(n, i) for n, i, _ in ports], [a for _, _, a in ports], 2),
        CHANNEL_P: _edges(p_pairs, [()] * len(p_pairs), 0),
        CHANNEL_Q: _edges(q_pairs, q_ground, 1),
        CHANNEL_ELEMENT: _edges(e_pairs, e_attrs, 2),
    }
    node_arrays: NodeArrays = {
        "conductor": {"x": x, "angle_reference": angle_reference},
        "pd_element": {
            "x": _one_hot(net.pd_element_classes, PD_ELEMENT_CLASSES, "PD element class"),
            "element_idx": np.array(net.pd_element_indices, dtype=np.int64),
        },
        "channel": {
            "kind": np.array([CHANNEL_KINDS.index(ch.kind) for ch in channels], dtype=np.int64),
            "sign": np.array([ch.sign for ch in channels], dtype=np.float64),
            "z": np.array(obs.z, dtype=np.float64),
            "sigma": np.array(obs.sigma, dtype=np.float64),
            "present": np.array(obs.present, dtype=np.bool_),
            "sensor_online": np.array(obs.sensor_online, dtype=np.bool_),
            "is_prior": np.array(sample.prior_flags, dtype=np.bool_),
        },
    }
    return node_arrays, edges


def to_pyg_data(sample: StateEstimationSample) -> Any:
    """``sample`` as a ``torch_geometric.data.HeteroData`` (module doc): floats as float64,
    indices and kinds as long, masks as bool. ``ImportError`` without torch and PyG."""
    from gridfm_datakit_distr.views.torch_graph import require

    torch = require("torch")
    data = require("torch_geometric.data").HeteroData()
    nodes, edges = graph_arrays(sample)
    for kind, arrays in nodes.items():
        store = data[kind]
        for name, array in arrays.items():
            setattr(store, name, torch.as_tensor(np.ascontiguousarray(array)))
        store.num_nodes = len(next(iter(arrays.values())))
    for key, (index, attr) in edges.items():
        data[key].edge_index = torch.as_tensor(np.ascontiguousarray(index))
        data[key].edge_attr = torch.as_tensor(np.ascontiguousarray(attr))
    data.reference = sample.reference
    data.sample_key = sample.key
    return data
