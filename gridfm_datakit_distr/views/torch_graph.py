"""PyTorch Geometric form of a factor graph.

Neither PyTorch nor PyTorch Geometric is a dependency of the package: they are imported when a
conversion runs (``ImportError`` with the install command otherwise), so importing this module
needs neither.

:func:`to_hetero_data` gives a ``torch_geometric.data.HeteroData`` with node types
``conductor``, ``pd_element`` and ``device`` (``x``: :func:`~gridfm_datakit_distr.views.
factor_graph.node_features`) and the edge types of :func:`~gridfm_datakit_distr.views.
factor_graph.edges` (``edge_index``, ``edge_attr``). Every node index is in an ``edge_index``, so
PyG's batching offsets all of them. Labels:

- ``conductor``: ``y`` (``v_pf_pu``; NaN without a power-flow label, a class-C scenario of task
  ``opf``), ``v_label_mask``, ``base_v``; ``y_opf`` with OPF targets;
- ``device``, with OPF targets, 0 off the controls: ``opf_mask``, ``p_opf_pu``, ``q_opf_pu``,
  ``p_avail_pu``, ``s_rated_pu``, ``q_max_pu``, ``c1_pu``, ``c2_pu``;
- the graph (tensors of one value): ``scenario_id``, ``s_base_va``, ``has_pf_label``; with OPF
  targets ``objective``, ``source_p_pu``, ``source_c1_pu``, ``source_c2_pu``,
  ``source_c1_export_pu``, ``source_c2_export_pu``, ``zip_objective``, ``source_power_at``,
  ``controls_hold`` (-1: None, no controls); ``device.cq_pu`` with the reactive tie-break.

:class:`TorchFactorGraphDataset` is a map-style dataset of them (``torch.utils.data.DataLoader``
and ``torch_geometric.loader.DataLoader`` take it); its ``__getitems__`` reads a batch's
scenarios at once.

Back to the evaluation: a prediction per device ``(D,)`` of one graph, gathered at
``FactorGraph.opf.unit_device``, goes to :func:`~gridfm_datakit_distr.evaluation.factor_graph.
denormalize_opf_dispatch`; voltages ``(N, 2)`` to :func:`~gridfm_datakit_distr.views.
factor_graph.denormalize_v`.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.views.factor_graph import (
    FactorGraph,
    FactorGraphDataset,
    edges,
    node_features,
)

INSTALL = "pip install torch torch-geometric"


def require(module: str) -> Any:
    """The module ``module``; ``ImportError`` naming the install command when it is missing."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"{module} is needed for the PyTorch Geometric form of a factor "
                          f"graph, and is not a dependency of gridfm-datakit-distr: {INSTALL}"
                          ) from error  # fmt: skip


def to_hetero_data(graph: FactorGraph, *, dtype: str = "float32") -> Any:
    """``graph`` as a ``HeteroData`` (module docstring); float arrays as ``torch.<dtype>``
    (``float64`` keeps the per-unit arrays exact), indices as ``torch.long``."""
    torch = require("torch")
    data = require("torch_geometric.data").HeteroData()
    real = getattr(torch, dtype)

    def tensor(x: NDArray[Any]) -> Any:
        return torch.as_tensor(np.ascontiguousarray(x), dtype=real)

    def flag(x: NDArray[Any]) -> Any:
        return torch.as_tensor(np.ascontiguousarray(x, dtype=bool))

    for kind, x in node_features(graph).items():
        data[kind].x = tensor(x)
        data[kind].num_nodes = x.shape[0]
    for key, (index, attr) in edges(graph).items():
        data[key].edge_index = torch.as_tensor(np.ascontiguousarray(index), dtype=torch.long)
        data[key].edge_attr = tensor(attr)
    st = graph.static
    v_pf = graph.v_pf_pu
    data["conductor"].y = tensor(v_pf if v_pf is not None else np.full((st.n_nodes, 2), np.nan))
    data.has_pf_label = torch.as_tensor([v_pf is not None])
    data["conductor"].v_label_mask = flag(st.conductors.v_label_mask)
    data["conductor"].base_v = tensor(st.base_v)
    data.scenario_id = torch.as_tensor([graph.scenario_id], dtype=torch.long)
    data.s_base_va = tensor(np.array([st.s_base_va]))
    if graph.trajectory_id is not None:
        data.trajectory_id = torch.as_tensor([graph.trajectory_id], dtype=torch.long)
        if graph.step_idx is not None:
            data.step_idx = torch.as_tensor([graph.step_idx], dtype=torch.long)
        if graph.elapsed_s is not None:
            data.elapsed_s = torch.as_tensor([graph.elapsed_s], dtype=torch.long)
        if graph.duration_s is not None:
            data.duration_s = torch.as_tensor([graph.duration_s], dtype=torch.long)
    o = graph.opf
    if o is not None:
        n = st.devices.kind.size

        def per_device(values: NDArray[np.float64]) -> Any:
            out = np.zeros(n, dtype=np.float64)
            out[o.unit_device] = values
            return tensor(out)

        mask = np.zeros(n, dtype=bool)
        mask[o.unit_device] = True
        data["conductor"].y_opf = tensor(o.v_pu)
        data["device"].opf_mask = flag(mask)
        per_unit = {"p_opf_pu": o.p_pu, "q_opf_pu": o.q_pu, "p_avail_pu": o.p_avail_pu,
                    "s_rated_pu": o.s_rated_pu, "q_max_pu": o.q_max_pu, "c1_pu": o.c1_pu,
                    "c2_pu": o.c2_pu}  # fmt: skip
        for name, values in per_unit.items():
            setattr(data["device"], name, per_device(values))
        for name in ("objective", "source_p_pu", "source_c1_pu", "source_c2_pu"):
            setattr(data, name, tensor(np.array([getattr(o, name)])))
        c1e = o.source_c1_pu if o.source_c1_export_pu is None else o.source_c1_export_pu
        c2e = o.source_c2_pu if o.source_c2_export_pu is None else o.source_c2_export_pu
        data.source_c1_export_pu = tensor(np.array([c1e]))
        data.source_c2_export_pu = tensor(np.array([c2e]))
        # The remaining OPF metadata: the reactive tie-break per control, the ZIP objective,
        # where the source's power is read, and whether the label's controls hold.
        if o.cq_pu is not None:
            data["device"].cq_pu = per_device(o.cq_pu)
        data.zip_objective = o.zip_objective
        data.source_power_at = o.source_power_at
        data.controls_hold = (
            torch.as_tensor([o.controls_hold], dtype=torch.long)
            if o.controls_hold is not None
            else torch.as_tensor([-1], dtype=torch.long)
        )
    return data


class TorchFactorGraphDataset:
    """A map-style dataset of :func:`to_hetero_data` over a
    :class:`~gridfm_datakit_distr.views.factor_graph.FactorGraphDataset` (PyTorch and PyG
    checked when made). ``transform`` is applied to each ``HeteroData``, e.g.
    ``torch_geometric.transforms.ToUndirected()``."""

    def __init__(
        self, graphs: FactorGraphDataset, *, dtype: str = "float32", transform: Any = None
    ) -> None:
        require("torch")
        require("torch_geometric.data")
        self.graphs, self.dtype, self.transform = graphs, dtype, transform

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, i: int) -> Any:
        return self._convert(self.graphs[i])

    def __getitems__(self, indices: Sequence[int]) -> list[Any]:
        """The items ``indices`` from one :meth:`~gridfm_datakit_distr.views.factor_graph.
        FactorGraphDataset.load` (one read of each table): the batch hook PyTorch's
        ``DataLoader`` (and PyG's) calls in place of ``__getitem__`` per item."""
        ids = [int(self.graphs.scenario_ids[i]) for i in indices]
        return [self._convert(g) for g in self.graphs.load(ids)]

    def _convert(self, graph: FactorGraph) -> Any:
        data = to_hetero_data(graph, dtype=self.dtype)
        return data if self.transform is None else self.transform(data)
