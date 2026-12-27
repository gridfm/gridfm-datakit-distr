"""PyTorch Geometric form of a state-estimation sample.

Neither PyTorch nor PyTorch Geometric is a dependency of the package: :func:`to_pyg_data`
imports them when it runs.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

import numpy as np

from gridfm_datakit_distr.views.factor_schema import CONDUCTOR_CLASSES

if TYPE_CHECKING:
    from gridfm_datakit_distr.views.dsse_sample import StateEstimationSample


def to_pyg_data(sample: StateEstimationSample) -> Any:
    """``sample`` as a ``torch_geometric.data.Data`` (float64): ``x`` (nominal and base voltage
    in V, one-hot conductor of ``CONDUCTOR_CLASSES``, is source, is grounded), ``edge_index`` and
    ``edge_attr`` (G, B in S) of ``y_state``'s nonzeros, the observation vectors and
    ``prior_flags``; ``sample_key`` apart, as metadata. ``ImportError`` without torch and PyG."""
    try:
        torch = importlib.import_module("torch")
        data_class = importlib.import_module("torch_geometric.data").Data
    except ImportError as error:
        raise ImportError(
            "to_pyg_data needs torch and torch_geometric, which gridfm-datakit-distr does not "
            "depend on: pip install torch torch-geometric"
        ) from error
    net, obs = sample.network, sample.observation
    nodes = np.arange(net.n_nodes)
    onehot = np.array(
        [[c == name for name in CONDUCTOR_CLASSES] for c in net.node_conductors], dtype=np.float64
    ).reshape(net.n_nodes, len(CONDUCTOR_CLASSES))
    flags = (np.isin(nodes, net.source_nodes), np.isin(nodes, net.grounded_nodes))
    x = np.column_stack([net.nominal_v, net.base_v, onehot, *flags]).astype(np.float64)
    coo = net.y_state.tocoo()

    def tensor(values: Any, dtype: Any) -> Any:
        return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype)

    vectors = {name: tensor(getattr(obs, name), torch.float64) for name in ("z", "sigma")}
    vectors |= {
        name: tensor(getattr(obs, name), torch.bool) for name in ("present", "sensor_online")
    }
    data = data_class(
        x=tensor(x, torch.float64),
        edge_index=tensor(np.vstack([coo.row, coo.col]), torch.long),
        edge_attr=tensor(np.column_stack([coo.data.real, coo.data.imag]), torch.float64),
        prior_flags=tensor(sample.prior_flags, torch.bool),
        **vectors,
    )
    data.sample_key = sample.key
    return data
