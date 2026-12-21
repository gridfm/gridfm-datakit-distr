"""The learning features of the factor-graph view: the node feature matrices and the edges.

:func:`node_features` builds the feature matrix of each node kind (:data:`CONDUCTOR_FEATURES`,
:data:`PD_ELEMENT_FEATURES`, :data:`DEVICE_FEATURES`) and :func:`edges` the ``(edge_index,
attributes)`` of each edge type (:data:`EDGE_FEATURES`), both pure NumPy on the arrays of
:mod:`gridfm_datakit_distr.views.factor_schema`: no I/O, no engine, no CasADi.
"""

from __future__ import annotations

import numpy as np

from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.views.factor_schema import (
    BOUNDED_PAIR,
    BRANCH_P,
    BRANCH_Q,
    CONDUCTOR_CLASSES,
    CONNECTIONS,
    DEVICE_KINDS,
    DEVICE_TERMINAL,
    PD_ELEMENT_CLASSES,
    PD_ELEMENT_FEATURES,
    PD_TERMINAL,
    Y_SOURCE,
    Y_STATE,
    EdgeType,
    FactorGraph,
    FloatArray,
    IntArray,
)


def node_features(graph: FactorGraph) -> dict[str, FloatArray]:
    """Feature matrices per node type: ``conductor`` (:data:`CONDUCTOR_FEATURES`),
    ``pd_element`` (:data:`PD_ELEMENT_FEATURES`), ``device`` (:data:`DEVICE_FEATURES`)."""
    st = graph.static
    c, pd, dev = st.conductors, st.pd_elements, st.devices
    n = st.n_nodes
    e_s = np.zeros(n, dtype=np.complex128)
    e_s[st.source_nodes] = graph.e_s_pu
    y_s = np.zeros(n, dtype=np.complex128)
    y_s[st.source_nodes] = np.diag(st.y_s_pu)
    conductor = np.column_stack([
        _one_hot(c.conductor, len(CONDUCTOR_CLASSES)), c.kv_base_ln, c.nominal_ratio,
        c.is_source, c.is_grounded, c.ground_by_convention, c.vmin_pu, c.vmax_pu,
        e_s.real, e_s.imag, y_s.real, y_s.imag,
    ])  # fmt: skip
    pd_x = np.column_stack([
        _one_hot(pd.element_class, len(PD_ELEMENT_CLASSES)), pd.n_terminals, pd.n_conductors,
        pd.is_tap_dependent, pd.has_rating_a, pd.rating_a_pu, pd.has_rating_va, pd.rating_va_pu,
    ])  # fmt: skip
    device = np.column_stack([
        _one_hot(dev.kind, len(DEVICE_KINDS)), _one_hot(dev.connection, len(CONNECTIONS)),
        dev.n_branches, graph.p0_pu, graph.q0_pu, dev.zip_weights, dev.v_rated_pu,
    ])  # fmt: skip
    return {
        "conductor": conductor.astype(np.float64),
        "pd_element": pd_x.astype(np.float64).reshape(-1, len(PD_ELEMENT_FEATURES)),
        "device": device.astype(np.float64),
    }


def edges(graph: FactorGraph) -> dict[EdgeType, tuple[IntArray, FloatArray]]:
    """``(edge_index (2, E), attributes (E, F))`` per edge type (:data:`EDGE_FEATURES`); every
    index is a node of its type (no ground)."""
    st = graph.static
    pd, dev = st.pd_elements, st.devices
    on = pd.position_node != GROUND
    diag = pd.yprim_row == pd.yprim_col
    y_self = np.zeros(pd.position_node.size, dtype=np.complex128)
    y_self[pd.yprim_row[diag]] = pd.yprim_pu[diag]
    y = st.y_state_pu.tocoo()
    grounded = dev.branch_q == GROUND
    src = st.source_nodes
    s_row, s_col = np.nonzero(st.y_s_pu)
    y_s = st.y_s_pu[s_row, s_col]
    bp, bq = st.bounded_pairs[:, 0], st.bounded_pairs[:, 1]
    to_ground = bq == GROUND
    return {
        PD_TERMINAL: (
            np.stack([pd.position_node[on], pd.position_element[on]]).astype(np.int64),
            np.column_stack(
                [pd.position_terminal, pd.position_conductor, y_self.real, y_self.imag]
            ).astype(np.float64)[on],
        ),
        DEVICE_TERMINAL: (
            np.stack([dev.terminal_node, dev.terminal_device]).astype(np.int64),
            np.column_stack([dev.terminal_position, dev.terminal_is_reference]).astype(np.float64),
        ),
        BRANCH_P: (
            np.stack([dev.branch_p, dev.branch_device]).astype(np.int64),
            np.zeros((dev.branch_p.size, 0), dtype=np.float64),
        ),
        BRANCH_Q: (
            np.stack([np.where(grounded, dev.branch_p, dev.branch_q), dev.branch_device]),
            grounded.astype(np.float64).reshape(-1, 1),
        ),
        Y_STATE: (
            np.stack([y.row, y.col]).astype(np.int64),
            np.column_stack([y.data.real, y.data.imag]).astype(np.float64),
        ),
        Y_SOURCE: (
            np.stack([src[s_row], src[s_col]]).astype(np.int64),
            np.column_stack([y_s.real, y_s.imag]).astype(np.float64),
        ),
        BOUNDED_PAIR: (
            np.stack([bp, np.where(to_ground, bp, bq)]).astype(np.int64),
            np.column_stack([to_ground, st.pair_vmin_pu, st.pair_vmax_pu]).astype(np.float64),
        ),
    }


def _one_hot(index: IntArray, n: int) -> FloatArray:
    return np.eye(n, dtype=np.float64)[index].reshape(-1, n)
