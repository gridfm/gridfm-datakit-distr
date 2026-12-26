"""Factor-graph view of a dataset for machine learning: a scenario as per-unit arrays, and back.

A scenario is a graph of three kinds of nodes, read from the stored tables alone (engine-free, as
:mod:`gridfm_datakit_distr.io.reader`, which it builds on):

- ``conductor``: the variant's nodes ``0..N-1`` (``variants/nodes.node_idx``), each a conductor
  (``a``, ``b``, ``c``, ``n``, ``s1``, ``s2``) of a bus (``bus_idx``, dense, in order of first
  appearance);
- ``pd_element``: the enabled power-delivery elements at the scenario's network state (lines,
  switches, transformers of any number of windings, capacitors, reactors), each with its
  primitive admittance; one ``(conductor, pd_element)`` edge per terminal position on a node
  (``variants/element_terminals``; a position on ground, ``node_idx = -1``, has none);
- ``device``: every enabled load, generator, PV system and storage unit (the units of
  :attr:`~gridfm_datakit_distr.io.reader.VariantData.branches`) and the voltage source, one
  ``(conductor, device)`` edge per node of its terminal. A unit draws its power through its
  branches (:func:`~gridfm_datakit_distr.model.pairs.unit_branches`): ``wye_g`` (each phase to
  ground), ``wye_n`` (each phase to a neutral node), ``delta`` (``ab``, ``bc``, ``ca``, or the two
  branches of an open delta, OpenDSS ``phases=2 conn=delta``, whatever conductor, a neutral or
  ground included, closes or joins it), ``p2p`` (branches between phases: one pair, the 240 V
  half of a split-phase service included, or the two of a two-phase wye whose star point is a
  phase conductor).

**Per unit.** Each node has the line-to-neutral base ``V_b = kv_base_ln·1e3`` (V) of its bus; a
network has one power base ``S_b`` (VA): ``s_base_va`` if given, else the configured
``networks.s_base_va``, else ``catalog/networks.s_base_va``. Then, at nodes ``i``, ``j``,

    v_i = V_i / V_b,i    s = S / S_b    i_i = I_i V_b,i / S_b    y_ij = Y_ij V_b,i V_b,j / S_b

so that ``i = y v`` and ``s_i = v_i conj(i_i)`` hold in per unit as in SI (``Y_state``, ``Yprim``
and ``Y_s`` alike; a Yprim position on ground takes the base of its terminal's first position on a
node, so each winding of a transformer keeps its own scale). Costs follow the powers:
``c1_pu = c1 S_b``, ``c2_pu = c2 S_b²``, so the objective keeps its value. Every map is a
scaling by a nonzero factor: :func:`denormalize_v` inverts it to float64 round-off, and the
evaluation bridges (:mod:`gridfm_datakit_distr.evaluation.factor_graph`) denormalize the per-unit
arrays into the inputs of :func:`~gridfm_datakit_distr.evaluation.evaluate_pf_scenario` and
:func:`~gridfm_datakit_distr.evaluation.evaluate_opf_scenario`.

**Kirchhoff.** :func:`kcl_residual` evaluates the network's current balance on the per-unit graph
alone, ``(Y_state + Y_s) v - Y_s e_s + Σ_branches i_drawn(v) = 0`` at every node, source nodes
included, ZIP loads at their voltages: the stored labels satisfy it to the precision of the stored
setpoints.

:class:`FactorGraphDataset` reads the scenarios of a split (:func:`~gridfm_datakit_distr.io.splits.
make_splits`) in batches, one read of each table's parts per batch, and keeps the arrays
of each ``(variant_id, state_id)``, which the scenarios sharing it share.

The implementation is split into
:mod:`~gridfm_datakit_distr.views.factor_schema` (the constants and dataclasses),
:mod:`~gridfm_datakit_distr.views.factor_physics` (the per-unit array builders and the
physics on them), :mod:`~gridfm_datakit_distr.views.factor_features` (the learning
features) and :mod:`~gridfm_datakit_distr.views.factor_dataset` (the dataset); this
module re-exports their public names, so existing imports keep working.
"""

from gridfm_datakit_distr.views.factor_dataset import FactorGraphDataset
from gridfm_datakit_distr.views.factor_features import edges, node_features
from gridfm_datakit_distr.views.factor_physics import (
    PLACED,
    denormalize_v,
    kcl_residual,
    opf_objective,
    placed_units,
    source_power_pu,
    y_state_pu,
    zip_deviation_pu,
)
from gridfm_datakit_distr.views.factor_schema import (
    BOUNDED_PAIR,
    BRANCH_P,
    BRANCH_Q,
    CONDUCTOR_CLASSES,
    CONDUCTOR_FEATURES,
    CONNECTIONS,
    CONSTANT_POWER,
    DEFAULT_CACHE_SIZE,
    DEVICE_FEATURES,
    DEVICE_KINDS,
    DEVICE_TERMINAL,
    EDGE_FEATURES,
    META_COLUMNS,
    OPF_KINDS,
    PD_ELEMENT_CLASSES,
    PD_ELEMENT_FEATURES,
    PD_TERMINAL,
    TEMPORAL_META_COLUMNS,
    Y_SOURCE,
    Y_STATE,
    ComplexArray,
    Conductors,
    Devices,
    EdgeType,
    FactorGraph,
    FactorGraphStatic,
    FloatArray,
    G,
    IntArray,
    KCLResidual,
    OPFTargets,
    PDElements,
    Task,
)

__all__ = [
    "BOUNDED_PAIR",
    "BRANCH_P",
    "BRANCH_Q",
    "CONDUCTOR_CLASSES",
    "CONDUCTOR_FEATURES",
    "CONNECTIONS",
    "CONSTANT_POWER",
    "DEFAULT_CACHE_SIZE",
    "DEVICE_FEATURES",
    "DEVICE_KINDS",
    "DEVICE_TERMINAL",
    "EDGE_FEATURES",
    "META_COLUMNS",
    "OPF_KINDS",
    "PD_ELEMENT_CLASSES",
    "PD_ELEMENT_FEATURES",
    "PD_TERMINAL",
    "PLACED",
    "TEMPORAL_META_COLUMNS",
    "Y_SOURCE",
    "Y_STATE",
    "ComplexArray",
    "Conductors",
    "Devices",
    "EdgeType",
    "FactorGraph",
    "FactorGraphDataset",
    "FactorGraphStatic",
    "FloatArray",
    "G",
    "IntArray",
    "KCLResidual",
    "OPFTargets",
    "PDElements",
    "Task",
    "denormalize_v",
    "edges",
    "kcl_residual",
    "node_features",
    "opf_objective",
    "placed_units",
    "source_power_pu",
    "y_state_pu",
    "zip_deviation_pu",
]
