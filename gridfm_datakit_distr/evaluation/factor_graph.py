"""Evaluation bridges of the factor-graph view: score per-unit predictions against the labels.

:mod:`gridfm_datakit_distr.views.factor_graph` never imports
:mod:`gridfm_datakit_distr.evaluation` (the layering keeps the views decoupled from the
evaluation), so the bridges between the two live here, on the evaluation side: they denormalize a
graph's per-unit arrays into the SI inputs of :func:`evaluate_pf_scenario` and
:func:`evaluate_opf_scenario` and run them at the dataset's limits and the scenario's state.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.metrics import PFScenarioEvaluation, evaluate_pf_scenario
from gridfm_datakit_distr.evaluation.opf import (
    OPFDispatch,
    OPFScenarioEvaluation,
    OPFScenarioSpec,
    evaluate_opf_scenario,
)
from gridfm_datakit_distr.opf.support import thermal_mode_of
from gridfm_datakit_distr.views.factor_graph import (
    DEVICE_KINDS,
    OPF_KINDS,
    FactorGraph,
    FactorGraphDataset,
    denormalize_v,
)

FloatArray = NDArray[np.float64]


def denormalize_opf_dispatch(graph: FactorGraph, p_pu: FloatArray, q_pu: FloatArray) -> OPFDispatch:
    """The :class:`OPFDispatch` (W, var) of a per-unit dispatch of the OPF's controls
    (:attr:`~gridfm_datakit_distr.views.factor_graph.OPFTargets.unit_device` order): the
    ``predicted`` of :func:`evaluate_opf_scenario` against ``OPFScenarioSpec.from_dataset``."""
    if graph.opf is None:
        raise ValueError(f"scenario {graph.scenario_id} has no OPF targets (task 'pf')")
    p, q = np.asarray(p_pu, dtype=np.float64), np.asarray(q_pu, dtype=np.float64)
    n = graph.opf.unit_device.size
    if p.shape != (n,) or q.shape != (n,):
        raise ValueError(f"expected {n} controls, got shapes {p.shape}, {q.shape}")
    s_base = graph.static.s_base_va
    kind = graph.static.devices.kind[graph.opf.unit_device]
    of = {k: kind == DEVICE_KINDS.index(k) for k in OPF_KINDS}
    return OPFDispatch(
        pv_p_w=p[of["pv"]] * s_base,
        pv_q_var=q[of["pv"]] * s_base,
        dg_p_w=p[of["dg"]] * s_base,
        dg_q_var=q[of["dg"]] * s_base,
        wind_p_w=p[of["wind"]] * s_base,
        wind_q_var=q[of["wind"]] * s_base,
        bess_p_w=p[of["bess"]] * s_base,
        bess_q_var=q[of["bess"]] * s_base,
    )


def evaluate_pf(
    dataset: FactorGraphDataset, graph: FactorGraph, v_pu: FloatArray
) -> PFScenarioEvaluation:
    """:func:`evaluate_pf_scenario` of predicted per-unit voltages ``(N, 2)`` of ``graph``, at
    the dataset's voltage limits and transformer thermal mode and the scenario's network state."""
    sc = next(iter(dataset.reader.scenarios([graph.scenario_id])))
    v = denormalize_v(graph, v_pu)
    model = dataset.reader.state_model(sc)
    mode = thermal_mode_of(dataset.reader.manifest.config)
    return evaluate_pf_scenario(sc, v, dataset.vmin_pu, dataset.vmax_pu, model_at_state=model,
                                trafo_thermal_mode=mode)  # fmt: skip


def evaluate_opf(
    dataset: FactorGraphDataset, graph: FactorGraph, p_pu: FloatArray, q_pu: FloatArray
) -> OPFScenarioEvaluation:
    """:func:`evaluate_opf_scenario` of a predicted per-unit dispatch of ``graph``
    (:attr:`~gridfm_datakit_distr.views.factor_graph.OPFTargets.unit_device` order) against the
    scenario's ``OPFScenarioSpec.from_dataset``."""
    sid = graph.scenario_id
    spec = OPFScenarioSpec.from_dataset(dataset.reader, [sid])[sid]
    sc = dataset.scenario(graph)
    predicted = denormalize_opf_dispatch(graph, p_pu, q_pu)
    model = dataset.reader.state_model(sc)
    return evaluate_opf_scenario(sc, spec, predicted, model_at_state=model)
