"""Kron view of a stored scenario: every neutral node at 0 V, solved without OpenDSS.

A scenario's network is ``A V = Y_s E + I(V)`` with ``A = Y_state + Y_s``
(:mod:`~gridfm_datakit_distr.validate.closed_loop`). The Kron assumption puts every neutral node
(conductor ``n``) at ground potential. With ``V_n = 0`` the rows of the phase nodes ``p`` (every
other conductor, in node order) read ``A_pp V_p = (Y_s E)_p + I_p(V_p)``: ``A_pp`` is the
principal submatrix of ``A`` on ``p``; the neutral rows drop out, their current returning through
ground. No impedance is reduced explicitly: for a line with series impedance ``Z``, the phase block
of ``Z^-1`` is ``(Z_pp - Z_pn Z_nn^-1 Z_np)^-1``, the inverse of its Kron-reduced impedance; a
transformer's star point on a neutral node is solidly grounded; a grounding reactor or a series
element between neutrals carries nothing. A load or DER branch to a neutral node becomes a branch
to ground. A network without neutral node is its own view.

Engine-free, like the reader: :func:`kron_reduce` slices the stored scenario, :func:`kron_solve`
solves the slice with :func:`~gridfm_datakit_distr.validate.closed_loop.fixed_point`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.io.reader import ScenarioData
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.validate.closed_loop import fixed_point


@dataclass(frozen=True, slots=True, eq=False)
class KronSolution:
    scenario_id: int
    nodes: NDArray[np.int64]
    """Node of the full model of each view node (:func:`phase_nodes`)."""
    v: NDArray[np.complex128]
    """Voltages of the view's nodes (V)."""
    iterations: int
    max_dv_pu: float | None
    """Largest ``|V_view - V_stored|`` over the view's nodes, per unit of each node's base: what
    the Kron assumption moves; None without stored voltages."""


def phase_nodes(model: ElectricalModel) -> NDArray[np.int64]:
    """The nodes of every conductor but the neutral ``n`` (phases, split-phase halves), in node
    order."""
    return np.array([n.idx for n in model.nodes if n.conductor != "n"], dtype=np.int64)


def kron_reduce(sc: ScenarioData) -> ScenarioData:
    """``sc`` with its neutral nodes at 0 V: the phase nodes only (:func:`phase_nodes`),
    renumbered in their order; ``sc`` itself without neutral node. The view's model holds its
    nodes only, no element. ``ValueError`` if the source or a unit has its first terminal
    conductor on a neutral (the source's ``E`` and ``Y_s`` are then not the phases' alone)."""
    var = sc.variant
    p = phase_nodes(var.model)
    if p.size == var.model.n_nodes:
        return sc
    to_view = np.full(var.model.n_nodes, GROUND, dtype=np.int64)  # neutral: ground
    to_view[p] = np.arange(p.size)
    source_nodes = to_view[var.source_nodes]
    if (source_nodes == GROUND).any():
        raise ValueError(f"{var.variant_id}: the source has a terminal on a neutral node")

    def at(k: int) -> int:
        return GROUND if k == GROUND else int(to_view[k])

    branches = {e: [(at(a), at(b)) for a, b in pairs] for e, pairs in var.branches.items()}
    if any(a == GROUND for pairs in branches.values() for a, _ in pairs):
        raise ValueError(f"{var.variant_id}: a unit branch starts on a neutral node")
    nodes = [replace(var.model.nodes[k], idx=i) for i, k in enumerate(p.tolist())]
    variant = replace(
        var,
        model=ElectricalModel(var.model.network_id, var.variant_id, nodes, []),
        base_v=var.base_v[p],
        y_base=var.y_base[p][:, p],
        source_nodes=source_nodes,
        branches=branches,
    )
    y_state = None if sc.y_state is None else sc.y_state[p][:, p]
    return replace(sc, variant=variant, y_state=y_state, v=None if sc.v is None else sc.v[p])


def kron_solve(sc: ScenarioData) -> KronSolution:
    """The Kron view of ``sc`` (:func:`kron_reduce`) solved by
    :func:`~gridfm_datakit_distr.validate.closed_loop.fixed_point`; ``ValueError`` as they
    raise."""
    view = kron_reduce(sc)
    v, iterations = fixed_point(view)
    dv = None if view.v is None else float(np.max(np.abs(v - view.v) / view.variant.base_v))
    return KronSolution(sc.scenario_id, phase_nodes(sc.variant.model), v, iterations, dv)
