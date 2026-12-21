"""Branch currents and the Z-bus fixed point, shared by the power-flow solvers.

The units of a network (loads, generators, PV systems, storage units) draw their power through
branches ``(a, b)`` — node pairs, the second node possibly ground — each an equal share of the
unit's power: a branch draws ``i = conj(s / (V_a - V_b))`` out of ``a`` and into ``b``, ``s`` its
share at the rated voltage, a ZIP load's at the branch's voltage ratio ``r = |V_a - V_b| / v0``
(:func:`~gridfm_datakit_distr.model.electrical.zip_power`). :class:`BranchTable` holds that
indexing once; :func:`branch_currents` evaluates the currents with the same guards everywhere (a
branch at zero power draws nothing, whatever its voltage; a branch drawing power across zero
voltage is refused, never divided by zero); :func:`node_injections` scatters them onto the nodes.

The Z-bus power flow iterates ``V ← F(V)`` from the no-load voltage. :func:`zbus_fixed_point` runs
that iteration with finiteness checks, a step floor against round-off spin-loops and a global
iteration cap. It backs ``validate/closed_loop.py`` on the stored admittance, ``views/posseq.py``
on the positive-sequence view, and is meant for the KCL residual of ``views/factor_graph.py``.

Pure NumPy and engine-free, like the rest of ``model/``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, zip_power


class BranchSingularityError(ValueError):
    """A branch draws a non-zero power across zero voltage: ``conj(s / 0)`` is undefined."""

    def __init__(self, branch: int, a: int, b: int) -> None:
        self.branch = branch
        """The index of the singular branch in the table."""
        super().__init__(
            f"branch {branch} draws power with no voltage across it (nodes {a} to {b})"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class BranchTable:
    """The branches the units of a network draw their power through, an equal share each.

    The powers and rated voltages are in whatever units the caller's voltages are (VA and V for
    the stored model, per unit for the views); ground is :data:`GROUND`, at 0 V.
    """

    a: NDArray[np.int64]
    """First node of each branch."""
    b: NDArray[np.int64]
    """Second node of each branch, :data:`GROUND` for ground."""
    s: NDArray[np.complex128]
    """Each branch's share of its unit's power at the rated voltage; a ZIP load's setpoint
    share, scaled by its ZIP curve at the branch's voltage ratio."""
    zip_idx: NDArray[np.int64]
    """The branches whose power depends on the voltage (ZIP loads); empty when none."""
    zip_v0: NDArray[np.float64]
    """Rated voltage across each ZIP branch, in the units of the node voltages."""
    zip_w: NDArray[np.float64]
    """``(len(zip_idx), 6)`` ZIP weights ``(z_p, i_p, p_p, z_q, i_q, p_q)`` per ZIP branch."""

    def __post_init__(self) -> None:
        n = self.a.size
        if self.b.shape != (n,) or self.s.shape != (n,):
            raise ValueError("a, b and s must be one-dimensional arrays of the same length")
        if self.zip_v0.shape != (self.zip_idx.size,) or self.zip_w.shape != (
            self.zip_idx.size,
            6,
        ):
            raise ValueError("zip_v0 and zip_w must hold one row per ZIP branch")


def branch_currents(table: BranchTable, v: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """The current each branch of ``table`` draws at the node voltages ``v``: ``i = conj(s /
    (V_a - V_b))`` out of ``a`` into ``b``, a ZIP branch's ``s`` at its voltage ratio
    ``|V_a - V_b| / v0``.

    A branch at zero power draws no current, whatever the voltage across it (no 0/0); a branch
    drawing a non-zero power across exactly zero voltage raises
    :class:`BranchSingularityError` — its current is undefined, and dividing would only carry
    NaN through the iteration. No division by zero and no ``RuntimeWarning`` either way.
    """
    grounded = table.b == GROUND
    dv = v[table.a] - np.where(grounded, 0.0, v[np.where(grounded, 0, table.b)])
    zero = (dv == 0) & (table.s != 0)
    if zero.any():
        k = int(np.argmax(zero))
        raise BranchSingularityError(k, int(table.a[k]), int(table.b[k]))
    idle = table.s == 0
    s = table.s
    if table.zip_idx.size:
        s = s.copy()
        z = table.zip_idx
        s[z] = zip_power(s[z], np.abs(dv[z]) / table.zip_v0, table.zip_w)
    return np.asarray(np.conj(s / np.where(idle, 1.0, dv)), dtype=np.complex128)


def node_injections(
    table: BranchTable, currents: NDArray[np.complex128], n_nodes: int
) -> NDArray[np.complex128]:
    """The currents the branches inject into the nodes of a network of ``n_nodes`` nodes:
    ``-i`` at each branch's ``a`` (the current is drawn out of it), ``+i`` at its ``b``; ground
    takes none. Branches sharing a node accumulate. A KCL residual that adds the branch
    currents at ``a`` and subtracts them at ``b`` is the negative of this."""
    out = np.zeros(n_nodes, dtype=np.complex128)
    np.subtract.at(out, table.a, currents)
    grounded = table.b == GROUND
    np.add.at(out, table.b[~grounded], currents[~grounded])
    return out


def zbus_fixed_point(
    compute: Callable[[NDArray[np.complex128]], NDArray[np.complex128]],
    v0: NDArray[np.complex128],
    *,
    tol_pu: float,
    floor_pu: float,
    max_iter: int,
    base: NDArray[np.float64] | None = None,
    min_v_pu: float = 0.0,
) -> tuple[NDArray[np.complex128], int]:
    """The Z-bus fixed point ``V ← compute(V)`` from the no-load voltage ``v0``: the node
    voltages and the iterations it took.

    The iteration stops when no node moves more than ``tol_pu`` in one step — per unit of
    ``base`` where given, of the voltages themselves otherwise — or when the step, below
    ``floor_pu``, stops shrinking (the round-off of the solve: no float64 underflow spin-loop).
    ``ValueError`` when an iterate is non-finite, when one that does not settle drops below
    ``min_v_pu`` in magnitude (0: no floor; for solvers whose current ``conj(s / V)`` is
    singular only at exactly 0 V), or when the iteration does not settle within ``max_iter`` —
    a global cap, never reset by inner events. Every voltage ``compute`` is called with has
    passed the finiteness and ``min_v_pu`` checks.
    """
    if not np.isfinite(v0).all():
        raise ValueError("non-finite initial voltages")
    if min_v_pu > 0.0 and float(np.abs(v0).min(initial=np.inf)) < min_v_pu:
        raise ValueError(f"initial voltage below {min_v_pu:g} pu")
    v = np.asarray(v0, dtype=np.complex128)
    previous = np.inf
    for k in range(1, max_iter + 1):
        new = np.asarray(compute(v), dtype=np.complex128)
        if not np.isfinite(new).all():  # a diverging dispatch: bail out, do not spin
            raise ValueError(f"non-finite voltages in iteration {k}")
        delta = np.abs(new - v)
        if base is not None:
            delta = delta / base
        step = float(delta.max(initial=0.0))
        v = new
        if step <= tol_pu or (step < floor_pu and step >= previous):
            return v, k
        if min_v_pu > 0.0 and float(np.abs(v).min(initial=np.inf)) < min_v_pu:
            raise ValueError(f"voltage below {min_v_pu:g} pu in iteration {k}")
        previous = step
    raise ValueError(f"no fixed point in {max_iter} iterations")
