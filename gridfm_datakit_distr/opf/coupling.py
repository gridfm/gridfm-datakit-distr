"""The coupling block of a horizon's NLP: what ties its periods together.

The block (:class:`CouplingBlock`, laid out by
:class:`~gridfm_datakit_distr.opf.layout.CouplingLayout`) reads a few entries of the stacked
periods' ``x`` — each storage unit's active and reactive power and each ramped DG's active power
in every period — and its own variables ``z``: the storage units' charging and discharging powers
and their energies at the ``H + 1`` boundaries. Its rows, per unit of the power base and energies
per unit of the power base for one hour (:mod:`~gridfm_datakit_distr.opf.temporal`):

- ``P[t] - (P_dis[t] - P_ch[t]) = 0``: a unit's power at its terminals is its discharging power
  minus its charging power;
- ``P[t]^2 + Q[t]^2 <= S^2``: its inverter's capability circle at the chosen active power;
- ``E[t + 1] - E[t] - dt_h[t] (eta_c P_ch[t] - P_dis[t] / eta_d) = 0``: its energy balance;
- each ramped DG's ``P[0]``, then ``P[t] - P[t - 1]``, bounded by its ramp rates;
- ``E[H] - E[0]`` of a cyclic terminal rule.

Its objective is the throughput price and the terminal value, both linear. The block is small:
its derivatives come from SX AD of the whole block, exact. :func:`~gridfm_datakit_distr.opf.stage.
stage_solver` appends it after the periods' own blocks, which it leaves unchanged.

Requires the ``opf`` extra (CasADi).
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.opf.layout import CouplingLayout
from gridfm_datakit_distr.opf.support import FloatArray

IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class CouplingBlock:
    """The coupling's rows and objective as CasADi functions of ``y = [x[select]; z]``, ``x`` the
    stacked periods' decision vector, ``z`` the block's own (:attr:`layout`), and of its
    parameters ``p_c``."""

    layout: CouplingLayout
    select: IntArray
    """The entries of the stacked periods' ``x`` the block reads, increasing."""
    fg: ca.Function
    """``(y, p_c) -> (f_c, g_c)``: the block's objective and rows."""
    jac_g: ca.Function
    """``(y, p_c) -> dg_c/dy``."""
    hess_lag: ca.Function
    """``(y, p_c, sigma, lam_c) -> H``: the Hessian of ``sigma f_c + lam_c . g_c`` in ``y``,
    full (symmetric)."""

    def y(self, x_stack: FloatArray, z: FloatArray) -> FloatArray:
        """The block's ``y`` at the stacked periods' ``x_stack`` and its own ``z``."""
        return np.r_[x_stack[self.select], z]


def build_coupling(
    layout: CouplingLayout, bess_p: IntArray, bess_q: IntArray, dg_p: IntArray
) -> CouplingBlock:
    """The block of ``layout``; ``bess_p``, ``bess_q``: ``(H, n)``, where each coupled storage
    unit's active and reactive power of each period sits in the stacked ``x``; ``dg_p``:
    ``(H, m)``, each ramped DG's active power."""
    h, n = layout.horizon, layout.n_bess
    if bess_p.shape != (h, n) or bess_q.shape != (h, n) or dg_p.shape != (h, layout.n_dg):
        raise ValueError(
            f"unit positions {bess_p.shape}, {bess_q.shape}, {dg_p.shape} do not match the "
            f"layout's {h} periods, {n} units and {layout.n_dg} DG"
        )
    select = np.unique(np.concatenate([bess_p.ravel(), bess_q.ravel(), dg_p.ravel()]))
    y = ca.SX.sym("y", select.size + layout.nz)
    par = ca.SX.sym("p", layout.n_par)
    z = y[select.size :]

    def x_at(index: IntArray) -> ca.SX:
        return y[np.searchsorted(select, index).tolist()]

    dt_h, eta_c, inv_eta_d = par[layout.p_dt_h], par[layout.p_eta_c], par[layout.p_inv_eta_d]
    f: ca.SX = ca.SX(0)
    link, circle, energy, ramp = [], [], [], []
    for t in range(h):
        if n:
            p, q = x_at(bess_p[t]), x_at(bess_q[t])
            ch, dis = z[layout.ch(t)], z[layout.dis(t)]
            link.append(p - (dis - ch))
            circle.append(p**2 + q**2)
            step = dt_h[t] * (eta_c * ch - inv_eta_d * dis)
            energy.append(z[layout.e(t + 1)] - z[layout.e(t)] - step)
            f += dt_h[t] * par[layout.p_use][t] * ca.sum1(ch + dis)
        if layout.n_dg:
            ramp.append(x_at(dg_p[t]) - (x_at(dg_p[t - 1]) if t else 0))
    gained = z[layout.e(h)] - z[layout.e(0)]
    terminal = [gained] if layout.g_terminal.stop > layout.g_terminal.start else []
    if n:
        f -= ca.dot(par[layout.p_value], gained)
    g = ca.vertcat(*link, *circle, *energy, *ramp, *terminal)
    assert g.numel() == layout.n_g
    sig, lam = ca.SX.sym("sig"), ca.SX.sym("lam_g", layout.n_g)
    hess = ca.hessian(sig * f + ca.dot(lam, g), y)[0]
    return CouplingBlock(
        layout=layout,
        select=select,
        fg=ca.Function("coupling_fg", [y, par], [f, g]),
        jac_g=ca.Function("coupling_jac_g", [y, par], [ca.jacobian(g, y)]),
        hess_lag=ca.Function("coupling_hess_lag", [y, par, sig, lam], [hess]),
    )
