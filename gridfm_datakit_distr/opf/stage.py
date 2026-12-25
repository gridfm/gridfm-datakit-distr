"""One period's AC OPF as a reusable block, and blocks side by side as one Ipopt NLP.

:func:`build_stage` turns :class:`StageData`, the CasADi-free description of one period's NLP
(per-unit network rows, device incidences, bounded voltage pairs, rated rows, objective options),
into an :class:`ACStage`: CasADi functions of that period's own ``x`` and ``p``, laid out by its
:class:`~gridfm_datakit_distr.opf.layout.NLPLayout` — the objective and constraints, their exact
Jacobian and upper-triangle Lagrangian Hessian, the source's active power. The KCL rows and the
rated currents are sparse constants in MX, the device rows SX with derivatives by SX AD: CasADi's
MX AD of the whole ``g`` colours the whole Jacobian (EDP rural: 16.5 s, 2.8 GiB, 387 ms a
Jacobian call), and through SX the KCL Jacobian costs one colour per nonzero of the densest row.

:func:`stage_solver` places stages side by side in one Ipopt NLP: ``x``, ``p`` and ``g`` the
periods' vectors one after the other, the objective the weighted sum of theirs, the Jacobian and
the Hessian block diagonal by construction. One stage of weight 1 is the snapshot OPF of
:class:`~gridfm_datakit_distr.opf.problem.OPFProblem`; a stage is built once per network state
and serves every period at that state.

Requires the ``opf`` extra (CasADi).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, Element
from gridfm_datakit_distr.model.source import SourcePowerAt
from gridfm_datakit_distr.opf.coupling import CouplingBlock
from gridfm_datakit_distr.opf.layout import NLPLayout, StackLayout
from gridfm_datakit_distr.opf.matrices import _incidence, _ScaledSource
from gridfm_datakit_distr.opf.support import FloatArray, ThermalRows, ZIPObjective

IPOPT_OPTIONS: dict[str, Any] = {"tol": 1e-9, "max_iter": 3000, "bound_relax_factor": 0.0}
"""With ``max_wall_time`` from the solver's time limit (a limit hit ends as
``Maximum_WallTime_Exceeded``). Bounds are not relaxed: Ipopt's default relaxes each by 1e-8 of
``max(1, |bound|)``, a relative ``1e-8 (s_base / S)^2`` on an inverter circle in units of the
power base (5.6e-4 on ``|S|`` for 30 kVA under 10 MVA). Writing the circle per unit of the rating
instead cost EDP rural 11 of its 139 solved labels; unrelaxed, 153 of 200 solve (job 130114)."""


@dataclass(frozen=True, slots=True, eq=False)
class StageData:
    """Everything one period's NLP is built from, per unit on each node's base voltage and the
    power base; CasADi-free. The bounds of a solve read the same rows through :attr:`layout`:
    the bounded voltage pairs (phase to neutral, phase to phase, a capped neutral to earth), the
    inverter circles, the rated transformers' power rows and the rated currents (coils and
    terminals, then line and switch conductors) are each one block of ``g``, the rated ones per
    unit of their rating."""

    layout: NLPLayout
    vb: FloatArray
    """Each node's base voltage (V)."""
    pairs: NDArray[np.int64]
    """Phase and neutral node (or second phase) of every bounded voltage."""
    load_incidence: sp.csc_matrix
    """``(n, nlb)``: the load and own-unit branches (:func:`~.matrices._incidence`)."""
    gen_incidence: sp.csc_matrix
    """``(n, ngb)``: the control branches."""
    gen_share: sp.csr_matrix
    """``(ngb, ng)``: each control branch's share of its control's power."""
    circle: NDArray[np.int64]
    """The controls bounded by a circle row."""
    zip_branches: NDArray[np.int64]
    """The load branches of ZIP loads."""
    zip_scale: FloatArray
    """A ZIP branch's ``u`` per unit of its per-unit voltage."""
    zip_weights: FloatArray
    """``(nz, 6)``: each ZIP branch's ``zipv`` weights."""
    source: _ScaledSource
    rated_power: tuple[tuple[Element, ThermalRows], ...]
    """The transformers whose power rows ``(n |V| |I| / rating)^2`` the NLP holds."""
    a_kcl: sp.csr_matrix
    """The KCL, source and closed-switch rows, ``a_kcl x = v_pu b_0 + wr b_1 + wi b_2``."""
    b_kcl: FloatArray
    """``(3, rows)``: the three right-hand sides of :attr:`a_kcl`."""
    m_rated: sp.csc_matrix
    """``(m, n + n_e)``, complex: the rated currents per unit of their limits."""
    source_power_at: SourcePowerAt
    export_split: bool
    zip_objective: ZIPObjective


@dataclass(frozen=True, slots=True, eq=False)
class ACStage:
    """One period's NLP as CasADi functions of its own ``x`` and ``p`` (:attr:`layout`)."""

    layout: NLPLayout
    fg: ca.Function
    """``(x, p) -> (f, g)``: the objective and the constraint vector."""
    jac_g: ca.Function
    """``(x, p) -> (g, dg/dx)``: the exact constraint Jacobian, KCL and rated rows written out."""
    hess_lag: ca.Function
    """``(x, p, sigma, lam_g) -> H``: the upper triangle of the Hessian of
    ``sigma f + lam_g . g``."""
    f: ca.Function
    """``(x, p) -> f`` in SX: the objective alone."""
    p_source: ca.Function
    """``(x, p) -> p_s``: the source's active power (pu), the ``p`` of its cost."""
    n_trafo_power: int
    """Rows of ``g_trafo_power``."""
    n_rated: int
    """Rows of ``g_line``."""


def build_stage(data: StageData) -> ACStage:
    """The CasADi block of ``data``: the device rows and the objective in SX, then the KCL and
    rated-current rows in MX with their derivatives written out (the line rows in SX build
    slower: IEEE 8500 16.1 s, in MX 11.8 s)."""
    layout = data.layout
    x = ca.SX.sym("x", layout.nx)
    par = ca.SX.sym("p", layout.n_par)
    f, h, p_src, n_trafo = _device_rows(data, x, par)
    n, nx = data.vb.size, layout.nx
    m_line = data.m_rated
    n_rated = m_line.shape[0]
    assert layout.n_g == data.a_kcl.shape[0] + h.numel() + n_rated
    xm, pm = ca.MX.sym("x", nx), ca.MX.sym("p", layout.n_par)
    f_m, h_m = ca.Function("fh", [x, par], [f, h])(xm, pm)
    a_keep, b_kcl = _dm(data.a_kcl), data.b_kcl
    kcl = ca.mtimes(a_keep, xm) - pm[layout.p_v_pu] * ca.DM(b_kcl[0])
    g = ca.vertcat(kcl - pm[layout.p_wr] * ca.DM(b_kcl[1])
                   - pm[layout.p_wi] * ca.DM(b_kcl[2]), h_m)  # fmt: skip
    sig, lam_h = ca.SX.sym("sig"), ca.SX.sym("lam_h", h.numel())
    jac_h = ca.Function("jac_h", [x, par], [ca.jacobian(h, x)])
    hess_h = ca.Function(
        "hess_h", [x, par, sig, lam_h], [ca.triu(ca.hessian(sig * f + ca.dot(lam_h, h), x)[0])]
    )
    sig_m, lam_m = ca.MX.sym("sig"), ca.MX.sym("lam_g", layout.n_g)
    jac = ca.vertcat(a_keep, jac_h(xm, pm))
    hess = hess_h(xm, pm, sig_m, lam_m[layout.g_device])
    if n_rated:  # (|I_k| / limit)^2 = (A x)^2 + (B x)^2, from V and I_e
        mv, me = m_line[:, :n], m_line[:, n:]
        pad = sp.csc_matrix((n_rated, layout.x_ier.start - layout.x_vi.stop))
        tail = sp.csc_matrix((n_rated, layout.x_p_exp.stop - layout.x_p_imp.start))
        a = _dm(sp.hstack([mv.real, -mv.imag, pad, me.real, -me.imag, tail]))
        b = _dm(sp.hstack([mv.imag, mv.real, pad, me.imag, me.real, tail]))
        irm, iim = ca.mtimes(a, xm), ca.mtimes(b, xm)
        g = ca.vertcat(g, irm**2 + iim**2)
        jac = ca.vertcat(jac, 2 * (ca.mtimes(ca.diag(irm), a) + ca.mtimes(ca.diag(iim), b)))
        lam = ca.diag(lam_m[layout.g_line])
        hess += ca.triu(2 * (ca.mtimes([a.T, lam, a]) + ca.mtimes([b.T, lam, b])))
    return ACStage(
        layout=layout,
        fg=ca.Function("fg", [xm, pm], [f_m, g]),
        jac_g=ca.Function("jac_g", [xm, pm], [g, jac]),
        hess_lag=ca.Function("hess_lag", [xm, pm, sig_m, lam_m], [hess]),
        f=ca.Function("f", [x, par], [f]),
        p_source=ca.Function("p_source", [x, par], [p_src]),
        n_trafo_power=n_trafo,
        n_rated=n_rated,
    )


def stage_solver(
    stages: Sequence[ACStage],
    weights: Sequence[float],
    time_limit_s: float,
    coupling: CouplingBlock | None = None,
) -> ca.Function:
    """The Ipopt solver of ``stages`` side by side: ``x``, ``p``, ``g`` (and the multipliers)
    each stage's block after the previous one's, the objective ``sum_t weights[t] f_t``, the
    Jacobian and the Lagrangian Hessian the stages' own exact blocks on the diagonal, nothing off
    it. ``time_limit_s``: Ipopt's wall-clock limit of one solve. With a ``coupling`` block its
    ``z``, ``p_c`` and ``g_c`` follow the stages' vectors and its objective adds to theirs: its
    rows' Jacobian reads the stage entries it selects, its Hessian adds to theirs."""
    if not stages or len(stages) != len(weights):
        raise ValueError(f"{len(stages)} stages and {len(weights)} weights: one each, at least one")
    if not all(np.isfinite(w) and w > 0 for w in weights):
        raise ValueError(f"stage weights must be positive and finite, not {list(weights)}")
    stack = StackLayout.of(tuple(s.layout for s in stages))
    c = coupling.layout if coupling is not None else None
    tails = (0, 0, 0) if c is None else (c.nz, c.n_par, c.n_g)
    x = ca.MX.sym("x", stack.x[-1].stop + tails[0])
    p = ca.MX.sym("p", stack.p[-1].stop + tails[1])
    sig, lam = ca.MX.sym("sig"), ca.MX.sym("lam_g", stack.g[-1].stop + tails[2])
    pieces = [
        ca.vertsplit(v, stack.offsets(blocks) + ([blocks[-1].stop + n] if c else []))
        for v, blocks, n in ((x, stack.x, tails[0]), (p, stack.p, tails[1]),
                             (lam, stack.g, tails[2]))
    ]  # fmt: skip
    own = [part[: len(stages)] for part in pieces]
    f: Any = 0
    g, jac, hess = [], [], []
    for s, w, xt, pt, lt in zip(stages, weights, *own, strict=True):
        ft, gt = s.fg(xt, pt)
        f += w * ft
        g.append(gt)
        jac.append(s.jac_g(xt, pt)[1])
        hess.append(s.hess_lag(xt, pt, w * sig, lt))
    jac_all, hess_all = ca.diagcat(*jac), ca.diagcat(*hess)
    if coupling is not None:  # z, p_c, lam_c: the last pieces
        f, g_c, jac_all, hess_all = _coupled(coupling, x, [v[-1] for v in pieces], sig,
                                             (f, jac_all, hess_all))  # fmt: skip
        g.append(g_c)
    g_all = ca.vertcat(*g)
    opts: dict[str, Any] = {"print_time": False, "error_on_fail": False}
    opts["jac_g"] = ca.Function("jac_g", [x, p], [g_all, jac_all])
    opts["hess_lag"] = ca.Function("hess_lag", [x, p, sig, lam], [hess_all])
    opts |= {"ipopt.print_level": 0, "ipopt.sb": "yes"}
    opts |= {f"ipopt.{key}": value for key, value in IPOPT_OPTIONS.items()}
    opts["ipopt.max_wall_time"] = time_limit_s
    return ca.nlpsol("opf", "ipopt", {"x": x, "p": p, "f": f, "g": g_all}, opts)


def _coupled(
    block: CouplingBlock,
    x: ca.MX,
    tails: list[ca.MX],
    sig: ca.MX,
    stages: tuple[Any, ca.MX, ca.MX],
) -> tuple[Any, ca.MX, ca.MX, ca.MX]:
    """The objective, the coupling rows, the Jacobian and the Hessian of the stages' ``stages``
    (objective, Jacobian, Hessian) with ``block`` appended: ``tails`` its ``z``, ``p_c`` and
    ``lam_c``, ``x`` the whole decision vector. The block reads ``y = S x``, ``S`` selecting its
    stage entries and ``z``: its Jacobian rows ``J_c S``, its Hessian ``triu(S^T H_c S)``."""
    z, pc, lam_c = tails
    f, jac, hess = stages
    nx, nz = x.numel(), z.numel()
    rows = np.r_[block.select, np.arange(nx - nz, nx)]
    pick = ca.DM(ca.Sparsity.triplet(rows.size, nx, list(range(rows.size)), rows.tolist()),
                 [1.0] * rows.size)  # fmt: skip
    y = ca.vertcat(x[block.select.tolist()], z)
    f_c, g_c = block.fg(y, pc)
    jac = ca.vertcat(ca.horzcat(jac, ca.MX(jac.size1(), nz)), ca.mtimes(block.jac_g(y, pc), pick))
    h_c = ca.mtimes([pick.T, block.hess_lag(y, pc, sig, lam_c), pick])
    return f + f_c, g_c, jac, ca.diagcat(hess, ca.MX(nz, nz)) + ca.triu(h_c)


def _device_rows(data: StageData, x: ca.SX, par: ca.SX) -> tuple[ca.SX, ca.SX, ca.SX, int]:
    """The objective, the device rows (branch powers, voltage magnitudes, inverter circles, the
    rated transformers' power rows, the import/export split) and the source's active power, in
    SX; and the number of transformer power rows."""
    layout, vb = data.layout, data.vb
    d = _incidence(vb.size, data.pairs, vb).T  # (V_p - V_n) / base_p per pair
    cl, cg = data.load_incidence, data.gen_incidence
    vr, vi = x[layout.x_vr], x[layout.x_vi]
    lr, li = x[layout.x_lr], x[layout.x_li]
    gr, gi = x[layout.x_gr], x[layout.x_gi]
    gp, gq = x[layout.x_gp], x[layout.x_gq]
    isr, isi = x[layout.x_isr], x[layout.x_isi]  # I_s
    ulr, uli = ca.mtimes(_dm(cl.T), vr), ca.mtimes(_dm(cl.T), vi)
    ugr, ugi = ca.mtimes(_dm(cg.T), vr), ca.mtimes(_dm(cg.T), vi)
    dvr, dvi = ca.mtimes(_dm(d), vr), ca.mtimes(_dm(d), vi)
    share = _dm(data.gen_share)
    s = data.source
    v_pu, wr, wi = par[layout.p_v_pu], par[layout.p_wr], par[layout.p_wi]
    er = v_pu * ca.DM(s.e.real) + wr * ca.DM(s.en.real) - wi * ca.DM(s.en.imag)
    ei = v_pu * ca.DM(s.e.imag) + wr * ca.DM(s.en.imag) + wi * ca.DM(s.en.real)
    ks = s.nodes.tolist()
    # Re(V_s^H I_s) at the terminal, or Re(E^H I_s), larger by I_s^H R_s I_s
    vsr, vsi = (vr[ks], vi[ks]) if data.source_power_at == "terminal" else (er, ei)
    p_src = ca.dot(vsr, isr) + ca.dot(vsi, isi)
    f, split = _objective(data, x, par, p_src)
    phases = [_power_loadings2(e, rows, vb, vr, vi) for e, rows in data.rated_power]
    p_l, q_l = ulr * lr + uli * li, uli * lr - ulr * li  # load branch P, Q
    if data.zip_branches.size:  # minus a ZIP branch's f_p(u) P_0, f_q(u) Q_0: rows of 0
        kzip = data.zip_branches.tolist()
        u2 = (ulr[kzip] ** 2 + uli[kzip] ** 2) * ca.DM(data.zip_scale**2)
        u = _zip_magnitude(u2)
        w = [ca.DM(col) for col in data.zip_weights.T]
        fp = w[0] * u2 + w[1] * u + w[2]
        p_l[kzip] = p_l[kzip] - par[layout.p_zip_p] * fp
        q_l[kzip] = q_l[kzip] - par[layout.p_zip_q] * (w[3] * u2 + w[4] * u + w[5])
        if data.zip_objective == "loss_aware":  # minus c1 times the loads' deviation
            f -= par[layout.p_c1][0] * ca.dot(par[layout.p_zip_p], fp - 1)
    circle = data.circle.tolist()
    # gp[[]] is 1x0, which vertcat counts as a row: storage the only controls, no circle at all
    circles = gp[circle] ** 2 + gq[circle] ** 2 if circle else ca.SX(0, 1)
    h = ca.vertcat(
        p_l, q_l,  # load branch P, Q
        ugr * gr + ugi * gi - ca.mtimes(share, gp),  # PV branch p
        ugi * gr - ugr * gi - ca.mtimes(share, gq),  # PV branch q
        dvr**2 + dvi**2,  # |V_p - V_n|^2, then a capped neutral's |V_n|^2
        circles,  # p^2 + q^2 of the circled controls
        *phases,  # (n |V_coil| |I_coil| / rating)^2
        *split,  # p_imp - p_exp - p_src = 0
    )  # fmt: skip
    n_trafo = sum(p.numel() for p in phases)
    assert n_trafo == layout.g_trafo_power.stop - layout.g_trafo_power.start
    return f, h, p_src, n_trafo


def _objective(data: StageData, x: ca.SX, par: ca.SX, p_src: ca.SX) -> tuple[ca.SX, list[ca.SX]]:
    """``sum_k (c2_k p_k^2 + c1_k p_k) + sum_j cq_j q_j^2`` over the source and the controls,
    the source's term on its import and export apart when its cost splits; and the split's row
    ``p_imp - p_exp - p_src`` (none otherwise)."""
    layout = data.layout
    gp, gq = x[layout.x_gp], x[layout.x_gq]
    c1, c2, cq = par[layout.p_c1], par[layout.p_c2], par[layout.p_cq]
    if not data.export_split:
        p_k = ca.vertcat(p_src, gp)
        return ca.dot(c1, p_k) + ca.dot(c2, p_k**2) + ca.dot(cq, gq**2), []
    p_imp, p_exp = x[layout.x_p_imp], x[layout.x_p_exp]  # p_src = p_imp - p_exp, both >= 0
    c1e, c2e = par[layout.p_c1_export], par[layout.p_c2_export]
    f = c2[0] * p_imp**2 + c1[0] * p_imp - c1e * p_exp + c2e * p_exp**2
    c1g = par[layout.p_c1_controls]  # the controls' coefficients, without the source's
    c2g = par[layout.p_c2_controls]  # (empty slices when ng = 0: slice par, not c1)
    f += ca.dot(c1g, gp) + ca.dot(c2g, gp**2) + ca.dot(cq, gq**2)
    return f, [p_imp - p_exp - p_src]


_ZIP_SQRT_EPS = 1e-12
"""Squared-voltage floor of the ZIP loads' ``sqrt`` (:func:`_zip_magnitude`), in pu^2. At
``u2 = 0`` the derivative of ``sqrt(u2)`` is infinite and Ipopt would read NaN derivatives of a
ZIP row there; ``sqrt(u2 + eps)`` keeps it finite (at most ``1 / (2 sqrt(eps))``) while moving
``u`` by about ``eps / 2`` at 1 pu, far below the solver's tolerance."""


def _zip_magnitude(u2: ca.SX) -> ca.SX:
    """``u = sqrt(u2)`` of a ZIP load's branch voltage, guarded at ``u2 = 0``
    (:data:`_ZIP_SQRT_EPS`): the derivative stays finite everywhere, so Ipopt never sees NaN
    derivatives at zero voltage."""
    return ca.sqrt(u2 + _ZIP_SQRT_EPS)


def _power_loadings2(
    element: Element, rows: ThermalRows, vb: FloatArray, vr: ca.SX, vi: ca.SX
) -> ca.SX:
    """``(n |V| |I| / rating)^2`` of every row of a rated transformer with a rating
    (:class:`~gridfm_datakit_distr.opf.support.ThermalRows`), 1 at the rating, the node voltages
    per unit on their bases ``vb``."""
    local = element.local_nodes()
    zero = ca.SX(0)
    ar = ca.vertcat(*[zero if node == GROUND else vb[node] * vr[node] for node in local])  # V
    ai = ca.vertcat(*[zero if node == GROUND else vb[node] * vi[node] for node in local])
    keep = rows.share_va > 0
    c = rows.current[keep] / rows.share_va[keep][:, None]  # A per VA of the row's share
    g, b = _dm(sp.csc_matrix(c.real)), _dm(sp.csc_matrix(c.imag))
    u = _dm(sp.csc_matrix(rows.voltage[keep]))
    ir, ii = ca.mtimes(g, ar) - ca.mtimes(b, ai), ca.mtimes(b, ar) + ca.mtimes(g, ai)
    dr, di = ca.mtimes(u, ar), ca.mtimes(u, ai)
    return (dr**2 + di**2) * (ir**2 + ii**2)


def _dm(a: sp.spmatrix) -> ca.DM:
    """A SciPy sparse matrix as a CasADi sparse ``DM``."""
    a = sp.csc_matrix(a, copy=True)  # .real/.imag share data: eliminate_zeros would rewrite it
    a.eliminate_zeros()
    a.sort_indices()
    sparsity = ca.Sparsity(a.shape[0], a.shape[1], a.indptr.tolist(), a.indices.tolist())
    return ca.DM(sparsity, a.data.tolist())
