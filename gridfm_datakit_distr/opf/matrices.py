"""The CasADi-free assembly helpers of the OPF NLP of
:mod:`gridfm_datakit_distr.opf.problem`: the scaled source, the closed switches in impedance
form, the incidence and branch-current matrices, the zone rows that write a capacitively tied
zone's common-mode error, the rated lines' and transformers' current matrices, the flat start,
and the small branch-table and vector helpers they share.

Pure NumPy/SciPy and model data: no CasADi, no engine, so this module stays importable without
the ``opf`` extra. :mod:`gridfm_datakit_distr.opf.problem` re-exports these names for backward
compatibility.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.model.source import Source
from gridfm_datakit_distr.model.topology import is_open
from gridfm_datakit_distr.opf.support import FloatArray, ThermalRows


@dataclass(frozen=True, slots=True, eq=False)
class _ScaledSource:
    """The source the NLP sees, per unit: its nodes, admittance ``Y_s`` (on the nodes' bases and
    the power base), ideal voltages ``e`` at 1 pu and their negative sequence ``en``."""

    nodes: NDArray[np.int64]
    ys: NDArray[np.complex128]
    e: NDArray[np.complex128]
    en: NDArray[np.complex128]


def _branch_currents(
    v: NDArray[np.complex128],
    vb: FloatArray,
    branches: NDArray[np.int64],
    power: ArrayLike,
    at_voltage: Callable[[NDArray[np.complex128], NDArray[np.complex128]], None] | None = None,
) -> NDArray[np.complex128]:
    """Per-unit branch currents at per-unit node voltages ``v`` for devices of per-unit powers
    ``power`` (an equal share per branch), as the NLP defines them; ``at_voltage(share, dv)``
    turns the shares into the powers at the branch voltages ``dv`` in place (ZIP loads)."""
    s = np.asarray(power, dtype=np.complex128)
    owner = branches[:, 2]
    counts = np.bincount(owner, minlength=s.size)
    a, b = branches[:, 0], branches[:, 1]
    ground = b == GROUND
    vb_b = np.where(ground, 1.0, vb[np.maximum(b, 0)])
    dv = v[a] - np.where(ground, 0.0, vb_b / vb[a] * v[np.maximum(b, 0)])
    share = s[owner] / counts[owner]
    if at_voltage is not None:
        at_voltage(share, dv)
    return np.asarray(np.conj(share / dv), dtype=np.complex128)


def _own_units(model: ElectricalModel, names: Sequence[str]) -> list[Element]:
    """The enabled generators, PV systems and storage units ``names``, in that order;
    ``ValueError`` on any other name."""
    units = {e.name: e for e in model.elements
             if e.enabled and e.element_class in ("generator", "pvsystem", "storage")}  # fmt: skip
    unknown = [name for name in names if name not in units]
    if unknown:
        raise ValueError(f"fixed_der: {', '.join(unknown[:3])} not an enabled generator, PV "
                         "system or storage unit")  # fmt: skip
    return [units[name] for name in names]


def _branches(model: ElectricalModel, devices: list[Element]) -> NDArray[np.int64]:
    """``(m, 3)``: the two nodes of every branch of the devices and the device's position."""
    rows = []
    for j, e in enumerate(devices):
        branches = unit_branches(model, e)
        if branches is None:  # unsupported_reason has refused the network
            raise ValueError(f"{e.name}: connection not covered")
        rows += [(a, b, j) for a, b in branches]
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def _shares(branches: NDArray[np.int64], n_devices: int) -> sp.csr_matrix:
    """``(branches, devices)``: 1 / (number of branches of the device) where the branch is its."""
    owner = branches[:, 2]
    counts = np.bincount(owner, minlength=n_devices)
    return sp.csr_matrix(
        (1.0 / counts[owner], (np.arange(len(owner)), owner)), shape=(len(owner), n_devices)
    )


def _zone_rows(
    a: sp.csr_matrix, zones: Sequence[Sequence[int]], vb: FloatArray, n: int
) -> sp.csr_matrix:
    """The KCL matrix ``a`` (real form, the real parts of the ``n`` complex rows first, then
    the imaginary parts) with the rows of each zone's
    first node ``k`` replaced by the zone's net current, the sum of its rows in amperes (weights
    ``vb[k] / vb[i]``), over its common-mode self-admittance ``y_cm`` (the net current of a unit
    shift of every voltage of the zone): the row's residual is the zone's common-mode voltage
    error, per unit of ``vb[k]``. An invertible row operation: the same solutions.

    In a :func:`~gridfm_datakit_distr.model.ground.capacitive_zones` zone the common mode hangs
    on a weak shunt alone. Ipopt scales each row down to a largest gradient of 100 and asks the
    scaled rows to meet its tolerance, so a KCL row of coefficients up to 7.8e4 (IEEE 37, power
    base 100 kVA) does not see a common-mode shift below 2.6e-6 pu; such residuals moved the
    common mode by up to 9e-6 pu, beyond the verification's 1e-6. In the net-current row series
    admittances and two-node device branches cancel, and over ``y_cm`` (0.067 pu there) its
    tolerance bounds the common-mode error at 1e-9 pu, however weak the shunt (up to the
    rounding of the series terms that cancel)."""
    if not zones:
        return a
    keep = np.ones(2 * n)
    rows, cols, vals = [], [], []
    for zone in zones:
        z = np.asarray(zone, dtype=np.int64)
        k = int(z[0])
        w = vb[k] / vb[z]  # amperes and volts on k's base
        y_cm = w @ (a[z][:, z] + 1j * a[n + z][:, z]).toarray() @ w
        keep[[k, n + k]] = 0.0
        rows += [np.full(z.size, k), np.full(z.size, n + k)]
        cols += [z, n + z]
        vals += [w / abs(y_cm)] * 2
    data = (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))
    t = sp.diags(keep, format="csr") + sp.csr_matrix(data, shape=(2 * n, 2 * n))
    return sp.csr_matrix(t @ a)


def _trafo_current_matrix(
    rated: Sequence[tuple[Element, ThermalRows]], vb: FloatArray, n: int
) -> sp.csc_matrix:
    """``(m, n)``, complex: the coil and terminal currents of the rated transformers per unit of
    their rated currents (:class:`~gridfm_datakit_distr.opf.support.ThermalRows`), from the node
    voltages per unit of their bases ``vb``. No row where the rating is 0 (no limit); of rows
    parallel to within :data:`PARALLEL_REL` (a two-winding transformer's coils without
    magnetising current carry the same loading) the largest alone: the same constraint twice
    would leave the constraint Jacobian rank-deficient where it binds."""
    blocks = []
    for e, rows in rated:
        keep = rows.rated_a() > 0  # a winding rated 0: no limit
        loc = np.array(e.local_nodes(), dtype=np.int64)
        on = loc >= 0  # ground: no voltage
        nodes, at = np.unique(loc[on], return_inverse=True)
        m = np.zeros((int(keep.sum()), nodes.size), dtype=np.complex128)
        scaled = rows.current[keep][:, on] * vb[loc[on]] / rows.rating_a[keep][:, None]
        np.add.at(m.T, at, scaled.T)  # positions on one node add up
        m = _largest_of_parallel(m)
        at_rows = (np.repeat(np.arange(len(m)), nodes.size), np.tile(nodes, len(m)))
        blocks.append(sp.csr_matrix((m.ravel(), at_rows), shape=(len(m), n)))
    return sp.vstack(blocks, format="csc") if blocks else sp.csc_matrix((0, n), dtype=complex)


PARALLEL_REL = 1e-9
"""Distance of two unit rated-current rows (up to a complex factor) at which they count as
parallel (:func:`_trafo_current_matrix`)."""


def _largest_of_parallel(m: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """The rows of ``m`` without zero rows and without any row parallel (:data:`PARALLEL_REL`)
    to a row of larger norm, or of equal norm earlier: ``|r V| <= 1`` for the row kept implies it
    for the rows dropped, up to that distance."""
    norm = np.linalg.norm(m, axis=1)
    order = [k for k in np.argsort(-norm, kind="stable").tolist() if norm[k] > 0]
    kept: list[NDArray[np.complex128]] = []
    rows: list[int] = []
    for k in order:
        u = m[k] / norm[k]
        if all(np.linalg.norm(u - np.vdot(j, u) / max(abs(np.vdot(j, u)), 1e-300) * j)
               > PARALLEL_REL for j in kept):  # fmt: skip
            kept.append(u)
            rows.append(k)
    return m[sorted(rows)]


def _closed_switches(model: ElectricalModel) -> list[Element]:
    """The switches written in impedance form, in element order: every enabled ``switch``
    (OpenDSS's ``Switch=yes`` lines, whatever their impedance) that is closed (not
    :func:`~gridfm_datakit_distr.model.topology.is_open`), with two terminals, no conductor at
    ground and a series block ``Y_e = -Yprim_ab = -Yprim_ba`` of full rank, so that
    ``Z_e = Y_e^-1`` exists and the impedance form is the same element. Any other switch stays an
    admittance, as every other element: exact too, only stiffer."""
    found = []
    for e in model.pd_elements():
        if e.element_class != "switch" or e.n_terminals != 2 or is_open(e):
            continue
        assert e.yprim is not None  # pd_elements checked it
        m, y = e.n_conductors, e.yprim
        if GROUND in e.local_nodes() or not np.array_equal(y[:m, m:], y[m:, :m]):
            continue
        if np.linalg.matrix_rank(y[:m, m:]) == m:
            found.append(e)
    return found


def _shunt_yprim(element: Element) -> NDArray[np.complex128]:
    """The Yprim of a two-terminal element without its series part ``-Yprim_ab``: its shunts
    ``Yprim_aa + Yprim_ab`` and ``Yprim_bb + Yprim_ba`` (zero for a switch without capacitance),
    with ``Yprim_ab = Yprim_ba``; no series term is subtracted, none is left by rounding."""
    assert element.yprim is not None
    m, y = element.n_conductors, element.yprim
    shunt = np.zeros_like(y)
    shunt[:m, :m] = y[:m, :m] + y[:m, m:]
    shunt[m:, m:] = y[m:, m:] + y[m:, :m]
    return shunt


def _shunts_only(model: ElectricalModel, elements: Sequence[Element]) -> ElectricalModel:
    """``model`` with each of ``elements`` reduced to its shunts (:func:`_shunt_yprim`)."""
    if not elements:
        return model
    names = {e.name for e in elements}
    return replace(
        model,
        elements=[replace(e, yprim=_shunt_yprim(e)) if e.name in names else e
                  for e in model.elements],
    )  # fmt: skip


def _line_current_matrix(
    lines: Sequence[Element],
    vb: FloatArray,
    n: int,
    series: dict[str, int],
    s_base_va: float,
    n_e: int,
) -> sp.csc_matrix:
    """``(m, n + n_e)``, complex: the conductor currents of ``lines`` per unit of their ampacity,
    ``I / rating_a``, from the node voltages per unit of their bases ``vb`` and the ``n_e``
    switch currents ``I_e`` per unit of their first nodes' bases (power base ``s_base_va``): a
    closed switch in impedance form (its first conductor at ``series[name]``) carries ``±I_e``
    plus its shunt's current, any other element ``Yprim V``. One row per conductor at both ends;
    at one end only for a two-terminal element without shunt admittance (its ends carry opposite
    currents: the same constraint twice would leave the constraint Jacobian rank-deficient where
    it binds); no row where the current is zero (no coupling to a node)."""
    rows, cols, vals = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0, complex)]
    m = 0
    for e in lines:
        assert e.yprim is not None
        assert e.rating_a
        first = series.get(e.name)
        y = e.yprim if first is None else _shunt_yprim(e)
        loc = np.array(e.local_nodes(), dtype=np.int64)
        keep = loc >= 0  # ground: no voltage
        nodes = loc[keep]
        ym = y[:, keep] * (vb[nodes][None, :] / e.rating_a)
        c = e.n_conductors
        if first is not None:  # +I_e at the first end, -I_e at the second (A per pu: s / vb_a)
            amps = np.diag(s_base_va / vb[loc[:c]] / e.rating_a)
            ym = np.hstack([ym, np.vstack([amps, -amps])])
            nodes = np.r_[nodes, n + first + np.arange(c)]
        if e.n_terminals == 2 and np.array_equal(y[:c], -y[c:]):
            ym = ym[:c]
        ym = ym[np.any(ym != 0, axis=1)]
        k = len(nodes)
        rows.append(np.repeat(np.arange(m, m + len(ym)), k))
        cols.append(np.tile(nodes, len(ym)))
        vals.append(ym.ravel())
        m += len(ym)
    data = (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))
    return sp.csc_matrix(data, shape=(m, n + n_e))


def _incidence(n: int, ends: NDArray[np.int64], vb: FloatArray) -> sp.csc_matrix:
    """``n x m``: +1 at the first node ``a`` of each pair, ``-vb[b] / vb[a]`` at its second ``b``
    (-1 on one voltage level); nothing at ground. Its transpose gives ``(V_a - V_b) / vb[a]`` in
    per unit; its columns put a current per unit of ``vb[a]`` into the per-unit KCL rows."""
    ends = ends[:, :2]
    m = len(ends)
    a, b = ends[:, 0], ends[:, 1]
    keep = b != GROUND
    rows = np.r_[a, b[keep]]
    cols = np.r_[np.arange(m), np.arange(m)[keep]]
    vals = np.r_[np.ones(m), -vb[b[keep]] / vb[a[keep]]]
    return sp.csc_matrix((vals, (rows, cols)), shape=(n, m))


def _flat_start(
    model: ElectricalModel, source: Source, e: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Per node, the ideal source voltage of its conductor (pu of the node's base, at 1 pu): the
    source's angle and 1 pu on every phase node, 0 on neutrals."""
    by_conductor = {
        model.nodes[int(i)].conductor: ek for i, ek in zip(source.nodes, e, strict=True)
    }
    # A centre-tap secondary has two opposite legs. Starting both at zero makes the
    # derivative of a ZIP load's voltage magnitude undefined at the first iteration.
    by_conductor.setdefault("s1", e[0])
    by_conductor.setdefault("s2", -by_conductor["s1"])
    return np.array([by_conductor.get(node.conductor, 0.0) for node in model.nodes], dtype=complex)


def _vector(values: ArrayLike, n: int, name: str) -> FloatArray:
    out = np.asarray(values, dtype=np.float64).ravel()
    if out.shape != (n,):
        raise ValueError(f"{name}: expected {n} values, got {out.size}")
    return out
