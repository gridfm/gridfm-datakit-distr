"""Analytic Jacobians ``Dh(V)`` of compiled measurement operators, sparse or dense.

Principle. Every channel reads one real component of a complex quantity ``x(V)``
(:mod:`~gridfm_datakit_distr.measurements.operators`) whose differential, for a complex
perturbation ``dV = dV_re + j dV_im``, has the Wirtinger form ``dx = F dV + G conj(dV)``:

- a voltage or current is linear, ``x = L V``: ``F = L``, ``G = 0``;
- a power is ``x = sum_r (a_r V) conj(b_r V)`` (rows ``a_r``, ``b_r`` of the compiled ``a``,
  ``b``, summed by ``gather``): by the product rule ``F = sum_r conj(b_r V) a_r`` and
  ``G = sum_r (a_r V) conj(b_r)``.

The reading's differential is ``dh = Re(s dx)``, times the channel's sign, with ``s = 1`` for the
real part, ``s = -j`` for the imaginary part and ``s = conj(x) / |x|`` for the magnitude
(``d|x| = Re(conj(x) dx) / |x|``). Since ``F dV + G conj(dV) = (F + G) dV_re + j (F - G) dV_im``,
every row is

    dh/dV_re = Re(s (F + G)),    dh/dV_im = -Im(s (F - G)).

The magnitude of ``x = 0`` has no derivative: a magnitude channel read at ``|x| <= mag_floor``
gets a zero row and is reported in :attr:`JacobianResult.undefined_channels`, never NaN.

Coordinates. Columns ``[0, n)`` are ``Re V``, ``[n, 2 n)`` are ``Im V`` (V), as
:class:`~gridfm_datakit_distr.state_estimation.constraints.StateCoordinates` stacks them; with
``v_scale`` the derivatives are with respect to ``x = [Re V / v_scale; Im V / v_scale]``, each
column block multiplied by ``v_scale``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.operators import _IM, _MAG, CompiledOperators

DEFAULT_MAG_FLOOR = 1e-12
"""Magnitude (V or A) at or below which a magnitude channel's derivative is undefined."""


@dataclass(frozen=True, slots=True, eq=False)
class JacobianResult:
    """The Jacobian of the selected channels at one voltage point."""

    matrix: sp.csr_matrix
    """``(n_selected, 2 n_nodes)`` float64: one row per selected channel, in layout order."""
    undefined_channels: tuple[int, ...]
    """Layout indices of the selected magnitude channels read at ``|x| <= mag_floor``; their
    rows are zero."""


def sparse_jacobian(
    compiled: CompiledOperators,
    v: NDArray[np.complex128],
    *,
    v_scale: NDArray[np.float64] | None = None,
    mask: NDArray[np.bool_] | None = None,
    mag_floor: float = DEFAULT_MAG_FLOOR,
) -> JacobianResult:
    """``Dh(v)`` as CSR (module doc): with respect to ``[Re V; Im V]`` (V), or to the scaled
    coordinates when ``v_scale`` (V, ``(n_nodes,)``) is given; the rows of the channels where
    ``mask`` (``(n_channels,)``) is True only, the others never computed."""
    v = _vector(v, compiled.n_nodes, "voltages")
    if not (np.isfinite(mag_floor) and mag_floor >= 0):
        raise ValueError(f"mag_floor must be finite and >= 0, got {mag_floor}")
    keep = _mask(compiled, mask)
    lin = np.flatnonzero(keep[compiled.linear_rows])
    pwr = np.flatnonzero(keep[compiled.power_rows])
    linear = compiled.linear[lin]
    gather = compiled.gather[pwr]
    av = compiled.a @ v
    conj_bv = np.conj(compiled.b @ v)
    f = gather @ sp.diags(conj_bv) @ compiled.a
    g = gather @ sp.diags(av) @ compiled.b.conj()
    rows = np.concatenate((compiled.linear_rows[lin], compiled.power_rows[pwr]))
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    x = np.concatenate((linear @ v, gather @ (av * conj_bv)))[order]
    plus = sp.csr_matrix(sp.vstack((linear, f + g), format="csr")[order])
    minus = sp.csr_matrix(sp.vstack((linear, f - g), format="csr")[order])
    s, undefined = _reading_weights(compiled, rows, x, mag_floor)
    weight = sp.diags(s)
    matrix = sp.hstack(((weight @ plus).real, -(weight @ minus).imag), format="csr")
    if v_scale is not None:
        scale = np.asarray(v_scale, dtype=np.float64)
        if scale.shape != (compiled.n_nodes,) or not (np.isfinite(scale) & (scale > 0)).all():
            raise ValueError(f"v_scale must be {compiled.n_nodes} finite positive voltages")
        matrix = matrix @ sp.diags(np.concatenate((scale, scale)))
    out = sp.csr_matrix(matrix, dtype=np.float64)
    out.eliminate_zeros()
    return JacobianResult(out, tuple(int(i) for i in rows[undefined]))


def dense_jacobian(
    compiled: CompiledOperators,
    v: NDArray[np.complex128],
    *,
    v_scale: NDArray[np.float64] | None = None,
    mask: NDArray[np.bool_] | None = None,
    mag_floor: float = DEFAULT_MAG_FLOOR,
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """:func:`sparse_jacobian` as a dense array, with its undefined channels."""
    result = sparse_jacobian(compiled, v, v_scale=v_scale, mask=mask, mag_floor=mag_floor)
    return np.asarray(result.matrix.toarray(), dtype=np.float64), result.undefined_channels


def directional_derivative(
    compiled: CompiledOperators,
    v: NDArray[np.complex128],
    dv: NDArray[np.complex128],
    *,
    mag_floor: float = DEFAULT_MAG_FLOOR,
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """``Dh(v)[dv]``: every channel's first-order change for the voltage change ``dv`` (V),
    with the undefined channels (their entries 0)."""
    dv = _vector(dv, compiled.n_nodes, "voltage change")
    result = sparse_jacobian(compiled, v, mag_floor=mag_floor)
    step = np.concatenate((dv.real, dv.imag))
    return np.asarray(result.matrix @ step, dtype=np.float64), result.undefined_channels


def _vector(value: NDArray[np.generic], n: int, name: str) -> NDArray[np.complex128]:
    out = np.asarray(value, dtype=np.complex128)
    if out.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _mask(compiled: CompiledOperators, mask: NDArray[np.bool_] | None) -> NDArray[np.bool_]:
    n = len(compiled.channel_ids)
    if mask is None:
        return np.ones(n, dtype=np.bool_)
    out = np.asarray(mask)
    if out.dtype != np.bool_ or out.shape != (n,):
        raise ValueError(f"mask must be a boolean array of shape ({n},)")
    return out


def _reading_weights(
    compiled: CompiledOperators,
    rows: NDArray[np.int64],
    x: NDArray[np.complex128],
    mag_floor: float,
) -> tuple[NDArray[np.complex128], NDArray[np.bool_]]:
    """Per selected channel, ``sign * s`` (module doc), and which magnitudes are undefined."""
    component = compiled.component[rows]
    size = np.abs(x)
    magnitude = component == _MAG
    undefined = magnitude & (size <= mag_floor)
    s = np.where(component == _IM, -1j, 1.0 + 0j)
    defined = magnitude & ~undefined
    s[defined] = np.conj(x[defined]) / size[defined]
    s[undefined] = 0.0
    return np.asarray(s * compiled.sign[rows], dtype=np.complex128), undefined
