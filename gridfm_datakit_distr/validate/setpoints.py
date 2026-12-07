"""Setpoint check of a solved operating point.

OpenDSS changes the model of a load or generator outside its voltage window and still reports
convergence. A solution is accepted only if every enabled load and
generator delivers its setpoint:

    |S_delivered - S_set| <= rel_tol * max(|S_set|, 1 VA),   rel_tol = 1e-6,

with ``S_delivered`` the sum of ``CktElement.Powers()`` over the element's conductors (consumed
power; a generator's setpoint is minus its kW + j kvar). PV systems and storage units have no
single setpoint and are not checked.

The delivered power lags the setpoint by about the last voltage update of the solver: measured
0.1 to 1.7 times ``Tolerance``, at most about 3.4 times by a first-order
bound. The check therefore requires ``Tolerance <= rel_tol / 100``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.engine.context import DssContext, complex_from_interleaved

TOLERANCE_MARGIN = 100.0
"""``rel_tol`` must exceed the solver tolerance by this factor."""


@dataclass(frozen=True, slots=True)
class SetpointReport:
    """Delivered power of loads and generators against their setpoints."""

    n_checked: int
    off: tuple[str, ...]
    """Elements off their setpoint (full names)."""
    max_rel: float
    """Largest ``|S_delivered - S_set| / max(|S_set|, 1 VA)``."""
    worst: str
    """Element with the largest relative deviation."""

    def passes(self) -> bool:
        return not self.off


def _check_preconditions(ctx: DssContext, rel_tol: float) -> None:
    api = ctx.api
    with ctx.engine_call("Solution options"):
        mode = int(api.Solution.Mode())
        load_mult = float(api.Solution.LoadMult())
        gen_mult = float(api.Solution.GenMult())
        tolerance = float(api.Solution.Convergence())
    if mode != 0:
        raise ValueError(
            f"the setpoint check needs Snapshot mode (0), the solution is in mode {mode}"
        )
    if load_mult != 1.0 or gen_mult != 1.0:
        raise ValueError(
            f"the setpoint check needs LoadMult = GenMult = 1, got {load_mult}, {gen_mult}"
        )
    if tolerance * TOLERANCE_MARGIN > rel_tol:
        raise ValueError(
            f"solver Tolerance {tolerance:g} is too loose for a setpoint check at {rel_tol:g}: "
            f"use Tolerance <= {rel_tol / TOLERANCE_MARGIN:g}"
        )


def _enabled(ctx: DssContext, cls: str) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Setpoint ``kW + j kvar`` and delivered power (kW + j kvar, summed over the conductors) of
    every enabled element of class ``cls``, in the order of its ``First``/``Next`` walk. One batch
    call of the engine's C-API per quantity, which DSS-Python does not wrap, instead of a few
    calls per element: the same values, bit for bit, 2 (CSIRO n21_f3) to 5 (EDP rural) times
    faster."""
    util = ctx.api._api_util
    lib, ffi = util.lib_unpatched, util.ffi
    ptr, dims = ffi.new("void***"), ffi.new("int32_t[4]")
    lib.Batch_CreateByInt32PropertyS(util.ctx, ptr, dims, cls.encode(), b"enabled", 1)
    batch, n = ptr[0], dims[0]
    try:
        util._check_for_error()
        kw = util.get_float64_array(lib.Batch_GetFloat64S, batch, n, b"kW")
        kvar = util.get_float64_array(lib.Batch_GetFloat64S, batch, n, b"kvar")
        powers = util.get_float64_array(lib.Alt_CEBatch_Get_Powers, batch, n)  # P, Q per conductor
        util._check_for_error()
        sizes = np.array(
            [
                2 * lib.Alt_CE_Get_NumTerminals(e) * lib.Alt_CE_Get_NumConductors(e)
                for e in batch[0:n]
            ],
            dtype=np.intp,
        )
    finally:
        lib.Batch_Dispose(batch)
    s_set = np.empty(n, dtype=np.complex128)
    s_set.real, s_set.imag = kw, kvar
    delivered = np.empty(n, dtype=np.complex128)
    first = np.cumsum(sizes) - sizes
    for size in np.unique(sizes):  # rows of one length, each summed as numpy sums one element
        rows = np.flatnonzero(sizes == size)
        block = complex_from_interleaved(powers[first[rows, None] + np.arange(size)].ravel())
        delivered[rows] = block.reshape(rows.size, -1).sum(axis=1)
    return s_set, delivered


def setpoint_report(ctx: DssContext, *, rel_tol: float = 1e-6) -> SetpointReport:
    """Check that every enabled load and generator of the solved circuit meets its setpoint."""
    _check_preconditions(ctx, rel_tol)
    api = ctx.api
    classes = ((api.Loads, "Load"), (api.Generators, "Generator"))
    with ctx.engine_call("Loads/Generators"):
        loads, generators = _enabled(ctx, "Load"), _enabled(ctx, "Generator")
    # (class, place in its First/Next walk) of each element checked
    where = [(c, j) for c, (s, _) in enumerate((loads, generators)) for j in range(s.size)]
    if not where:
        return SetpointReport(n_checked=0, off=(), max_rel=0.0, worst="")
    target = np.r_[loads[0], -generators[0]] * 1e3  # consumed VA
    delivered = np.r_[loads[1], generators[1]] * 1e3
    d = delivered - target  # hypot as Python's abs(complex); np.abs differs in the last bit
    rel = np.hypot(d.real, d.imag) / np.maximum(np.hypot(target.real, target.imag), 1.0)
    off = np.flatnonzero(~(rel <= rel_tol))  # NaN is off
    k = int(np.argmax(np.where(np.isnan(rel), np.inf, rel)))  # NaN is the worst
    wanted = {where[j] for j in [*off.tolist(), k]}
    names: dict[tuple[int, int], str] = {}
    with ctx.engine_call("Loads/Generators names"):  # only those reported: a second walk
        for c, (cls, prefix) in enumerate(classes):
            i, place = cls.First(), 0
            while i > 0 and len(names) < len(wanted):
                if (c, place) in wanted:
                    names[(c, place)] = f"{prefix}.{cls.Name()}"
                i, place = cls.Next(), place + 1
    return SetpointReport(
        n_checked=len(where),
        off=tuple(names[where[j]] for j in off.tolist()),
        max_rel=float(rel[k]),
        worst=names[where[k]],
    )
