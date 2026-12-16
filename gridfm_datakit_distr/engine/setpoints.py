"""Setpoint check of a solved operating point.

OpenDSS changes the model of a load, generator, PV system or storage unit outside its voltage
window and still reports convergence. A solution is accepted only if every enabled one delivers
its setpoint:

    |S_delivered - S_set| <= rel_tol * max(|S_set|, 1 VA),   rel_tol = 1e-6,

with ``S_delivered`` the sum of ``CktElement.Powers()`` over the element's conductors (consumed
power; a generator's, PV system's or storage unit's setpoint is minus its kW + j kvar,
:meth:`~gridfm_datakit_distr.engine.context.DssContext.enabled_outputs`: a PV system's output after
its curves, cut-in and cut-out and ``kVA`` limit, a storage unit's for its state, idling its
idling losses). Below ``vminpu``, above ``vmaxpu`` or held by ``LimitCurrent=yes`` they deliver
less than that, and the check catches it. A load of model ``ZIPV`` (8) has the
setpoint its own ``ZIPV`` gives at its solved terminal voltages (:func:`zip_setpoints`): within
its voltage window OpenDSS follows that polynomial, outside it switches to an impedance (confirmed
by experiment on every connection), which this check catches as for a constant-power load; a pure
constant-impedance load is that impedance on both sides.

The delivered power lags the setpoint by about the last voltage update of the solver: measured
0.1 to 1.7 times ``Tolerance``, at most about 3.4 times by a first-order
bound. The check therefore requires ``Tolerance <= rel_tol / 100``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.engine.context import DssContext, complex_from_interleaved
from gridfm_datakit_distr.model.electrical import zip_power
from gridfm_datakit_distr.model.units import load_v_rated

TOLERANCE_MARGIN = 100.0
"""``rel_tol`` must exceed the solver tolerance by this factor."""
ZIP_MODEL = 8
"""OpenDSS load model ``ZIPV``."""


@dataclass(frozen=True, slots=True)
class SetpointReport:
    """Delivered power of loads, generators, PV systems and storage units against their
    setpoints."""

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


def setpoint_report(ctx: DssContext, *, rel_tol: float = 1e-6) -> SetpointReport:
    """Check that every enabled load, generator, PV system and storage unit of the solved circuit
    meets its setpoint."""
    _check_preconditions(ctx, rel_tol)
    classes = ("Load", "Generator", "PVSystem", "Storage")
    loads, *sources = found = [ctx.enabled_setpoints(cls) for cls in classes]
    # (class, place in its First/Next walk) of each element checked
    where = [(c, j) for c, (s, _) in enumerate(found) for j in range(s.size)]
    if not where:
        return SetpointReport(n_checked=0, off=(), max_rel=0.0, worst="")
    zips = np.flatnonzero(ctx.enabled_load_models() == ZIP_MODEL)
    if zips.size:
        loads = (loads[0].copy(), loads[1])
        loads[0][zips] = zip_setpoints(ctx, zips.tolist())
    target = np.concatenate([loads[0], *(-s for s, _ in sources)]) * 1e3  # consumed VA
    delivered = np.concatenate([loads[1], *(taken for _, taken in sources)]) * 1e3
    d = delivered - target  # hypot as Python's abs(complex); np.abs differs in the last bit
    rel = np.hypot(d.real, d.imag) / np.maximum(np.hypot(target.real, target.imag), 1.0)
    off = np.flatnonzero(~(rel <= rel_tol))  # NaN is off
    k = int(np.argmax(np.where(np.isnan(rel), np.inf, rel)))  # NaN is the worst
    wanted = {where[j] for j in [*off.tolist(), k]}
    names: dict[tuple[int, int], str] = {}
    for c, cls in enumerate(classes):  # only those reported
        places = sorted(j for cc, j in wanted if cc == c)
        if places:
            names.update(zip([(c, j) for j in places], ctx.enabled_names(cls, places), strict=True))
    return SetpointReport(
        n_checked=len(where),
        off=tuple(names[where[j]] for j in off.tolist()),
        max_rel=float(rel[k]),
        worst=names[where[k]],
    )


def zip_setpoints(ctx: DssContext, places: list[int]) -> NDArray[np.complex128]:
    """The power (kW + j kvar) that each enabled load at ``places`` (of
    :meth:`DssContext.enabled_setpoints`'s order, model ``ZIPV``) takes by its ``ZIPV`` at its
    solved terminal voltages: per branch, ``(kW + j kvar) / phases`` scaled as
    :func:`~gridfm_datakit_distr.model.electrical.zip_power` at ``|V_branch| / VBase``. Branches
    as OpenDSS forms them: phase ``i`` to the last conductor for a wye, to the next conductor for
    a delta; ``VBase`` :func:`~gridfm_datakit_distr.model.units.load_v_rated`."""
    api = ctx.api
    out = np.empty(len(places), dtype=np.complex128)
    for j, name in enumerate(ctx.enabled_names("Load", places)):
        with ctx.engine_call(f"ZIPV of {name}"):
            api.Loads.Name(name.split(".", 1)[1])  # also the active circuit element
            zipv = np.asarray(api.Loads.ZipV(), dtype=np.float64)
            kv, phases, delta = float(api.Loads.kV()), int(api.Loads.Phases()), api.Loads.IsDelta()
            s0 = complex(api.Loads.kW(), api.Loads.kvar())
            v = complex_from_interleaved(np.asarray(api.CktElement.Voltages(), dtype=np.float64))
        k = np.arange(phases)
        dv = v[k] - v[(k + 1) % v.size] if delta else v[k] - v[-1]
        share = np.full(phases, s0 / phases, dtype=np.complex128)
        r = np.abs(dv) / load_v_rated(kv, phases, delta)
        out[j] = zip_power(share, r, zipv[:6]).sum()
    return out
