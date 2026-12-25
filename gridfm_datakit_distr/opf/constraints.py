"""The OPF constraint checks, once: pure NumPy, no CasADi, no engine.

The verification of a dispatch (:mod:`gridfm_datakit_distr.opf.verify`), the labelling of a
scenario (:mod:`gridfm_datakit_distr.solve.opf_labeller`) and the evaluation of a predicted
dispatch (:mod:`gridfm_datakit_distr.evaluation.opf`) all score with the functions below, so the
three cannot drift:

- the inverter capability circles and the active/reactive box bounds of the PV, wind, storage
  and dispatchable units (:func:`capability_circle_excess`, :func:`inverter_box_excess`,
  :func:`dg_box_excess`, :func:`bess_box_excess`), each excess per unit of its scale, 0 within
  the bound, infinite on a non-finite output or on an output beyond the round-off tolerance of a
  unit whose scale is 0 (:func:`~gridfm_datakit_distr.opf.support.relative_excess`);
- the bounded voltages, neutral-to-earth caps included (:func:`voltage_excess_pu`,
  :func:`voltage_within_bounds`);
- a storage schedule over the periods of a horizon (:func:`storage_schedule_check`): each
  period's active power within the charge and discharge ratings, its reactive power within the
  reactive limit and the capability circle at that active power, and the energy rebuilt from the
  delivered powers within the usable range at every boundary;
- the transformer thermal ratings and the line ampacities at solved node voltages
  (:func:`transformer_loadings`, :func:`line_loadings`), read from the constraint data pre-built
  per network state (:func:`~gridfm_datakit_distr.opf.support.model_constraints`,
  :class:`~gridfm_datakit_distr.opf.support.OPFBounds`), never refitted inside a per-scenario
  loop.

Importing this module imports neither the engine nor CasADi, and it imports neither ``solve/``
nor ``evaluation/``: it sits directly on :mod:`~gridfm_datakit_distr.opf.support`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.pairs import pair_voltages
from gridfm_datakit_distr.opf.support import (
    TOLERANCE_PU,
    LineThermal,
    OPFBounds,
    TrafoThermalMode,
    TransformerThermal,
    line_thermal,
    rated_lines,
    rated_transformers,
    relative_excess,
    transformer_thermal,
    voltage_excess_at,
)
from gridfm_datakit_distr.scenarios.storage import StorageLimits, energy_trace, terminal_energies

FloatArray = NDArray[np.float64]


def capability_circle_excess(
    p_w: ArrayLike, q_var: ArrayLike, s_rated_va: ArrayLike, zero_tol: float = 0.0
) -> FloatArray:
    """Each unit's ``|p + jq|`` above its rating, per unit of the rating: the inverter capability
    circle of a PV or wind unit, the capability circle of a dispatchable generator; 0 within the
    rating. On a unit rated 0 VA an output up to ``zero_tol`` (VA) is 0, a larger one infinite."""
    p = np.asarray(p_w, dtype=np.float64)
    q = np.asarray(q_var, dtype=np.float64)
    rated = np.asarray(s_rated_va, dtype=np.float64)
    return relative_excess(np.hypot(p, q) - rated, rated, zero_tol)


def inverter_box_excess(
    p_w: ArrayLike,
    q_var: ArrayLike,
    p_avail_w: ArrayLike,
    q_max_var: ArrayLike,
    s_rated_va: ArrayLike,
    zero_tol: float = 0.0,
) -> FloatArray:
    """Each PV or wind unit's excess over its box bounds ``0 <= p <= p_avail`` (W) and
    ``|q| <= q_max`` (var), per unit of its inverter rating (VA); 0 within them."""
    p = np.asarray(p_w, dtype=np.float64)
    q = np.asarray(q_var, dtype=np.float64)
    box = np.max(
        [
            -p,
            p - np.asarray(p_avail_w, dtype=np.float64),
            np.abs(q) - np.asarray(q_max_var, dtype=np.float64),
        ],
        axis=0,
        initial=0.0,
    )
    return relative_excess(box, np.asarray(s_rated_va, dtype=np.float64), zero_tol)


def dg_box_excess(
    p_w: ArrayLike,
    q_var: ArrayLike,
    p_max_w: ArrayLike,
    q_max_var: ArrayLike,
    zero_tol: float = 0.0,
) -> FloatArray:
    """Each dispatchable generator's excess over its box bounds ``0 <= p <= p_max`` (W) and
    ``|q| <= q_max`` (var), per unit of its ``p_max`` (W); 0 within them."""
    p = np.asarray(p_w, dtype=np.float64)
    q = np.asarray(q_var, dtype=np.float64)
    p_max = np.asarray(p_max_w, dtype=np.float64)
    box = np.max(
        [-p, p - p_max, np.abs(q) - np.asarray(q_max_var, dtype=np.float64)],
        axis=0,
        initial=0.0,
    )
    return relative_excess(box, p_max, zero_tol)


def bess_box_excess(
    p_w: ArrayLike,
    q_var: ArrayLike,
    p_set_w: ArrayLike,
    q_max_var: ArrayLike,
    s_rated_va: ArrayLike,
    zero_tol: float = 0.0,
) -> FloatArray:
    """Each storage unit's excess over its box bounds ``p == p_set`` (W, its fixed set-point) and
    ``|q| <= q_max`` (var), per unit of its inverter rating (VA); 0 within them."""
    p = np.asarray(p_w, dtype=np.float64)
    q = np.asarray(q_var, dtype=np.float64)
    box = np.max(
        [
            np.abs(p - np.asarray(p_set_w, dtype=np.float64)),
            np.abs(q) - np.asarray(q_max_var, dtype=np.float64),
        ],
        axis=0,
        initial=0.0,
    )
    return relative_excess(box, np.asarray(s_rated_va, dtype=np.float64), zero_tol)


SCHEDULE_CHECKS = (
    "charge_rating",
    "discharge_rating",
    "capability_circle",
    "reactive_limit",
    "energy_min",
    "energy_max",
)
"""The checks of :func:`storage_schedule_check`: the power ones per unit of the unit's rating
``S``, the energy ones per unit of its capacity."""


@dataclass(frozen=True, slots=True, eq=False)
class ScheduleCheck:
    """A storage schedule against its units' limits (:func:`storage_schedule_check`)."""

    excess: dict[str, FloatArray]
    """Each check of :data:`SCHEDULE_CHECKS` by name: ``(H, n)`` power excesses per unit of the
    rating, ``(H + 1, n)`` energy excesses per unit of the capacity; 0 within the limit."""
    e_j: FloatArray
    """``(H + 1, n)``: the energy (J) at every boundary, rebuilt from the delivered powers."""
    names: tuple[str, ...]
    """The units, in column order."""

    @property
    def max_excess(self) -> float:
        return max((float(np.max(x, initial=0.0)) for x in self.excess.values()), default=0.0)

    @property
    def ok(self) -> bool:
        """Every excess within :data:`~gridfm_datakit_distr.opf.support.TOLERANCE_PU`."""
        return self.max_excess <= TOLERANCE_PU

    @property
    def reason(self) -> str | None:
        """The failed checks, each with its worst unit and period (boundary for the energy);
        None when :attr:`ok`."""
        failed = []
        for name, x in self.excess.items():
            if not np.max(x, initial=0.0) <= TOLERANCE_PU:
                t, u = np.unravel_index(int(np.argmax(x)), x.shape)
                failed.append(f"{name}: {self.names[u]} at {t} by {float(x[t, u]):.2e}")
        return "; ".join(failed) or None


def storage_schedule_check(
    limits: StorageLimits,
    e0_j: ArrayLike,
    dt_s: ArrayLike,
    p_w: ArrayLike,
    q_var: ArrayLike,
    names: Sequence[str],
    zero_tol_va: float = 0.0,
) -> ScheduleCheck:
    """The storage units' schedule ``p_w``, ``q_var`` (``(H, n)``: W, var, positive injected,
    held for ``dt_s`` seconds each, ``(H,)``) from the energies ``e0_j`` (J) against ``limits``:
    the charge rating ``-p <= P_ch_max``, the discharge rating ``p <= P_dis_max``, the circle
    ``|p + jq| <= S`` (which holds ``|p| <= S``), the reactive limit ``|q| <= Q_max``, each per
    unit of ``S`` (a unit rated 0 VA: an output up to ``zero_tol_va`` is 0, a larger one
    infinite), and the energy, rebuilt from the delivered powers (charging the negative part,
    discharging the positive one: one at a time), within ``[E_min, E_max]`` per unit of the
    capacity at every boundary. ``ValueError`` on arrays of the wrong shape."""
    p, q = (np.atleast_2d(np.asarray(a, dtype=np.float64)) for a in (p_w, q_var))
    dt = np.asarray(dt_s, dtype=np.float64).ravel()
    shape = (dt.size, limits.n_units)
    if p.shape != shape or q.shape != shape or len(names) != limits.n_units:
        raise ValueError(f"a schedule of {shape} (periods, units) and {limits.n_units} names, "
                         f"got p {p.shape}, q {q.shape}, {len(names)} names")  # fmt: skip
    lim, s = limits, limits.s_rated_va
    ch, dis = terminal_energies(p.ravel(), np.repeat(dt, shape[1]))
    e = energy_trace(limits.check_energy(e0_j), ch.reshape(shape), dis.reshape(shape),
                     lim.eta_c, lim.eta_d)  # fmt: skip
    cap = lim.e_capacity_j
    excess = {
        "charge_rating": relative_excess(np.maximum(-p - lim.p_ch_max_w, 0.0), s, zero_tol_va),
        "discharge_rating": relative_excess(np.maximum(p - lim.p_dis_max_w, 0.0), s, zero_tol_va),
        "capability_circle": capability_circle_excess(p, q, np.broadcast_to(s, shape), zero_tol_va),
        "reactive_limit": relative_excess(np.maximum(np.abs(q) - lim.q_max_var, 0.0), s,
                                          zero_tol_va),
        "energy_min": np.maximum(lim.e_min_j - e, 0.0) / cap,
        "energy_max": np.maximum(e - lim.e_max_j, 0.0) / cap,
    }  # fmt: skip
    return ScheduleCheck(excess, e, tuple(names))


def voltage_excess_pu(
    v: NDArray[np.complex128],
    pairs: NDArray[np.int64],
    lo_v: FloatArray,
    hi_v: FloatArray,
    nominal_v: FloatArray,
) -> float:
    """Largest excess of ``|V_p - V_n|`` of the ``pairs`` over their bounds ``[lo_v, hi_v]`` (V)
    at node voltages ``v`` (V), per unit of each pair's nominal voltage ``nominal_v`` (V), read
    pre-built from the constraint data; 0 within the bounds."""
    return voltage_excess_at(np.abs(pair_voltages(v, pairs)), lo_v, hi_v, nominal_v)


def voltage_within_bounds(
    v: NDArray[np.complex128], pairs: NDArray[np.int64], lo_v: FloatArray, hi_v: FloatArray
) -> bool:
    """Whether every ``|V_p - V_n|`` of the ``pairs`` at node voltages ``v`` (V) lies within its
    bounds ``[lo_v, hi_v]`` (V)."""
    vpn = np.abs(pair_voltages(v, pairs))
    return bool(np.all((vpn >= lo_v) & (vpn <= hi_v)))


def transformer_loadings(
    items: Sequence[TransformerThermal], v: NDArray[np.complex128], mode: TrafoThermalMode
) -> dict[str, float]:
    """Each transformer's largest loading at node voltages ``v`` (V) in ``mode``, by name: 1 at
    its rating (:meth:`~gridfm_datakit_distr.opf.support.TransformerThermal.loading`)."""
    return {t.name: t.loading(v, mode) for t in items}


def line_loadings(items: Sequence[LineThermal], v: NDArray[np.complex128]) -> dict[str, float]:
    """Each rated line or switch's largest conductor loading at node voltages ``v`` (V), by name:
    1 at its ampacity (:meth:`~gridfm_datakit_distr.opf.support.LineThermal.loading`)."""
    return {line.name: line.loading(v) for line in items}


def bounded_transformers(
    bounds: OPFBounds, model: ElectricalModel
) -> tuple[TransformerThermal, ...]:
    """The rated transformers a check of ``bounds`` covers on the voltages of ``model``: the
    pre-built :attr:`~gridfm_datakit_distr.opf.support.OPFBounds.transformers` when
    :func:`~gridfm_datakit_distr.opf.support.build_bounds` made them from this very model object
    (:attr:`~gridfm_datakit_distr.opf.support.OPFBounds.built_from`), else the rated transformers
    of ``model`` named in
    :attr:`~gridfm_datakit_distr.opf.support.OPFBounds.transformer_names` (bounds built by hand,
    or built from another model, e.g. the variant's apart from a state's)."""
    if bounds.transformers and bounds.built_from is model:
        return bounds.transformers
    names = set(bounds.transformer_names)
    return tuple(
        t for t in (transformer_thermal(e) for e in rated_transformers(model)) if t.name in names
    )


def bounded_lines(bounds: OPFBounds, model: ElectricalModel) -> tuple[LineThermal, ...]:
    """The rated lines and switches a check of ``bounds`` covers on the voltages of ``model``:
    the pre-built :attr:`~gridfm_datakit_distr.opf.support.OPFBounds.lines` when
    :func:`~gridfm_datakit_distr.opf.support.build_bounds` made them from this very model object
    (:attr:`~gridfm_datakit_distr.opf.support.OPFBounds.built_from`), else the rated lines and
    switches of ``model`` named in
    :attr:`~gridfm_datakit_distr.opf.support.OPFBounds.line_names` (bounds built by hand, or
    built from another model)."""
    if bounds.lines and bounds.built_from is model:
        return bounds.lines
    names = set(bounds.line_names)
    return tuple(
        line for line in (line_thermal(e) for e in rated_lines(model)) if line.name in names
    )
