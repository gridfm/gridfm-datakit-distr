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

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.pairs import pair_voltages
from gridfm_datakit_distr.opf.support import (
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
