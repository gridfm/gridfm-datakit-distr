"""The input frame of one solve and its application to an engine context (B13 A06, A09).

:class:`InputFrame` is the immutable per-step input frame: load P/Q, DER set-points, source
magnitude and angle data, in W and var. :func:`set_setpoints` applies it to an engine
(:meth:`~gridfm_datakit_distr.solve.frozen.apply_frame_to` wraps it with the per-context
indices); :func:`add_negative_sequence_source` and :func:`negative_sequence_current` build the
current source that gives a voltage source its negative sequence. Factored out of
``solve/pf_batch.py`` so the snapshot runner and the QSTS runner share one application path
(B13 A09); ``solve/pf_batch.py`` re-exports everything here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.source import Source, negative_sequence, vsource_of
from gridfm_datakit_distr.model.units import ALPHA
from gridfm_datakit_distr.scenarios.der import PVDraw, WindDraw

__all__ = [
    "NEG_SEQUENCE_SOURCE",
    "InputFrame",
    "add_negative_sequence_source",
    "der_setpoints",
    "negative_sequence_current",
    "set_setpoints",
]


NEG_SEQUENCE_SOURCE = "source_neg_seq"
"""Name of the ``Isource`` that gives the voltage source its negative sequence."""


def add_negative_sequence_source(ctx: DssContext, model: ElectricalModel) -> Source:
    """Add to the compiled circuit of ``model`` the current source that gives its voltage source
    a negative sequence, and return the voltage source (:func:`read_source`).

    A Thevenin source ``E_1 + E_2`` behind ``Y_s`` injects ``Y_s (E_1 + E_2 - V)``; the Vsource
    injects ``Y_s (E_1 - V)``, so an ideal current source at the same nodes injecting
    ``I_2 = Y_s E_2`` completes it, with no node and no admittance added. For a
    negative-sequence ``E_2`` and a source built from sequence impedances ``I_2`` is a balanced
    negative-sequence set: one ``Isource ... sequence=neg``, zero until
    :func:`negative_sequence_current` sets it. Added after the extraction, which does not take
    it: the model keeps one source. The system Y is rebuilt right away, as compiled: a new element
    makes the next solve rebuild it with the generators' admittances at that solve's setpoints,
    and every later solve would iterate on that matrix (OpenDSS rebuilds them only then), so the
    iterations would depend on the scenario solved first and diverge after one at high PV output.
    ``ValueError`` unless the source has three conductors and an admittance that keeps the
    sequences apart."""
    source = read_source(ctx, model)
    i = source.y_s @ negative_sequence(source.e_v)
    neg = (i[0] + ALPHA**2 * i[1] + ALPHA * i[2]) / 3
    if max(abs(i.sum()) / 3, abs(i[0] + ALPHA * i[1] + ALPHA**2 * i[2]) / 3) > 1e-9 * abs(neg):
        raise ValueError(f"{model.variant_id}: the source admittance couples the sequences")
    vs = vsource_of(model)
    ctx.activate_element(vs.name)
    with ctx.engine_call(f"CktElement.BusNames {vs.name}"):
        bus1 = str(ctx.api.CktElement.BusNames()[0])
    name = f"Isource.{NEG_SEQUENCE_SOURCE}"
    ctx.command(f"New {name} bus1={bus1} phases=3 amps=0 angle=0 sequence=neg")
    with ctx.engine_call("Solution.BuildYMatrix"):
        ctx.api.Solution.BuildYMatrix(2, True)  # the whole matrix, arrays resized
    return source


def negative_sequence_current(source: Source, v_src: float, u2: float, angle_rad: float) -> complex:
    """Current (A) of the first conductor of the negative-sequence current source for a source
    voltage ``v_src`` (pu) with ratio ``u2`` and angle ``angle_rad``: ``(Y_s E_2)_0``."""
    e2 = v_src * u2 * np.exp(1j * angle_rad) * negative_sequence(source.e_v)
    return complex((source.y_s @ e2)[0])


def set_setpoints(
    api: Any,
    load_idx: Sequence[int],
    load_p_w: NDArray[np.float64],
    load_q_var: NDArray[np.float64],
    der_idx: Sequence[int],
    der_p_w: NDArray[np.float64] | None,
    der_q_var: NDArray[np.float64] | None,
    source: str,
    v_src: float,
    i_neg: complex | None = None,
) -> None:
    """Set the customers' loads and the DER generators (PV, wind, storage, DG; W, var), the source's
    voltage (pu) and, with ``i_neg`` (A, :func:`negative_sequence_current`), the current of its
    negative-sequence source in the engine; ``der_p_w`` None leaves the generators as they
    are."""
    for j, p, q in zip(load_idx, load_p_w, load_q_var, strict=True):
        api.Loads.Idx(j)
        api.Loads.kW(float(p) / 1e3)
        api.Loads.kvar(float(q) / 1e3)
    if der_p_w is not None and der_q_var is not None:
        for j, p, q in zip(der_idx, der_p_w, der_q_var, strict=True):
            api.Generators.Idx(j)
            api.Generators.kW(float(p) / 1e3)
            api.Generators.kvar(float(q) / 1e3)
    api.Vsources.Name(source)
    api.Vsources.PU(v_src)
    if i_neg is not None:
        api.Isource.Name(NEG_SEQUENCE_SOURCE)
        api.Isource.Amps(abs(i_neg))
        api.Isource.AngleDeg(float(np.degrees(np.angle(i_neg))))


def der_setpoints(
    pv_p_w: NDArray[np.float64] | None,
    pv_q_var: NDArray[np.float64] | None,
    bess_p_w: NDArray[np.float64] | None,
    dg_p_w: NDArray[np.float64] | None = None,
    wind_p_w: NDArray[np.float64] | None = None,
    wind_q_var: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """The DER generators' setpoints in :attr:`VariantRunner.der_generators` order (PV, wind,
    then storage and DG at q = 0); None without units."""
    pairs = ((pv_p_w, pv_q_var), (wind_p_w, wind_q_var))
    inverters = [(p, q) for p, q in pairs if p is not None and q is not None]
    fixed = [(p, np.zeros(p.size)) for p in (bess_p_w, dg_p_w) if p is not None]
    parts = inverters + fixed
    if not parts:
        return None, None
    return np.concatenate([p for p, _ in parts]), np.concatenate([q for _, q in parts])


@dataclass(frozen=True, slots=True, eq=False)
class InputFrame:
    """The immutable per-step input frame of one scenario (B13 A06).

    Separates the **draw** responsibility (:meth:`VariantRunner.draw_frame`) from the
    **application** responsibility (:meth:`VariantRunner.apply_frame`, which calls
    :func:`set_setpoints`). The same frame can be applied identically to a live context and an
    isolated label context; a solve retry reuses the exact same frame, so a retry never sees
    different inputs. All arrays are in W and var, in the runner's customer and DER order.
    """

    p_w: NDArray[np.float64]
    """Load active set-points (W), in ``VariantRunner.load_elements`` order."""
    q_var: NDArray[np.float64]
    """Load reactive set-points (var), in ``VariantRunner.load_elements`` order."""
    pv: PVDraw | None
    """PV set-points and availability; None without PV units."""
    time_s: int | None
    """The profile time of day (s); None without a common profile time."""
    v_src: float
    """Source voltage magnitude (pu)."""
    bess: NDArray[np.float64] | None
    """Storage set-points (W, discharging positive); None without storage units."""
    dg: NDArray[np.float64] | None = None
    """DG set-points (W); None without DG units."""
    dg_avail: NDArray[np.float64] | None = None
    """DG available capacities (W), not ramped (as PV's available power)."""
    u2: float = 0.0
    """Negative-sequence ratio of the source."""
    u2_angle: float | None = None
    """Its angle (rad); None when not drawn."""
    wind: WindDraw | None = None
    """Wind set-points and availability; None without wind units."""
