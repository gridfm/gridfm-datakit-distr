"""The voltage source of a model: ideal voltages behind an admittance.

:class:`~gridfm_datakit_distr.model.electrical.ElectricalModel` keeps neither the Vsource's Yprim
(it is not a power-delivery element) nor its base voltage and angle; the OPF needs them. They are
read from the engine (:func:`~gridfm_datakit_distr.extract.source.read_source`) and stored in the
dataset (``variants/source``, ``variants/source_yprim``) so that a reader can rebuild the source
without OpenDSS (:mod:`gridfm_datakit_distr.io.model_parquet`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.units import ALPHA


@dataclass(frozen=True, slots=True, eq=False)
class Source:
    """The voltage source: ideal voltages behind an admittance, at its terminal's nodes."""

    nodes: NDArray[np.int64]
    """Model nodes of the source terminal, in conductor order."""
    y_s: NDArray[np.complex128]
    """Admittance (S) between the ideal source and :attr:`nodes`."""
    e_v: NDArray[np.complex128]
    """Ideal source voltages (V) at 1 pu; a scenario's are :func:`scenario_e`."""


def negative_sequence(e_v: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """The negative-sequence counterpart of a three-phase source's ideal voltages ``e_v``: the
    ``k``-th conductor at ``e_k a^(2k)``, ``a = exp(j 2 pi / 3)`` (same magnitudes, phase order
    reversed, conductor 0 unchanged). ``ValueError`` unless three conductors."""
    if e_v.shape != (3,):
        raise ValueError(f"a negative sequence needs a three-phase source, not {e_v.shape[0]} "
                         "conductors")  # fmt: skip
    return np.asarray(e_v * ALPHA ** (2 * np.arange(3)), dtype=np.complex128)


def scenario_e(
    e_v: NDArray[np.complex128], v_pu: float, u2: float = 0.0, angle_rad: float | None = None
) -> NDArray[np.complex128]:
    """A scenario's ideal source voltages (V): ``v_pu (e_v + u2 exp(j angle) n)``, ``n`` the
    :func:`negative_sequence` of ``e_v``, the voltages at 1 pu. ``v_pu`` is the positive-sequence
    magnitude, ``u2 = |E_2| / |E_1|`` and ``angle`` the angle of ``E_2`` relative to ``E_1``
    (rad), both of the ideal voltages behind the source impedance; ``u2 = 0`` gives
    ``v_pu e_v`` exactly."""
    if u2 == 0.0:
        return np.asarray(v_pu * e_v, dtype=np.complex128)
    rotation = np.exp(1j * (angle_rad or 0.0))
    return np.asarray(v_pu * (e_v + u2 * rotation * negative_sequence(e_v)), dtype=np.complex128)


SourcePowerAt = Literal["terminal", "ideal"]
"""Where the source's power is read (:func:`source_active_power`)."""


def source_active_power(
    source: Source,
    v: NDArray[np.complex128],
    v_pu: float,
    u2: float = 0.0,
    angle_rad: float | None = None,
    at: SourcePowerAt = "terminal",
) -> float:
    """Active power (W) the voltage source delivers at node voltages ``v`` (V), the OPF's source
    cost, of the current ``I_s = Y_s (E - V_s)``, ``E`` the scenario's ideal voltages
    (:func:`scenario_e`): ``terminal``, into the network at the source's nodes,
    ``Re(V_s^H I_s)``; ``ideal``, from its ideal voltages behind the impedance, ``Re(E^H I_s)``,
    larger by the source impedance's loss ``Re(I_s^H Z_s I_s)``."""
    e_v = scenario_e(source.e_v, v_pu, u2, angle_rad)
    v_s = v[source.nodes]
    i_s = source.y_s @ (e_v - v_s)
    return float(np.real(np.vdot(v_s if at == "terminal" else e_v, i_s)))


def vsource_of(model: ElectricalModel) -> Element:
    """The model's one enabled Vsource, grounded at its second terminal (``ValueError`` if not)."""
    found = [e for e in model.elements if e.enabled and e.element_class == "vsource"]
    if len(found) != 1:
        raise ValueError(f"{model.variant_id}: {len(found)} enabled voltage sources, one expected")
    if any(n != GROUND for terminal in found[0].terminals[1:] for n in terminal):
        raise ValueError(f"{found[0].name} is not grounded at its second terminal")
    return found[0]
