"""The voltage source of a model: ideal voltages behind an admittance, read from the engine.

:class:`~gridfm_datakit_distr.model.electrical.ElectricalModel` keeps neither the Vsource's Yprim
(it is not a power-delivery element) nor its base voltage and angle; the OPF needs them, and the
dataset stores them (``variants/source``, ``variants/source_yprim``, :func:`source_tables`) so
that a reader can rebuild the source without OpenDSS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element

if TYPE_CHECKING:
    from gridfm_datakit_distr.engine.context import DssContext


@dataclass(frozen=True, slots=True, eq=False)
class Source:
    """The voltage source: ideal voltages behind an admittance, at its terminal's nodes."""

    nodes: NDArray[np.int64]
    """Model nodes of the source terminal, in conductor order."""
    y_s: NDArray[np.complex128]
    """Admittance (S) between the ideal source and :attr:`nodes`."""
    e_v: NDArray[np.complex128]
    """Ideal source voltages (V) at 1 pu; a scenario's are :func:`scenario_e`."""


A = np.exp(2j * np.pi / 3)


def negative_sequence(e_v: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """The negative-sequence counterpart of a three-phase source's ideal voltages ``e_v``: the
    ``k``-th conductor at ``e_k a^(2k)``, ``a = exp(j 2 pi / 3)`` (same magnitudes, phase order
    reversed, conductor 0 unchanged). ``ValueError`` unless three conductors."""
    if e_v.shape != (3,):
        raise ValueError(f"a negative sequence needs a three-phase source, not {e_v.shape[0]} "
                         "conductors")  # fmt: skip
    return np.asarray(e_v * A ** (2 * np.arange(3)), dtype=np.complex128)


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


def source_active_power(
    source: Source,
    v: NDArray[np.complex128],
    v_pu: float,
    u2: float = 0.0,
    angle_rad: float | None = None,
) -> float:
    """Active power (W) the voltage source delivers at node voltages ``v`` (V), the OPF's source
    cost: ``Re(E^H Y_s (E - V_s))``, ``E`` the scenario's ideal voltages (:func:`scenario_e`)."""
    e_v = scenario_e(source.e_v, v_pu, u2, angle_rad)
    return float(np.real(np.vdot(e_v, source.y_s @ (e_v - v[source.nodes]))))


def read_source(ctx: DssContext, model: ElectricalModel) -> Source:
    """The source of ``model`` from its compiled circuit in ``ctx``.

    :class:`ElectricalModel` keeps neither the Vsource's Yprim (it is not a PD element) nor its
    base voltage and angle, so they are read from the engine: ``Y_s`` is the Yprim block of the
    first terminal (the second is ground, :func:`unsupported_reason`), ``E`` has the magnitude
    ``BasekV`` (line-to-neutral) and the angles ``AngleDeg - 120°·k`` per conductor ``k``.
    Raises ``ValueError`` unless the model has one enabled Vsource, grounded at its second
    terminal.
    """
    vs = vsource_of(model)
    keep = [k for k, node in enumerate(vs.terminals[0]) if node != GROUND]
    y_s = ctx.element_yprim(vs.name)[np.ix_(keep, keep)]
    api = ctx.api
    with ctx.engine_call(f"Vsources {vs.name}"):
        api.Vsources.Name(vs.name.split(".", 1)[1])
        base_kv, angle_deg = float(api.Vsources.BasekV()), float(api.Vsources.AngleDeg())
        phases = int(api.Vsources.Phases())
    v_ln = base_kv * 1e3 / (np.sqrt(3.0) if phases > 1 else 1.0)
    angles = np.deg2rad(angle_deg) - 2.0 * np.pi / 3.0 * np.array(keep)
    nodes = np.array([vs.terminals[0][k] for k in keep], dtype=np.int64)
    return Source(nodes=nodes, y_s=y_s, e_v=v_ln * np.exp(1j * angles))


def vsource_of(model: ElectricalModel) -> Element:
    """The model's one enabled Vsource, grounded at its second terminal (``ValueError`` if not)."""
    found = [e for e in model.elements if e.enabled and e.element_class == "vsource"]
    if len(found) != 1:
        raise ValueError(f"{model.variant_id}: {len(found)} enabled voltage sources, one expected")
    if any(n != GROUND for terminal in found[0].terminals[1:] for n in terminal):
        raise ValueError(f"{found[0].name} is not grounded at its second terminal")
    return found[0]


def source_tables(model: ElectricalModel, source: Source) -> dict[str, pa.Table]:
    """``variants/source`` and ``variants/source_yprim`` rows of ``source`` (outputs.md §4)."""
    vs = vsource_of(model)
    positions = np.array([vs.terminals[0].index(int(n)) for n in source.nodes], dtype=np.int8)
    n = positions.size
    rows, cols = np.nonzero(source.y_s)
    vid = model.variant_id
    return {
        "variants/source": pa.table(
            {
                "variant_id": [vid] * n,
                "element_idx": np.full(n, vs.idx, dtype=np.int32),
                "position": positions,
                "node_idx": source.nodes.astype(np.int32),
                "e_re": source.e_v.real,
                "e_im": source.e_v.imag,
            },
            schema=schema.SOURCE,
        ),
        "variants/source_yprim": pa.table(
            {
                "variant_id": [vid] * rows.size,
                "row": positions[rows].astype(np.int16),
                "col": positions[cols].astype(np.int16),
                "g": source.y_s[rows, cols].real,
                "b": source.y_s[rows, cols].imag,
            },
            schema=schema.SOURCE_YPRIM,
        ),
    }
