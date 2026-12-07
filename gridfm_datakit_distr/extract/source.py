"""The voltage source of a model read from the engine (:class:`Source`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.source import Source, vsource_of
from gridfm_datakit_distr.model.units import SQRT3

if TYPE_CHECKING:
    from gridfm_datakit_distr.engine.context import DssContext


def read_source(ctx: DssContext, model: ElectricalModel) -> Source:
    """The source of ``model`` from its compiled circuit in ``ctx``.

    :class:`ElectricalModel` keeps neither the Vsource's Yprim (it is not a PD element) nor its
    base voltage and angle, so they are read from the engine: ``Y_s`` is the Yprim block of the
    first terminal (the second is ground: :func:`vsource_of`), ``E`` has the magnitude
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
    v_ln = base_kv * 1e3 / (SQRT3 if phases > 1 else 1.0)
    angles = np.deg2rad(angle_deg) - 2.0 * np.pi / 3.0 * np.array(keep)
    nodes = np.array([vs.terminals[0][k] for k in keep], dtype=np.int64)
    return Source(nodes=nodes, y_s=y_s, e_v=v_ln * np.exp(1j * angles))
