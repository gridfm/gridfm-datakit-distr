"""The voltage source of a model read from the engine (:class:`Source`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.source import Source, vsource_of

if TYPE_CHECKING:
    from gridfm_datakit_distr.engine.context import DssContext

DSS_DEG_PER_RAD = 57.29577951
"""Degrees per radian as OpenDSS truncates it (``pdegtocomplex``), 5.4e-11 relative below
``180/π``."""


def read_source(ctx: DssContext, model: ElectricalModel) -> Source:
    """The source of ``model`` from its compiled circuit in ``ctx``.

    :class:`ElectricalModel` keeps neither the Vsource's Yprim (it is not a PD element) nor its
    base voltage and angle, so they are read from the engine: ``Y_s`` is the Yprim block of the
    first terminal (the second is ground: :func:`vsource_of`), ``E`` the phasors OpenDSS itself
    builds: on ``n`` phases, conductor ``k`` at the magnitude ``BasekV / (2 sin(180°/n))``
    (``BasekV`` on one phase) and the angle ``360° + AngleDeg - k·360°/n``, turned into radians
    by OpenDSS's own factor :data:`DSS_DEG_PER_RAD`, not ``180/π``: a stiff ``Y_s`` turns the
    angles' difference of up to 5e-10 rad into source power (0.02 W on a 400 V feeder).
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
    v_ln = base_kv * 1e3
    if phases > 1:  # OpenDSS's own expression, to its rounding
        v_ln = v_ln / 2.0 / np.sin(180.0 / phases * np.pi / 180.0)
    angles = (360.0 + angle_deg - np.array(keep) * 360.0 / phases) / DSS_DEG_PER_RAD
    nodes = np.array([vs.terminals[0][k] for k in keep], dtype=np.int64)
    return Source(nodes=nodes, y_s=y_s, e_v=v_ln * np.exp(1j * angles))
