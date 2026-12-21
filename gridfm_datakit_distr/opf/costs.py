"""The OPF objective's cost coefficients: :class:`Costs` and its presets.

The objective of :class:`~gridfm_datakit_distr.opf.problem.OPFProblem` is
``sum_k (c2_k p_k^2 + c1_k p_k) + sum_j cq_j q_j^2`` over the source and the controls, ``p_k``
the active power element ``k`` delivers and ``q_j`` the reactive power of control ``j``. The
source's term is convex piecewise (:func:`~gridfm_datakit_distr.opf.support.source_cost`):
``c2 p^2 + c1 p`` on import ``p >= 0``, ``c2_export p^2 + c1_export p`` on export, with
``0 <= c1_export <= c1`` and ``c2, c2_export >= 0``; unless it is ``c1 p`` on both sides, the
source's power splits into import and export (:attr:`Costs.export_split`).

CasADi-free and engine-free: the coefficients and their validation are pure data, so this module
stays importable without the ``opf`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridfm_datakit_distr.opf.support import FloatArray, export_split


@dataclass(frozen=True, slots=True, eq=False)
class Costs:
    """Coefficients of ``c2 p^2 + c1 p`` per controllable element: the source, then the PV units
    in :attr:`~gridfm_datakit_distr.opf.problem.OPFProblem.pv_names` order, the wind units in
    :attr:`~gridfm_datakit_distr.opf.problem.OPFProblem.wind_names` order, the storage units in
    :attr:`~gridfm_datakit_distr.opf.problem.OPFProblem.bess_names` order, then the DG in
    :attr:`~gridfm_datakit_distr.opf.problem.OPFProblem.dg_names` order; ``p`` in W, ``c1`` per
    W, ``c2`` per W^2. ``cq``: the coefficient of ``q^2`` (per var^2) of each control, without
    the source; None: none. The source's ``c1`` and ``c2`` price its import; ``source_c1_export``
    (None: its ``c1``) and ``source_c2_export`` its export, ``0 <= source_c1_export <= c1``,
    ``source_c2_export >= 0``, the source's ``c2 >= 0``
    (:func:`~gridfm_datakit_distr.opf.support.source_cost`).

    Validation: ``c1`` and ``c2`` are non-empty (the source's coefficient exists) and finite,
    as is ``cq`` when given; the source's ``c2[0] >= 0`` (a concave import cost would make the
    two-piece cost non-convex); ``c1[0] >= 0`` when ``source_c1_export`` is None (its export
    price is then its import price); ``0 <= source_c1_export <= c1[0]`` and
    ``source_c2_export >= 0`` otherwise.
    """

    c1: FloatArray
    c2: FloatArray
    cq: FloatArray | None = None
    source_c1_export: float | None = None
    source_c2_export: float = 0.0

    def __post_init__(self) -> None:
        c1 = np.asarray(self.c1, dtype=np.float64).ravel()
        c2 = np.asarray(self.c2, dtype=np.float64).ravel()
        if c1.size == 0 or c2.size == 0:
            raise ValueError("Costs need at least the source's c1 and c2: empty array")
        if not np.all(np.isfinite(c1)) or not np.all(np.isfinite(c2)):
            raise ValueError("Costs coefficients must be finite")
        if self.cq is not None and not np.all(np.isfinite(np.asarray(self.cq, dtype=np.float64))):
            raise ValueError("cq must be finite")  # fmt: skip
        if not float(c2[0]) >= 0.0:  # a concave import cost: the two-piece cost not convex
            raise ValueError(f"source c2 {c2[0]} is negative")
        c1e = self.source_c1_export
        if c1e is not None and not np.isfinite(c1e):
            raise ValueError(f"source_c1_export {c1e} is not finite")
        if not np.isfinite(self.source_c2_export):
            raise ValueError(f"source_c2_export {self.source_c2_export} is not finite")
        if c1e is None:
            if not float(c1[0]) >= 0.0:
                raise ValueError(f"source c1 {c1[0]} is negative without a source_c1_export")
        elif not 0.0 <= c1e <= float(c1[0]):
            raise ValueError(f"source_c1_export {c1e} outside [0, source c1 {c1[0]}]")
        if not self.source_c2_export >= 0.0:
            raise ValueError(f"source_c2_export {self.source_c2_export} is negative")

    @property
    def c1_export(self) -> float:
        """The source's ``c1`` of export."""
        c1e = self.source_c1_export
        return float(np.asarray(self.c1).ravel()[0]) if c1e is None else float(c1e)

    @property
    def export_split(self) -> bool:
        """Whether the source's cost needs import and export apart: anything but ``c1 p``
        (:func:`~gridfm_datakit_distr.opf.support.export_split`)."""
        c1 = np.asarray(self.c1, dtype=np.float64).ravel()
        c2 = np.asarray(self.c2, dtype=np.float64).ravel()
        return export_split(float(c1[0]), float(c2[0]), self.c1_export, self.source_c2_export)


DG_C1 = 0.1
"""``c1`` of a DG in the preset ``economic``: a tenth of the source's, as Geth, Claeys and
Deconinck (PSCC 2022, DG case study: "ten times smaller than the generation cost of the reference
bus generator")."""


def economic(n_pv: int, n_dg: int = 0, n_bess: int = 0) -> Costs:
    """Preset ``economic`` without its tie-break: source ``c1 = 1``, DG ``c1 = DG_C1``,
    everything else 0 (``n_pv``: the PV and wind units, both free; ``n_bess``: the storage units,
    between them and the DG). Without DG the objective is the power the source delivers (W): the
    minimum import. Export counts as negative import: with DG the optimum can export."""
    c1 = np.asarray(np.r_[1.0, np.zeros(n_pv + n_bess), np.full(n_dg, DG_C1)], dtype=np.float64)
    c2 = np.zeros(1 + n_pv + n_bess + n_dg, dtype=np.float64)
    return Costs(c1=c1, c2=c2)
