"""Constants of the three-phase conventions (SI internally; per unit only in exported views),
element naming and small formatting helpers shared across packages. Pure Python and NumPy.

With ``v_ll`` the line-to-line voltage, ``v_ln = v_ll / sqrt(3)``. A split-phase zone (0.12 kV
halves) has ``v_ln = 0.12 kV`` and the three-phase-equivalent ``v_ll = 0.208 kV``, as ``Bus.kVBase``
in OpenDSS.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

SQRT3 = math.sqrt(3.0)
ALPHA = complex(np.exp(2j * np.pi / 3))
"""The rotation ``a = exp(j 2 pi / 3)`` of the symmetrical components."""
PHASES = ("a", "b", "c")
PHASE_LABELS = ("a", "b", "c", "s1", "s2")
"""Phase conductors (outputs.md §1): the three phases and the two halves of a split-phase
service, in canonical order."""

PV_PREFIX, BESS_PREFIX, DG_PREFIX = "pv", "bess", "dg"
"""Name prefixes of the PV, storage and dispatchable units the variants place at customers
(:func:`generator_name`)."""
WIND_PREFIX = "wind"
"""Name prefix of the wind units the variants place at customers."""


def load_v_rated(kv: float, phases: int, delta: bool) -> float:
    """Rated voltage (V) across each branch of an OpenDSS load of rated ``kv``: OpenDSS's
    ``VBase``, ``kv`` over √3 for a two- or three-phase wye, ``kv`` otherwise (confirmed by
    experiment on every connection)."""
    return kv * 1e3 / SQRT3 if not delta and phases in (2, 3) else kv * 1e3


def generator_name(prefix: str, load: str) -> str:
    """``Generator.<prefix>_<name>``: the unit ``prefix`` places at customer ``load``
    (``Load.<name>``)."""
    return f"Generator.{prefix}_{load.split('.', 1)[1]}"


def lower_triangle_str(m: NDArray[np.float64]) -> str:
    """The lower triangle of a square matrix as an OpenDSS matrix literal, ``[a | b c | ...]``
    (row by row, values with ``repr``)."""
    rows = [" ".join(repr(float(m[i, j])) for j in range(i + 1)) for i in range(m.shape[0])]
    return "[" + " | ".join(rows) + "]"


def wrap_deg(deg: ArrayLike) -> NDArray[np.float64]:
    """Angles in [-180, 180) degrees."""
    return np.asarray((np.asarray(deg, dtype=np.float64) + 180.0) % 360.0 - 180.0)
