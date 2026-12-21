"""Constants of the three-phase conventions (SI internally; per unit only in exported views),
element naming and small formatting helpers shared across packages. Pure Python and NumPy.

With ``v_ll`` the line-to-line voltage, ``v_ln = v_ll / sqrt(3)``. A split-phase zone (0.12 kV
halves) has ``v_ln = 0.12 kV`` and the three-phase-equivalent ``v_ll = 0.208 kV``, as ``Bus.kVBase``
in OpenDSS.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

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


DER_ORDER: tuple[str, ...] = ("pv", "wind", "bess", "dg")
"""The canonical order of the DER kinds — PV, wind, storage, dispatchable generators — everywhere
they are listed together (field order, argument order, concatenated arrays). Never introduce a
different order."""


def _zeros() -> NDArray[np.float64]:
    return np.zeros(0)


@dataclass(frozen=True, slots=True)
class UnitDispatch:
    """The set-points of one DER kind's units (W, var), in the kind's unit order."""

    p_w: NDArray[np.float64] = field(default_factory=_zeros)
    q_var: NDArray[np.float64] = field(default_factory=_zeros)


@dataclass(frozen=True, slots=True)
class UnitBounds:
    """The OPF bounds of one DER kind's units, in the kind's unit order: the active-power bound
    (W) — the available power of a PV, wind or dispatchable unit, a storage unit's fixed
    set-point —, the rating (VA) — an inverter's rating, a dispatchable unit's capability circle
    at its availability — and the reactive limit (var)."""

    p_avail_w: NDArray[np.float64] = field(default_factory=_zeros)
    s_rated_va: NDArray[np.float64] = field(default_factory=_zeros)
    q_max_var: NDArray[np.float64] = field(default_factory=_zeros)


@dataclass(frozen=True, slots=True, kw_only=True)
class DERDispatch:
    """The set-points of every DER kind, each in its unit order, the kinds in :data:`DER_ORDER`.
    Keyword-only: with four same-shaped fields a positional construction could silently swap two
    kinds' arrays."""

    pv: UnitDispatch = field(default_factory=UnitDispatch)
    wind: UnitDispatch = field(default_factory=UnitDispatch)
    bess: UnitDispatch = field(default_factory=UnitDispatch)
    dg: UnitDispatch = field(default_factory=UnitDispatch)

    def _by_kind(self) -> dict[str, UnitDispatch]:
        return {"pv": self.pv, "wind": self.wind, "bess": self.bess, "dg": self.dg}

    def of(self, kind: str) -> UnitDispatch:
        """The dispatch of the kind ``kind``; ``ValueError`` outside :data:`DER_ORDER`."""
        try:
            return self._by_kind()[kind]
        except KeyError:
            raise ValueError(f"{kind!r} is not a DER kind of {DER_ORDER}") from None

    def items(self) -> Iterator[tuple[str, UnitDispatch]]:
        """Every kind with its dispatch, in :data:`DER_ORDER`."""
        by_kind = self._by_kind()
        return ((kind, by_kind[kind]) for kind in DER_ORDER)

    @property
    def p_w(self) -> NDArray[np.float64]:
        """The active powers of every unit, concatenated in :data:`DER_ORDER`."""
        return np.concatenate([d.p_w for _, d in self.items()]).astype(np.float64)

    @property
    def q_var(self) -> NDArray[np.float64]:
        """The reactive powers of every unit, concatenated in :data:`DER_ORDER`."""
        return np.concatenate([d.q_var for _, d in self.items()]).astype(np.float64)


@dataclass(frozen=True, slots=True, kw_only=True)
class DERControls:
    """The OPF controls of every DER kind — each kind's unit names and bounds — the kinds in
    :data:`DER_ORDER`. Keyword-only: the order of the kinds is the point of the container."""

    pv_names: tuple[str, ...] = ()
    wind_names: tuple[str, ...] = ()
    bess_names: tuple[str, ...] = ()
    dg_names: tuple[str, ...] = ()
    pv: UnitBounds = field(default_factory=UnitBounds)
    wind: UnitBounds = field(default_factory=UnitBounds)
    bess: UnitBounds = field(default_factory=UnitBounds)
    dg: UnitBounds = field(default_factory=UnitBounds)

    def _names_by_kind(self) -> dict[str, tuple[str, ...]]:
        return {
            "pv": self.pv_names,
            "wind": self.wind_names,
            "bess": self.bess_names,
            "dg": self.dg_names,
        }

    def _bounds_by_kind(self) -> dict[str, UnitBounds]:
        return {"pv": self.pv, "wind": self.wind, "bess": self.bess, "dg": self.dg}

    def names_of(self, kind: str) -> tuple[str, ...]:
        """The generator names of the kind ``kind``; ``ValueError`` outside :data:`DER_ORDER`."""
        try:
            return self._names_by_kind()[kind]
        except KeyError:
            raise ValueError(f"{kind!r} is not a DER kind of {DER_ORDER}") from None

    def of(self, kind: str) -> UnitBounds:
        """The bounds of the kind ``kind``; ``ValueError`` outside :data:`DER_ORDER`."""
        try:
            return self._bounds_by_kind()[kind]
        except KeyError:
            raise ValueError(f"{kind!r} is not a DER kind of {DER_ORDER}") from None

    @property
    def names(self) -> tuple[str, ...]:
        """Every control's generator name, concatenated in :data:`DER_ORDER`."""
        return self.pv_names + self.wind_names + self.bess_names + self.dg_names
