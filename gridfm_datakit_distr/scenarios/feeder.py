"""Deterministic indexed input series for regulated MV feeders (B13 A05).

A :class:`MappedSeriesProvider` maps an external input series to each customer of a variant
explicitly, with full provenance: source ID, checksum, unit conversion, sign, scaling and
start-time assumption. It reproduces the s91 spike's fixture inputs (EDP rural household
profiles summed per customer and scaled to the nominal power) as a reusable, testable
provider rather than an inline script.

Every customer must have exactly one assignment: a missing or duplicated assignment is
rejected at construction. A short profile is never wrapped implicitly: :meth:`read_index`
raises :class:`IndexError` past the end. Values are in W and var, in the provider's customer
order, ready for :func:`~gridfm_datakit_distr.solve.pf_batch.set_setpoints`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.networks.prepare import Customer
from gridfm_datakit_distr.scenarios.profiles import LoadDraw


class FeederInputError(ValueError):
    """A feeder input series cannot serve the variant's customers."""


@dataclass(frozen=True, slots=True)
class SeriesProvenance:
    """Where an external input series comes from and how it is interpreted.

    ``source_id`` names the licensed source; ``checksum`` is the SHA-256 of the source files
    (a digest alone cannot reconstruct a missing private input, but it pins the exact bytes a
    run consumed). ``unit`` is the source's power unit; ``sign`` is +1 when positive means
    consumption (load) and -1 when positive means injection (generation); ``scale`` multiplies
    every value after unit conversion; ``start_time_s`` is the assumed time of the first row
    (seconds from the profile origin; the source is not dated, this is a convention).
    ``interval_s`` is the row spacing.
    """

    source_id: str
    checksum: str
    unit: Literal["W", "kW", "MW"]
    sign: Literal[1, -1]
    scale: float
    start_time_s: int
    interval_s: int

    def to_watts(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Source values in their unit to watts, with sign and scale applied."""
        factor = {"W": 1.0, "kW": 1e3, "MW": 1e6}[self.unit]
        return self.sign * self.scale * factor * values

    def verify(self, paths: Sequence[Path]) -> None:
        """Refuse source files whose bytes are not the recorded ones (:func:`file_checksum`):
        :class:`FeederInputError` naming the source and both checksums."""
        found = file_checksum(paths)
        if found != self.checksum:
            raise FeederInputError(
                f"{self.source_id}: source files changed: checksum {found} != recorded "
                f"{self.checksum}"
            )


def file_checksum(paths: Sequence[Path]) -> str:
    """SHA-256 over the sorted file paths and their bytes: the checksum of a file set."""
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(str(path.name).encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class MappedSeriesProvider:
    """Deterministic indexed input series mapped explicitly to each customer (B13 A05).

    ``p_w`` and ``q_var`` are ``(n_source_rows, n_times)`` arrays in W and var, already
    converted, signed and scaled by the caller from the source's raw values
    (:meth:`SeriesProvenance.to_watts`). ``assignments`` maps each customer's element to its
    row in those arrays; every customer must appear exactly once. ``provenance`` records where
    the series comes from.
    """

    name = "mapped_series"
    """The provider's name (``ScenarioDraws.profile_source``), like the other providers'."""

    customers: tuple[Customer, ...]
    provenance: SeriesProvenance
    p_w: NDArray[np.float64]
    """``(n_source_rows, n_times)`` active power (W)."""
    q_var: NDArray[np.float64]
    """``(n_source_rows, n_times)`` reactive power (var)."""
    assignments: dict[str, int]
    """Customer element -> row index in ``p_w``/``q_var``. Every customer exactly once."""
    _rows: NDArray[np.intp] = field(init=False, repr=False)
    """Row index of each customer in ``p_w``/``q_var``, in customer order."""
    _n_times: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "customers", tuple(self.customers))
        if self.q_var.shape != self.p_w.shape:
            raise FeederInputError(f"P and Q shapes differ: {self.p_w.shape} vs {self.q_var.shape}")
        n_times = self.p_w.shape[1]
        elements = [c.element for c in self.customers]
        assigned = set(self.assignments)
        missing = set(elements) - assigned
        extra = assigned - set(elements)
        if missing:
            raise FeederInputError(f"customers without an assignment: {sorted(missing)}")
        if extra:
            raise FeederInputError(f"assignments for unknown customers: {sorted(extra)}")
        rows = [self.assignments[e] for e in elements]
        if len(set(rows)) != len(rows):
            duplicates = sorted({r for r in rows if rows.count(r) > 1})
            raise FeederInputError(f"duplicated row assignments: {duplicates}")
        for e, r in zip(elements, rows, strict=True):
            if not 0 <= r < self.p_w.shape[0]:
                raise FeederInputError(f"{e}: row {r} out of range [0, {self.p_w.shape[0]})")
        object.__setattr__(self, "_rows", np.array(rows, dtype=np.intp))
        object.__setattr__(self, "_n_times", n_times)

    @property
    def n_times(self) -> int:
        """The number of time rows in the series."""
        return self._n_times

    @property
    def interval_s(self) -> int:
        """The row spacing in seconds."""
        return self.provenance.interval_s

    def read_index(self, t: int) -> LoadDraw:
        """The customers' setpoints at time index ``t`` (zero-based), deterministically.

        Values are in W and var, in customer order. ``IndexError`` for ``t`` outside
        ``[0, n_times)``: a short profile is never wrapped implicitly.
        """
        if not 0 <= t < self._n_times:
            raise IndexError(f"time index {t} out of range [0, {self._n_times})")
        return LoadDraw(
            p_w=self.p_w[self._rows, t].copy(),
            q_var=self.q_var[self._rows, t].copy(),
            time_s=self.provenance.start_time_s + (t + 1) * self.provenance.interval_s,
        )
