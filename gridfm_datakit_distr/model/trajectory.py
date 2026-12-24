"""The time contract of a QSTS trajectory: ranges, cadences and keys.

A :class:`TrajectoryPlan` owns the pure integer indexing of ``R`` equal-length
trajectories over one source profile. It has no engine and no Parquet dependency
(only :mod:`gridfm_datakit_distr.model.ids` for the scenario key), so the whole
mapping is testable without OpenDSS and every layer (config, solve, io) shares this one
source of truth for ``(r, j) <-> s <-> (chunk, offset)`` and the half-open part ranges.

With ``r`` the zero-based trajectory index, ``a[r]`` its source start index, ``W``
the number of warm-up input rows, ``T`` the number of reported outputs per path,
``d`` the input step in seconds, ``M = output_step_s / d >= 1`` the input rows per
output (sampling and reporting are separate: an output closes ``M`` rows), ``h`` the
control tick in seconds and ``C`` the maximum scenario rows per part, output
step ``j`` of path ``r`` maps as::

    i              = a[r] + W + (j+1)*M - 1   last source row of output (r, j)
    profile_time_s = (i + 1) * d              source shape time (first row at d)
    elapsed_s      = (j + 1) * M * d          since the end of warm-up
    engine_time_s  = (W + (j+1)*M) * d        origin at the path's first tick boundary
    s              = r * T + j             global output index (the scenario's s)
    chunk          = r * ceil(T / C) + floor(j / C)
    offset         = j % C

``s`` is the 31-bit scenario field of :func:`model.ids.scenario_id`, so a plan
admits at most ``2**31`` outputs. Chunking is per path: the global
``ceil(R*T/C)`` can differ from ``R*ceil(T/C)`` (e.g. ``R=2, T=7, C=3`` gives 5
vs 6 parts) and the plan always uses the per-path layout. A path consumes
``W + M*T`` source rows; rows ``a[r] + W + j*M .. i`` are output ``j``'s interval.

Boundary convention (as in spike s91): each source row ``i`` holds its input for
ticks ``1..d/h`` following that row's start; control actions due at the end tick
are processed before the observation is emitted; the next row is installed only
after logging the current one.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from gridfm_datakit_distr.model.ids import MAX_SCENARIO_INDEX, scenario_id

__all__ = ["TrajectoryPlan", "TrajectoryPoint"]


class TrajectoryPoint(NamedTuple):
    """The full mapping of one output step ``j`` of trajectory ``r`` (all times in s)."""

    r: int
    """Zero-based trajectory index."""
    j: int
    """Zero-based output step within the path."""
    source_row: int
    """``i = a[r] + W + (j+1)*M - 1``: the last source row of the output's interval, in force
    at the observation (zero-based)."""
    profile_time_s: int
    """``(i + 1) * d``: time of the source shape (its first row is at ``d``)."""
    elapsed_s: int
    """``(j + 1) * M * d``: seconds since the end of warm-up."""
    engine_time_s: int
    """``(W + (j+1)*M) * d``: seconds since the trajectory's first tick boundary."""
    s: int
    """``r * T + j``: the global output index, the ``s`` field of ``scenario_id``."""
    chunk: int
    """``r * ceil(T / C) + floor(j / C)``: the output part (file chunk)."""
    offset: int
    """``j % C``: the row offset inside its part."""


def _as_int(name: str, value: int) -> int:
    """Return ``value`` if it is a genuine integer (``bool`` rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True, slots=True)
class TrajectoryPlan:
    """Immutable plan of ``R`` equal-length trajectories over one source profile.

    All durations are integer seconds. Construction validates the whole contract
    (:class:`ValueError` for an inconsistent configuration, :class:`TypeError` for
    non-integer fields); the mapping methods raise :class:`IndexError` for
    out-of-range ``r``, ``j``, ``s``, ``chunk`` or ``offset`` arguments.
    """

    start_indices: Sequence[int]
    """``a[r]``: the first warm-up source row (zero-based) of each path, stored as a tuple."""
    warmup_steps: int
    """``W``: warm-up input rows per path, consumed but never reported."""
    steps: int
    """``T >= 1``: reported outputs per path."""
    input_step_s: int
    """``d > 0``: duration of one input row in seconds."""
    output_step_s: int
    """``M * input_step_s``: the reporting interval, an integer multiple ``M >= 1`` of ``d``."""
    control_step_s: int
    """``h > 0``: the control tick in seconds; ``d % h == 0`` is required."""
    chunk_size: int
    """``C >= 1``: the maximum scenario rows per output part."""

    def __post_init__(self) -> None:
        starts = tuple(_as_int(f"start_indices[{k}]", a) for k, a in enumerate(self.start_indices))
        object.__setattr__(self, "start_indices", starts)
        for name, value in (
            ("warmup_steps", _as_int("warmup_steps", self.warmup_steps)),
            ("steps", _as_int("steps", self.steps)),
            ("input_step_s", _as_int("input_step_s", self.input_step_s)),
            ("output_step_s", _as_int("output_step_s", self.output_step_s)),
            ("control_step_s", _as_int("control_step_s", self.control_step_s)),
            ("chunk_size", _as_int("chunk_size", self.chunk_size)),
        ):
            object.__setattr__(self, name, value)
        if not starts:
            raise ValueError("start_indices must not be empty")
        if any(a < 0 for a in starts):
            raise ValueError(f"start_indices must be non-negative, got {starts}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1 (zero outputs rejected), got {self.steps}")
        for name in ("input_step_s", "output_step_s", "control_step_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.output_step_s % self.input_step_s != 0:
            raise ValueError(
                f"output_step_s {self.output_step_s} is not a multiple of input_step_s "
                f"{self.input_step_s}"
            )
        if self.input_step_s % self.control_step_s != 0:
            raise ValueError(
                f"non-integral cadence: input_step_s {self.input_step_s} is not a multiple "
                f"of control_step_s {self.control_step_s}"
            )
        if self.n_outputs > MAX_SCENARIO_INDEX + 1:
            raise ValueError(
                f"R*T = {self.n_outputs} exceeds the 31-bit scenario field "
                f"(max {MAX_SCENARIO_INDEX + 1})"
            )

    # ------------------------------------------------------------- sizes

    @property
    def n_paths(self) -> int:
        """``R``: the number of trajectories."""
        return len(self.start_indices)

    @property
    def n_outputs(self) -> int:
        """``R*T``: the total number of reported outputs (and of scenario keys)."""
        return self.n_paths * self.steps

    @property
    def parts_per_path(self) -> int:
        """``ceil(T / C)``: the number of output parts of one path."""
        return -(-self.steps // self.chunk_size)

    @property
    def n_parts(self) -> int:
        """``R * ceil(T / C)``: the total number of output parts (per-path layout)."""
        return self.n_paths * self.parts_per_path

    @property
    def ticks_per_input_row(self) -> int:
        """``d / h``: control ticks for which one source row is held."""
        return self.input_step_s // self.control_step_s

    @property
    def rows_per_output(self) -> int:
        """``M = output_step_s / input_step_s``: source rows in one output's interval."""
        return self.output_step_s // self.input_step_s

    @property
    def path_rows(self) -> int:
        """``W + M*T``: source rows one path consumes, warm-up included."""
        return self.warmup_steps + self.rows_per_output * self.steps

    @property
    def consumed_input_rows(self) -> int:
        """``R * (W + M*T)``: source rows consumed per variant, warm-up included."""
        return self.n_paths * self.path_rows

    @property
    def fixed_ticks(self) -> int:
        """``R * (W + M*T) * d / h``: control ticks of the fixed-step baseline, warm-up
        included."""
        return self.consumed_input_rows * self.ticks_per_input_row

    def part_lengths(self) -> tuple[int, ...]:
        """The length of every output part, in chunk order (``C`` except the last per path)."""
        return tuple(self.part_length(chunk) for chunk in range(self.n_parts))

    # ------------------------------------------------------------- forward mapping

    def _check_rj(self, r: int, j: int) -> None:
        if not 0 <= r < self.n_paths:
            raise IndexError(f"trajectory index r={r} out of range [0, {self.n_paths})")
        if not 0 <= j < self.steps:
            raise IndexError(f"output step j={j} out of range [0, {self.steps})")

    def start_index(self, r: int) -> int:
        """``a[r]``: the first warm-up source row of path ``r``."""
        if not 0 <= r < self.n_paths:
            raise IndexError(f"trajectory index r={r} out of range [0, {self.n_paths})")
        return self.start_indices[r]

    def first_row(self, r: int, j: int) -> int:
        """``a[r] + W + j*M``: the first source row of output ``(r, j)``'s interval."""
        self._check_rj(r, j)
        return self.start_indices[r] + self.warmup_steps + j * self.rows_per_output

    def source_row(self, r: int, j: int) -> int:
        """``i = a[r] + W + (j+1)*M - 1``: the last source row of output ``(r, j)``'s interval,
        in force at the observation."""
        return self.first_row(r, j) + self.rows_per_output - 1

    def profile_time_s(self, r: int, j: int) -> int:
        """``(i + 1) * d``: the source shape's time of output ``(r, j)`` in seconds."""
        return (self.source_row(r, j) + 1) * self.input_step_s

    def elapsed_s(self, r: int, j: int) -> int:
        """``(j + 1) * M * d``: seconds since the end of warm-up."""
        self._check_rj(r, j)
        return (j + 1) * self.output_step_s

    def engine_time_s(self, r: int, j: int) -> int:
        """``(W + (j+1)*M) * d``: seconds since the path's first tick boundary."""
        self._check_rj(r, j)
        return self.warmup_steps * self.input_step_s + (j + 1) * self.output_step_s

    def output_index(self, r: int, j: int) -> int:
        """``s = r * T + j``: the global output index."""
        self._check_rj(r, j)
        return r * self.steps + j

    def chunk_of(self, r: int, j: int) -> int:
        """``r * ceil(T/C) + floor(j/C)``: the output part of ``(r, j)``."""
        self._check_rj(r, j)
        return r * self.parts_per_path + j // self.chunk_size

    def offset_in_part(self, r: int, j: int) -> int:
        """``j % C``: the row of ``(r, j)`` inside its part."""
        self._check_rj(r, j)
        return j % self.chunk_size

    def point(self, r: int, j: int) -> TrajectoryPoint:
        """The full mapping of output ``(r, j)`` in one immutable record."""
        i = self.source_row(r, j)
        return TrajectoryPoint(
            r=r,
            j=j,
            source_row=i,
            profile_time_s=(i + 1) * self.input_step_s,
            elapsed_s=(j + 1) * self.output_step_s,
            engine_time_s=self.warmup_steps * self.input_step_s + (j + 1) * self.output_step_s,
            s=r * self.steps + j,
            chunk=r * self.parts_per_path + j // self.chunk_size,
            offset=j % self.chunk_size,
        )

    def scenario_key(self, network_idx: int, variant_idx: int, r: int, j: int) -> int:
        """The dataset-unique ``scenario_id`` of output ``(r, j)`` of one variant."""
        return scenario_id(network_idx, variant_idx, self.output_index(r, j))

    # ------------------------------------------------------------- inverse mapping

    def _check_s(self, s: int) -> None:
        if not 0 <= s < self.n_outputs:
            raise IndexError(f"output index s={s} out of range [0, {self.n_outputs})")

    def split_output_index(self, s: int) -> tuple[int, int]:
        """``(r, j)`` with ``r * T + j == s``."""
        self._check_s(s)
        return divmod(s, self.steps)

    def locate(self, s: int) -> tuple[int, int]:
        """``(chunk, offset)`` of global output index ``s``."""
        r, j = self.split_output_index(s)
        return r * self.parts_per_path + j // self.chunk_size, j % self.chunk_size

    def split_chunk_offset(self, chunk: int, offset: int) -> tuple[int, int]:
        """``(r, j)`` of part ``chunk`` at row ``offset`` inside it."""
        if not 0 <= chunk < self.n_parts:
            raise IndexError(f"chunk={chunk} out of range [0, {self.n_parts})")
        length = self.part_length(chunk)
        if not 0 <= offset < length:
            raise IndexError(f"offset={offset} out of range [0, {length}) for chunk {chunk}")
        r = chunk // self.parts_per_path
        j = (chunk % self.parts_per_path) * self.chunk_size + offset
        return r, j

    # ------------------------------------------------------------- ranges

    def _check_chunk(self, chunk: int) -> None:
        if not 0 <= chunk < self.n_parts:
            raise IndexError(f"chunk={chunk} out of range [0, {self.n_parts})")

    def part_length(self, chunk: int) -> int:
        """The number of outputs in part ``chunk`` (``C``, except the last part of a path)."""
        self._check_chunk(chunk)
        part = chunk % self.parts_per_path
        return min(self.chunk_size, self.steps - part * self.chunk_size)

    def part_s_range(self, chunk: int) -> tuple[int, int]:
        """Half-open ``[first, stop)`` range of global output indices ``s`` in part ``chunk``."""
        self._check_chunk(chunk)
        first = (chunk // self.parts_per_path) * self.steps + (
            chunk % self.parts_per_path
        ) * self.chunk_size
        return first, first + self.part_length(chunk)

    def part_j_range(self, r: int, part: int) -> tuple[int, int]:
        """Half-open ``[first, stop)`` range of output steps ``j`` of path ``r`` in its
        ``part``-th chunk (``part`` in ``[0, ceil(T/C))``)."""
        if not 0 <= r < self.n_paths:
            raise IndexError(f"trajectory index r={r} out of range [0, {self.n_paths})")
        if not 0 <= part < self.parts_per_path:
            raise IndexError(f"part={part} out of range [0, {self.parts_per_path})")
        first = part * self.chunk_size
        return first, min(first + self.chunk_size, self.steps)

    def path_s_range(self, r: int) -> tuple[int, int]:
        """Half-open ``[first, stop)`` range of global output indices of path ``r``."""
        if not 0 <= r < self.n_paths:
            raise IndexError(f"trajectory index r={r} out of range [0, {self.n_paths})")
        return r * self.steps, (r + 1) * self.steps

    def part_ranges(self) -> Iterator[tuple[int, int, int]]:
        """Yield ``(chunk, first, stop)`` for every part in chunk order: the half-open
        ``[first, stop)`` ranges of global output indices, contiguous over ``[0, R*T)``."""
        for chunk in range(self.n_parts):
            first, stop = self.part_s_range(chunk)
            yield chunk, first, stop
