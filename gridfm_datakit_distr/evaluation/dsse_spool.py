"""Temporary files that bound the memory of a state-estimation evaluation, as
:func:`~gridfm_datakit_distr.evaluation.metrics.aggregate_pf` bounds the power-flow one: up to
:data:`BLOCK` values of each array kind stay in memory, more go to an unnamed temporary file (in
the folder of :mod:`tempfile`: ``TMPDIR``), deleted when the evaluation's ``ExitStack`` closes.

- :class:`EstimateStash`: estimates by key in any order, their voltages in a file, so that
  references streamed in their own order find theirs;
- :class:`ErrorSpool`: the raw errors of the scored samples per metric, with each network's
  byte ranges, summarised a block at a time.

Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack
from functools import partial
from tempfile import SpooledTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation import metrics
from gridfm_datakit_distr.evaluation.metrics import ErrorSummary
from gridfm_datakit_distr.measurements.types import SampleKey

if TYPE_CHECKING:
    from gridfm_datakit_distr.evaluation.state_estimation import EstimateRecord

BLOCK = metrics.BLOCK
"""Values kept in memory per file, and read back at a time."""

_File = SpooledTemporaryFile[bytes]


def _spooled(stack: ExitStack) -> _File:
    return stack.enter_context(SpooledTemporaryFile(max_size=8 * BLOCK))


class EstimateStash:
    """Estimates by key; each one's voltages in a temporary file until :meth:`take`."""

    def __init__(self, stack: ExitStack) -> None:
        self._file = _spooled(stack)
        self._index: dict[SampleKey, tuple[EstimateRecord, tuple[int, ...] | None, int]] = {}

    def fill(self, estimates: Iterable[EstimateRecord]) -> set[str]:
        """Stash ``estimates`` (read once); return the study ids of their keys. ``ValueError``
        on a repeated key."""
        repeated: list[SampleKey] = []
        for e in estimates:
            if e.key in self._index:
                repeated.append(e.key)
                continue
            shape, offset = None, self._file.tell()
            if e.v_est is not None:
                v = np.ascontiguousarray(e.v_est, dtype=np.complex128)
                shape = v.shape
                self._file.write(v.tobytes())
            self._index[e.key] = (dataclasses.replace(e, v_est=None), shape, offset)
        if repeated:
            raise ValueError(f"{len(set(repeated))} repeated estimate keys, e.g. {repeated[0]}")
        return {key.study_id for key in self._index}

    def take(self, key: SampleKey) -> EstimateRecord | None:
        """The estimate of ``key``, removed from the stash; None without one."""
        hit = self._index.pop(key, None)
        if hit is None:
            return None
        record, shape, offset = hit
        if shape is None:
            return record
        self._file.seek(offset)
        data = self._file.read(16 * math.prod(shape))
        v = np.frombuffer(data, dtype=np.complex128).reshape(shape)
        return dataclasses.replace(record, v_est=v)

    def left(self) -> list[SampleKey]:
        """The keys never taken."""
        return list(self._index)


class ErrorSpool:
    """The raw errors of ``names``, appended a sample at a time; summaries over every sample
    or over one network's."""

    def __init__(self, stack: ExitStack, names: Iterable[str]) -> None:
        self._files = {name: _spooled(stack) for name in names}
        self._spans: dict[str, dict[str, list[list[int]]]] = {}

    def add(self, network_id: str, raw: Mapping[str, NDArray[np.float64]]) -> None:
        """Append one sample's absolute errors (a value per pair, node or bus)."""
        spans = self._spans.setdefault(network_id, {name: [] for name in self._files})
        for name, file in self._files.items():
            start = file.tell()
            file.write(np.ascontiguousarray(raw[name], dtype=np.float64).tobytes())
            mine = spans[name]
            if mine and mine[-1][1] == start:  # the network's previous sample: one range
                mine[-1][1] = file.tell()
            else:
                mine.append([start, file.tell()])

    def summaries(self, network_id: str | None = None) -> dict[str, ErrorSummary]:
        """Per name, the summary of every sample's errors, or of ``network_id``'s alone. Call
        after the last :meth:`add`."""
        out = {}
        for name, file in self._files.items():
            if network_id is None:
                spans = [[0, file.seek(0, 2)]]
            else:
                spans = self._spans.get(network_id, {}).get(name, [])
            out[name] = ErrorSummary._of_blocks(partial(_read, file, spans))
        return out


def _read(file: _File, spans: list[list[int]]) -> Iterator[NDArray[np.float64]]:
    """The values in the byte ranges ``spans`` of ``file``, :data:`BLOCK` at a time."""
    for start, end in spans:
        at = start
        while at < end:
            file.seek(at)
            data = file.read(min(8 * BLOCK, end - at))
            at += len(data)
            yield np.frombuffer(data, dtype=np.float64)
