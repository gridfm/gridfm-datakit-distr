"""Load profiles: the customers of a variant and what a scenario draws for them.

A provider is built for one variant and its customers (enabled loads, ordered by name) and draws
each scenario's active and reactive powers from the scenario's own streams. Profile time
is the offset from the start of the source's profile in seconds (``time_s``): no catalog source
dates its data (European LV: one unnamed day at 1-minute steps; EDP meter files: rows of P and Q
without timestamps).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.networks.prepare import Customer


class ProfileError(RuntimeError):
    """A provider cannot draw for a network (no loadshapes, unsupported shape, ...)."""


@dataclass(frozen=True, slots=True, eq=False)
class LoadDraw:
    """One scenario's setpoints, ordered as the provider's customers."""

    p_w: NDArray[np.float64]
    q_var: NDArray[np.float64]
    time_s: int | None = None
    """Profile time shared by all customers (``same_timestamp``); None otherwise."""
    customer_times_s: NDArray[np.int64] | None = None
    """Profile time of each customer when they do not share one."""
    global_scale: float | None = None
    """The synthetic provider's factor on all nominal loads."""

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LoadDraw):
            return NotImplemented
        times_equal = (self.customer_times_s is None and other.customer_times_s is None) or (
            self.customer_times_s is not None
            and other.customer_times_s is not None
            and np.array_equal(self.customer_times_s, other.customer_times_s)
        )
        return (
            np.array_equal(self.p_w, other.p_w)
            and np.array_equal(self.q_var, other.q_var)
            and self.time_s == other.time_s
            and times_equal
            and self.global_scale == other.global_scale
        )


class ProfileProvider(Protocol):
    name: str
    customers: tuple[Customer, ...]

    def draw(self, seed: int, net: int, k: int, s: int) -> LoadDraw:
        """Setpoints of scenario ``s`` of variant ``k`` of the network of key ``net``."""
        ...
