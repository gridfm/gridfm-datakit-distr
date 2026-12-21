"""The Z-bus fixed point on a weakly grounded bus: it settles to round-off, and a load past the
line's transfer limit still has no fixed point."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.validate.closed_loop import fixed_point
from tests.circuits import DELTA_DELTA
from tests.test_kron_edges import base_case, loaded

# Nothing on the delta-delta secondary (IEEE 123's bus 610): its common mode is tied to ground
# only by the windings' anti-float admittance, 1e-8 of their own.
FLOATING = (
    DELTA_DELTA["master.dss"]
    .replace("New Load.x bus1", "! New Load.x bus1")
    .replace("New Generator.pv_x", "! New Generator.pv_x")
    .replace("~ vminpu=0.6", "! ~ vminpu=0.6")
)


def test_the_fixed_point_is_smooth_on_a_floating_bus(tmp_path: Path) -> None:
    """Loads 1e-12 larger move the fixed point by round-off. Partial pivoting moved it 1e-8 pu
    here and 1e-6 on IEEE 123, where the iteration then never settled."""
    sc = base_case(loaded(tmp_path, FLOATING))
    base = sc.variant.base_v
    v, iterations = fixed_point(sc)
    assert iterations <= 10
    assert np.max(np.abs(v - sc.v) / base) < 1e-8  # measured 7e-9 (1.7e-8 before)
    nudged, _ = fixed_point(
        replace(sc, s_drawn={k: s * (1 + 1e-12) for k, s in sc.s_drawn.items()})
    )
    assert np.max(np.abs(nudged - v) / base) < 1e-12  # measured 5.5e-15 (9.9e-9 before)


def test_a_diverging_dispatch_stops_at_the_first_non_finite_voltage() -> None:
    """A dispatch that solves to non-finite voltages bails out at once: NaN steps never settle,
    so without the check the iteration would spin to ``max_iter``."""
    from gridfm_datakit_distr.validate.closed_loop import _iterate

    class Diverging:
        """A fake system: one finite step that does not settle, then NaN."""

        scenario_id = 7

        def __init__(self) -> None:
            self.calls = 0

        def injections(self, v: np.ndarray) -> np.ndarray:
            return v

        def solve(self, injections: np.ndarray) -> np.ndarray:
            self.calls += 1
            if self.calls == 1:
                return np.full(3, 2.0 + 0j)
            return np.full(3, np.nan + 0j)

    system = Diverging()
    with pytest.raises(ValueError, match="scenario 7: non-finite voltages in iteration 2"):
        _iterate(system, np.ones(3, dtype=np.complex128), np.ones(3), max_iter=500)
    assert system.calls == 2  # stopped at once, not after 500 iterations


def test_a_load_past_the_transfer_limit_has_no_fixed_point(tmp_path: Path) -> None:
    """21 MVA through a 0.3 + 0.3j ohm line at 4.16 kV, past its ~11 MVA nose: no power flow."""
    sc = base_case(loaded(tmp_path, FLOATING))
    with pytest.raises(ValueError, match="no fixed point"):
        fixed_point(replace(sc, s_drawn={k: 100 * s for k, s in sc.s_drawn.items()}))
