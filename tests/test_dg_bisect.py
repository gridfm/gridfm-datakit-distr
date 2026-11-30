"""The DG capacity bisection retries a diverged midpoint from a fresh start."""

from __future__ import annotations

import math

import pytest

from gridfm_datakit_distr.variants.dg import search


def test_a_midpoint_that_diverges_once_is_solved_again() -> None:
    """``r(P) = P / 10 kW``: the bound is reached at 10 kW. The first solve at one midpoint
    diverges (a warm start from the previous point), the next solve there, which ``dg_capacity``
    starts afresh after a divergence, converges: the search ends ``ok`` at 10 kW."""
    tried: set[float] = set()

    def probe(p_w: float) -> tuple[bool, float]:
        if 9.2e3 < p_w < 9.8e3 and p_w not in tried:  # inside the bracket (8, 16) kW only
            tried.add(p_w)
            return False, math.nan
        return True, p_w / 10e3

    status, lo, hi = search(probe, 1e3)
    assert tried  # a midpoint diverged once
    assert status == "ok"
    assert lo < 10e3 <= hi
    assert hi == pytest.approx(10e3, rel=1e-2)
