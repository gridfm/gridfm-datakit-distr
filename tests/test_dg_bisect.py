"""The DG capacity bisection retries a diverged midpoint from a fresh start."""

from __future__ import annotations

import math

import pytest

from gridfm_datakit_distr.variants.dg import search


def test_a_midpoint_that_diverges_once_is_solved_again() -> None:
    """``r(P) = P / 10 kW``: the bound is reached at 10 kW. A solve at a midpoint in (9.2, 9.8)
    kW diverges from a warm start (the previous point) and converges afresh: the search retries
    it afresh and ends ``ok`` at 10 kW."""
    retried: list[float] = []

    def probe(p_w: float, fresh: bool = False) -> tuple[bool, float]:
        if 9.2e3 < p_w < 9.8e3 and not fresh:  # inside the bracket (8, 16) kW only
            return False, math.nan
        if fresh:
            retried.append(p_w)
        return True, p_w / 10e3

    status, lo, hi = search(probe, 1e3)
    assert retried  # a midpoint diverged, then was solved afresh
    assert all(9.2e3 < p < 9.8e3 for p in retried)
    assert status == "ok"
    assert lo < 10e3 <= hi
    assert hi == pytest.approx(10e3, rel=1e-2)
