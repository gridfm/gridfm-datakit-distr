"""The independent verification of a planned window: its stages in OpenDSS, its joint checks.

A window plan (:class:`~gridfm_datakit_distr.opf.plan.WindowPlan`) earns ``plan_verified`` only
with an accepted solver status (:data:`~gridfm_datakit_distr.opf.support.SOLVED`), all its periods
(a complete window), every period's AC dispatch verified in OpenDSS at its prescribed state
(:func:`verify_stages`: :func:`~gridfm_datakit_distr.opf.verify.verify`, its tolerances
unchanged) and every joint check (:func:`~gridfm_datakit_distr.opf.plan.check_plan`). The four are
kept apart in :class:`PlanVerdict`; a live replay of the plan is another record again, never part
of this verdict.

Importing this module imports the engine (through :mod:`~gridfm_datakit_distr.opf.verify`), not
CasADi.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.opf.plan import JointChecks
from gridfm_datakit_distr.opf.support import SOLVED, OPFBounds
from gridfm_datakit_distr.opf.verify import Verification, verify

if TYPE_CHECKING:
    from gridfm_datakit_distr.opf.horizon import HorizonResult

Hold = Callable[[int], contextlib.AbstractContextManager[DssContext]]
"""``hold(k)``: a context manager giving an engine context that holds period ``k``'s scenario
(its loads, source and prescribed state, controls off), released on leaving."""


def verify_stages(
    result: HorizonResult, bounds: Sequence[OPFBounds], hold: Hold
) -> tuple[Verification, ...]:
    """Each period of ``result`` verified in the context ``hold`` gives for it, under its state's
    ``bounds`` (whose model is the state's); an exception is that period's failed verification,
    never raised."""
    out = []
    for k, (period, b) in enumerate(zip(result.periods, bounds, strict=True)):
        try:
            if b.built_from is None:
                raise ValueError("bounds without the model of their state")
            with hold(k) as ctx:
                out.append(verify(ctx, b.built_from, b, period))
        except Exception as exc:  # recorded per period, never dropped
            reason = f"{type(exc).__name__}: {exc}".splitlines()[0]
            out.append(Verification(False, reason, False, np.nan, np.nan))
    return tuple(out)


@dataclass(frozen=True, slots=True, eq=False)
class PlanVerdict:
    """A window's solver status, stage checks and joint checks, each apart."""

    solver_status: str
    horizon: int
    """``H``, the periods the window declares."""
    stages: tuple[Verification, ...] = ()
    """Each period's OpenDSS verification; empty when not run (an unsolved or incomplete
    window)."""
    joint: JointChecks | None = None
    """None when not run."""

    @property
    def solved(self) -> bool:
        return self.solver_status == SOLVED

    @property
    def complete(self) -> bool:
        """Every declared period planned and checked in OpenDSS."""
        return len(self.stages) == self.horizon > 0

    @property
    def stage_verified(self) -> bool:
        return self.complete and all(s.verified for s in self.stages)

    @property
    def joint_verified(self) -> bool:
        return self.joint is not None and self.joint.ok

    @property
    def plan_verified(self) -> bool:
        """An accepted solve, a complete window, every stage and every joint check."""
        return self.solved and self.stage_verified and self.joint_verified

    @property
    def stage_reason(self) -> str | None:
        """The first failed stage with its reason; None when none failed."""
        for k, s in enumerate(self.stages):
            if not s.verified:
                return f"period {k}: {s.reason}"
        return None

    @property
    def max_dv_pu(self) -> float:
        """The largest OpenDSS-vs-plan voltage gap over the stages (pu; NaN without any)."""
        gaps = [s.max_dv_pu for s in self.stages]
        return float(np.max(gaps)) if gaps else float("nan")
