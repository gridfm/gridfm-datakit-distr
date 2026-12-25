"""The storage units' feasible baseline on a QSTS live path (B13 F01, F03).

:class:`StorageLoop` is the one writer of the generated storage units' commands on the live context
(``CommandOwners`` ``storage``) and the one owner of their energy. Per path it starts every unit at
its configured energy at the start of the warm-up (``scenarios.storage.initial_soc``); per input row
the baseline policy requests an active power (``idle``: none; ``scripted``: the row's schedule
value times the unit's rating; ``load_following``: its customer's demand minus its PV unit's drawn
output) and no reactive power. At every control tick, before the solve,
:func:`~gridfm_datakit_distr.scenarios.storage.transition` clips the request to what the unit can
hold for the tick (``h`` seconds) and the feasible ``(P, Q)`` is written to its generator; only
once the tick's solve is accepted and every unit delivers its command
(:meth:`StorageLoop.check_delivery`) is its energy advanced (:meth:`StorageLoop.commit`). A retried
solve reuses the same command, and a failed solve, inner volt-var iteration, undelivered command
or rejected tick never advances the energy: it is integrated exactly once per accepted tick.

The delivered ``(P, Q)`` of the observed tick are the frame's storage set-points (``scenarios/der``,
the frozen label and the snapshot OPF, which keeps ``P`` and may dispatch ``Q`` within
``min(Q_max, sqrt(S^2 - P^2))`` on the isolated label context only). Each output interval, and the
warm-up as a whole, closes with one ``trajectories/storage`` row per unit (:meth:`record`): its
energy before and after in float64, the terminal energies charged and discharged, the request and
delivery of its last tick, the bounds of that tick and the bounds that clipped any tick.

``strict`` (``scripted`` only) refuses, before the first solve, a schedule that any unit cannot
follow exactly on any path: the same transitions the live path would take, from each path's
initial energy, at every tick.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.config.temporal import QstsStorage
from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.model.trajectory import TrajectoryPlan
from gridfm_datakit_distr.scenarios.der import RatedUnit
from gridfm_datakit_distr.scenarios.storage import (
    StorageLimits,
    StorageStep,
    reason_names,
    transition,
)
from gridfm_datakit_distr.solve.frames import InputFrame

__all__ = ["DELIVERY_REL_TOL", "StorageLoop"]

DELIVERY_REL_TOL = 1e-6
"""A unit delivers its command when ``|S_delivered - S_command| <= DELIVERY_REL_TOL *
max(|S_command|, 1 VA)``: the snapshot set-point check's rule and default
(:func:`~gridfm_datakit_distr.engine.setpoints.setpoint_report`)."""


class StorageLoop:
    """The baseline commands and the energy of a variant's storage units on one live context.
    Per-path state; :meth:`reset` at the start of every trajectory."""

    def __init__(
        self,
        ctx: DssContext,
        units: Sequence[RatedUnit],
        spec: QstsStorage,
        plan: TrajectoryPlan,
        *,
        engine_idx: Sequence[int],
        element_idx: NDArray[np.int32],
        customer_idx: Sequence[int],
        pv_idx: Sequence[int | None],
    ) -> None:
        """``engine_idx``: the units' 1-based ``Generators.Idx``; ``element_idx``: their
        ``variants/elements`` index; ``customer_idx``: each unit's customer in the input frame's
        load order; ``pv_idx``: its PV unit in the frame's PV order (None: no PV unit)."""
        self.ctx, self.spec, self.plan = ctx, spec, plan
        self.generators = tuple(u.generator for u in units)
        self.engine_idx, self.element_idx = tuple(engine_idx), element_idx
        self.customer_idx = np.asarray(customer_idx, dtype=np.intp)
        self.pv_idx = np.array([-1 if i is None else i for i in pv_idx], dtype=np.intp)
        self.rated_w = np.array([1e3 * u.kw for u in units], dtype=np.float64)
        self.limits = StorageLimits.of(
            [u.kw for u in units],
            [u.s_rated_va for u in units],
            [u.reactive_fraction * u.s_rated_va for u in units],
            spec,
        )
        socs = spec.initial_soc
        per_path = socs if isinstance(socs, list) else [socs] * plan.n_paths
        self.e0 = [self.limits.check_energy(s * self.limits.e_capacity_j) for s in per_path]
        """Each path's energy at the start of its warm-up (J per unit)."""
        self.dt_s = float(plan.control_step_s)
        if spec.strict:
            self._check_schedule()
        self.reset(0)

    # ------------------------------------------------------------------ path and rows

    def reset(self, r: int) -> None:
        """A new trajectory ``r``: its initial energy, nothing requested or delivered yet."""
        n = len(self.generators)
        self.e = self.e0[r].copy()
        self.request = np.zeros(n)
        self.pending: StorageStep | None = None
        self.last: StorageStep | None = None
        self.delivered = np.zeros(n, dtype=np.complex128)
        """``P + jQ`` each unit injected at the last checked solve (W, var)."""
        self.begin_interval()

    def begin_interval(self) -> None:
        """Start an output interval (or the warm-up): its energy before and its sums."""
        n = len(self.generators)
        self.e_before = self.e.copy()
        self.charged_j, self.discharged_j = np.zeros(n), np.zeros(n)
        self.limited = np.zeros(n, dtype=np.int32)
        self.reasons = np.zeros(n, dtype=np.uint8)

    def begin_row(self, offset: int, frame: InputFrame) -> None:
        """The policy's request for the row ``offset`` rows after the path's first warm-up row,
        from that row's (drawn) inputs ``frame``."""
        policy = self.spec.policy
        if policy == "scripted":
            assert self.spec.schedule is not None
            self.request = self.spec.schedule[offset] * self.rated_w
        elif policy == "load_following":
            pv = np.zeros(len(self.generators))
            if frame.pv is not None:
                has = self.pv_idx >= 0
                pv[has] = frame.pv.p_w[self.pv_idx[has]]
            self.request = frame.p_w[self.customer_idx] - pv
        else:
            self.request = np.zeros(len(self.generators))

    # ------------------------------------------------------------------ ticks

    def write(self) -> StorageStep:
        """The feasible command of the next tick, written to the live context (not yet
        committed: :meth:`commit` once the tick's solve is accepted)."""
        step = transition(self.limits, self.e, self.request, np.zeros(self.request.size),
                          self.dt_s)  # fmt: skip
        gens = self.ctx.api.Generators
        for j, p, q in zip(self.engine_idx, step.p_w, step.q_var, strict=True):
            gens.Idx(j)
            gens.kW(float(p) / 1e3)
            gens.kvar(float(q) / 1e3)
        self.pending = step
        return step

    def check_delivery(self) -> str | None:
        """Read back what each unit injects at the accepted solve into :attr:`delivered`; why the
        tick cannot be accepted when a unit is off its pending command (:data:`DELIVERY_REL_TOL`),
        None when every unit delivers it."""
        step = self.pending
        assert step is not None, "write a tick first"
        for u, name in enumerate(self.generators):
            self.ctx.activate_element(name)
            powers = np.asarray(self.ctx.api.CktElement.Powers(), dtype=np.float64)
            self.delivered[u] = -1e3 * complex(powers[0::2].sum(), powers[1::2].sum())
        command = step.p_w + 1j * step.q_var
        rel = np.abs(self.delivered - command) / np.maximum(np.abs(command), 1.0)
        off = np.flatnonzero(~(rel <= DELIVERY_REL_TOL))  # NaN is off
        if not off.size:
            return None
        u = int(off[0])
        return (
            f"storage unit {self.generators[u]} delivered {self.delivered[u]:.6g} VA against its "
            f"command {command[u]:.6g} VA"
        )

    def commit(self) -> None:
        """Advance the energy by the written tick, once, on its accepted solve."""
        step = self.pending
        assert step is not None, "write a tick first"
        self.e = step.e_next_j
        self.charged_j += self.dt_s * step.p_ch_w
        self.discharged_j += self.dt_s * step.p_dis_w
        self.limited += step.reasons != 0
        self.reasons |= step.reasons
        self.last, self.pending = step, None

    def delivered_w(self) -> NDArray[np.float64]:
        """Active power delivered at the last accepted tick (W); 0 before the first."""
        return np.zeros(len(self.generators)) if self.last is None else self.last.p_w.copy()

    # ------------------------------------------------------------------ records

    def record(self, step_idx: int | None) -> list[dict[str, Any]]:
        """The ``trajectories/storage`` rows of the interval that just closed (``step_idx`` None:
        the warm-up), without the path's identity; then a new interval starts."""
        last = self.last
        assert last is not None, "no accepted tick in the interval"
        rows = [
            {
                "step_idx": step_idx,
                "element_idx": int(self.element_idx[u]),
                "e_before_j": float(self.e_before[u]),
                "e_after_j": float(self.e[u]),
                "soc": float(self.e[u] / self.limits.e_capacity_j[u]),
                "e_charge_j": float(self.charged_j[u]),
                "e_discharge_j": float(self.discharged_j[u]),
                "p_req_w": float(self.request[u]),
                "q_req_var": 0.0,
                "p_w": float(last.p_w[u]),
                "q_var": float(last.q_var[u]),
                "p_ch_limit_w": float(last.p_ch_limit_w[u]),
                "p_dis_limit_w": float(last.p_dis_limit_w[u]),
                "n_limited_ticks": int(self.limited[u]),
                "limit_reason": reason_names(int(self.reasons[u])),
            }
            for u in range(len(self.generators))
        ]
        self.begin_interval()
        return rows

    # ------------------------------------------------------------------ strict

    def _check_schedule(self) -> None:
        """``ValueError`` naming the first unit, path, row and bound at which the scripted
        schedule cannot be followed exactly (module docstring)."""
        assert self.spec.schedule is not None
        plan, ticks = self.plan, self.plan.ticks_per_input_row
        q = np.zeros(len(self.generators))
        for r, e in enumerate(self.e0):
            for offset, value in enumerate(self.spec.schedule):
                request = value * self.rated_w
                for _ in range(ticks):
                    step = transition(self.limits, e, request, q, self.dt_s)
                    if step.reasons.any():
                        u = int(np.flatnonzero(step.reasons)[0])
                        raise ValueError(
                            f"storage.strict: {self.generators[u]} cannot follow the schedule on "
                            f"path {r} at input row {offset} (source row "
                            f"{plan.start_index(r) + offset}): requested {request[u]:.6g} W, "
                            f"limited by {reason_names(int(step.reasons[u]))}"
                        )
                    e = step.e_next_j
