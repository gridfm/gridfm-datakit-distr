"""A horizon of ``H`` periods' AC OPF solved as one NLP, without intertemporal coupling.

Each period has its own network state (the taps and capacitor steps of a
:class:`~gridfm_datakit_distr.model.state.NetworkState`) and its own scenario: loads, source,
DER limits, costs and start (:class:`~gridfm_datakit_distr.opf.problem.SolveInputs`). Its block of
the NLP is the stage of its state's :class:`~gridfm_datakit_distr.opf.problem.OPFProblem`
(:attr:`~gridfm_datakit_distr.opf.problem.OPFProblem.stage`), shared by every period at that
state; :func:`~gridfm_datakit_distr.opf.stage.stage_solver` places the blocks side by side
(:class:`~gridfm_datakit_distr.opf.layout.StackLayout`) and weights each period's objective, by
its duration in hours for an energy cost. Storage units keep their set-points, as in the snapshot
OPF.

With nothing coupling the periods the NLP is separable: its Jacobian and Lagrangian Hessian are
block diagonal, and its optimum is the periods' snapshot optima side by side. One period of
weight 1 is the snapshot OPF itself, down to Ipopt's iterates.

:class:`HorizonCache` keeps a worker's horizons by what fixes their NLP (:class:`HorizonKey`), at
most a few: each costs an Ipopt solver over its stages, and its new states their CasADi blocks.

Requires the ``opf`` extra (CasADi).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.source import SourcePowerAt
from gridfm_datakit_distr.opf.layout import StackLayout
from gridfm_datakit_distr.opf.problem import OPFProblem, OPFResult, SolveInputs
from gridfm_datakit_distr.opf.stage import stage_solver
from gridfm_datakit_distr.opf.support import SOLVED, FloatArray, ZIPObjective

MAX_CACHED_HORIZONS = 4
"""Horizons a :class:`HorizonCache` keeps by default, those of the most recent keys."""

Devices = tuple[tuple[str, ...], ...]
"""A problem's device layout (:func:`devices`)."""


def devices(problem: OPFProblem) -> Devices:
    """The loads, PV units, wind units, storage units, DG and own units of ``problem`` by name,
    in the NLP's order: what the blocks of its ``x`` hold."""
    return (problem.load_names, problem.pv_names, problem.wind_names, problem.bess_names,
            problem.dg_names, problem.fixed_names)  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class HorizonResult:
    """One solve of a horizon, whatever its outcome."""

    status: str
    """Ipopt's return status of the whole horizon; only :data:`SOLVED` counts as solved."""
    objective: float
    """``sum_t weights[t] periods[t].objective``."""
    iterations: int
    t_solve_s: float
    periods: tuple[OPFResult, ...]
    """Each period's result, its objective unweighted; its ``status``, ``iterations`` and
    ``t_solve_s`` are the horizon's: one solve."""
    x: FloatArray
    """The solution per unit, the periods' blocks side by side (:attr:`OPFHorizon.layout`)."""

    @property
    def solved(self) -> bool:
        return self.status == SOLVED


class OPFHorizon:
    """The NLP of ``H`` periods side by side, built once; each scenario is one :meth:`solve`."""

    def __init__(
        self,
        problems: Sequence[OPFProblem],
        weights: Sequence[float] | None = None,
        time_limit_s: float = 300.0,
    ) -> None:
        """``problems``: each period's network state, in order (one object for periods at one
        state); ``weights``: each period's objective weight (default 1: the snapshot's
        objective), positive; ``time_limit_s``: wall-clock limit of one solve (s). ``ValueError``
        on no period or periods of different devices (:func:`devices`)."""
        if not problems:
            raise ValueError("a horizon has at least one period")
        if len({devices(p) for p in problems}) > 1:
            raise ValueError("the periods' loads or DER units differ")
        self.problems = tuple(problems)
        self.weights = (1.0,) * len(problems) if weights is None else tuple(map(float, weights))
        self.layout = StackLayout.of(tuple(p.layout for p in problems))
        """Where each period's block sits in the NLP's ``x``, ``p`` and ``g``."""
        self._solver = stage_solver([p.stage for p in problems], self.weights, time_limit_s)

    @property
    def horizon(self) -> int:
        """``H``, the number of periods."""
        return len(self.problems)

    def solve(self, periods: Sequence[SolveInputs]) -> HorizonResult:
        """Solve the scenario of each period at once (``periods``: one each, in order, as
        :meth:`OPFProblem.solve` takes them, its start included). The status is returned, never
        raised; ``ValueError`` on inputs a period's problem refuses."""
        if len(periods) != self.horizon:
            raise ValueError(f"{len(periods)} periods' inputs for a horizon of {self.horizon}")
        nlps = [p.stage_nlp(i) for p, i in zip(self.problems, periods, strict=True)]
        t0 = time.perf_counter()
        sol = self._solver(
            x0=np.concatenate([n.x0 for n in nlps]), p=np.concatenate([n.par for n in nlps]),
            lbx=np.concatenate([n.lbx for n in nlps]), ubx=np.concatenate([n.ubx for n in nlps]),
            lbg=np.concatenate([n.lbg for n in nlps]), ubg=np.concatenate([n.ubg for n in nlps]),
        )  # fmt: skip
        t_solve = time.perf_counter() - t0
        stats = self._solver.stats()
        status, iterations = str(stats["return_status"]), int(stats["iter_count"])
        x = np.asarray(sol["x"], dtype=np.float64).ravel()
        results = []
        for problem, nlp, block in zip(self.problems, nlps, self.layout.x, strict=True):
            xt = x[block]
            f = float(problem.stage.f(xt, nlp.par))
            results.append(problem.read_result(nlp, xt, f, status, iterations, t_solve))
        objective = sum(w * r.objective for w, r in zip(self.weights, results, strict=True))
        return HorizonResult(status, float(objective), iterations, t_solve, tuple(results), x)


@dataclass(frozen=True, slots=True)
class HorizonKey:
    """What fixes a horizon's NLP: its periods' network states in order, the device layout, the
    objective's structure (the source's import/export split, the ZIP loads' term, where the
    source's power is read, each period's weight) and the coupling between the periods."""

    state_ids: tuple[str, ...]
    devices: Devices
    export_split: bool
    zip_objective: ZIPObjective
    source_power_at: SourcePowerAt
    weights: tuple[float, ...]
    coupling: tuple[str, ...] = ()
    """The intertemporal couplings of the periods: none so far, the periods are separable."""

    @property
    def horizon(self) -> int:
        """``H``, the number of periods."""
        return len(self.state_ids)


class HorizonCache:
    """One worker's horizons by :class:`HorizonKey`: at most ``size``, a new key beyond that
    drops the least recently used one."""

    def __init__(
        self,
        problem_of: Callable[[str, bool], OPFProblem],
        devices: Devices,
        *,
        zip_objective: ZIPObjective = "import_cost",
        source_power_at: SourcePowerAt = "terminal",
        time_limit_s: float = 300.0,
        size: int = MAX_CACHED_HORIZONS,
    ) -> None:
        """``problem_of(state_id, export_split)``: the problem of a network state, of these
        ``devices`` and objective options (the worker's own, e.g. its bounded cache of
        problems); ``time_limit_s``: each horizon's limit of one solve."""
        self._problem_of = problem_of
        self.devices = devices
        self.zip_objective: ZIPObjective = zip_objective
        self.source_power_at: SourcePowerAt = source_power_at
        self.time_limit_s = time_limit_s
        self._horizons: BoundedCache[HorizonKey, OPFHorizon] = BoundedCache(size)

    def __len__(self) -> int:
        return len(self._horizons)

    def __contains__(self, key: object) -> bool:
        return key in self._horizons

    def key(
        self, state_ids: Sequence[str], export_split: bool, weights: Sequence[float] | None = None
    ) -> HorizonKey:
        """The key of the horizon of the states ``state_ids`` in order (weights default 1)."""
        ids = tuple(state_ids)
        w = (1.0,) * len(ids) if weights is None else tuple(map(float, weights))
        return HorizonKey(ids, self.devices, export_split, self.zip_objective,
                          self.source_power_at, w)  # fmt: skip

    def horizon(
        self, state_ids: Sequence[str], export_split: bool, weights: Sequence[float] | None = None
    ) -> OPFHorizon:
        """The horizon of :meth:`key`, built and kept if not held."""
        key = self.key(state_ids, export_split, weights)
        return self._horizons.get_or_set(key, lambda: self._build(key))

    def _build(self, key: HorizonKey) -> OPFHorizon:
        """The horizon of ``key``, each distinct state's problem asked once; ``ValueError`` if a
        problem does not match the key."""
        problems = {s: self._problem_of(s, key.export_split) for s in dict.fromkeys(key.state_ids)}
        for state_id, p in problems.items():
            have = (devices(p), p.export_split, p.zip_objective, p.source_power_at)
            if have != (key.devices, key.export_split, key.zip_objective, key.source_power_at):
                raise ValueError(f"the problem of state {state_id} does not match the horizon's "
                                 "devices or objective")  # fmt: skip
        return OPFHorizon([problems[s] for s in key.state_ids], key.weights, self.time_limit_s)
