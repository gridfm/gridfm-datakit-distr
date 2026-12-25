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

A :class:`~gridfm_datakit_distr.opf.temporal.Coupling` ties the periods together: the storage
units' active power free and their energy carried from period to period, the DG's ramps, a
terminal rule, a monetary tariff (:mod:`~gridfm_datakit_distr.opf.temporal`). Its block
(:mod:`~gridfm_datakit_distr.opf.coupling`) follows the periods' blocks, which stay those of the
snapshot; each solve takes the coupling's numbers
(:class:`~gridfm_datakit_distr.opf.temporal.TemporalInputs`). The periods are then weighted by
their durations in hours.

:class:`HorizonCache` keeps a worker's horizons by what fixes their NLP (:class:`HorizonKey`), at
most a few: each costs an Ipopt solver over its stages, and its new states their CasADi blocks.

Requires the ``opf`` extra (CasADi).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.source import SourcePowerAt
from gridfm_datakit_distr.opf.constraints import storage_schedule_check
from gridfm_datakit_distr.opf.coupling import CouplingBlock, build_coupling
from gridfm_datakit_distr.opf.layout import CouplingLayout, StackLayout, within
from gridfm_datakit_distr.opf.problem import OPFProblem, OPFResult, SolveInputs, StageNLP
from gridfm_datakit_distr.opf.stage import stage_solver
from gridfm_datakit_distr.opf.support import SOLVED, TOLERANCE_PU, FloatArray, ZIPObjective
from gridfm_datakit_distr.opf.temporal import (
    S_PER_H,
    UNCOUPLED,
    BlockNumbers,
    Coupling,
    Resolved,
    TemporalInputs,
    TemporalResult,
    bess_box,
    block_numbers,
    monetary_costs,
    resolve,
    screen,
    simultaneous,
    tariff_costs,
)
from gridfm_datakit_distr.scenarios.storage import q_limit_var

MAX_CACHED_HORIZONS = 4
"""Horizons a :class:`HorizonCache` keeps by default, those of the most recent keys."""

Devices = tuple[tuple[str, ...], ...]
"""A problem's device layout (:func:`devices`)."""


def devices(problem: OPFProblem) -> Devices:
    """The loads, PV units, wind units, storage units, DG and own units of ``problem`` by name,
    in the NLP's order: what the blocks of its ``x`` hold."""
    return (problem.load_names, problem.pv_names, problem.wind_names, problem.bess_names,
            problem.dg_names, problem.fixed_names)  # fmt: skip


@dataclass(frozen=True, slots=True)
class NLPSize:
    """The size of a horizon's NLP as Ipopt sees it: what its sparse factorisation scales with."""

    variables: int
    rows: int
    """Constraint rows (equalities and inequalities)."""
    jac_nnz: int
    """Structural nonzeros of the constraint Jacobian."""
    hess_nnz: int
    """Structural nonzeros of the Lagrangian Hessian, as the solver's Hessian function stores
    them."""


@dataclass(frozen=True, slots=True, eq=False)
class HorizonResult:
    """One solve of a horizon, whatever its outcome."""

    status: str
    """Ipopt's return status of the whole horizon; only :data:`SOLVED` counts as solved."""
    objective: float
    """``sum_t weights[t] periods[t].objective`` plus the coupling block's objective (the
    storage throughput and terminal value), all in the periods' cost units times hours."""
    iterations: int
    t_solve_s: float
    periods: tuple[OPFResult, ...]
    """Each period's result, its objective unweighted; its ``status``, ``iterations`` and
    ``t_solve_s`` are the horizon's: one solve."""
    x: FloatArray
    """The solution per unit, the periods' blocks side by side (:attr:`OPFHorizon.layout`),
    then the coupling block's ``z``."""
    temporal: TemporalResult | None = None
    """A coupled solve's storage schedule, checks, causes and money; None without coupling."""

    @property
    def solved(self) -> bool:
        return self.status == SOLVED

    @property
    def physical(self) -> bool:
        """Solved and, coupled, a physical schedule (:attr:`TemporalResult.physical`): a label."""
        return self.solved and (self.temporal is None or self.temporal.physical)


class OPFHorizon:
    """The NLP of ``H`` periods side by side, built once; each scenario is one :meth:`solve`."""

    def __init__(
        self,
        problems: Sequence[OPFProblem],
        weights: Sequence[float] | None = None,
        time_limit_s: float = 300.0,
        coupling: Coupling = UNCOUPLED,
    ) -> None:
        """``problems``: each period's network state, in order (one object for periods at one
        state); ``weights``: each period's objective weight (default 1: the snapshot's
        objective), positive, with a coupling its duration in hours; ``time_limit_s``:
        wall-clock limit of one solve (s); ``coupling``: what ties the periods (default nothing).
        ``ValueError`` on no period, periods of different devices (:func:`devices`), or a
        coupling block over periods of different power bases."""
        if not problems:
            raise ValueError("a horizon has at least one period")
        if len({devices(p) for p in problems}) > 1:
            raise ValueError("the periods' loads or DER units differ")
        self.problems = tuple(problems)
        self.weights = (1.0,) * len(problems) if weights is None else tuple(map(float, weights))
        self.layout = StackLayout.of(tuple(p.layout for p in problems))
        """Where each period's block sits in the NLP's ``x``, ``p`` and ``g``."""
        self.coupling = coupling
        self._block: CouplingBlock | None = None
        if coupling.block:
            if len({p.s_base_va for p in problems}) > 1:
                raise ValueError("a coupled horizon needs one power base for all its periods")
            self._block = build_coupling(*self._positions())
        stages = [p.stage for p in problems]
        self._solver = stage_solver(stages, self.weights, time_limit_s, self._block)

    def _positions(self) -> tuple[CouplingLayout, np.ndarray, np.ndarray, np.ndarray]:
        """The coupling block's layout and where the storage units' ``P``, ``Q`` and the ramped
        DG's ``P`` of each period sit in the stacked ``x``, ``(H, n)`` each."""
        c, h = self.coupling, self.horizon
        free = c.storage != "fixed"

        def at(kind: int, reactive: bool, on: bool) -> np.ndarray:
            rows = [self.layout.x_index(t, within(p.layout.x_gq if reactive else p.layout.x_gp,
                                                  p.control_kinds[kind]) if on else slice(0, 0))
                    for t, p in enumerate(self.problems)]  # fmt: skip
            return np.array(rows, dtype=np.int64).reshape(h, -1)

        first = self.problems[0]
        layout = CouplingLayout.of(h, len(first.bess_names) if free else 0,
                                   len(first.dg_names) if c.dg_ramp else 0,
                                   c.terminal in ("cyclic", "cyclic_min"))  # fmt: skip
        return layout, at(2, False, free), at(2, True, free), at(3, False, c.dg_ramp)

    @property
    def horizon(self) -> int:
        """``H``, the number of periods."""
        return len(self.problems)

    def size(self) -> NLPSize:
        """The NLP's variables, rows and derivative nonzeros (affine in ``H`` for a fixed
        network and coupling)."""
        jac = self._solver.get_function("nlp_jac_g").sparsity_out(1)
        hess = self._solver.get_function("nlp_hess_l").sparsity_out(0)
        return NLPSize(jac.size2(), jac.size1(), jac.nnz(), hess.nnz())

    def solve(
        self, periods: Sequence[SolveInputs], temporal: TemporalInputs | None = None
    ) -> HorizonResult:
        """Solve the scenario of each period at once (``periods``: one each, in order, as
        :meth:`OPFProblem.solve` takes them, its start included; with free storage its
        ``bess_p_w`` is the start alone, its bounds from ``temporal``), coupled by ``temporal``
        (whose :attr:`~TemporalInputs.coupling` must be the horizon's). The status is returned,
        never raised; ``ValueError`` on inputs a period's problem or the coupling refuses."""
        if len(periods) != self.horizon:
            raise ValueError(f"{len(periods)} periods' inputs for a horizon of {self.horizon}")
        given = UNCOUPLED if temporal is None else temporal.coupling
        if given != self.coupling:
            raise ValueError(f"inputs of {given} for a horizon of {self.coupling}")
        first, r = self.problems[0], None
        if temporal is not None:
            r = resolve(temporal, np.asarray(self.weights), len(first.bess_names),
                        len(first.dg_names))  # fmt: skip
            if r.prices is not None:
                n_before_dg = first.control_kinds[3].start
                periods = [replace(i, costs=tariff_costs(i.costs, r.prices, t, n_before_dg,
                                                         r.scale))
                           for t, i in enumerate(periods)]  # fmt: skip
        nlps = [p.stage_nlp(i) for p, i in zip(self.problems, periods, strict=True)]
        names = ("x0", "par", "lbx", "ubx", "lbg", "ubg")
        vectors = {k: [np.array(getattr(n, k)) for n in nlps] for k in names}
        numbers = None if self._block is None else self._couple(r, vectors)
        if numbers is not None:
            for k, v in zip(names, (numbers.z0, numbers.par, numbers.lbz, numbers.ubz,
                                    numbers.lbg, numbers.ubg), strict=True):  # fmt: skip
                vectors[k].append(v)
        args = {("p" if k == "par" else k): np.concatenate(v) for k, v in vectors.items()}
        t0 = time.perf_counter()
        sol = self._solver(**args)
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
        z = x[self.layout.x[-1].stop :]
        if self._block is not None and numbers is not None:
            y = self._block.y(x, z)
            objective += float(self._block.fg(y, numbers.par)[0]) * first.s_base_va
        extra = None
        if r is not None:
            results, extra = self._temporal(r, results, nlps, z, float(objective))
        return HorizonResult(status, float(objective), iterations, t_solve, tuple(results), x,
                             extra)  # fmt: skip

    def _couple(self, r: Resolved | None, vectors: dict[str, list[FloatArray]]) -> BlockNumbers:
        """The coupling block's numbers; with free storage each period's storage units free
        within their temporal bounds in ``vectors`` (``x0`` clipped into them)."""
        assert r is not None
        assert self._block is not None
        layout, s = self._block.layout, self.problems[0].s_base_va
        p_start = np.zeros((self.horizon, layout.n_bess))
        if layout.n_bess:
            assert r.limits is not None
            p_lo, p_hi, q_hi, _ = bess_box(r.limits, s)
            for t, problem in enumerate(self.problems):
                bess, lay = problem.control_kinds[2], problem.layout
                kp, kq = within(lay.x_gp, bess), within(lay.x_gq, bess)
                vectors["lbx"][t][kp], vectors["ubx"][t][kp] = p_lo, p_hi
                vectors["lbx"][t][kq], vectors["ubx"][t][kq] = -q_hi, q_hi
                vectors["x0"][t][kp] = p_start[t] = np.clip(vectors["x0"][t][kp], p_lo, p_hi)
        return block_numbers(r, layout, s, p_start)

    def _temporal(
        self, r: Resolved, results: list[OPFResult], nlps: list[StageNLP], z: FloatArray,
        objective: float,
    ) -> tuple[list[OPFResult], TemporalResult]:  # fmt: skip
        """The periods' results with the storage units' planned set-points and reactive envelope
        at them, and the :class:`TemporalResult` of the solution's ``z``."""
        first, h = self.problems[0], self.horizon
        s = first.s_base_va
        n = 0 if self._block is None else self._block.layout.n_bess
        layout = CouplingLayout.of(h, 0, 0, False) if self._block is None else self._block.layout
        p_ch = np.array([z[layout.ch(t)] for t in range(h)]).reshape(h, n) * s
        p_dis = np.array([z[layout.dis(t)] for t in range(h)]).reshape(h, n) * s
        e = np.array([z[layout.e(k)] for k in range(h + 1)]).reshape(h + 1, n) * S_PER_H * s
        names, schedule = first.bess_names, None
        both: tuple[tuple[int, str], ...] = ()
        if n:
            lim = r.limits
            assert lim is not None
            results = [replace(x, bess_p_set_w=x.bess_p_w, bess_s_rated_va=lim.s_rated_va,
                               bess_q_max_var=q_limit_var(lim.q_max_var, lim.s_rated_va,
                                                          x.bess_p_w))
                       for x in results]  # fmt: skip
            p = np.array([x.bess_p_w for x in results])
            q = np.array([x.bess_q_var for x in results])
            schedule = storage_schedule_check(lim, r.e0_j, r.dt_s, p, q, names, TOLERANCE_PU * s)
            both = simultaneous(p_ch, p_dis, lim.s_rated_va, s, names)
        dg_max = np.array([nlp.dg_p_max_w for nlp in nlps]).reshape(h, -1)
        causes = screen(r, dg_max, names, first.dg_names)
        costs = None
        if r.prices is not None:
            source = np.array([x.source_p_w for x in results])
            dg = np.array([x.dg_p_w for x in results]).reshape(h, -1)
            gained = e[-1] - e[0] if n else np.zeros(0)
            costs = monetary_costs(r.prices, r.dt_s, source, np.sum(p_ch + p_dis, axis=1), dg,
                                   r.value, gained, objective * r.scale / 1e6)  # fmt: skip
        return results, TemporalResult(p_ch, p_dis, e, both, schedule, causes, costs)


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
    coupling: Coupling = UNCOUPLED
    """The intertemporal coupling of the periods (default none: separable): every storage mode,
    terminal rule, ramp and tariff a key of its own."""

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
        self,
        state_ids: Sequence[str],
        export_split: bool,
        weights: Sequence[float] | None = None,
        coupling: Coupling = UNCOUPLED,
    ) -> HorizonKey:
        """The key of the horizon of the states ``state_ids`` in order (weights default 1)."""
        ids = tuple(state_ids)
        w = (1.0,) * len(ids) if weights is None else tuple(map(float, weights))
        return HorizonKey(ids, self.devices, export_split, self.zip_objective,
                          self.source_power_at, w, coupling)  # fmt: skip

    def horizon(
        self,
        state_ids: Sequence[str],
        export_split: bool,
        weights: Sequence[float] | None = None,
        coupling: Coupling = UNCOUPLED,
    ) -> OPFHorizon:
        """The horizon of :meth:`key`, built and kept if not held."""
        key = self.key(state_ids, export_split, weights, coupling)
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
        return OPFHorizon([problems[s] for s in key.state_ids], key.weights, self.time_limit_s,
                          key.coupling)  # fmt: skip
