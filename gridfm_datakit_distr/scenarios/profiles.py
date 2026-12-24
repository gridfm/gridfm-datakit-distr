"""Load profiles: what a scenario draws for the customers of a variant.

A provider is built for one variant and its customers (enabled loads, ordered by name:
:func:`~gridfm_datakit_distr.networks.prepare.customers_of`) and draws each scenario's active and
reactive powers from the scenario's own streams. Profile time is the offset from the start of the
source's profile in seconds (``time_s``): no catalog source dates its data (European LV: one
unnamed day at 1-minute steps; EDP meter files: rows of P and Q without timestamps).

``synthetic`` (:class:`SyntheticProvider`): per variant a load level ``L`` (``variant_scale``
spec, drawn with the variant's perturbation), per scenario a global factor ``g``
(``global_scale`` spec) and per customer a mean-one lognormal factor
``m = exp(sigma·z - sigma²/2)``, ``z ~ N(0, 1)``, so that ``E[P] = L · E[g] · P_nominal``; per
customer a power factor ``pf`` (spec): ``P = L · g · m · P_nominal``, ``Q = P · tan(acos(pf))``
(lagging, the sign of ``P``). Each quantity has its own stream.

``network_loadshapes`` (:class:`LoadshapeProvider`) reads the loads' loadshapes through the
engine: the EDP masters attach each meter's file to its load (``Load.Pn daily=Pn``,
``Loadshape.Pn PQCSVFile=PQ_csv/Pn.csv``), so the meter data are the loadshapes. Series follow the
engine, read from the network compiled by its recipe without the coincident-peak base loads,
which replace the base kW the multipliers scale: the daily shape, else the yearly one;
``UseActual``: multipliers are kW and kvar, else they scale the base kW and kvar; without a Q
curve, Q keeps the base kvar/kW ratio. Point ``k`` (1-based) applies at ``k · interval``. Shapes
of one point are constants, not profiles. The profile window is the duration of the shortest
multi-point shape, so every mapped customer has a measured value at every time drawn; customers
without a multi-point shape keep a constant (their one point or their nominal value).
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import LoadshapeLoads, SyntheticLoads
from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.seeds import scenario_rng
from gridfm_datakit_distr.networks.catalog import LOCAL_SOURCE, Network
from gridfm_datakit_distr.networks.compile import compile_network
from gridfm_datakit_distr.networks.prepare import Customer
from gridfm_datakit_distr.normalize.loads import (
    LoadNormalisationError,
    profile_interval,
    read_loadshapes,
)


class ProfileError(RuntimeError):
    """A provider cannot draw for a network (no loadshapes, unsupported shape, ...)."""


@dataclass(frozen=True, slots=True, eq=False)
class LoadDraw:
    """One scenario's setpoints, ordered as the provider's customers."""

    p_w: NDArray[np.float64]
    q_var: NDArray[np.float64]
    time_s: int | None = None
    """Profile time shared by all customers (``same_timestamp``); None otherwise."""
    global_scale: float | None = None
    """The synthetic provider's factor on all nominal loads."""


# ------------------------------------------------------------------------------ synthetic


class SyntheticProvider:
    name = "synthetic"

    def __init__(
        self, customers: Sequence[Customer], spec: SyntheticLoads, level: float = 1.0
    ) -> None:
        """``level``: the variant's load level ``L``."""
        self.customers = tuple(customers)
        self.spec = spec
        self._p_nominal = level * np.array([c.p_w for c in self.customers], dtype=np.float64)

    def draw(self, seed: int, net: int, k: int, s: int) -> LoadDraw:
        n = len(self.customers)
        g = float(self.spec.global_scale.sample(scenario_rng(seed, net, k, s, "load_scale")))
        sigma = self.spec.local_sigma
        z = scenario_rng(seed, net, k, s, "load_noise").standard_normal(n)
        m = np.exp(sigma * z - sigma**2 / 2)
        rng = scenario_rng(seed, net, k, s, "power_factor")
        pf = np.array([float(self.spec.power_factor.sample(rng)) for _ in range(n)])
        p = g * m * self._p_nominal
        q = p * np.tan(np.arccos(pf))
        return LoadDraw(p_w=p, q_var=q, global_scale=g)


# ------------------------------------------------------------------------------ loadshapes


MAX_CACHED_SERIES = 4
"""Networks whose series a process keeps (a dataset's tasks run one network at a time)."""


@dataclass(frozen=True, slots=True, eq=False)
class LoadshapeSeries:
    """The loads' profiles of a network over the common window."""

    interval_s: int
    names: tuple[str, ...]
    """Loads with a multi-point shape, ordered by name."""
    p_w: NDArray[np.float64]
    """``(len(names), n_times)``."""
    q_var: NDArray[np.float64]
    constants: dict[str, tuple[float, float]]
    """Loads with a one-point shape -> (P W, Q var)."""

    @property
    def times_s(self) -> NDArray[np.int64]:
        return self.interval_s * np.arange(1, self.p_w.shape[1] + 1, dtype=np.int64)


_SERIES: BoundedCache[tuple[str, str], LoadshapeSeries] = BoundedCache(MAX_CACHED_SERIES)
"""The series this process read, by network and cache root: compiling EDP urban takes 30 s, and
every variant's runner reads the same series (providers only index into them)."""
_SERIES_LOCK = threading.Lock()
"""Guards :data:`_SERIES` and :data:`_READ_LOCKS`; held only to look up or store."""
_READ_LOCKS: dict[tuple[str, str], threading.Lock] = {}
"""One lock per key, held while that network is read (a few per process: never pruned)."""


def read_series(
    network: Network, root: Path | None = None, *, refresh: bool = False
) -> LoadshapeSeries:
    """The loads' loadshapes of ``network`` (:func:`_read_series`), read once per process:
    threads asking for one network wait for its one read, other networks are read meanwhile."""
    key = (network.model_dump_json(), str(root))
    with _SERIES_LOCK:
        read_lock = _READ_LOCKS.setdefault(key, threading.Lock())
    with read_lock:
        with _SERIES_LOCK:
            cached = None if refresh else _SERIES.get(key)
        if cached is None:
            cached = _read_series(network, root)
            with _SERIES_LOCK:
                _SERIES.set(key, cached)
    return cached


def _read_series(network: Network, root: Path | None = None) -> LoadshapeSeries:
    """Compile ``network`` without coincident-peak base loads and read its loads' loadshapes."""
    ctx = DssContext.new()
    compile_network(ctx, network.model_copy(update={"base_loads": "as_is"}), root)
    try:
        loads = sorted(
            (load for load in read_loadshapes(ctx) if load.shape), key=lambda load: load.name
        )
        interval = profile_interval(loads)
    except LoadNormalisationError as exc:
        raise ProfileError(f"{network.id}: {exc}") from exc
    if not loads:
        raise ProfileError(f"{network.id}: no load has a daily or yearly loadshape")
    profiles: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    constants: dict[str, tuple[float, float]] = {}
    for load in loads:
        name = f"Load.{load.name}"
        p = 1e3 * load.pmult * (1.0 if load.use_actual else load.kw)
        if load.qmult is not None:
            q = 1e3 * load.qmult * (1.0 if load.use_actual else load.kvar)
        else:
            q = p * (load.kvar / load.kw if load.kw else 0.0)
        if load.pmult.size == 1:
            constants[name] = (float(p[0]), float(q[0]))
        else:
            profiles[name] = (p, q)
    if interval is None:
        raise ProfileError(f"{network.id}: no load has a loadshape of more than one point")
    n = min(p.size for p, _ in profiles.values())
    names = tuple(sorted(profiles))
    return LoadshapeSeries(
        interval_s=interval,
        names=names,
        p_w=np.array([profiles[c][0][:n] for c in names]),
        q_var=np.array([profiles[c][1][:n] for c in names]),
        constants=constants,
    )


class LoadshapeProvider:
    """Draws a profile time per scenario (or per customer) uniformly over the window."""

    name = "network_loadshapes"

    def __init__(
        self, customers: Sequence[Customer], series: LoadshapeSeries, *, same_timestamp: bool = True
    ) -> None:
        self.customers = tuple(customers)
        self.series = series
        self.same_timestamp = same_timestamp
        row = {n: r for r, n in enumerate(series.names)}
        self._rows = np.array([row.get(c.element, -1) for c in self.customers])
        fixed = [
            series.constants.get(c.element, (c.p_w, c.q_var)) for c in self.customers
        ]  # one-point shapes, else nominal values
        self._fixed_p = np.array([f[0] for f in fixed])
        self._fixed_q = np.array([f[1] for f in fixed])

    @property
    def n_times(self) -> int:
        """The rows of the profile window (the shortest multi-point shape)."""
        return int(self.series.p_w.shape[1])

    @property
    def interval_s(self) -> int:
        """The row spacing in seconds."""
        return self.series.interval_s

    def read_index(self, t: int) -> LoadDraw:
        """The customers' setpoints at the series' time index ``t`` (zero-based), deterministically.

        Mapped customers take their profile row at ``t``; customers without a multi-point shape
        keep their constant (one-point shape or nominal value). Values are in W and var, in the
        provider's customer order. ``IndexError`` for ``t`` outside ``[0, n_times)``: profiles
        are never wrapped implicitly.
        """
        n_times = self.series.p_w.shape[1]
        if not 0 <= t < n_times:
            raise IndexError(f"profile time index {t} out of range [0, {n_times})")
        mapped = self._rows >= 0
        p, q = self._fixed_p.copy(), self._fixed_q.copy()
        p[mapped] = self.series.p_w[self._rows[mapped], t]
        q[mapped] = self.series.q_var[self._rows[mapped], t]
        return LoadDraw(p_w=p, q_var=q, time_s=int(self.series.times_s[t]))

    def draw(self, seed: int, net: int, k: int, s: int) -> LoadDraw:
        # one time for all on "profile_time"; per-customer times on their own stream, since the PV
        # hour of a scenario without a common time is drawn from "profile_time"
        stream = "profile_time" if self.same_timestamp else "customer_times"
        rng = scenario_rng(seed, net, k, s, stream)
        n_times = self.series.p_w.shape[1]
        if self.same_timestamp:
            return self.read_index(int(rng.integers(n_times)))
        ts = rng.integers(n_times, size=len(self.customers))
        mapped = self._rows >= 0
        p, q = self._fixed_p.copy(), self._fixed_q.copy()
        p[mapped] = self.series.p_w[self._rows[mapped], ts[mapped]]
        q[mapped] = self.series.q_var[self._rows[mapped], ts[mapped]]
        return LoadDraw(p_w=p, q_var=q)


# ------------------------------------------------------------------------------ providers

ProfileProvider = SyntheticProvider | LoadshapeProvider


def make_provider(
    config: SyntheticLoads | LoadshapeLoads,
    customers: Sequence[Customer],
    network: Network,
    root: Path | None = None,
    level: float = 1.0,
) -> ProfileProvider:
    """The provider ``config.provider`` for a variant's customers; ``level``, the variant's load
    level, scales the synthetic provider's nominal loads (drawn for it only)."""
    if isinstance(config, SyntheticLoads):
        return SyntheticProvider(customers, config, level)
    return LoadshapeProvider(
        customers, read_series(network, root), same_timestamp=config.same_timestamp
    )


def profile_issues(
    config: SyntheticLoads | LoadshapeLoads, networks: Sequence[Network], root: Path | None = None
) -> list[str]:
    """Why ``config.provider`` cannot serve each network it cannot serve, before any work: a
    loadshape provider reads each network's loadshapes as :func:`make_provider` does."""
    if config.provider == "synthetic":
        return []
    issues = []
    for network in networks:
        try:
            # A local master or its profiles can change in place between runs. Read them
            # once here, then let all variants of this run share the freshly compiled series.
            read_series(network, root, refresh=network.source == LOCAL_SOURCE)
        except ProfileError as exc:
            issues.append(str(exc))
    return issues
