"""Pseudo-measurements of the net power drawn at single-phase service points, fitted on the
training scenarios of a dataset alone.

A service with no reading (never metered, or its meter dropped out) is given a prior instead:
the mean and spread of its net active and reactive power over the converged training
scenarios. The power is read by the nodal power operator of
:mod:`gridfm_datakit_distr.measurements.operators`, ``-(V[p] - V[q]) * conj((Y_state @ V)[p])``,
the quantity a service meter reads: import positive, export negative, W and var.

Each ``(network_id, service_id)`` keeps a running Welford mean and sum of squared deviations
(constant memory per service, numerically stable), and so does the pool of every training
observation of every service. A standard deviation is the sample one (``ddof=1``), never below a
floor; a single observation has the floor. A service never seen in training gets the pooled
prior (``population`` policy) or none (``unavailable``): it is never read as a zero.

Only the training scenarios are read: their keys are selected through
:func:`gridfm_datakit_distr.io.splits.select_scenarios`, and the provenance records a digest of
them, so changing anything of a validation or test scenario leaves the priors unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.splits import SPLITS, select_scenarios
from gridfm_datakit_distr.measurements.operators import compile_operators
from gridfm_datakit_distr.measurements.placement import (
    build_measurement_layout,
    enumerate_service_points,
)
from gridfm_datakit_distr.measurements.types import (
    CHANNEL_UNITS,
    ChannelKind,
    ChannelSpec,
    MeasurementLayout,
    ObservationSet,
    SensorSpec,
    ServicePoint,
)
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ids import split_scenario_id

FallbackPolicy = Literal["population", "unavailable"]
FALLBACK_POLICIES: tuple[str, ...] = get_args(FallbackPolicy)
_POWER: tuple[tuple[ChannelKind, ChannelKind], ...] = (
    ("p_service", "p_pseudo"),
    ("q_service", "q_pseudo"),
)
"""Per component (P, Q): the metered kind a prior stands in for, and the prior's kind."""

Sample = tuple[str, ElectricalModel, NDArray[np.complex128]]
"""A training observation: network id, the model at the scenario's state, node voltages (V)."""


def _canonical_digest(data: object) -> str:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_floors(p_std_floor_w: float, q_std_floor_var: float) -> None:
    for name, value in (("p_std_floor_w", p_std_floor_w), ("q_std_floor_var", q_std_floor_var)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive and finite, got {value}")


def _coerce(record: object, kinds: Mapping[str, Callable[[Any], object]]) -> None:
    """Store the named fields of a frozen record as plain ``float`` / ``int``, so that equal
    records have one canonical form (and digest)."""
    for name, kind in kinds.items():
        object.__setattr__(record, name, kind(getattr(record, name)))


@dataclass(frozen=True, slots=True)
class ServicePrior:
    """The prior of a service's net power: mean and standard deviation of P (W) and Q (var)
    over ``n_samples`` training observations. ``is_fallback``: the pooled prior of every
    service, given to one not seen in training."""

    p_mean_w: float
    p_std_w: float
    q_mean_var: float
    q_std_var: float
    n_samples: int
    is_fallback: bool = False

    def __post_init__(self) -> None:
        _coerce(
            self,
            {"p_mean_w": float, "p_std_w": float, "q_mean_var": float, "q_std_var": float,
             "n_samples": int, "is_fallback": bool},
        )  # fmt: skip
        if not (math.isfinite(self.p_mean_w) and math.isfinite(self.q_mean_var)):
            raise ValueError(f"prior means must be finite: {self.p_mean_w}, {self.q_mean_var}")
        for name in ("p_std_w", "q_std_var"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"prior {name} must be positive and finite, got {value}")
        if self.n_samples < 1:
            raise ValueError(f"a prior needs n_samples >= 1, got {self.n_samples}")


@dataclass(frozen=True, slots=True)
class PriorProvenance:
    """What the priors were fitted on: the split and a SHA-256 of its sorted scenario keys
    ``(network_id, variant_idx, s)`` (those fitted), counts, floors and fallback policy."""

    train_split: str
    splits_digest: str
    n_train_scenarios: int
    n_train_networks: int
    n_services_fitted: int
    p_std_floor_w: float
    q_std_floor_var: float
    fallback_policy: FallbackPolicy

    def __post_init__(self) -> None:
        _coerce(
            self,
            {"n_train_scenarios": int, "n_train_networks": int, "n_services_fitted": int,
             "p_std_floor_w": float, "q_std_floor_var": float},
        )  # fmt: skip
        _check_floors(self.p_std_floor_w, self.q_std_floor_var)
        if self.fallback_policy not in FALLBACK_POLICIES:
            raise ValueError(
                f"fallback_policy must be one of {FALLBACK_POLICIES}, not {self.fallback_policy!r}"
            )


@dataclass(frozen=True, slots=True)
class PseudoMeasurementModel:
    """Fitted service priors, sorted by ``(network_id, service_id)``, with the pooled fallback
    (None under the ``unavailable`` policy) and their provenance."""

    per_service: tuple[tuple[tuple[str, str], ServicePrior], ...]
    population_fallback: ServicePrior | None
    provenance: PriorProvenance

    def __post_init__(self) -> None:
        keys = [key for key, _ in self.per_service]
        if any(a >= b for a, b in pairwise(keys)):
            raise ValueError("per_service must be sorted by (network_id, service_id), unique")
        if any(prior.is_fallback for _, prior in self.per_service):
            raise ValueError("a fitted service prior cannot be a fallback")
        fallback = self.population_fallback
        if (fallback is None) != (self.provenance.fallback_policy == "unavailable"):
            raise ValueError("a population fallback exists iff the fallback policy is population")
        if fallback is not None and not fallback.is_fallback:
            raise ValueError("the population fallback must be marked is_fallback")

    def lookup(self, network_id: str, service_id: str) -> ServicePrior | None:
        """The prior fitted for the service, else the population fallback, else None."""
        key = (network_id, service_id)
        i = bisect_left(self.per_service, key, key=lambda item: item[0])
        if i < len(self.per_service) and self.per_service[i][0] == key:
            return self.per_service[i][1]
        return self.population_fallback

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready data; :meth:`from_dict` reads it back to an equal model."""
        fallback = self.population_fallback
        return {
            "per_service": [
                {"network_id": n, "service_id": s, **asdict(prior)}
                for (n, s), prior in self.per_service
            ],
            "population_fallback": None if fallback is None else asdict(fallback),
            "provenance": asdict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PseudoMeasurementModel:
        per_service = []
        for entry in data["per_service"]:
            values = dict(entry)
            key = (str(values.pop("network_id")), str(values.pop("service_id")))
            per_service.append((key, ServicePrior(**values)))
        fallback = data["population_fallback"]
        return cls(
            per_service=tuple(per_service),
            population_fallback=None if fallback is None else ServicePrior(**fallback),
            provenance=PriorProvenance(**data["provenance"]),
        )

    def digest(self) -> str:
        """SHA-256 (hex) of the canonical JSON of :meth:`to_dict`."""
        return _canonical_digest(self.to_dict())


@dataclass(slots=True)
class _Moments:
    """Running count, means and sums of squared deviations of (P, Q) (Welford)."""

    n: int = 0
    p_mean: float = 0.0
    p_m2: float = 0.0
    q_mean: float = 0.0
    q_m2: float = 0.0

    def add(self, p: float, q: float) -> None:
        self.n += 1
        dp, dq = p - self.p_mean, q - self.q_mean
        self.p_mean += dp / self.n
        self.q_mean += dq / self.n
        self.p_m2 += dp * (p - self.p_mean)
        self.q_m2 += dq * (q - self.q_mean)

    def prior(self, p_floor: float, q_floor: float, is_fallback: bool = False) -> ServicePrior:
        def std(m2: float, floor: float) -> float:
            return floor if self.n < 2 else max(floor, math.sqrt(m2 / (self.n - 1)))

        return ServicePrior(
            p_mean_w=self.p_mean,
            p_std_w=std(self.p_m2, p_floor),
            q_mean_var=self.q_mean,
            q_std_var=std(self.q_m2, q_floor),
            n_samples=self.n,
            is_fallback=is_fallback,
        )


def _service_powers(
    model: ElectricalModel, v: NDArray[np.complex128]
) -> tuple[list[ServicePoint], NDArray[np.float64]]:
    """Every service point of ``model`` and its net (P, Q) drawn at node voltages ``v``,
    ``(n_services, 2)``, read by the service meter's own operators."""
    services, _ = enumerate_service_points(model)
    layout = build_measurement_layout(
        model, services=services, head_channels=(), service_channels=("p_service", "q_service")
    )
    return services, compile_operators(model, layout).evaluate(v).reshape(-1, 2)


def fit_service_priors_from_samples(
    samples: Iterable[Sample],
    *,
    p_std_floor_w: float = 500.0,
    q_std_floor_var: float = 250.0,
    fallback_policy: FallbackPolicy = "population",
    train_split: str = "train",
    splits_digest: str = "",
) -> PseudoMeasurementModel:
    """The priors of every service point over ``samples`` (each a training scenario), in one
    pass. ``train_split`` and ``splits_digest`` are recorded as given. ``ValueError`` on an
    invalid floor or policy, a sample whose network id is not its model's, and when no sample
    has a service point (no prior is ever made of nothing)."""
    _check_floors(p_std_floor_w, q_std_floor_var)
    if fallback_policy not in FALLBACK_POLICIES:
        raise ValueError(
            f"fallback_policy must be one of {FALLBACK_POLICIES}, not {fallback_policy!r}"
        )
    per: dict[tuple[str, str], _Moments] = {}
    population = _Moments()
    n_scenarios = 0
    networks: set[str] = set()
    for network_id, model, v in samples:
        if network_id != model.network_id:
            raise ValueError(f"sample of {network_id!r} holds a model of {model.network_id!r}")
        services, power = _service_powers(model, v)
        for service, (p, q) in zip(services, power.tolist(), strict=True):
            per.setdefault((network_id, service.service_id), _Moments()).add(p, q)
            population.add(p, q)
        n_scenarios += 1
        networks.add(network_id)
    if population.n == 0:
        raise ValueError(
            f"no training observation of any service point ({n_scenarios} scenarios): "
            "no prior can be fitted"
        )
    floors = (p_std_floor_w, q_std_floor_var)
    return PseudoMeasurementModel(
        per_service=tuple((key, per[key].prior(*floors)) for key in sorted(per)),
        population_fallback=(
            population.prior(*floors, is_fallback=True) if fallback_policy == "population" else None
        ),
        provenance=PriorProvenance(
            train_split=train_split,
            splits_digest=splits_digest,
            n_train_scenarios=n_scenarios,
            n_train_networks=len(networks),
            n_services_fitted=len(per),
            p_std_floor_w=p_std_floor_w,
            q_std_floor_var=q_std_floor_var,
            fallback_policy=fallback_policy,
        ),
    )


def _samples(
    reader: DatasetReader, ids: Sequence[int], names: Mapping[int, str], batch_size: int
) -> Iterator[Sample]:
    for start in range(0, len(ids), batch_size):
        for sc in reader.scenarios(ids[start : start + batch_size]):
            assert sc.v is not None  # a converged scenario has its stored voltages
            yield names[split_scenario_id(sc.scenario_id)[0]], reader.state_model(sc), sc.v


def fit_service_priors(
    reader: DatasetReader,
    splits: pa.Table | Path,
    *,
    train_split: str = "train",
    p_std_floor_w: float = 500.0,
    q_std_floor_var: float = 250.0,
    fallback_policy: FallbackPolicy = "population",
    batch_size: int = 64,
) -> PseudoMeasurementModel:
    """:func:`fit_service_priors_from_samples` over the converged scenarios of ``train_split``
    in ``splits`` (a :data:`~gridfm_datakit_distr.io.splits.SPLIT_SCHEMA` table or its path,
    checked against the dataset), read ``batch_size`` at a time; no other scenario's rows are
    read. The provenance digests the sorted keys of the scenarios fitted."""
    _check_floors(p_std_floor_w, q_std_floor_var)
    if train_split not in SPLITS:
        raise ValueError(f"train_split must be one of {SPLITS}, not {train_split!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    chosen = select_scenarios(reader, "pf", splits, train_split)
    ids = np.intersect1d(chosen, reader.labelled_ids("pf")).tolist()
    names = {int(n["network_idx"]): str(n["network_id"]) for n in reader.manifest.networks}
    keys = sorted((names[i], k, s) for i, k, s in map(split_scenario_id, ids))
    return fit_service_priors_from_samples(
        _samples(reader, ids, names, batch_size),
        p_std_floor_w=p_std_floor_w,
        q_std_floor_var=q_std_floor_var,
        fallback_policy=fallback_policy,
        train_split=train_split,
        splits_digest=_canonical_digest(keys),
    )


@dataclass(frozen=True, slots=True)
class PriorAugmentationResult:
    """A layout and observation set with the pseudo-measurements appended after every existing
    channel, how many services got one (of them, how many the fallback), and the services left
    without one (no prior under the ``unavailable`` policy)."""

    layout: MeasurementLayout
    observation: ObservationSet
    n_added_services: int
    n_fallback_services: int
    unavailable_service_ids: tuple[str, ...]


def _pseudo_sensor(
    service: ServicePoint, kinds: Sequence[ChannelKind]
) -> tuple[SensorSpec, list[ChannelSpec]]:
    """The pseudo sensor of ``service``, reading the power it draws through its pair."""
    sensor_id = f"pseudo:{service.service_id}"
    channels = [
        ChannelSpec(
            channel_id=f"{sensor_id}/{kind}",
            sensor_id=sensor_id,
            kind=kind,
            unit=CHANNEL_UNITS[kind],
            node_p=service.node_p,
            node_q=service.node_q,
            is_prior=True,
        )
        for kind in kinds
    ]
    sensor = SensorSpec(
        sensor_id=sensor_id,
        kind="pseudo",
        location_id=service.service_id,
        channel_ids=tuple(c.channel_id for c in channels),
        clock_reference="unsynchronized",
        multiplicity=service.multiplicity,
        element_indices=service.all_element_indices,
        node_p=service.node_p,
        node_q=service.node_q,
    )
    return sensor, channels


def augment_with_priors(
    layout: MeasurementLayout,
    observation: ObservationSet,
    services: Sequence[ServicePoint],
    priors: PseudoMeasurementModel,
    *,
    network_id: str,
    unmetered_only: bool = True,
) -> PriorAugmentationResult:
    """Append a ``pseudo`` sensor ``pseudo:{service_id}`` for each of ``services`` with a prior:
    a ``p_pseudo`` and a ``q_pseudo`` channel (``is_prior``) reading the prior's mean, with its
    standard deviation as sigma. With ``unmetered_only``, a component (P or Q) is added only
    when no present ``p_service`` / ``q_service`` channel reads the service's pair, so a fully
    metered service gets none. The existing channels and readings are kept as they are, first.
    ``ValueError`` if ``observation`` is not of ``layout`` or ``network_id`` is not its
    network."""
    if network_id != layout.network_id:
        raise ValueError(f"priors of {network_id!r} applied to a layout of {layout.network_id!r}")
    if (
        observation.channel_ids != layout.channel_ids
        or observation.layout_digest != layout.digest()
    ):
        raise ValueError("the observation set does not belong to the layout")
    metered = {
        (c.kind, c.node_p, c.node_q)
        for c, present in zip(layout.channels, observation.present.tolist(), strict=True)
        if present
    }
    sensors: list[SensorSpec] = []
    channels: list[ChannelSpec] = []
    z: list[float] = []
    sigma: list[float] = []
    unavailable: list[str] = []
    n_fallback = 0
    for service in services:
        pair = (service.node_p, service.node_q)
        wanted = [
            (component, kind)
            for component, (meter, kind) in enumerate(_POWER)
            if not (unmetered_only and (meter, *pair) in metered)
        ]
        if not wanted:
            continue
        prior = priors.lookup(network_id, service.service_id)
        if prior is None:
            unavailable.append(service.service_id)
            continue
        sensor, added = _pseudo_sensor(service, [kind for _, kind in wanted])
        sensors.append(sensor)
        channels += added
        means, stds = (prior.p_mean_w, prior.q_mean_var), (prior.p_std_w, prior.q_std_var)
        z += [means[component] for component, _ in wanted]
        sigma += [stds[component] for component, _ in wanted]
        n_fallback += prior.is_fallback
    new_layout = replace(
        layout, sensors=layout.sensors + tuple(sensors), channels=layout.channels + tuple(channels)
    )
    online = np.ones(len(channels), dtype=np.bool_)
    new_observation = ObservationSet(
        layout_digest=new_layout.digest(),
        channel_ids=new_layout.channel_ids,
        z=np.concatenate([observation.z, np.array(z, dtype=np.float64)]),
        sigma=np.concatenate([observation.sigma, np.array(sigma, dtype=np.float64)]),
        present=np.concatenate([observation.present, online]),
        sensor_online=np.concatenate([observation.sensor_online, online]),
    )
    return PriorAugmentationResult(
        layout=new_layout,
        observation=new_observation,
        n_added_services=len(sensors),
        n_fallback_services=n_fallback,
        unavailable_service_ids=tuple(unavailable),
    )
