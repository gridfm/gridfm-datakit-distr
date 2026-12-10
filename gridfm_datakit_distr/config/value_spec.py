"""Drawn values for config entries (value specs).

Adapted from gridfm-datakit, ``gridfm_datakit/utils/value_spec.py`` at commit 1b974c0
(https://github.com/gridfm/gridfm-datakit), Apache License 2.0. The semantics are unchanged.
Changes: typed for ``mypy --strict``; :func:`parse_spec` parses without a config path (pydantic
adds the location) and checks a ceiling too; a choice's values are numbers, stored as floats;
``to_config`` returns a spec's config form (``parse_spec(s.to_config(), floor) == s``).

Forms:
    number                                              fixed
    {distribution: normal, mean, std, min?, max?}       truncated normal
    {distribution: uniform, low, high}                  on [low, high)
    {distribution: log_uniform, low, high}              log uniform on [low, high), 0 < low
    {distribution: choice, values, weights?}            one listed value

Range of a quantity: a floor and a ceiling. Fixed, (log-)uniform and choice specs whose support
fails the floor are rejected; a normal is truncated at it (a value equal to a strict floor is
redrawn, at most ``_MAX_REDRAWS`` times: ``truncnorm`` returns the bound itself on an interval too
narrow to resolve). Every spec's whole support must lie under the ceiling. A normal's support is
``[min, max]`` intersected with the floor, an unbounded side ending 6 std beyond the mean or
beyond the other side's bound, whichever is further out; out-of-range values are redrawn, never
clipped, and a truncation interval missing ``[mean - 6 std, mean + 6 std]`` is rejected.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.stats import truncnorm

_NORMAL_SPAN = 6.0
_MAX_REDRAWS = 1000


@dataclass(frozen=True)
class Floor:
    """Lower bound every drawn value must admit (``strict``: the bound itself excluded)."""

    bound: float
    strict: bool

    def admits(self, x: float) -> bool:
        """Whether ``x`` lies above the bound, or on it when not strict."""
        return x > self.bound if self.strict else x >= self.bound


POSITIVE = Floor(0.0, strict=True)
NON_NEGATIVE = Floor(0.0, strict=False)


class ValueSpec:
    """A value drawn once per use."""

    def sample(self, rng: np.random.Generator) -> float:
        """Draw one value."""
        raise NotImplementedError

    def support(self) -> tuple[float, float]:
        """The smallest and largest value a draw can take (worst case bounds)."""
        raise NotImplementedError

    def to_config(self) -> float | dict[str, Any]:
        """The spec in its config form: a number or a mapping with a ``distribution`` key."""
        raise NotImplementedError


@dataclass(frozen=True)
class Fixed(ValueSpec):
    """A constant: every draw returns ``value``."""

    value: float

    def sample(self, rng: np.random.Generator) -> float:
        return self.value

    def support(self) -> tuple[float, float]:
        return self.value, self.value

    def to_config(self) -> float:
        return self.value


@dataclass(frozen=True)
class Normal(ValueSpec):
    """A normal of ``mean`` and ``std`` truncated to ``[lower, upper]`` (infinite: unbounded);
    ``strict``: ``lower`` excluded."""

    mean: float
    std: float
    lower: float = -math.inf
    upper: float = math.inf
    strict: bool = False

    def sample(self, rng: np.random.Generator) -> float:
        """Draw from the truncated normal; ValueError if no draw lands above a strict ``lower``."""
        lower, upper = self.support()
        a, b = (lower - self.mean) / self.std, (upper - self.mean) / self.std
        for _ in range(_MAX_REDRAWS):
            x = float(truncnorm.rvs(a, b, loc=self.mean, scale=self.std, random_state=rng))
            if not (self.strict and x <= self.lower):
                return x
        raise ValueError(
            f"no draw above {self.lower} in [{lower}, {upper}] after {_MAX_REDRAWS} attempts"
        )

    def support(self) -> tuple[float, float]:
        span = _NORMAL_SPAN * self.std
        lower = min(self.mean, self.upper) - span if math.isinf(self.lower) else self.lower
        upper = max(self.mean, self.lower) + span if math.isinf(self.upper) else self.upper
        return lower, upper

    def to_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"distribution": "normal", "mean": self.mean, "std": self.std}
        if self.lower != -math.inf:  # +inf, an empty interval, is kept to be refused
            config["min"] = self.lower
        if self.upper != math.inf:
            config["max"] = self.upper
        return config


@dataclass(frozen=True)
class Uniform(ValueSpec):
    """A uniform distribution on ``[low, high)``."""

    low: float
    high: float

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))

    def support(self) -> tuple[float, float]:
        return self.low, self.high

    def to_config(self) -> dict[str, Any]:
        return {"distribution": "uniform", "low": self.low, "high": self.high}


@dataclass(frozen=True)
class LogUniform(ValueSpec):
    """``exp(u)``, ``u`` uniform on ``[ln low, ln high)``, ``0 < low``: median
    ``sqrt(low · high)``."""

    low: float
    high: float

    def sample(self, rng: np.random.Generator) -> float:
        x = float(np.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return min(max(x, self.low), self.high)  # exp(ln x) can round one ulp past a bound

    def support(self) -> tuple[float, float]:
        return self.low, self.high

    def to_config(self) -> dict[str, Any]:
        return {"distribution": "log_uniform", "low": self.low, "high": self.high}


@dataclass(frozen=True)
class Choice(ValueSpec):
    """One of a list of values, drawn with the given probabilities."""

    values: tuple[float, ...]
    probabilities: tuple[float, ...]

    def sample(self, rng: np.random.Generator) -> float:
        return self.values[rng.choice(len(self.values), p=self.probabilities)]

    def support(self) -> tuple[float, float]:
        return min(self.values), max(self.values)

    def to_config(self) -> dict[str, Any]:
        return {
            "distribution": "choice",
            "values": list(self.values),
            "weights": list(self.probabilities),
        }


def parse_spec(spec: object, floor: Floor | None = None, ceiling: float | None = None) -> ValueSpec:
    """Parse a config entry, or a spec object checked as its config form, into a value spec.

    Raises:
        ValueError: If the entry is malformed, a parameter is invalid, or a value can fail the
            floor or exceed the ceiling. The message states the reason only (pydantic adds the
            location).
    """
    given = spec
    if isinstance(spec, ValueSpec):
        spec = spec.to_config()
    if not isinstance(spec, Mapping):
        parsed: ValueSpec = Fixed(_admitted(_number(spec, "value"), floor))
    else:
        distribution = spec.get("distribution")
        if not isinstance(distribution, str) or distribution not in _PARSERS:
            raise ValueError(
                f"distribution must be one of {sorted(_PARSERS)}, got {distribution!r}"
            )
        required, optional, parser = _PARSERS[distribution]
        if unknown := sorted(set(spec) - required - optional - {"distribution"}):
            raise ValueError(f"unknown key(s) {unknown} for {distribution}")
        if missing := sorted(required - set(spec)):
            raise ValueError(f"missing key(s) {missing} for {distribution}")
        parsed = parser(spec, floor)
    if (  # the config form has no strict bound: kept where the floor did not move it
        isinstance(given, Normal)
        and given.strict
        and isinstance(parsed, Normal)
        and parsed.lower == given.lower
    ):
        parsed = replace(parsed, strict=True)
    high = parsed.support()[1]
    if ceiling is not None and high > ceiling:
        raise ValueError(f"every value must be <= {ceiling:g}, but draws reach {high:g}")
    return parsed


def _normal(spec: Mapping[str, Any], floor: Floor | None) -> Normal:
    mean, std = _number(spec["mean"], "mean"), _number(spec["std"], "std")
    if std <= 0:
        raise ValueError(f"std must be positive, got {std}")
    lower = _number(spec["min"], "min") if "min" in spec else -math.inf
    upper = _number(spec["max"], "max") if "max" in spec else math.inf
    if lower >= upper:
        raise ValueError(f"min must be below max, got {lower} and {upper}")
    if floor is not None:
        lower = max(lower, floor.bound)
    span = _NORMAL_SPAN * std
    if lower >= min(upper, mean + span) or upper <= max(lower, mean - span):
        raise ValueError(
            f"truncation interval [{lower}, {upper}] misses "
            f"[{mean - span}, {mean + span}], mean +/- {_NORMAL_SPAN:g} std"
        )
    strict = floor is not None and floor.strict and lower == floor.bound
    return Normal(mean, std, lower, upper, strict)


def _uniform(spec: Mapping[str, Any], floor: Floor | None) -> Uniform:
    low, high = _number(spec["low"], "low"), _number(spec["high"], "high")
    if low >= high:
        raise ValueError(f"low must be below high, got {low} and {high}")
    return Uniform(_admitted(low, floor), high)


def _log_uniform(spec: Mapping[str, Any], floor: Floor | None) -> LogUniform:
    u = _uniform(spec, floor)
    if u.low <= 0:
        raise ValueError(f"low must be positive, got {u.low}")
    return LogUniform(u.low, u.high)


def _choice(spec: Mapping[str, Any], floor: Floor | None) -> Choice:
    values = tuple(_admitted(v, floor) for v in _numbers(spec["values"], "values"))
    if not values:
        raise ValueError("values must not be empty")
    weights = spec.get("weights")
    w = (1.0,) * len(values) if weights is None else _numbers(weights, "weights")
    if len(w) != len(values):
        raise ValueError(f"weights has {len(w)} entries, values has {len(values)}")
    if any(x < 0 for x in w):
        raise ValueError(f"weights must be non-negative, got {list(w)}")
    total = sum(w)
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    return Choice(values, tuple(x / total for x in w))


_Parser = Callable[[Mapping[str, Any], Floor | None], ValueSpec]
_PARSERS: dict[str, tuple[set[str], set[str], _Parser]] = {
    "normal": ({"mean", "std"}, {"min", "max"}, _normal),
    "uniform": ({"low", "high"}, set(), _uniform),
    "log_uniform": ({"low", "high"}, set(), _log_uniform),
    "choice": ({"values"}, {"weights"}, _choice),
}


def _number(value: object, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    return float(value)


def _numbers(value: object, key: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{key} must be a list, got {value!r}")
    return tuple(_number(v, key) for v in value)


def _admitted(value: float, floor: Floor | None) -> float:
    if floor is not None and not floor.admits(value):
        relation = ">" if floor.strict else ">="
        raise ValueError(f"every value must be {relation} {floor.bound}, got {value}")
    return value


__all__ = [
    "NON_NEGATIVE",
    "POSITIVE",
    "Choice",
    "Fixed",
    "Floor",
    "LogUniform",
    "Normal",
    "Uniform",
    "ValueSpec",
    "parse_spec",
]
