"""Shared base of the config models: the strict pydantic base, spec ranges and doc types.

Kept apart from ``schema.py`` so that focused submodules (``temporal.py``) can use the same
base without a circular import: ``_base.py`` imports only ``value_spec.py`` and
``model/ids.py``, ``temporal.py`` imports ``_base.py``, and ``schema.py`` imports both.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    GetCoreSchemaHandler,
    PlainValidator,
)
from pydantic_core import CoreSchema, core_schema

from gridfm_datakit_distr.config.value_spec import (
    NON_NEGATIVE,
    POSITIVE,
    Floor,
    ValueSpec,
    parse_spec,
)
from gridfm_datakit_distr.model.ids import MAX_SCENARIO_INDEX, MAX_VARIANT_INDEX

MAX_VARIANTS = MAX_VARIANT_INDEX + 1
"""Variant ids keep four digits (``v{k:04d}``)."""
MAX_SCENARIOS_PER_VARIANT = MAX_SCENARIO_INDEX + 1
"""Scenario ids hold 31 bits of scenario index."""
MAX_TOLERANCE = 1e-8
"""The setpoint check needs ``Tolerance`` ≤ its relative tolerance (1e-6) / 100."""


@dataclass(frozen=True, slots=True)
class SpecRange:
    """Range of a value-spec field (:func:`parse_spec`), as the annotation that validates it and
    dumps its config form."""

    floor: Floor | None = None
    ceiling: float | None = None

    def parse(self, value: object) -> ValueSpec:
        return parse_spec(value, self.floor, self.ceiling)

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_plain_validator_function(
            self.parse,
            serialization=core_schema.plain_serializer_function_ser_schema(_to_config),
        )


def _to_config(spec: ValueSpec) -> float | dict[str, Any]:
    return spec.to_config()


@dataclass(frozen=True, slots=True)
class DocType:
    """Type label for the reference doc of a field validated by a custom validator."""

    text: str


PositiveSpec = Annotated[ValueSpec, SpecRange(POSITIVE)]
NonNegativeSpec = Annotated[ValueSpec, SpecRange(NON_NEGATIVE)]
FractionSpec = Annotated[ValueSpec, SpecRange(NON_NEGATIVE, 1.0)]
PowerFactorSpec = Annotated[ValueSpec, SpecRange(POSITIVE, 1.0)]
SignedFractionSpec = Annotated[ValueSpec, SpecRange(Floor(-1.0, strict=False), 1.0)]
LatitudeSpec = Annotated[ValueSpec, SpecRange(Floor(-90.0, strict=False), 90.0)]


def _s_base(value: object) -> str | float:
    if value == "auto":
        return "auto"
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    ):
        return float(value)
    raise ValueError(f"must be 'auto' or a number > 0 (VA), got {value!r}")


SBase = Annotated[
    Literal["auto"] | float, DocType("`auto` or a number > 0 (VA)"), PlainValidator(_s_base)
]


def _tag_default(key: str, default: str) -> BeforeValidator:
    """Fills in a discriminated union's tag ``key`` when omitted: its default member."""
    return BeforeValidator(lambda v: {key: default, **v} if isinstance(v, Mapping) else v)


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
