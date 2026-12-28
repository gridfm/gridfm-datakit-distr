"""Measurement study config models.

A measurement study (``scripts/config/dsse_example.yaml``) says which meters a network carries,
which channels each meter reports and how their errors are drawn. It is read by
:func:`load_measurement_config`, separately from the generation config. The models forbid unknown
keys and non-finite numbers, do not coerce types (``"1"`` is not an integer) and are immutable:
:meth:`with_updates` returns a re-validated copy.

The error scales (standard deviations, ``sigma``) are synthetic benchmark settings, not
field-calibrated instrument specifications.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

Sigma = Annotated[float, Field(gt=0.0)]
"""A standard deviation: finite and strictly positive."""
Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
Name = Annotated[str, Field(min_length=1)]


def _tuples(value: object) -> object:
    """YAML and JSON give lists: read ``[[name, terminal], ...]`` as tuples (still strict)."""
    if isinstance(value, list):
        return tuple(tuple(v) if isinstance(v, list) else v for v in value)
    return value


def _channels(
    synchronized: bool,
    voltage: float | None,
    current: float | None,
    p: float | None,
    q: float | None,
) -> tuple[str, ...]:
    """Channel kinds of a meter, in canonical order: a synchronized phasor reports Re/Im."""
    kinds = (
        (voltage, ("v_re", "v_im") if synchronized else ("v_mag",)),
        (current, ("i_re", "i_im") if synchronized else ("i_mag",)),
        (p, ("p_terminal",)),
        (q, ("q_terminal",)),
    )
    return tuple(kind for sigma, names in kinds if sigma is not None for kind in names)


def _sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    def with_updates(self, **updates: Any) -> Self:
        """A copy with ``updates`` applied (shallow, by field), validated like a new config."""
        return self.model_validate({**self.model_dump(), **updates})


class HeadMeasurementConfig(_Config):
    """Meter at the feeder head. A ``None`` sigma disables its channel; with
    ``synchronized_phasor`` the voltage and current sigmas apply to each Re/Im component."""

    selector: Literal["unique", "explicit", "none"] = "unique"
    """``unique``: the single head terminal of the network; ``explicit``: the terminals in
    ``explicit``; ``none``: no head meter."""
    explicit: Annotated[tuple[tuple[Name, NonNegativeInt], ...], BeforeValidator(_tuples)] = ()
    """``(element name, terminal)`` pairs, for ``selector: explicit`` only."""
    voltage_sigma_v: Sigma | None = 1.0
    current_sigma_a: Sigma | None = 0.5
    p_sigma_w: Sigma | None = 200.0
    q_sigma_var: Sigma | None = 200.0
    synchronized_phasor: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.selector == "explicit" and not self.explicit:
            raise ValueError("selector 'explicit' needs a non-empty 'explicit' list")
        if self.selector != "explicit" and self.explicit:
            raise ValueError(f"'explicit' must be empty for selector {self.selector!r}")
        if len(set(self.explicit)) != len(self.explicit):
            raise ValueError("'explicit' lists a terminal more than once")
        if self.selector != "none" and not self.channels():
            raise ValueError("a head meter needs at least one channel sigma (not all null)")
        return self

    def channels(self) -> tuple[str, ...]:
        """Channel kinds of the head meter (empty without one)."""
        if self.selector == "none":
            return ()
        return _channels(
            self.synchronized_phasor,
            self.voltage_sigma_v,
            self.current_sigma_a,
            self.p_sigma_w,
            self.q_sigma_var,
        )


class ServiceMeasurementConfig(_Config):
    """Meters at service (customer) connections. A ``None`` sigma disables its channel; with
    ``synchronized_phasor`` the voltage sigma applies to each Re/Im component."""

    share: Fraction = 0.30
    """Fraction of service connections that carry a meter."""
    voltage_sigma_v: Sigma | None = 1.0
    p_sigma_w: Sigma | None = 50.0
    q_sigma_var: Sigma | None = 50.0
    synchronized_phasor: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.share > 0.0 and not self.channels():
            raise ValueError("service meters need at least one channel sigma (not all null)")
        return self

    def channels(self) -> tuple[str, ...]:
        """Channel kinds of a service meter (empty when ``share`` is 0)."""
        if self.share == 0.0:
            return ()
        return _channels(
            self.synchronized_phasor, self.voltage_sigma_v, None, self.p_sigma_w, self.q_sigma_var
        )


class NoiseConfig(_Config):
    """How measurement errors are drawn around the true values."""

    kind: Literal["gaussian"] = "gaussian"
    sensor_dropout: Fraction = 0.0
    """Probability that a sensor is out: every reading of its channels is then missing."""
    bias_by_sensor: dict[Name, float] = Field(default_factory=dict)
    """Constant bias added to a sensor or channel, by its id (in that channel's unit)."""
    outlier_rate: Fraction = 0.0
    """Probability that a reading is a gross error."""
    outlier_scale: Sigma = 10.0
    """Gross-error magnitude, as a multiple of the channel sigma: an outlier is offset by
    exactly ``± outlier_scale * sigma``."""
    pq_correlation: Annotated[float, Field(gt=-1.0, lt=1.0)] = 0.0
    """Correlation coefficient of the P and Q errors of one meter."""
    phasor_loss_policy: Literal["fail", "fallback_unsynchronized"] = "fail"
    """What to do when every synchronized phasor reading drops out."""


class MeasurementConfig(_Config):
    """A measurement study: meter placement, channels and noise for one network sample."""

    study: Name
    """Study identifier, e.g. ``lv_sparse``."""
    seed: NonNegativeInt = 42
    placement_id: NonNegativeInt = 0
    """Index of the meter placement drawn for this study."""
    replicate: NonNegativeInt = 0
    """Index of the noise draw on a fixed placement."""
    reference: Literal["source_phase_a", "source_phase_b", "source_phase_c", "synchronized"] = (
        "source_phase_a"
    )
    """Angle reference: a source phase, or the time reference of synchronized phasors."""
    head: HeadMeasurementConfig = Field(default_factory=HeadMeasurementConfig)
    services: ServiceMeasurementConfig = Field(default_factory=ServiceMeasurementConfig)
    noise: NoiseConfig = Field(default_factory=NoiseConfig)

    @model_validator(mode="after")
    def _synchronized_reference(self) -> Self:
        # the time reference survives while a voltage phasor does (noise._reference): a meter's
        # current phasors without its voltage phasor would outlive it in the absolute frame
        meters = (self.enabled_head_channels(), self.enabled_service_channels())
        if self.reference == "synchronized" and (
            not any("v_re" in kinds for kinds in meters)
            or any("i_re" in kinds and "v_re" not in kinds for kinds in meters)
        ):
            raise ValueError(
                "reference 'synchronized' needs a synchronized voltage phasor: set"
                " synchronized_phasor with a voltage sigma on an enabled head or service meter,"
                " and a voltage sigma on every meter that reports current phasors"
            )
        return self

    def enabled_head_channels(self) -> tuple[str, ...]:
        """Channel kinds of the head meter: ``v_mag``/``i_mag`` (``v_re``, ``v_im``, ``i_re``,
        ``i_im`` when synchronized), ``p_terminal``, ``q_terminal``; empty without one."""
        return self.head.channels()

    def enabled_service_channels(self) -> tuple[str, ...]:
        """Channel kinds of a service meter: ``v_mag`` (``v_re``, ``v_im`` when synchronized),
        ``p_terminal``, ``q_terminal``; empty when ``share`` is 0."""
        return self.services.channels()

    def study_digest(self) -> str:
        """SHA-256 of the canonical JSON of the whole resolved config, defaults included:
        private provenance, as it holds the seed."""
        return _sha256(self.model_dump(mode="json"))

    def public_study_digest(self) -> str:
        """:meth:`study_digest` without ``seed``, for what an estimator sees: a digest over a
        low-entropy seed and fields it knows would let it find the seed by trial, and with it
        every noise draw."""
        return _sha256(self.model_dump(mode="json", exclude={"seed"}))

    def placement_digest(self) -> str:
        """SHA-256 of the fields that decide where meters go and what they report: it ignores
        the noise, the sigma values and ``replicate``. Private, as it holds the seed."""
        return _sha256(
            {
                "study": self.study,
                "seed": self.seed,
                "placement_id": self.placement_id,
                "reference": self.reference,
                "head_selector": self.head.selector,
                "head_explicit": [list(t) for t in self.head.explicit],
                "service_share": self.services.share,
                "head_channels": list(self.enabled_head_channels()),
                "service_channels": list(self.enabled_service_channels()),
            }
        )


def load_measurement_config(path: Path | str) -> MeasurementConfig:
    """Read and validate a measurement study YAML file."""
    # shortcut: yaml.safe_load keeps the last of duplicate keys; use a unique-key loader if
    # hand-edited study files start to collide.
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return MeasurementConfig.model_validate(data)


def dump_measurement_config(config: MeasurementConfig) -> str:
    """The config as YAML, every resolved field included, in declaration order."""
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
