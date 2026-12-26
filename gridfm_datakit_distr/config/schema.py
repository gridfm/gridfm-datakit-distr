"""Generation config models.

A config is a YAML file (``scripts/config/*.yaml``) read by
:func:`gridfm_datakit_distr.config.load_config`. The models forbid unknown keys and non-finite
numbers and do not coerce types (``"1"`` is not an integer). A feature is one section; an optional
one is null when off, and a choice between variants of a section is a discriminated union whose
tag may be omitted for its default. The docstrings and descriptions are the user reference:
``config/reference.py`` renders them as docs/manual/config.md.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    PlainValidator,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from gridfm_datakit_distr.config._base import (
    MAX_SCENARIOS_PER_VARIANT,
    MAX_TOLERANCE,
    MAX_VARIANTS,
    FractionSpec,
    LatitudeSpec,
    NonNegativeSpec,
    PositiveSpec,
    PowerFactorSpec,
    SBase,
    SignedFractionSpec,
    _Config,
    _tag_default,
)
from gridfm_datakit_distr.config._base import (
    DocType as DocType,
)
from gridfm_datakit_distr.config._base import SpecRange as SpecRange
from gridfm_datakit_distr.config.temporal import (
    QstsScenarios as QstsScenarios,
)
from gridfm_datakit_distr.config.temporal import (
    QstsTimeControls as QstsTimeControls,
)
from gridfm_datakit_distr.config.temporal import (
    QstsTrajectories as QstsTrajectories,
)
from gridfm_datakit_distr.config.value_spec import (
    Choice,
    Fixed,
    LogUniform,
    Uniform,
    ValueSpec,
)

# ------------------------------------------------------------------------------------ networks


NEV_PRESETS_V: dict[str, float] = {
    "iec_touch_dry": 50.0,
    "iec_touch_wet": 25.0,
    "ieee1695_stray": 10.0,
}
"""Neutral-to-earth caps by name (V): the conventional touch-voltage limits of IEC 60364-4-41
in dry and in wet conditions, and the stray-voltage screening level of IEEE Std 1695-2016."""


def _v_nev(value: object) -> str | float | None:
    if value is None or (isinstance(value, str) and value in NEV_PRESETS_V):
        return value
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    ):
        return float(value)
    raise ValueError(f"must be null, a number > 0 (V) or one of {sorted(NEV_PRESETS_V)}, "
                     f"got {value!r}")  # fmt: skip


NevCap = Annotated[
    Literal["iec_touch_dry", "iec_touch_wet", "ieee1695_stray"] | float | None,
    DocType("null, a number > 0 (V), `iec_touch_dry`, `iec_touch_wet` or `ieee1695_stray`"),
    PlainValidator(_v_nev),
]


def resolve_v_nev_max_v(value: str | float | None) -> float | None:
    """A ``v_nev_max_v`` as written (a config's or a manifest's) in volts, None for no cap."""
    return NEV_PRESETS_V[value] if isinstance(value, str) else value


class VoltageLimits(_Config):
    """Voltage limits, per unit of each bus's nominal line-to-neutral voltage
    (`variants/nodes.kv_nominal_ln`). They bound the OPF, count the violations in `stats` and
    set `export-posseq`'s limits; the power-flow labels do not depend on them. Defaults: UK ESQCR
    (230 V +10 %/-6 %); ANSI C84.1 Range A is 0.95 to 1.05. A phase-to-phase pair is bounded
    at the same per-unit limits of its nominal voltage ([OPF labels](opf.md))."""

    vmin_pu: float = Field(default=0.94, gt=0, description="Lower limit; below `vmax_pu`.")
    vmax_pu: float = Field(default=1.10, gt=0, description="Upper limit.")
    v_nev_max_v: NevCap = Field(
        default=None,
        description="Cap (V) on the voltage to earth of every explicit neutral node (but ideal "
        "grounds and `ground_by_convention` nodes) in the OPF, its verification and its "
        "evaluation; null: none, as in OpenDSS and "
        "PowerModelsDistribution. Presets: `iec_touch_dry` 50 V, `iec_touch_wet` 25 V "
        "(IEC 60364-4-41 touch voltage), `ieee1695_stray` 10 V (IEEE Std 1695-2016).",
    )

    def resolved_v_nev_max_v(self) -> float | None:
        """:attr:`v_nev_max_v` in volts (a preset's value), None without a cap."""
        return resolve_v_nev_max_v(self.v_nev_max_v)

    @model_validator(mode="after")
    def _ordered(self) -> VoltageLimits:
        if self.vmin_pu >= self.vmax_pu:
            raise ValueError(
                f"vmin_pu must be below vmax_pu, got {self.vmin_pu} and {self.vmax_pu}"
            )
        return self


NetworkId = Annotated[
    str,
    DocType("string: `/`-separated names of letters, digits, `.`, `_`, `-`"),
    Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)*$"),
]


class CustomNetwork(_Config):
    """A local OpenDSS circuit, outside the catalog, that `include` selects by its id like a
    catalog network ([Networks](networks.md#custom-networks)): the recipe keys of a catalog
    network, and its licence and citation. Its row of `catalog/networks` has source `local` and
    the fingerprint of the master and the files it includes."""

    id: NetworkId = Field(
        description="Network id, unique and not a catalog network's; each name starts with a "
        "letter or digit."
    )
    master: str = Field(
        min_length=1,
        description="Path of the OpenDSS master file; a relative one is resolved against the "
        "config file's folder (the working directory for a mapping) and stored absolute.",
    )
    neutral: Literal["explicit", "kron", "mixed"] | None = Field(
        default=None,
        description="Expected neutral representation (check C6); null: any.",
    )
    extra_commands: list[str] = Field(
        default_factory=list, description="OpenDSS commands run right after the master."
    )
    master_stop_before: str | None = Field(
        default=None,
        description="Compile only the lines of the master before this line (compared stripped, "
        "ignoring case); the cut is written to a temporary folder, not next to the master.",
    )
    base_loads: Literal["as_is", "loadshape_coincident_peak"] = Field(
        default="as_is",
        description="`loadshape_coincident_peak`: each load's base kW and kvar from its "
        "loadshape, scaled to the network's coincident peak "
        "([Networks](networks.md#how-a-network-is-prepared)).",
    )
    nominal_kv_ln: Annotated[
        dict[float, float], DocType("mapping of number (kV, line to line) to number (kV)")
    ] = Field(
        default_factory=dict,
        description="Nominal phase-to-neutral voltage (kV) of the buses of a voltage level, keyed "
        "by the level's line-to-line base (kV), where it differs from the base.",
    )
    load_level: bool = Field(
        default=True,
        description="Whether its variants draw the load level `loads.variant_scale`.",
    )
    license: str = Field(default="custom", description="Licence (`catalog/networks.license`).")
    citation: str = Field(default="", description="Citation (`catalog/networks.citation`).")

    @field_validator("master")
    @classmethod
    def _absolute(cls, value: str, info: ValidationInfo) -> str:
        base = (info.context or {}).get("base_dir")
        path = Path(value).expanduser()
        # normpath collapses ".." and "." segments: the same circuit hashes the same, whatever
        # spelling its path had (the fingerprint feeds config_hash and the resume check)
        return os.path.normpath(str((Path(base) / path if base is not None else path).absolute()))


class Networks(_Config):
    """Which catalog and custom networks enter the dataset, which model of each is loaded and how
    it is normalised ([Networks](networks.md))."""

    include: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=1,
        description="Catalog or custom network ids or `fnmatch` patterns (`*` also matches `/`), "
        "each matching a network; `<pattern>@<representation>` loads that representation. "
        "Sorted by id, they number the networks (`network_idx`) "
        "([Networks](networks.md#selecting-networks)).",
    )
    neutral_representation: Literal["explicit", "kron"] = Field(
        default="explicit",
        description="`kron`: the `kron` representation where a network has one; `explicit`: each "
        "network's default model. An `@representation` in `include` wins.",
    )
    voltage_limits: VoltageLimits = VoltageLimits()
    trafo_thermal_mode: Literal["current", "power", "both"] = Field(
        default="current",
        description="What holds a rated transformer to its ratings in the OPF, its verification, "
        "the classes and the statistics: `current`, every coil of every winding within its rated "
        "current (`kVA / (phases · coil kV)`) and every terminal of a delta winding within √3 "
        "times it; `power`, every coil's `phases · |V| |I|` within the winding's kVA; `both` "
        "([OPF labels](opf.md#the-problem)). A dataset made without it reads as `power`.",
    )
    s_base_va: SBase = Field(
        default="auto",
        description="Power base (VA) of every network (`catalog/networks.s_base_va`, "
        "`export-posseq`). `auto`: per network, its largest source-zone transformer, else its "
        "total nominal load, else 1 MVA.",
    )
    load_vminpu: float = Field(
        default=0.6,
        gt=0,
        lt=1,
        description="Lower end of the voltage window (pu of rated) within which every load and "
        "DER unit is constant P, Q; outside it OpenDSS makes it an impedance and the scenario is "
        "`off_setpoint`.",
    )
    load_vmaxpu: float = Field(default=1.5, gt=1, description="Upper end of that window.")
    custom: list[CustomNetwork] = Field(
        default_factory=list,
        description="Local OpenDSS circuits that `include` can select "
        "([Networks](networks.md#custom-networks)).",
    )

    @model_validator(mode="after")
    def _unique_custom(self) -> Networks:
        ids = [c.id for c in self.custom]
        if len(set(ids)) < len(ids):
            duplicated = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"custom network ids must be unique, got {duplicated} twice")
        return self


# ---------------------------------------------------------------------------------- loads


class LoadZIP(_Config):
    """Voltage-dependent customers: each one's `P` and `Q` mix constant impedance (`z`), constant
    current (`i`) and constant power (`p = 1 - z - i`), `P = P0 (z_p r^2 + i_p r + p_p)`,
    `Q = Q0 (z_q r^2 + i_q r + p_q)`, `r` the voltage across each of its branches over the rated
    one and `P0 + j Q0` the scenario's setpoint (OpenDSS `model=8`). The four weights are drawn
    per customer and variant, each from its own stream; every draw must leave `p_p, p_q >= 0`
    ([Variants](variants.md#zip-loads)). The defaults spread each `z` and `i` over [0, 0.5): a
    range for training data, not a fitted load class."""

    z_p: FractionSpec = Field(
        default=Uniform(0.0, 0.5), description="Constant-impedance share of `P`."
    )
    i_p: FractionSpec = Field(
        default=Uniform(0.0, 0.5), description="Constant-current share of `P`."
    )
    z_q: FractionSpec = Field(
        default=Uniform(0.0, 0.5), description="Constant-impedance share of `Q`."
    )
    i_q: FractionSpec = Field(
        default=Uniform(0.0, 0.5), description="Constant-current share of `Q`."
    )

    @model_validator(mode="after")
    def _shares(self) -> LoadZIP:
        for x, z, i in (("p", self.z_p, self.i_p), ("q", self.z_q, self.i_q)):
            top = z.support()[1] + i.support()[1]
            if top > 1.0:
                raise ValueError(
                    f"z_{x} + i_{x} reaches {top:g}: their largest draws must sum to at most 1, "
                    f"so that p_{x} = 1 - z_{x} - i_{x} >= 0"
                )
        return self


_ZIP = "Voltage-dependent (ZIP) customers; null: constant power, `{}`: the defaults."


class SyntheticLoads(_Config):
    """`P = L · g · m · P_nominal`, lagging `Q = P · tan(acos(pf))`
    ([Scenarios](scenarios.md#loads))."""

    provider: Literal["synthetic"] = "synthetic"
    variant_scale: PositiveSpec = Field(
        default=LogUniform(1 / 2.64, 2.64),
        description="Load level `L`, drawn per variant; networks with catalog `load_level: "
        "false` keep 1 ([Networks](networks.md#load-level)).",
    )
    global_scale: NonNegativeSpec = Field(
        default=Uniform(0.1, 1.2), description="Factor `g` on every load, drawn per scenario."
    )
    local_sigma: float = Field(
        default=0.3,
        ge=0,
        description="Sigma of the mean-1 log-normal factor `m`, drawn per customer and scenario; "
        "0: none.",
    )
    power_factor: PowerFactorSpec = Field(
        default=Uniform(0.9, 0.99),
        description="Power factor `pf`, drawn per customer and scenario.",
    )
    zip: LoadZIP | None = Field(default=None, description=_ZIP)


class LoadshapeLoads(_Config):
    """The loads' daily (else yearly) loadshapes in the source model, at a profile time drawn
    per scenario ([Scenarios](scenarios.md#loads)); `generate` refuses a network without them."""

    provider: Literal["network_loadshapes"] = "network_loadshapes"
    same_timestamp: bool = Field(
        default=True,
        description="`true`: one profile time per scenario, also the PV hour; `false`: one per "
        "customer, the PV hour drawn on its own.",
    )
    zip: LoadZIP | None = Field(default=None, description=_ZIP)


Loads = Annotated[
    SyntheticLoads | LoadshapeLoads,
    Field(discriminator="provider"),
    _tag_default("provider", "synthetic"),
]


# ------------------------------------------------------------------------------- variants


class NeutralEarthing(_Config):
    """Multiple earthing of the neutral (PME, MEN): an earth electrode from the neutral to
    ground, `Reactor.pme_<bus>_<node>`, at a share of the neutral nodes not yet earthed, placed
    and sized per variant ([Variants](variants.md#multiple-neutral-earthing)). Only on networks
    with an explicit neutral; elsewhere nothing is drawn."""

    share: FractionSpec = Field(
        default=Uniform(0.0, 1.0),
        description="Probability that an eligible neutral node gets an electrode, drawn per "
        "variant; 0: none.",
    )
    resistance_ohm: PositiveSpec = Field(
        default=LogUniform(1.0, 100.0),
        description="Resistance (Ω) of each electrode, drawn per node and variant.",
    )


class TopologyPerturbation(_Config):
    """Switching of the network's own switches and lines, drawn per variant: the variant's
    topology differs from the source's but energises the same nodes
    ([Variants](variants.md#topology)). Where the network offers fewer candidates than asked,
    fewer are switched (none on a radial network without tie switches)."""

    switch_reconfigurations: int = Field(
        default=1,
        ge=0,
        description="Tie-switch swaps per variant: an open switch with both ends energised is "
        "closed and a closed switch on the loop it forms is opened, each drawn uniformly; 0: none.",
    )
    n_minus_1_outages: int = Field(
        default=0,
        ge=0,
        description="Closed lines or switches opened per variant after the swaps, each drawn "
        "uniformly among those whose opening leaves every energised node fed; 0: none.",
    )


class Variants(_Config):
    """Perturbed copies of each network ([Variants](variants.md)). A fixed `1.0` (null for the
    resistance and the added earthing, 0 for the fraction) keeps the source's values and draws
    nothing."""

    n_variants: int = Field(
        default=4, ge=1, le=MAX_VARIANTS, description="Variants per network (`v0000`-`v9999`)."
    )
    feeder_length_scale: PositiveSpec = Field(
        default=Fixed(1.0),
        description="Factor on every line's length (switches excluded), drawn once per variant; "
        "it multiplies each line's `line_length_scale`.",
    )
    line_length_scale: PositiveSpec = Field(
        default=Uniform(0.9, 1.1),
        description="Factor on each line's length (switches excluded), drawn per line.",
    )
    neutral_impedance_scale: PositiveSpec = Field(
        default=Fixed(1.0),
        description="Factor β on each line's neutral self impedance (√β on its phase-neutral "
        "mutuals), drawn per line with a neutral.",
    )
    grounding_resistance_ohm: PositiveSpec | None = Field(
        default=None,
        description="Resistance (Ω) of every earth electrode but the source's neutral bond, drawn "
        "per electrode; null: the source's values.",
    )
    neutral_earthing: NeutralEarthing | None = Field(
        default=None,
        description="Earth electrodes added along the neutral; null: none, `{}`: the defaults.",
    )
    source_impedance_scale: PositiveSpec = Field(
        default=Fixed(1.0),
        description="Factor on the source impedance (`Z1`, `Z2`, `Z0`), drawn per variant.",
    )
    phase_reallocation_fraction: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description="Share of the single-phase loads moved to another phase of their bus in each "
        "variant; 0: none.",
    )
    topology: TopologyPerturbation | None = Field(
        default=None,
        description="Switching of switches and lines; null: the source's topology, `{}`: one "
        "tie-switch swap per variant.",
    )


# -------------------------------------------------------------------------------------- DER


class PowerFactorReactive(_Config):
    """Reactive power from a power factor: `q = -p · tan(acos(pf))`, within the reactive limit."""

    mode: Literal["power_factor"] = "power_factor"
    power_factor: PowerFactorSpec = Field(
        default=Fixed(1.0), description="Power factor of each inverter, drawn per unit and variant."
    )


class UniformReactive(_Config):
    """Reactive power drawn per unit and scenario, uniform across the reactive limit in both
    directions (IEEE 1547's constant reactive power mode); power factor 1."""

    mode: Literal["uniform"] = "uniform"


class VoltVarReactive(_Config):
    """IEEE 1547-2018 volt-var: `q` follows the unit's terminal voltage `v` (pu of nominal) on a
    piecewise-linear curve, `+q_max` at or below `v1_pu`, 0 between `v2_pu` and `v3_pu`, `-q_max`
    at or above `v4_pu`, linear between; then clipped to the rating circle at the unit's active
    power (active power priority: volt-var never curtails). Power factor 1. Defaults: Category B,
    `VRef` 1.0 ([Scenarios](scenarios.md#volt-var-and-volt-watt)). Not with `opf`."""

    mode: Literal["volt_var"] = "volt_var"
    v1_pu: float = Field(default=0.92, gt=0, description="End of full injection (pu).")
    v2_pu: float = Field(default=0.98, gt=0, description="Start of the deadband (pu).")
    v3_pu: float = Field(default=1.02, gt=0, description="End of the deadband (pu).")
    v4_pu: float = Field(default=1.08, gt=0, description="Start of full absorption (pu).")

    @model_validator(mode="after")
    def _ordered(self) -> VoltVarReactive:
        if not self.v1_pu < self.v2_pu <= self.v3_pu < self.v4_pu:
            raise ValueError("need v1_pu < v2_pu <= v3_pu < v4_pu")
        return self


Reactive = Annotated[
    PowerFactorReactive | UniformReactive | VoltVarReactive,
    Field(discriminator="mode"),
    _tag_default("mode", "power_factor"),
]


class VoltWatt(_Config):
    """IEEE 1547-2018 volt-watt: a ceiling on each unit's active power,
    `p_lim = s_rated · (1 - (1 - p_min_pu) · clip((v - v1_pu) / (v2_pu - v1_pu), 0, 1))`, so
    `p = min(p_avail, p_lim)` ([Scenarios](scenarios.md#volt-var-and-volt-watt)). Not with
    `opf`."""

    v1_pu: float = Field(
        default=1.06, gt=0, description="Voltage (pu) above which the ceiling falls."
    )
    v2_pu: float = Field(default=1.10, gt=0, description="Voltage (pu) of the lowest ceiling.")
    p_min_pu: float = Field(
        default=0.0,
        ge=0,
        lt=1,
        description="Lowest ceiling, as a fraction of the rating `s_rated`.",
    )

    @model_validator(mode="after")
    def _ordered(self) -> VoltWatt:
        if self.v1_pu >= self.v2_pu:
            raise ValueError(f"v1_pu must be below v2_pu, got {self.v1_pu} and {self.v2_pu}")
        return self


TRIP_OV_UNION = Choice((1.10, 1.14), (0.5, 0.5))
"""Default over-voltage trip thresholds (pu of nominal), uniform over the effective settings of
published inverter profiles ([Scenarios](scenarios.md#pv-voltage-trip))."""
TRIP_UV_UNION = Choice((0.70, 0.80, 0.85, 0.88), (0.25, 0.25, 0.25, 0.25))
"""Default under-voltage trip thresholds (pu of nominal), likewise."""


class PVTrip(_Config):
    """Over- and under-voltage disconnection of the PV inverters, thresholds drawn per variant: a
    unit beyond one in a solved scenario trips (`p = q = 0`) and the scenario is solved again
    ([Scenarios](scenarios.md#pv-voltage-trip)). Not with `opf`."""

    ov_pu: PositiveSpec = Field(
        default=TRIP_OV_UNION, description="Over-voltage threshold (pu of nominal)."
    )
    uv_pu: PositiveSpec = Field(
        default=TRIP_UV_UNION,
        description="Under-voltage threshold (pu of nominal); every value below every `ov_pu`.",
    )

    @model_validator(mode="after")
    def _consistent(self) -> PVTrip:
        if self.uv_pu.support()[1] >= self.ov_pu.support()[0]:
            raise ValueError("every uv_pu value must lie below every ov_pu value")
        return self


class PV(_Config):
    """Rooftop PV units: placed and sized per variant on the customers (every enabled load), output
    per scenario from the clear sky at the variant's latitude, a day of the year and the hour,
    times a cloud factor ([Variants](variants.md#rooftop-pv),
    [Scenarios](scenarios.md#pv-output))."""

    penetration: FractionSpec = Field(
        default=Uniform(0.0, 0.8),
        description="Probability that a customer gets a unit, drawn per variant; 0: no PV.",
    )
    kwp: PositiveSpec = Field(
        default=Uniform(0.5, 10.0),
        description="Peak power (kW) of each unit, drawn per customer and variant.",
    )
    inverter_kva_per_kwp: float = Field(
        default=1.1, gt=0, description="Inverter rating (kVA) per kWp; active power clips at it."
    )
    reactive_fraction: FractionSpec = Field(
        default=Fixed(0.44),
        description="Reactive limit as a fraction of the rating, in the OPF and the power flow "
        "(IEEE 1547 Category B: 0.44); drawn per unit and variant.",
    )
    reactive_threshold: FractionSpec = Field(
        default=Fixed(0.05),
        description="Below this fraction of its rating in available power, a unit gives no "
        "reactive power (IEEE 1547 Category B: 0.05); drawn per unit and variant.",
    )
    reactive: Reactive = Field(
        default=PowerFactorReactive(),
        description="Reactive power of each inverter in the power flow.",
    )
    latitude: LatitudeSpec = Field(
        default=Uniform(25.0, 55.0),
        description="Latitude (degrees, north positive) of the PV units, drawn per variant; the "
        "default spans the catalog's regions, from southern Florida to Cumbria.",
    )
    cloudiness: FractionSpec = Field(
        default=Uniform(0.0, 1.0),
        description="Cloud cover `c`, drawn per scenario: output times `1 - 0.75 c^3.4`.",
    )
    availability: FractionSpec = Field(
        default=Fixed(1.0),
        description="Factor on each unit's available power, drawn per unit and scenario (0: out "
        "of service).",
    )
    trip: PVTrip | None = Field(
        default=None, description="Voltage trip of the inverters; null: none."
    )
    volt_watt: VoltWatt | None = Field(
        default=None,
        description="Volt-watt curtailment of the inverters; null: none, `{}`: the defaults.",
    )

    @property
    def power_factor(self) -> ValueSpec:
        """The inverters' power factor in the power flow: 1 unless set by `power_factor`."""
        if isinstance(self.reactive, PowerFactorReactive):
            return self.reactive.power_factor
        return Fixed(1.0)

    @property
    def voltage_control(self) -> bool:
        """Whether a unit's output follows its voltage (volt-var or volt-watt)."""
        return isinstance(self.reactive, VoltVarReactive) or self.volt_watt is not None


class Wind(_Config):
    """Small wind turbines behind an inverter (`Generator.wind_<load>`): placed and sized per
    variant on the customers, output per scenario from a capacity factor shared by the network
    times each unit's availability; inverter limits as PV's, in the power flow and the OPF
    ([Variants](variants.md#wind-turbines), [Scenarios](scenarios.md#wind-output))."""

    penetration: FractionSpec = Field(
        default=Uniform(0.0, 0.3),
        description="Probability that a customer gets a unit, drawn per variant; 0: no wind.",
    )
    kw: PositiveSpec = Field(
        default=Uniform(5.0, 50.0),
        description="Rated power (kW) of each unit, drawn per customer and variant; the default "
        "spans small wind up to 50 kW, large for an LV customer "
        "([Variants](variants.md#wind-turbines)).",
    )
    inverter_kva_per_kw: float = Field(
        default=1.1, gt=0, description="Inverter rating (kVA) per kW; active power clips at it."
    )
    power_factor: PowerFactorSpec = Field(
        default=Fixed(1.0),
        description="Power factor of each inverter in the power flow (absorbing below 1, within "
        "the reactive limit), drawn per unit and variant.",
    )
    reactive_fraction: FractionSpec = Field(
        default=Fixed(0.44),
        description="Reactive limit as a fraction of the rating, in the OPF and the power flow "
        "(as `pv.reactive_fraction`); drawn per unit and variant.",
    )
    reactive_threshold: FractionSpec = Field(
        default=Fixed(0.05),
        description="Below this fraction of its rating in available power, a unit gives no "
        "reactive power (as `pv.reactive_threshold`); drawn per unit and variant.",
    )
    capacity_factor: FractionSpec = Field(
        default=Uniform(0.0, 1.0),
        description="Output per unit of rated power, one for every unit of the network, drawn "
        "per scenario.",
    )
    availability: FractionSpec = Field(
        default=Fixed(1.0),
        description="Factor on each unit's available power, drawn per unit and scenario (0: out "
        "of service).",
    )


class Storage(_Config):
    """Battery storage units at PV customers (`Generator.bess_<load>`), placed and sized per
    variant, at a signed active set-point per scenario in the power flow and the OPF; with
    `reactive_control` the OPF dispatches their reactive power within the inverter's limits
    ([Variants](variants.md#storage), [Scenarios](scenarios.md#storage-set-points),
    [OPF labels](opf.md#the-problem))."""

    share: FractionSpec = Field(
        description="Probability that a PV customer gets a unit, drawn per variant."
    )
    kw: PositiveSpec | None = Field(
        default=None,
        description="Rating (kW) of each unit, drawn per unit and variant; null: from its "
        "customer's kWp by the SMART-DS rule.",
    )
    setpoint: SignedFractionSpec = Field(
        default=Uniform(-1.0, 1.0),
        description="Active power as a fraction of the rating (positive discharging), drawn per "
        "unit and scenario.",
    )
    reactive_control: bool = Field(
        default=True,
        description="Whether the OPF dispatches each unit's reactive power, its active power "
        "fixed at the set-point; false: zero reactive power, as in the power flow.",
    )
    inverter_kva_per_kw: float = Field(
        default=1.1, ge=1.0, description="Inverter rating (kVA) per kW of the unit's rating."
    )
    reactive_fraction: FractionSpec = Field(
        default=Fixed(0.44),
        description="Reactive limit in the OPF as a fraction of the inverter rating (as "
        "`pv.reactive_fraction`); drawn per unit and variant.",
    )


class DG(_Config):
    """Dispatchable generators (`Generator.dg_<load>`) at every 4th load, as in Geth, Claeys and
    Deconinck (PSCC 2022): capacity `P^max` per network, set-point and availability `a` per
    scenario; the OPF dispatches `0 <= p <= a · P^max` and `|q| <= q_max` within the capability
    circle `p² + q² <= S²`, `S = a · inverter_kva_per_kw · P^max`,
    `q_max = reactive_fraction · S` ([Variants](variants.md#dispatchable-generators),
    [Scenarios](scenarios.md#dispatchable-generators), [OPF labels](opf.md#the-problem))."""

    capacity_scale: float = Field(
        default=1.0,
        gt=0,
        description="Total capacity as a multiple of the customers' total nominal apparent power, "
        "split equally.",
    )
    setpoint: FractionSpec = Field(
        default=Uniform(0.0, 1.0),
        description="Power-flow active power as a fraction of `a · P^max`, drawn per unit and "
        "scenario.",
    )
    availability: FractionSpec = Field(
        default=Fixed(1.0),
        description="Availability `a`, drawn per unit and scenario (0: out of service).",
    )
    inverter_kva_per_kw: float = Field(
        default=1.1, ge=1.0, description="Apparent-power rating (kVA) per kW of capacity."
    )
    reactive_fraction: FractionSpec = Field(
        default=Fixed(0.44),
        description="Reactive limit in the OPF as a fraction of the rating at the scenario's "
        "availability (as `pv.reactive_fraction`); drawn per unit and variant.",
    )


# ------------------------------------------------------------------------------ scenarios


class StaticSettleControls(_Config):
    """`ControlMode=STATIC` settles regulators and capacitors at the scenario's setpoints, the
    regulated taps are jittered and settle again, and the state is frozen; a load ramp is the
    fallback ([Scenarios](scenarios.md#controls))."""

    mode: Literal["static_settle"] = "static_settle"
    tap_jitter_steps: int = Field(
        default=2,
        ge=0,
        description="Largest jitter (tap steps) of each regulated winding's settled tap; 0: "
        "settle once.",
    )


class AsIsControls(_Config):
    """The taps and capacitor states as compiled."""

    mode: Literal["as_is"] = "as_is"


Controls = Annotated[
    StaticSettleControls | AsIsControls,
    Field(discriminator="mode"),
    _tag_default("mode", "static_settle"),
]


class SnapshotScenarios(_Config):
    """Independent operating points of each variant ([Scenarios](scenarios.md)); each scenario
    draws from its own streams. The default temporal mode (``mode: snapshot``, omitted from the
    hashed dump so existing snapshot runs keep their ``config_hash``)."""

    mode: Literal["snapshot"] = "snapshot"
    n_scenarios_per_variant: int = Field(
        ge=1, le=MAX_SCENARIOS_PER_VARIANT, description="Scenarios per variant of each network."
    )
    source_voltage_pu: PositiveSpec = Field(
        default=Uniform(0.98, 1.05),
        description="Positive-sequence magnitude of the source's ideal voltage, drawn per "
        "scenario.",
    )
    source_unbalance: FractionSpec = Field(
        default=Fixed(0.0),
        description="Ratio of the negative- to the positive-sequence magnitude of the source's "
        "ideal voltage, drawn per scenario with a uniform angle; needs a three-phase source "
        "([Scenarios](scenarios.md#source-voltage)).",
    )
    controls: Controls = Field(
        default=StaticSettleControls(),
        description="Regulator taps and capacitor states per scenario; ignored on a network "
        "without them.",
    )

    @model_serializer(mode="wrap")
    def _omit_snapshot_mode(self, handler: Any) -> dict[str, Any]:
        """Drop ``"mode": "snapshot"`` from the dump: a snapshot config hashes as it did before
        the temporal branch existed."""
        data: dict[str, Any] = handler(self)
        if data.get("mode") == "snapshot":
            data.pop("mode")
        return data


Scenarios = Annotated[
    SnapshotScenarios | QstsScenarios,
    Field(discriminator="mode"),
    _tag_default("mode", "snapshot"),
]
"""The temporal branch: independent snapshots (default) or QSTS trajectories."""


# ------------------------------------------------------------------------------------- OPF


EXPORT_PRICE_RATIO = Field(
    default=1.0,
    ge=0.0,
    le=1.0,
    description="The source's price of export over its price of import: power the source takes "
    "back from the network costs `-export_price_ratio · source_c1` per W, and the source's `c2` "
    "applies to import alone; 1 with `c2 = 0`: export counts as negative import "
    "([OPF labels](opf.md#the-problem)).",
)


class EconomicCosts(_Config):
    """Source 1 per W, PV and wind units 0 (minimum import), dispatchable generators 0.1, with a
    small quadratic tie-break on each unit's output per unit of its rating
    ([OPF labels](opf.md#the-problem))."""

    preset: Literal["economic"] = "economic"
    p_tiebreak_pu: float = Field(
        default=1e-4,
        ge=0.0,
        description="`c2 = p_tiebreak_pu / s_rated` per W² of each PV unit, wind unit and "
        "dispatchable generator (`s_rated`: `scenarios/der.s_rated_va`): a strictly convex cost "
        "in its active power, the marginal cost at the rating `2 p_tiebreak_pu`; 0: none.",
    )
    q_tiebreak_pu: float = Field(
        default=1e-5,
        ge=0.0,
        description="`q_tiebreak_pu / s_rated` per var² on the reactive power of each PV unit, "
        "wind unit, storage unit and dispatchable generator; 0: none.",
    )
    export_price_ratio: float = EXPORT_PRICE_RATIO


class SampledCosts(_Config):
    """Coefficients of `c2 p^2 + c1 p` (`p` in W) drawn per scenario: one pair for the source,
    one per PV unit, one per dispatchable generator, one per wind unit (drawn last: enabling wind
    leaves the others unchanged)."""

    preset: Literal["sampled"] = "sampled"
    source_c1: NonNegativeSpec = Field(default=Fixed(1.0), description="Source, per W.")
    source_c2: NonNegativeSpec = Field(default=Fixed(0.0), description="Source, per W².")
    pv_c1: NonNegativeSpec = Field(default=Uniform(0.0, 1.0), description="PV unit, per W.")
    pv_c2: NonNegativeSpec = Field(default=Fixed(0.0), description="PV unit, per W².")
    dg_c1: NonNegativeSpec = Field(default=Fixed(0.1), description="Generator, per W.")
    dg_c2: NonNegativeSpec = Field(default=Fixed(0.0), description="Generator, per W².")
    wind_c1: NonNegativeSpec = Field(
        default=Uniform(0.0, 1.0), description="Wind unit, per W (as `pv_c1`)."
    )
    wind_c2: NonNegativeSpec = Field(default=Fixed(0.0), description="Wind unit, per W².")
    export_price_ratio: float = EXPORT_PRICE_RATIO


Costs = Annotated[
    EconomicCosts | SampledCosts,
    Field(discriminator="preset"),
    _tag_default("preset", "economic"),
]


class OPF(_Config):
    """OPF labels: the minimum-cost OPF of every scenario, verified in OpenDSS, next to the
    power-flow labels ([OPF labels](opf.md)). Needs the `opf` extra (CasADi)."""

    costs: Costs = Field(default=EconomicCosts(), description="Cost coefficients.")
    time_limit_s: float = Field(
        default=300.0,
        gt=0,
        description="Wall-clock limit (s) of each Ipopt solve; a retry from the power flow can "
        "double it ([OPF labels](opf.md#reproducibility)).",
    )
    zip_objective: Literal["import_cost", "loss_aware"] = Field(
        default="import_cost",
        description="`import_cost`: the source's power at its cost, as PowerModelsDistribution; "
        "`loss_aware`: minus the source's `c1` times the ZIP loads' deviation from their "
        "set-points, so that lowering the voltages to shed load gains nothing "
        "([OPF labels](opf.md#the-problem)). The same without ZIP loads.",
    )
    source_power_at: Literal["terminal", "ideal"] = Field(
        default="terminal",
        description="Where the source's power (`opf_meta.source_p_w`) is read: `terminal`, "
        "into the network at the source bus; `ideal`, behind the source impedance, its losses "
        "included, as PowerModelsDistribution's reference generator.",
    )


# -------------------------------------------------------------------------------- settings


class Settings(_Config):
    """How the run is executed and written. `data_dir`, `num_processes` and `overwrite` are
    execution-only: outside the config hash, overridden by `generate`'s options."""

    data_dir: str = Field(
        default="./data",
        min_length=1,
        description="Parent directory of the dataset, `<data_dir>/<dataset_name>`.",
    )
    seed: int = Field(
        ge=0,
        description="Root of the seed tree: every draw is keyed by seed, network id, indices and "
        "quantity, never by the order of work "
        "([Scenarios](scenarios.md#seeds-and-reproducibility)).",
    )
    num_processes: int | None = Field(
        default=None, ge=1, description="Worker processes; null: one per CPU core."
    )
    chunk_size: int = Field(
        default=500,
        ge=1,
        description="Scenarios per work unit: one Parquet part per table, the unit of resume.",
    )
    residual_sample_rate: float = Field(
        default=0.01,
        ge=0,
        le=1,
        description="Share of converged scenarios whose Kirchhoff residual is stored "
        "(`scenario_meta.residual_rel`).",
    )
    overwrite: bool = Field(
        default=False,
        description="Replace a dataset of another config hash or versions; `false` refuses.",
    )
    validation_tolerance: float = Field(
        default=1e-10,
        gt=0,
        le=MAX_TOLERANCE,
        description="OpenDSS `Tolerance` of every solve; at most 1e-8 for the 1e-6 setpoint check.",
    )


DATASET_NAME = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
"""What a dataset name (``dataset_name``, its directory's name) may be."""


class GenerationConfig(_Config):
    """Top-level keys, in the order a dataset is built. `wind`, `storage`, `dg` and `opf` are off
    when null (the default)."""

    dataset_name: str = Field(
        pattern=DATASET_NAME,
        description="Name of the dataset: its directory is `<settings.data_dir>/<dataset_name>`.",
    )
    networks: Networks
    loads: Loads = Field(default=SyntheticLoads(), description="Where the loads come from.")
    variants: Variants = Variants()
    pv: PV = PV()
    wind: Wind | None = None
    storage: Storage | None = None
    dg: DG | None = None
    scenarios: Scenarios
    opf: OPF | None = None
    settings: Settings

    @model_validator(mode="after")
    def _trip_without_opf(self) -> GenerationConfig:
        """The OPF moves the voltages a trip or a voltage control was decided on."""
        if self.opf is None:
            return self
        if self.pv.trip is not None:
            raise ValueError("pv.trip and opf cannot both be set")
        if isinstance(self.pv.reactive, VoltVarReactive):
            raise ValueError("pv.reactive.mode volt_var and opf cannot both be set")
        if self.pv.volt_watt is not None:
            raise ValueError("pv.volt_watt and opf cannot both be set")
        return self

    @model_validator(mode="after")
    def _qsts_restrictions(self) -> GenerationConfig:
        """QSTS admits only the combinations developed so far: coincident load profiles, storage
        only with its energy (``scenarios.storage``) and on fixed ticks, no dispatchable
        generators (their set-points have no chronology yet), wind only with its capacity-factor
        process, the inverters' local controls (trip, volt-var,
        volt-watt) on fixed ticks only and with a return band inside the trip thresholds, and no
        static settling or tap jitter (the QSTS controls are the external time clock)."""
        if not isinstance(self.scenarios, QstsScenarios):
            return self
        if isinstance(self.loads, LoadshapeLoads) and not self.loads.same_timestamp:
            raise ValueError("scenarios.mode qsts needs loads.same_timestamp: true")
        local = self.pv.trip is not None or self.pv.voltage_control
        if self.scenarios.controls.adaptive and local:
            raise ValueError(
                "scenarios.controls.adaptive cannot be used with pv.trip, volt-var or volt-watt: "
                "the inverters' timers and curves do not pass through the engine's control "
                "queue; use fixed ticks"
            )
        if self.pv.trip is not None:
            inverter = self.scenarios.inverter
            uv_max, ov_min = self.pv.trip.uv_pu.support()[1], self.pv.trip.ov_pu.support()[0]
            if not uv_max < inverter.reconnect_v_min_pu < inverter.reconnect_v_max_pu < ov_min:
                raise ValueError(
                    "scenarios.inverter's return band [reconnect_v_min_pu, reconnect_v_max_pu] "
                    f"must lie strictly inside every pv.trip threshold pair ({uv_max}, {ov_min})"
                )
        if self.dg is not None:  # its set-points have no chronology yet
            raise ValueError("dg is not supported with scenarios.mode qsts yet")
        if (self.storage is None) != (self.scenarios.storage is None):
            raise ValueError(
                "storage with scenarios.mode qsts needs scenarios.storage (its energy, initial "
                "state and policy), and scenarios.storage needs storage"
            )
        if self.storage is not None and self.scenarios.controls.adaptive:
            raise ValueError(
                "scenarios.controls.adaptive cannot be used with storage: its energy advances "
                "at every tick; use fixed ticks"
            )
        if self.wind is not None and self.scenarios.wind_capacity_factor is None:
            raise ValueError("wind with scenarios.mode qsts needs scenarios.wind_capacity_factor")
        if self.scenarios.plans is not None:
            if self.opf is None:
                raise ValueError("scenarios.plans requires opf")
            if self.storage is None or self.scenarios.storage is None:
                raise ValueError("scenarios.plans requires storage and scenarios.storage")
            starts = self.scenarios.plans.window_starts(self.scenarios.trajectories.steps)
            if (
                self.scenarios.plans.replay
                and any(j0 > 0 for j0 in starts)
                and self.scenarios.storage.policy != "idle"
            ):
                raise ValueError(
                    "scenarios.plans.replay with start_step > 0 requires "
                    "scenarios.storage.policy: idle (or set plans.replay: false)"
                )
        return self
