"""Measurement study config: parsing, validation, re-validated updates and digests."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from gridfm_datakit_distr.measurements.config import (
    HeadMeasurementConfig,
    MeasurementConfig,
    NoiseConfig,
    ServiceMeasurementConfig,
    dump_measurement_config,
    load_measurement_config,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "scripts" / "config" / "dsse_example.yaml"
SIGMAS = {
    "head": ("voltage_sigma_v", "current_sigma_a", "p_sigma_w", "q_sigma_var"),
    "services": ("voltage_sigma_v", "p_sigma_w", "q_sigma_var"),
}
SIGMA_CASES = [(section, field) for section, fields in SIGMAS.items() for field in fields]


def study(**sections: Any) -> dict[str, Any]:
    return {"study": "t", **sections}


def rejects(data: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        MeasurementConfig.model_validate(data)


def example_and(updates: dict[str, Any]) -> tuple[MeasurementConfig, MeasurementConfig]:
    """The example config, and a copy with ``updates`` merged into its sections."""
    base = load_measurement_config(EXAMPLE)
    data = base.model_dump()
    for key, value in updates.items():
        data[key] = {**data[key], **value} if isinstance(value, dict) else value
    return base, MeasurementConfig.model_validate(data)


# ------------------------------------------------------------------- example file


def test_example_file_parses_to_the_documented_values() -> None:
    config = load_measurement_config(EXAMPLE)
    assert (config.study, config.seed, config.placement_id, config.replicate) == (
        "lv_sparse",
        42,
        0,
        0,
    )
    assert config.reference == "source_phase_a"
    assert config.head == HeadMeasurementConfig(
        selector="unique",
        voltage_sigma_v=1.0,
        current_sigma_a=0.5,
        p_sigma_w=200.0,
        q_sigma_var=200.0,
    )
    assert config.services == ServiceMeasurementConfig(
        share=0.30, voltage_sigma_v=1.0, p_sigma_w=50.0, q_sigma_var=50.0
    )
    assert config.noise == NoiseConfig(kind="gaussian", sensor_dropout=0.05)
    assert config.enabled_head_channels() == ("v_mag", "i_mag", "p_terminal", "q_terminal")
    assert config.enabled_service_channels() == ("v_mag", "p_terminal", "q_terminal")


def test_yaml_round_trip(tmp_path: Path) -> None:
    config = load_measurement_config(str(EXAMPLE))
    text = dump_measurement_config(config)
    assert list(yaml.safe_load(text)) == list(MeasurementConfig.model_fields)
    path = tmp_path / "again.yaml"
    path.write_text(text, encoding="utf-8")
    again = load_measurement_config(path)
    assert again == config
    assert again.study_digest() == config.study_digest()


def test_explicit_head_round_trips_through_yaml() -> None:
    data = study(head={"selector": "explicit", "explicit": [["Line.l1", 1], ["Line.l2", 2]]})
    config = MeasurementConfig.model_validate(data)
    assert config.head.explicit == (("Line.l1", 1), ("Line.l2", 2))
    text = dump_measurement_config(config)
    assert MeasurementConfig.model_validate(yaml.safe_load(text)) == config


def test_a_non_mapping_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- study\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_measurement_config(path)


# --------------------------------------------------------------------- strictness


@pytest.mark.parametrize("section", [None, "head", "services", "noise"])
def test_unknown_keys_are_rejected(section: str | None) -> None:
    data = study(extra_key=1) if section is None else study(**{section: {"extra_key": 1}})
    rejects(data, "extra_key")


def test_types_are_not_coerced() -> None:
    rejects(study(seed="1"), "seed")
    rejects(study(seed=True), "seed")
    rejects(study(head={"selector": "explicit", "explicit": [["l1", "1"]]}), "explicit")


def test_configs_are_immutable() -> None:
    config = MeasurementConfig(study="t")
    with pytest.raises(ValidationError):
        config.seed = 1


def test_study_is_required_and_non_empty() -> None:
    with pytest.raises(ValidationError, match="study"):
        MeasurementConfig.model_validate({})
    rejects(study(study=""), "study")


@pytest.mark.parametrize("field", ["seed", "placement_id", "replicate"])
def test_indices_are_non_negative(field: str) -> None:
    rejects(study(**{field: -1}), field)


# ------------------------------------------------------------------ sigmas, ranges


@pytest.mark.parametrize(("section", "field"), SIGMA_CASES)
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_sigmas_must_be_finite_and_positive(section: str, field: str, value: float) -> None:
    rejects(study(**{section: {field: value}}), field)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("services", "share", -0.01),
        ("services", "share", 1.01),
        ("services", "share", math.nan),
        ("noise", "sensor_dropout", -0.01),
        ("noise", "sensor_dropout", 1.01),
        ("noise", "outlier_rate", -0.01),
        ("noise", "outlier_rate", 1.01),
        ("noise", "outlier_scale", 0.0),
        ("noise", "pq_correlation", 1.0),
        ("noise", "pq_correlation", -1.0),
        ("noise", "pq_correlation", math.inf),
    ],
)
def test_out_of_range_values_are_rejected(section: str, field: str, value: float) -> None:
    rejects(study(**{section: {field: value}}), field)


def test_biases_must_be_finite() -> None:
    rejects(study(noise={"bias_by_sensor": {"m1.v_mag": math.nan}}), "bias_by_sensor")
    noise = NoiseConfig(bias_by_sensor={"m1.v_mag": -0.5}, pq_correlation=0.5)
    assert noise.bias_by_sensor == {"m1.v_mag": -0.5}


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_share_bounds_are_allowed(share: float) -> None:
    config = MeasurementConfig.model_validate(study(services={"share": share}))
    assert config.services.share == share


def test_zero_share_allows_all_service_channels_off() -> None:
    off = {"voltage_sigma_v": None, "p_sigma_w": None, "q_sigma_var": None}
    config = MeasurementConfig.model_validate(study(services={"share": 0.0, **off}))
    assert config.enabled_service_channels() == ()
    rejects(study(services={"share": 0.1, **off}), "at least one channel")


def test_a_head_meter_needs_a_channel() -> None:
    off = dict.fromkeys(SIGMAS["head"])
    rejects(study(head=off), "at least one channel")
    config = MeasurementConfig.model_validate(study(head={"selector": "none", **off}))
    assert config.enabled_head_channels() == ()


# ---------------------------------------------------------------- head selector


def test_explicit_selector_needs_terminals() -> None:
    rejects(study(head={"selector": "explicit"}), "non-empty 'explicit'")
    rejects(study(head={"selector": "explicit", "explicit": []}), "non-empty 'explicit'")


@pytest.mark.parametrize("entry", [["l1", -1], ["", 1]])
def test_explicit_terminals_are_validated(entry: list[Any]) -> None:
    rejects(study(head={"selector": "explicit", "explicit": [entry]}), "explicit")


def test_explicit_terminals_are_unique() -> None:
    rejects(study(head={"selector": "explicit", "explicit": [["l1", 1], ["l1", 1]]}), "once")


@pytest.mark.parametrize("selector", ["unique", "none"])
def test_other_selectors_reject_explicit_terminals(selector: str) -> None:
    rejects(study(head={"selector": selector, "explicit": [["l1", 1]]}), "must be empty")


# ------------------------------------------------------------- synchronized phasors


def test_synchronized_channels_report_components() -> None:
    config = MeasurementConfig.model_validate(
        study(head={"synchronized_phasor": True}, services={"synchronized_phasor": True})
    )
    assert config.enabled_head_channels() == (
        "v_re",
        "v_im",
        "i_re",
        "i_im",
        "p_terminal",
        "q_terminal",
    )
    assert config.enabled_service_channels() == ("v_re", "v_im", "p_terminal", "q_terminal")


def test_synchronized_reference_needs_a_voltage_phasor() -> None:
    match = "synchronized voltage phasor"
    rejects(study(reference="synchronized"), match)
    # the flag alone is not enough: the phasor meter must exist and report V
    rejects(
        study(reference="synchronized", head={"selector": "none", "synchronized_phasor": True}),
        match,
    )
    no_phasor = {"synchronized_phasor": True, "voltage_sigma_v": None, "current_sigma_a": None}
    rejects(study(reference="synchronized", head=no_phasor), match)
    # current phasors alone would outlive the time reference: refused, with or without
    # voltage phasors on the service meters
    current_only = {"synchronized_phasor": True, "voltage_sigma_v": None}
    rejects(study(reference="synchronized", head=current_only), match)
    services = {"share": 1.0, "synchronized_phasor": True}
    rejects(study(reference="synchronized", head=current_only, services=services), match)
    # a source phase frame takes current phasors alone
    assert MeasurementConfig.model_validate(study(head=current_only)).enabled_head_channels() == (
        "i_re", "i_im", "p_terminal", "q_terminal",
    )  # fmt: skip
    for section in ("head", "services"):
        data = study(reference="synchronized", **{section: {"synchronized_phasor": True}})
        assert MeasurementConfig.model_validate(data).reference == "synchronized"


# ------------------------------------------------------------- updates, digests


def test_with_updates_revalidates() -> None:
    config = load_measurement_config(EXAMPLE)
    assert config.with_updates(replicate=3).replicate == 3
    head = config.head.with_updates(voltage_sigma_v=2.0)
    assert config.with_updates(head=head).head.voltage_sigma_v == 2.0
    assert config.head.voltage_sigma_v == 1.0  # the original is unchanged
    with pytest.raises(ValidationError, match="seed"):
        config.with_updates(seed=-1)
    with pytest.raises(ValidationError, match="voltage_sigma_v"):
        config.head.with_updates(voltage_sigma_v=0.0)
    with pytest.raises(ValidationError, match="unknown"):
        config.with_updates(unknown=1)
    with pytest.raises(ValidationError, match="synchronized voltage phasor"):
        config.with_updates(reference="synchronized")
    with pytest.raises(ValidationError, match="non-empty 'explicit'"):
        config.with_updates(head={"selector": "explicit"})


def test_digests_are_deterministic_hex() -> None:
    a, b = load_measurement_config(EXAMPLE), load_measurement_config(EXAMPLE)
    for digest in (a.study_digest(), a.placement_digest()):
        assert len(digest) == 64
        int(digest, 16)
    assert a.study_digest() == b.study_digest()
    assert a.placement_digest() == b.placement_digest()
    assert a.study_digest() != a.placement_digest()
    assert a.public_study_digest() not in (a.study_digest(), a.placement_digest())
    reseeded = a.with_updates(seed=a.seed + 1)
    assert reseeded.study_digest() != a.study_digest()
    assert reseeded.public_study_digest() == a.public_study_digest()
    assert a.with_updates(replicate=1).public_study_digest() != a.public_study_digest()


def test_an_integer_and_a_float_value_give_the_same_digest() -> None:
    a = MeasurementConfig.model_validate(study(services={"share": 1}))
    b = MeasurementConfig.model_validate(study(services={"share": 1.0}))
    assert a.study_digest() == b.study_digest()


@pytest.mark.parametrize(
    "updates",
    [
        {"replicate": 1},
        {"head": {"voltage_sigma_v": 2.0}},
        {"services": {"p_sigma_w": 10.0}},
        {"noise": {"sensor_dropout": 0.5}},
    ],
)
def test_noise_settings_change_the_study_but_not_the_placement(updates: dict[str, Any]) -> None:
    base, changed = example_and(updates)
    assert changed.study_digest() != base.study_digest()
    assert changed.placement_digest() == base.placement_digest()


@pytest.mark.parametrize(
    "updates",
    [
        {"study": "other"},
        {"seed": 7},
        {"placement_id": 1},
        {"reference": "source_phase_b"},
        {"head": {"selector": "explicit", "explicit": [["l1", 1]]}},
        {"head": {"current_sigma_a": None}},
        {"head": {"synchronized_phasor": True}},
        {"services": {"share": 0.5}},
        {"services": {"q_sigma_var": None}},
    ],
)
def test_placement_fields_change_the_placement(updates: dict[str, Any]) -> None:
    base, changed = example_and(updates)
    assert changed.placement_digest() != base.placement_digest()
