"""Tests for the generation config: models, loader, rules, reference doc.

Error messages are matched as ``<dotted.path>: <reason>`` lines, as gridfm-datakit's config tests
do.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from gridfm_datakit_distr.config import (
    ConfigError,
    GenerationConfig,
    SelectedNetwork,
    load_config,
    select_networks,
    validate_config,
)
from gridfm_datakit_distr.config.load import _UniqueKeyLoader
from gridfm_datakit_distr.config.reference import reference_markdown
from gridfm_datakit_distr.config.schema import SampledCosts, SpecRange, Variants
from gridfm_datakit_distr.config.value_spec import NON_NEGATIVE, Fixed, Floor, Normal, Uniform
from gridfm_datakit_distr.io.manifest import config_hash
from gridfm_datakit_distr.networks.catalog import load_catalog

REPO = Path(__file__).resolve().parents[1]
# dsse_*.yaml are measurement studies (measurements.config), not generation configs.
CONFIGS = sorted(
    p for p in (REPO / "scripts" / "config").glob("*.yaml") if not p.name.startswith("dsse_")
)

MINIMAL: dict[str, Any] = {
    "dataset_name": "t",
    "networks": {"include": ["ieee13"]},
    "scenarios": {"n_scenarios_per_variant": 10},
    "settings": {"seed": 1},
}


def with_(path: str, value: Any, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """A copy of ``base`` (default MINIMAL) with ``value`` set at the dotted ``path``."""
    data = copy.deepcopy(MINIMAL if base is None else base)
    *parents, leaf = path.split(".")
    node = data
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value
    return data


def issues(data: Any) -> list[str]:
    with pytest.raises(ConfigError) as info:
        validate_config(data)
    lines = [f"{loc}: {message}" for loc, message in info.value.issues]
    assert str(info.value).splitlines()[1:] == [f"- {line}" for line in lines]
    return lines


def one_issue(data: Any, path: str, pattern: str) -> None:
    found = issues(data)
    assert len(found) == 1, found
    assert re.match(f"^{re.escape(path)}: {pattern}", found[0]), found[0]


# ------------------------------------------------------------------- valid configs


def test_a_minimal_config_takes_the_documented_defaults() -> None:
    config = validate_config(MINIMAL)
    assert isinstance(config, GenerationConfig)
    assert config.networks.neutral_representation == "explicit"
    assert (config.networks.voltage_limits.vmin_pu, config.networks.voltage_limits.vmax_pu) == (
        0.94,
        1.10,
    )
    assert config.networks.s_base_va == "auto"
    # defaults perturb the variants (four per network)
    assert config.variants.n_variants == 4
    assert config.variants.line_length_scale == Uniform(0.9, 1.1)
    assert config.variants.grounding_resistance_ohm is None
    assert config.variants.phase_reallocation_fraction == 0.2
    assert config.pv.penetration == Uniform(0.0, 0.8)
    assert config.loads.provider == "synthetic"
    assert config.loads.global_scale == Uniform(0.1, 1.2)
    assert config.scenarios.source_voltage_pu == Uniform(0.98, 1.05)
    assert config.scenarios.source_unbalance == Fixed(0.0)  # balanced
    assert config.scenarios.controls.mode == "static_settle"
    # optional sections are off, and so null in the manifest
    assert (config.pv.trip, config.storage, config.dg, config.opf) == (None, None, None, None)
    assert config.settings.num_processes is None  # all cores
    assert config.settings.validation_tolerance == 1e-10


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_example_configs_validate(path: Path) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw.get("opf") is not None:
        pytest.importorskip("casadi")  # refused without the `opf` extra, by design
    config = load_config(path)
    assert config.dataset_name


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_a_stored_config_validates_again_to_the_same_hash(path: Path) -> None:
    """The resolved config a manifest stores (its JSON dump, a QSTS config's derived scenario
    count included) validates again to the same config and hash."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw.get("opf") is not None:
        pytest.importorskip("casadi")
    config = load_config(path)
    stored = config.model_dump(mode="json")
    again = GenerationConfig.model_validate_json(json.dumps(stored))
    assert again == config
    assert config_hash(again.model_dump(mode="json")) == config_hash(stored)


def test_there_are_example_configs() -> None:
    assert {p.name for p in CONFIGS} >= {
        "ieee13_small.yaml",
        "csiro_enwl_pf.yaml",
        "edp_rural.yaml",
    }


def test_the_health_run_leaves_out_the_feeder_that_fails_conformance() -> None:
    """`health.yaml`: every catalog network but `csiro_enwl/n13_f4`, which fails check C1."""
    config = load_config(REPO / "scripts" / "config" / "health.yaml")
    catalog = load_catalog()
    selected = {s.network_id for s in select_networks(config.networks, catalog)}
    assert selected == set(catalog.networks) - {"csiro_enwl/n13_f4"}


def test_dump_round_trip() -> None:
    config = load_config(REPO / "scripts" / "config" / "csiro_enwl_pf.yaml")
    dumped = config.model_dump(mode="json")
    assert validate_config(dumped) == config
    assert dumped["variants"]["line_length_scale"] == {
        "distribution": "uniform",
        "low": 0.9,
        "high": 1.1,
    }


def test_the_pv_size_default_covers_uk_installed_sizes() -> None:
    assert validate_config(MINIMAL).pv.kwp == Uniform(0.5, 10.0)


def test_specs_take_numbers_and_distributions() -> None:
    config = validate_config(with_("pv.kwp", 4))
    assert config.pv.kwp == Fixed(4.0)
    spec = {"distribution": "normal", "mean": 1.0, "std": 0.02}
    assert validate_config(with_("scenarios.source_voltage_pu", spec)).scenarios.source_voltage_pu


def test_the_source_unbalance_is_a_fraction() -> None:
    spec = {"distribution": "uniform", "low": 0.0, "high": 0.02}
    config = validate_config(with_("scenarios.source_unbalance", spec))
    assert config.scenarios.source_unbalance == Uniform(0.0, 0.02)
    for bad in (-0.01, 1.5):
        with pytest.raises(ConfigError, match="source_unbalance"):
            validate_config(with_("scenarios.source_unbalance", bad))


def test_voltage_limit_defaults() -> None:
    """The defaults are UK ESQCR's; other limits are given as numbers, no named preset."""
    limits = validate_config(MINIMAL).networks.voltage_limits
    assert (limits.vmin_pu, limits.vmax_pu) == (0.94, 1.10)
    one_issue(
        with_("networks.voltage_limits", {"preset": "ansi_a"}),
        "networks.voltage_limits.preset",
        "Extra inputs are not permitted",
    )


# ------------------------------------------------------------------- structure errors


def test_unknown_keys_are_rejected_at_their_path() -> None:
    one_issue(
        with_("variants.line_lenght_scale", 1.0),
        "variants.line_lenght_scale",
        "Extra inputs are not permitted",
    )
    one_issue(with_("sedd", 1), "sedd", "Extra inputs are not permitted")
    # the inline Kron view is gone (computed from a dataset by views/kron): its key fails loud
    one_issue(with_("views.kron", True), "views", "Extra inputs are not permitted")


@pytest.mark.parametrize(
    ("drop", "path"),
    [
        ("dataset_name", "dataset_name"),
        ("networks", "networks"),
        ("scenarios", "scenarios"),
        ("settings", "settings"),
    ],
)
def test_required_sections(drop: str, path: str) -> None:
    data = copy.deepcopy(MINIMAL)
    del data[drop]
    one_issue(data, path, "Field required")


def test_required_fields_inside_sections() -> None:
    one_issue(with_("settings", {}), "settings.seed", "Field required")
    one_issue(with_("networks", {}), "networks.include", "Field required")


def test_types_are_not_coerced() -> None:
    one_issue(with_("settings.seed", "1"), "settings.seed", "Input should be a valid integer")
    one_issue(
        with_("settings.overwrite", "yes"), "settings.overwrite", "Input should be a valid boolean"
    )
    one_issue(
        with_("loads.same_timestamp", 1, with_("loads.provider", "network_loadshapes")),
        "loads.same_timestamp",
        "Input should be a valid boolean",
    )


@pytest.mark.parametrize("text", ["1e-10", "1E-9", "5e-9", ".5e-8", "1.0e-10", "1.0e-9"])
def test_yaml_numbers_with_an_exponent_are_floats(tmp_path: Path, text: str) -> None:
    """As in YAML 1.2; PyYAML (YAML 1.1) reads most of these as text, which the strict float field
    would refuse."""
    path = tmp_path / "c.yaml"
    data = with_("settings.validation_tolerance", "TOL")
    path.write_text(yaml.safe_dump(data).replace("TOL", text), encoding="utf-8")
    assert load_config(path).settings.validation_tolerance == float(text)


def test_the_config_loader_reads_every_other_scalar_as_pyyaml() -> None:
    """Only numbers with an exponent change: booleans, octals, sexagesimals, dates and text read
    as with PyYAML's safe loader, which itself is unchanged."""
    text = (
        "a: yes\nb: 010\nc: 0x1F\nd: 1_000\ne: 1.5\nf: 1.0e+3\ng: ieee13\nh: 1:30\ni: -.inf\n"
        "j: e5\nk: 1e\nl: 2026-12-10\nm: 1e5x\nn: off\n"
    )
    assert yaml.load(text, Loader=_UniqueKeyLoader) == yaml.safe_load(text)
    assert yaml.safe_load("x: 1e-10")["x"] == "1e-10"
    loaded = yaml.load("x: [1e3, -2E-2, +3e+1]", Loader=_UniqueKeyLoader)["x"]
    assert loaded == [1000.0, -0.02, 30.0]
    assert all(type(x) is float for x in loaded)


def test_list_items_are_located_by_index() -> None:
    one_issue(
        with_("networks.include", ["ieee13", ""]),
        "networks.include[1]",
        "String should have at least 1 character",
    )


def test_ranges() -> None:
    one_issue(
        with_("settings.chunk_size", 0),
        "settings.chunk_size",
        "Input should be greater than or equal to 1",
    )
    one_issue(
        with_("settings.residual_sample_rate", 1.5),
        "settings.residual_sample_rate",
        "Input should be less than or equal to 1",
    )
    one_issue(
        with_("variants.n_variants", 10_001),
        "variants.n_variants",
        "Input should be less than or equal to 10000",
    )
    one_issue(
        with_("networks.load_vminpu", 1.0),
        "networks.load_vminpu",
        "Input should be less than 1",
    )
    one_issue(
        with_("networks.load_vmaxpu", 1.0),
        "networks.load_vmaxpu",
        "Input should be greater than 1",
    )
    one_issue(
        with_("variants.phase_reallocation_fraction", 1.5),
        "variants.phase_reallocation_fraction",
        "Input should be less than or equal to 1",
    )


def test_literals_list_their_values() -> None:
    one_issue(
        with_("networks.neutral_representation", "four_wire"),
        "networks.neutral_representation",
        "Input should be 'explicit' or 'kron', got 'four_wire'",
    )


def test_dataset_name_is_a_directory_name() -> None:
    one_issue(with_("dataset_name", "my data"), "dataset_name", "String should match pattern")


def test_s_base() -> None:
    assert validate_config(with_("networks.s_base_va", 1e6)).networks.s_base_va == 1e6
    one_issue(
        with_("networks.s_base_va", -5),
        "networks.s_base_va",
        r"must be 'auto' or a number > 0 \(VA\), got -5",
    )


@pytest.mark.parametrize(
    ("value", "volts"),
    [(None, None), (10, 10.0), (12.5, 12.5), ("iec_touch_dry", 50.0), ("iec_touch_wet", 25.0),
     ("ieee1695_stray", 10.0)],
)  # fmt: skip
def test_a_neutral_to_earth_cap_is_null_volts_or_a_preset(value: Any, volts: float | None) -> None:
    """Off by default; a number of volts or a named limit, kept as written through YAML and the
    resolved config, read in volts."""
    assert validate_config(MINIMAL).networks.voltage_limits.v_nev_max_v is None
    data = with_("networks.voltage_limits", {"v_nev_max_v": value})
    limits = validate_config(yaml.safe_load(yaml.safe_dump(data))).networks.voltage_limits
    assert limits.resolved_v_nev_max_v() == volts
    dumped = limits.model_dump(mode="json")
    assert dumped["v_nev_max_v"] == (value if isinstance(value, str | None) else volts)
    assert type(limits).model_validate(dumped) == limits


@pytest.mark.parametrize("value", [0, -1.0, math.nan, math.inf, True, "iec", [10]])
def test_a_neutral_to_earth_cap_is_positive_and_finite(value: Any) -> None:
    one_issue(
        with_("networks.voltage_limits", {"v_nev_max_v": value}),
        "networks.voltage_limits.v_nev_max_v",
        r"must be null, a number > 0 \(V\) or one of \['iec_touch_dry', 'iec_touch_wet', "
        r"'ieee1695_stray'\], got ",
    )


def test_a_spec_object_meets_the_same_bounds_as_its_config_form() -> None:
    """From the Python API a spec object is checked as YAML's number or mapping is."""
    with pytest.raises(ValidationError, match="every value must be > 0"):
        Variants(neutral_impedance_scale=Fixed(-5.0))
    with pytest.raises(ValidationError, match="every value must be > 0"):
        Variants(neutral_impedance_scale=Uniform(-1.0, 2.0))
    assert Variants(neutral_impedance_scale=Fixed(2.0)).neutral_impedance_scale == Fixed(2.0)
    with pytest.raises(ValidationError, match="finite"):  # an empty interval, not unbounded
        Variants(neutral_impedance_scale=Normal(1.0, 0.1, lower=math.inf))
    assert Variants()  # the defaults, spec objects themselves, pass


def test_validation_tolerance_respects_the_setpoint_check() -> None:
    one_issue(
        with_("settings.validation_tolerance", 1.0e-6),
        "settings.validation_tolerance",
        r"Input should be less than or equal to 0\.00000001, got 1e-06",
    )


def test_several_errors_are_reported_together() -> None:
    data = with_("settings.chunk_size", 0, with_("opf.time_limit_s", "no"))
    found = issues(data)
    assert [line.split(":")[0] for line in found] == ["opf.time_limit_s", "settings.chunk_size"]


# ------------------------------------------------------------------- value specs


def test_spec_errors_are_located() -> None:
    one_issue(
        with_("variants.line_length_scale", {"distribution": "uniform", "low": 1.1, "high": 0.9}),
        "variants.line_length_scale",
        "low must be below high, got 1.1 and 0.9",
    )
    one_issue(
        with_("pv.kwp", {"distribution": "uniform", "low": 0, "high": 6}),
        "pv.kwp",
        r"every value must be > 0.0, got 0.0",
    )


def test_spec_ceilings() -> None:
    one_issue(
        with_("pv.penetration", {"distribution": "uniform", "low": 0, "high": 1.5}),
        "pv.penetration",
        "every value must be <= 1, but draws reach 1.5",
    )
    # an unbounded normal reaches mean + 6 std: a ceiling needs an explicit max
    one_issue(
        with_("loads.power_factor", {"distribution": "normal", "mean": 0.95, "std": 0.01}),
        "loads.power_factor",
        "every value must be <= 1, but draws reach 1.01",
    )
    bounded = {"distribution": "normal", "mean": 0.95, "std": 0.01, "max": 1.0}
    assert validate_config(with_("loads.power_factor", bounded))


# ------------------------------------------------------------------- cross-field rules


def test_voltage_limits() -> None:
    one_issue(
        with_("networks.voltage_limits", {"vmin_pu": 1.05, "vmax_pu": 0.95}),
        "networks.voltage_limits",
        "vmin_pu must be below vmax_pu, got 1.05 and 0.95",
    )


def test_a_drawn_pv_reactive_power_has_no_power_factor() -> None:
    """`uniform` draws q itself: a power factor is a key of the other mode, an error."""
    one_issue(
        with_("pv.reactive", {"mode": "uniform", "power_factor": 0.95}),
        "pv.reactive.power_factor",
        "Extra inputs are not permitted",
    )
    config = validate_config(with_("pv.reactive", {"mode": "uniform"}))
    assert config.pv.reactive.mode == "uniform"
    assert config.pv.power_factor == Fixed(1.0)
    assert validate_config(config.model_dump(mode="json")) == config  # a stored config reloads


def test_a_choice_takes_its_default_variant_without_a_tag() -> None:
    config = validate_config(with_("pv.reactive", {"power_factor": 0.95}))
    assert config.pv.power_factor == Fixed(0.95)
    controls = validate_config(with_("scenarios.controls", {"tap_jitter_steps": 1}))
    assert controls.scenarios.controls.model_dump() == {
        "mode": "static_settle",
        "tap_jitter_steps": 1,
    }
    one_issue(  # the error's path is the config's: the variant's tag is not a key
        with_("loads", {"local_sigma": -1.0}),
        "loads.local_sigma",
        "Input should be greater than or equal to 0",
    )
    one_issue(
        with_("loads", {"provider": "metered"}),
        "loads",
        "Input tag 'metered' found using 'provider' does not match any of the expected tags",
    )


def test_synthetic_settings_need_the_synthetic_provider() -> None:
    data = with_("loads", {"provider": "network_loadshapes", "local_sigma": 0.1})
    one_issue(data, "loads.local_sigma", "Extra inputs are not permitted")


def test_as_is_controls_have_no_tap_jitter() -> None:
    data = with_("scenarios.controls", {"mode": "as_is", "tap_jitter_steps": 2})
    one_issue(data, "scenarios.controls.tap_jitter_steps", "Extra inputs are not permitted")


def test_optional_sections_are_on_when_given() -> None:
    config = validate_config(with_("dg", {}, with_("storage", {"share": 0.5})))
    assert config.dg is not None
    assert config.dg.capacity_scale == 1.0
    assert config.storage is not None
    assert config.storage.share == Fixed(0.5)
    one_issue(with_("storage", {}), "storage.share", "Field required")
    trip = validate_config(with_("pv.trip", {})).pv.trip
    assert trip is not None
    assert trip.ov_pu.support() == (1.10, 1.14)
    volt_watt = validate_config(with_("pv.volt_watt", {})).pv.volt_watt
    assert volt_watt is not None
    assert (volt_watt.v1_pu, volt_watt.v2_pu, volt_watt.p_min_pu) == (1.06, 1.10, 0.0)
    stored = config.model_dump(mode="json")
    assert stored["opf"] is None
    assert stored["pv"]["trip"] is None
    assert stored["pv"]["volt_watt"] is None
    assert GenerationConfig.model_validate(stored) == config


def test_the_pv_trip_and_opf_labels_exclude_each_other() -> None:
    one_issue(
        with_("opf", {}, with_("pv.trip", {})),
        "configuration",
        "pv.trip and opf cannot both be set",
    )


def test_the_pv_voltage_controls_and_opf_labels_exclude_each_other() -> None:
    one_issue(
        with_("opf", {}, with_("pv.reactive", {"mode": "volt_var"})),
        "configuration",
        "pv.reactive.mode volt_var and opf cannot both be set",
    )
    one_issue(
        with_("opf", {}, with_("pv.volt_watt", {})),
        "configuration",
        "pv.volt_watt and opf cannot both be set",
    )
    one_issue(
        with_("pv.reactive", {"mode": "volt_var", "v2_pu": 1.03}),
        "pv.reactive",
        "need v1_pu < v2_pu <= v3_pu < v4_pu",
    )


def test_the_power_flow_labels_have_no_switch() -> None:
    """They are always computed: `labels` is an unknown key."""
    one_issue(with_("labels.pf", True), "labels", "Extra inputs are not permitted")


def test_every_load_is_constant_power() -> None:
    """There is no load-model key: every load is constant power."""
    one_issue(
        with_("networks.load_model", "constant_power"),
        "networks.load_model",
        "Extra inputs are not permitted",
    )


def test_a_config_with_a_loadshape_provider_round_trips() -> None:
    """The manifest stores the provider's own keys only."""
    config = validate_config(with_("loads.provider", "network_loadshapes"))
    stored = config.model_dump(mode="json")
    assert stored["loads"] == {
        "provider": "network_loadshapes",
        "same_timestamp": True,
        "zip": None,
    }
    assert GenerationConfig.model_validate(stored) == config


def test_networks_must_have_distinct_seed_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from gridfm_datakit_distr.config import load

    monkeypatch.setattr(load, "network_key", lambda network_id: 7)  # force a collision
    one_issue(
        with_("networks.include", ["ieee13", "ieee34"]),
        "networks.include",
        "ieee13 and ieee34 share a seed key",
    )


def test_opf_labels_are_accepted() -> None:
    pytest.importorskip("casadi")
    config = validate_config(with_("opf", {}))
    assert config.opf is not None
    assert (config.opf.costs.preset, config.opf.time_limit_s) == ("economic", 300.0)


def test_opf_labels_need_the_opf_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "casadi" else real(name, *a)
    )
    one_issue(with_("opf", {}), "opf", "OPF labels need the 'opf'")


def test_the_cost_presets_are_economic_and_sampled() -> None:
    pytest.importorskip("casadi")
    sampled = validate_config(with_("opf.costs", {"preset": "sampled"}))
    assert sampled.opf is not None
    assert isinstance(sampled.opf.costs, SampledCosts)
    assert sampled.opf.costs.source_c1.sample(np.random.default_rng(0)) == 1.0
    found = issues(with_("opf.costs", {"preset": "shared"}))
    assert found[0].startswith("opf.costs: Input tag 'shared' found using 'preset'"), found
    one_issue(  # the economic preset has no coefficients
        with_("opf.costs", {"pv_c1": 0.5}), "opf.costs.pv_c1", "Extra inputs are not permitted"
    )


# ------------------------------------------------------------------- network selection


def test_patterns_must_match_catalog_networks() -> None:
    one_issue(
        with_("networks.include", ["ieee13", "ieee14"]),
        "networks.include[1]",
        "'ieee14' matches no catalog network",
    )


def test_representations() -> None:
    catalog = load_catalog()
    config = validate_config(with_("networks.include", ["ieee8500", "csiro_enwl/n01_f*@kron"]))
    selected = select_networks(config.networks, catalog)
    assert selected[0] == SelectedNetwork("csiro_enwl/n01_f1", "kron")
    assert selected[-1] == SelectedNetwork("ieee8500", None)
    assert [s.network_id for s in selected] == sorted(s.network_id for s in selected)
    one_issue(
        with_("networks.include", ["ieee13@kron"]),
        "networks.include[0]",
        "ieee13 has no representation 'kron'",
    )
    one_issue(  # the source's unloaded models are not representations
        with_("networks.include", ["ieee8500@unbalanced"]),
        "networks.include[0]",
        "ieee8500 has no representation 'unbalanced'",
    )
    one_issue(  # a trailing @ with an empty representation is malformed, not the default model
        with_("networks.include", ["ieee13@"]),
        "networks.include[0]",
        "'ieee13@': an empty representation after '@'",
    )


def test_a_representation_carries_its_own_neutral_expectation() -> None:
    """The catalog's expectation is the default master's: a Kron-reduced model expects kron."""
    from gridfm_datakit_distr.solve.executor import jobs_of

    include = ["csiro_enwl/n01_f1@kron", "csiro_enwl/n01_f2@four_wire", "csiro_enwl/n01_f3"]
    jobs = jobs_of(validate_config(with_("networks.include", include)), load_catalog())
    assert [(j.network.id, j.network.neutral) for j in jobs] == [
        ("csiro_enwl/n01_f1", "kron"),
        ("csiro_enwl/n01_f2", "explicit"),
        ("csiro_enwl/n01_f3", "explicit"),
    ]


def test_kron_selects_the_sources_kron_files_where_they_exist() -> None:
    catalog = load_catalog()
    data = with_(
        "networks", {"include": ["csiro_enwl/n01_f1", "ieee13"], "neutral_representation": "kron"}
    )
    selected = select_networks(validate_config(data).networks, catalog)
    assert selected == [
        SelectedNetwork("csiro_enwl/n01_f1", "kron"),
        SelectedNetwork("ieee13", None),
    ]


def test_a_suffix_overrides_a_pattern_and_two_suffixes_conflict() -> None:
    catalog = load_catalog()
    data = with_("networks.include", ["csiro_enwl/n01_f1*", "csiro_enwl/n01_f1@kron"])
    assert select_networks(validate_config(data).networks, catalog) == [
        SelectedNetwork("csiro_enwl/n01_f1", "kron")
    ]
    one_issue(
        with_("networks.include", ["csiro_enwl/n01_f1@kron", "csiro_enwl/n01_f1@four_wire"]),
        "networks.include[1]",
        "csiro_enwl/n01_f1 is already selected with representation 'kron'",
    )


# ------------------------------------------------------------------- YAML loading


def test_yaml_errors(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("dataset_name: a\ndataset_name: b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"line 2: duplicate key 'dataset_name'"):
        load_config(path)
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"configuration: expected a mapping, got list"):
        load_config(path)
    path.write_text("dataset_name: [a\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"YAML"):
        load_config(path)
    for unhashable in ("[1, 2]: x\n", "settings: {{a: 1}: x}\n"):
        path.write_text(unhashable, encoding="utf-8")
        with pytest.raises(ConfigError, match=r"(?s)invalid YAML: .*unhashable key"):
            load_config(path)
    with pytest.raises(ConfigError, match=r"no such file"):
        load_config(tmp_path / "missing.yaml")


def test_errors_name_the_file(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("dataset_name: a\n", encoding="utf-8")
    with pytest.raises(
        ConfigError, match=rf"^invalid configuration {re.escape(str(path))}:\n- networks: "
    ):
        load_config(path)


# ------------------------------------------------------------------- reference doc


def test_a_value_spec_from_python_keeps_a_strict_lower_bound() -> None:
    strict = Normal(1.0, 0.5, lower=0.2, strict=True)
    parsed = SpecRange(NON_NEGATIVE).parse(strict)
    assert parsed == strict
    assert SpecRange().parse(strict) == strict
    assert SpecRange(NON_NEGATIVE).parse(Normal(1.0, 0.5, lower=0.2)) == Normal(1.0, 0.5, 0.2)
    raised = SpecRange(Floor(0.5, strict=False)).parse(strict)  # the floor is the bound now
    assert raised == Normal(1.0, 0.5, lower=0.5)
    with pytest.raises(ValueError, match="every value must be <= 1"):
        SpecRange(NON_NEGATIVE, 1.0).parse(Normal(0.5, 0.1, lower=0.2, upper=2.0, strict=True))


def test_reference_doc_is_current() -> None:
    expected = reference_markdown()
    current = (REPO / "docs" / "manual" / "config.md").read_text(encoding="utf-8")
    assert current == expected, "regenerate: uv run python -m gridfm_datakit_distr.config.reference"


def test_every_field_is_documented() -> None:
    text = reference_markdown()
    assert "| `settings.seed` | integer ≥ 0 | required |" in text
    expected = "`{distribution: uniform, low: 0.0, high: 0.8}`"
    assert f"| `pv.penetration` | value spec, ≥ 0 and ≤ 1 | {expected} |" in text
    assert "### `loads` with `provider: network_loadshapes`" in text
    assert "| `opf.costs.pv_c1` |" in text
    assert "## `storage`" in text
    assert "Optional: off when null" in text
    assert "TODO" not in text


def test_load_config_refuses_a_directory(tmp_path: Path) -> None:
    """A directory — an empty path is one — is a config error, not an IsADirectoryError
    traceback."""
    for path in (tmp_path, Path("")):
        with pytest.raises(ConfigError, match="no such file"):
            load_config(path)


def test_inspect_refuses_an_empty_representation() -> None:
    """A trailing '@' with no representation is refused, not read as the default model."""
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    result = CliRunner().invoke(app, ["inspect", "ieee13@"])
    assert result.exit_code == 2
    assert "an empty representation after '@'" in result.output


def test_generate_refuses_an_override_that_breaks_the_schema(tmp_path: Path) -> None:
    """An override that breaks the Settings schema is refused as a config error, not applied
    unvalidated the way ``model_copy(update=...)`` would (typer's own range check keeps this
    from the command line; the call must not bypass it either)."""
    import typer

    from gridfm_datakit_distr.cli import generate

    config = tmp_path / "c.yaml"
    config.write_text(
        "dataset_name: d\nscenarios: {n_scenarios_per_variant: 1}\nsettings: {seed: 1}\n"
        "networks:\n  include: [ieee13]\n"
    )
    with pytest.raises(typer.Exit) as info:
        generate(config, processes=0, cache=tmp_path / "cache")
    assert info.value.exit_code == 2


def test_generate_notes_networks_without_an_explicit_neutral(tmp_path: Path) -> None:
    """``explicit`` (the default) loads each network's own model: a Kron-reduced one is said so."""
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    config = tmp_path / "c.yaml"
    config.write_text(
        "dataset_name: d\nscenarios: {n_scenarios_per_variant: 1}\nsettings: {seed: 1}\n"
        "networks:\n  include: [ieee13, edp/rural]\n"
    )
    result = CliRunner().invoke(app, ["generate", str(config), "--cache", str(tmp_path / "none")])
    assert "note: no explicit neutral in ieee13 (Kron-reduced source model)" in result.output
    assert "edp/rural" not in result.output.split("note:")[1].splitlines()[0]
    explicit = config.read_text() + "  neutral_representation: kron\n"
    config.write_text(explicit)
    result = CliRunner().invoke(app, ["generate", str(config), "--cache", str(tmp_path / "none")])
    assert "note:" not in result.output
