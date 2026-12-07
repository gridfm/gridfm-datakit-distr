"""Tests for the generation config: models, loader, rules, reference doc.

Error messages are matched as ``<dotted.path>: <reason>`` lines, as gridfm-datakit's config tests
do.
"""

from __future__ import annotations

import copy
import importlib.util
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
    stored_config,
    validate_config,
)
from gridfm_datakit_distr.config.reference import reference_markdown
from gridfm_datakit_distr.config.schema import Admittance, SpecRange, Variants
from gridfm_datakit_distr.config.value_spec import NON_NEGATIVE, Fixed, Floor, Normal, Uniform
from gridfm_datakit_distr.networks.catalog import load_catalog

REPO = Path(__file__).resolve().parents[1]
CONFIGS = sorted((REPO / "scripts" / "config").glob("*.yaml"))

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
    assert config.normalisation.s_base_va == "auto"
    # defaults perturb the variants (four per network)
    assert config.variants.n_variants == 4
    assert config.variants.admittance.line_length_scale == Uniform(0.9, 1.1)
    assert config.variants.admittance.grounding_resistance_ohm is None
    assert config.variants.phase_reallocation.enabled
    assert config.der.pv.penetration == Uniform(0.0, 0.8)
    assert config.scenarios.profiles.synthetic.global_scale == Uniform(0.1, 1.2)
    assert config.scenarios.source_voltage_pu == Uniform(0.98, 1.05)
    assert config.scenarios.source_unbalance == Fixed(0.0)  # balanced
    assert config.settings.num_processes is None  # all cores
    assert config.settings.validation_tolerance == 1e-10


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_example_configs_validate(path: Path) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw.get("labels", {}).get("opf", {}).get("enabled"):
        pytest.importorskip("casadi")  # refused without the `opf` extra, by design
    config = load_config(path)
    assert config.dataset_name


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
    assert dumped["variants"]["admittance"]["line_length_scale"] == {
        "distribution": "uniform",
        "low": 0.9,
        "high": 1.1,
    }


def test_the_pv_size_default_covers_uk_installed_sizes() -> None:
    assert validate_config(MINIMAL).der.pv.kwp == Uniform(0.5, 10.0)


def test_specs_take_numbers_and_distributions() -> None:
    config = validate_config(with_("der.pv.kwp", 4))
    assert config.der.pv.kwp == Fixed(4.0)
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
        with_("variants.admittance.line_lenght_scale", 1.0),
        "variants.admittance.line_lenght_scale",
        "Extra inputs are not permitted",
    )
    one_issue(with_("sedd", 1), "sedd", "Extra inputs are not permitted")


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
    one_issue(with_("views.kron", 1), "views.kron", "Input should be a valid boolean")


@pytest.mark.parametrize(
    ("text", "hint"),
    [("1e-10", "1.0e-10"), ("1.0e10", "1.0e+10"), ("2E3", "2.0E+3"), ("-5e+2", "-5.0e+2")],
)
def test_yaml_text_numbers_get_a_hint(text: str, hint: str) -> None:
    # PyYAML (YAML 1.1) reads an exponent as text without a decimal point and a sign
    assert isinstance(yaml.safe_load(f"x: {text}")["x"], str)
    assert isinstance(yaml.safe_load(f"x: {hint}")["x"], float)
    one_issue(
        with_("settings.validation_tolerance", text),
        "settings.validation_tolerance",
        rf"Input should be a valid number, got '{re.escape(text)}' "
        rf"\(YAML reads it as text: write {re.escape(hint)}\)",
    )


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
        with_("normalisation.loads.vminpu", 1.0),
        "normalisation.loads.vminpu",
        "Input should be less than 1",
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
    assert validate_config(with_("normalisation.s_base_va", 1e6)).normalisation.s_base_va == 1e6
    one_issue(
        with_("normalisation.s_base_va", -5),
        "normalisation.s_base_va",
        r"must be 'auto' or a number > 0 \(VA\), got -5",
    )


def test_a_spec_object_meets_the_same_bounds_as_its_config_form() -> None:
    """From the Python API a spec object is checked as YAML's number or mapping is."""
    with pytest.raises(ValidationError, match="every value must be > 0"):
        Admittance(neutral_impedance_scale=Fixed(-5.0))
    with pytest.raises(ValidationError, match="every value must be > 0"):
        Admittance(neutral_impedance_scale=Uniform(-1.0, 2.0))
    assert Admittance(neutral_impedance_scale=Fixed(2.0)).neutral_impedance_scale == Fixed(2.0)
    with pytest.raises(ValidationError, match="finite"):  # an empty interval, not unbounded
        Admittance(neutral_impedance_scale=Normal(1.0, 0.1, lower=math.inf))
    assert Variants()  # the defaults, spec objects themselves, pass


def test_validation_tolerance_respects_the_setpoint_check() -> None:
    one_issue(
        with_("settings.validation_tolerance", 1.0e-6),
        "settings.validation_tolerance",
        r"Input should be less than or equal to 0\.00000001, got 1e-06",
    )


def test_several_errors_are_reported_together() -> None:
    data = with_("settings.chunk_size", 0, with_("views.kron", "no"))
    found = issues(data)
    assert [line.split(":")[0] for line in found] == ["views.kron", "settings.chunk_size"]


# ------------------------------------------------------------------- value specs


def test_spec_errors_are_located() -> None:
    one_issue(
        with_(
            "variants.admittance.line_length_scale",
            {"distribution": "uniform", "low": 1.1, "high": 0.9},
        ),
        "variants.admittance.line_length_scale",
        "low must be below high, got 1.1 and 0.9",
    )
    one_issue(
        with_("der.pv.kwp", {"distribution": "uniform", "low": 0, "high": 6}),
        "der.pv.kwp",
        r"every value must be > 0.0, got 0.0",
    )


def test_spec_ceilings() -> None:
    one_issue(
        with_("der.pv.penetration", {"distribution": "uniform", "low": 0, "high": 1.5}),
        "der.pv.penetration",
        "every value must be <= 1, but draws reach 1.5",
    )
    # an unbounded normal reaches mean + 6 std: a ceiling needs an explicit max
    one_issue(
        with_(
            "scenarios.profiles.synthetic.power_factor",
            {"distribution": "normal", "mean": 0.95, "std": 0.01},
        ),
        "scenarios.profiles.synthetic.power_factor",
        "every value must be <= 1, but draws reach 1.01",
    )
    bounded = {"distribution": "normal", "mean": 0.95, "std": 0.01, "max": 1.0}
    assert validate_config(with_("scenarios.profiles.synthetic.power_factor", bounded))


# ------------------------------------------------------------------- cross-field rules


def test_voltage_limits() -> None:
    one_issue(
        with_("networks.voltage_limits", {"vmin_pu": 1.05, "vmax_pu": 0.95}),
        "networks.voltage_limits",
        "vmin_pu must be below vmax_pu, got 1.05 and 0.95",
    )


def test_a_drawn_pv_reactive_power_needs_unit_power_factor() -> None:
    one_issue(
        with_("der.pv", {"reactive_mode": "uniform", "power_factor": 0.95}),
        "der.pv",
        "reactive_mode 'uniform' draws q itself: power_factor must be 1",
    )
    config = validate_config(with_("der.pv", {"reactive_mode": "uniform"}))
    assert config.der.pv.reactive_mode == "uniform"
    assert validate_config(config.model_dump(mode="json")) == config  # a stored config reloads


def test_synthetic_settings_need_the_synthetic_provider() -> None:
    data = with_(
        "scenarios.profiles", {"provider": "network_loadshapes", "synthetic": {"local_sigma": 0.1}}
    )
    one_issue(data, "scenarios.profiles", "synthetic is used only with provider 'synthetic'")


def test_the_power_flow_labels_have_no_switch() -> None:
    """They are always computed: `labels.pf` is an unknown key."""
    one_issue(with_("labels.pf", True), "labels.pf", "Extra inputs are not permitted")


def test_every_load_is_constant_power() -> None:
    """There is no load-model key: every load is constant power."""
    one_issue(
        with_("normalisation.loads.model", "constant_power"),
        "normalisation.loads.model",
        "Extra inputs are not permitted",
    )


def test_a_stored_config_drops_the_keys_removed_since() -> None:
    """A dataset's manifest written before a key was removed is still read."""
    old = validate_config(MINIMAL).model_dump(mode="json")
    old["labels"]["pf"] = True
    old["labels"]["element_currents"] = False
    old["settings"]["float_precision"] = "full"
    old["normalisation"]["loads"]["model"] = "as_is"
    assert stored_config(old) == validate_config(MINIMAL)
    old["normalisation"]["loads"]["model"] = "constant_power"
    old["networks"]["voltage_limits"]["preset"] = "uk_esqcr"
    old["networks"]["neutral_representation"] = "as_is"
    # the reserved, never-built features and the OPF stub of the v0.1.0 and v0.2.0 samples
    old["variants"]["reconfiguration"] = {"enabled": False}
    old["baselines"] = {"lindist_pf": False, "lindist_opf": False}
    old["measurements"] = {"enabled": False}
    old["labels"]["opf"].update(objectives=["min_import"], formulation="auto", max_cpu_time_s=60.0)
    assert stored_config(old) == validate_config(MINIMAL)


def test_a_stored_config_with_a_loadshape_provider_is_rebuilt() -> None:
    """The manifest stores every key, the default `synthetic` section included."""
    config = validate_config(with_("scenarios.profiles.provider", "network_loadshapes"))
    stored = config.model_dump(mode="json")
    assert "synthetic" in stored["scenarios"]["profiles"]
    assert stored_config(stored) == config
    stored["scenarios"]["profiles"]["provider"] = "edp_smart_meter"  # its removed alias
    assert stored_config(stored) == config


def test_a_stored_config_reads_after_an_unused_sections_defaults_change() -> None:
    """A manifest stores the unused sections with the defaults of its version: a change of
    those defaults since must not make it unreadable."""
    data = with_("scenarios.profiles.provider", "network_loadshapes")
    london = {"lat": 53.48, "lon": -2.24, "timezone": "Europe/London"}
    data["scenarios"]["pv_profile"] = {"provider": "pvgis", "pvgis": {"locations": {"*": london}}}
    config = validate_config(data)
    stored = config.model_dump(mode="json")
    first = next(iter(stored["scenarios"]["profiles"]["synthetic"]))
    stored["scenarios"]["profiles"]["synthetic"][first] = "an earlier default"
    stored["scenarios"]["pv_profile"]["cloudiness"] = {"kind": "fixed", "value": 0.5}
    assert stored_config(stored) == config
    clear = validate_config(MINIMAL).model_dump(mode="json")
    first = next(k for k in clear["scenarios"]["pv_profile"]["pvgis"] if k != "orientation")
    clear["scenarios"]["pv_profile"]["pvgis"][first] = "an earlier default"
    assert stored_config(clear) == validate_config(MINIMAL)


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
    config = validate_config(with_("labels.opf.enabled", True))
    assert (config.labels.opf.costs, config.labels.opf.time_limit_s) == ("economic", 300.0)


def test_opf_labels_need_the_opf_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "casadi" else real(name, *a)
    )
    one_issue(with_("labels.opf.enabled", True), "labels.opf.enabled", "OPF labels need the 'opf'")


def test_the_cost_presets_are_economic_and_sampled() -> None:
    pytest.importorskip("casadi")
    sampled = validate_config(with_("labels.opf", {"enabled": True, "costs": "sampled"}))
    assert sampled.labels.opf.sampled.source_c1.sample(np.random.default_rng(0)) == 1.0
    found = issues(with_("labels.opf", {"enabled": True, "costs": "shared"}))
    assert found[0].startswith("labels.opf.costs: Input should be 'economic' or 'sampled'"), found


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
    assert f"| `der.pv.penetration` | value spec, ≥ 0 and ≤ 1 | {expected} |" in text
    assert "TODO" not in text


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
