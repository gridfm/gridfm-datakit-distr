"""Tests for the discriminated temporal branch of the generation config (B13 A01).

``scenarios.mode`` selects ``"snapshot"`` (the existing independent scenarios, the default)
or ``"qsts"`` (chronological trajectories over the source profiles). Snapshot configs keep
their exact ``config_hash``: ``"mode": "snapshot"`` is omitted from the hashed dump. QSTS
derives the path count ``R = len(start_indices)`` and the total observations ``R * T``,
kept as ``n_scenarios_per_variant`` in the resolved config for existing consumers.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from gridfm_datakit_distr.config import ConfigError, validate_config
from gridfm_datakit_distr.config.schema import (
    GenerationConfig,
    QstsScenarios,
    SnapshotScenarios,
)
from gridfm_datakit_distr.io.manifest import config_hash

MINIMAL: dict[str, Any] = {
    "dataset_name": "t",
    "networks": {"include": ["ieee13"]},
    "scenarios": {"n_scenarios_per_variant": 10},
    "settings": {"seed": 1},
}

QSTS: dict[str, Any] = {
    "dataset_name": "t",
    "networks": {"include": ["ieee13"]},
    "loads": {"provider": "network_loadshapes", "same_timestamp": True},
    "scenarios": {
        "mode": "qsts",
        "source_voltage_pu": 1.0,
        "source_unbalance": 0.0,
        "trajectories": {
            "start_indices": [540, 560],
            "warmup_steps": 2,
            "steps": 8,
            "input_step_s": 60,
            "output_step_s": 60,
        },
        "controls": {"mode": "time", "step_s": 1, "adaptive": False},
    },
    "settings": {"seed": 1, "chunk_size": 3},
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
    return [f"{loc}: {message}" for loc, message in info.value.issues]


def one_issue(data: Any, path: str, pattern: str) -> None:
    import re

    found = issues(data)
    assert len(found) == 1, found
    assert re.match(f"^{re.escape(path)}: {pattern}", found[0]), found[0]


# ------------------------------------------------------------------ snapshot mode (default)


def test_omitted_mode_selects_snapshot() -> None:
    config = validate_config(MINIMAL)
    assert isinstance(config.scenarios, SnapshotScenarios)
    assert config.scenarios.mode == "snapshot"
    assert config.scenarios.n_scenarios_per_variant == 10


def test_explicit_snapshot_mode_matches_omitted() -> None:
    explicit = validate_config(with_("scenarios.mode", "snapshot"))
    omitted = validate_config(MINIMAL)
    assert isinstance(explicit.scenarios, SnapshotScenarios)
    assert explicit.scenarios == omitted.scenarios


def test_snapshot_config_hash_unchanged_by_mode_field() -> None:
    """The hashed dump omits ``"mode": "snapshot"``: existing snapshot runs stay resumable."""
    omitted = validate_config(MINIMAL)
    explicit = validate_config(with_("scenarios.mode", "snapshot"))
    dump_omitted = omitted.model_dump(mode="json")
    dump_explicit = explicit.model_dump(mode="json")
    assert "mode" not in dump_omitted["scenarios"]
    assert "mode" not in dump_explicit["scenarios"]
    assert config_hash(dump_omitted) == config_hash(dump_explicit)
    # the dump is exactly the pre-A01 shape: no new key in scenarios
    assert set(dump_omitted["scenarios"]) == {
        "n_scenarios_per_variant",
        "source_voltage_pu",
        "source_unbalance",
        "controls",
    }


def test_snapshot_defaults_preserved() -> None:
    config = validate_config(MINIMAL)
    s = config.scenarios
    assert isinstance(s, SnapshotScenarios)
    assert s.controls.mode == "static_settle"
    assert s.source_voltage_pu is not None
    assert s.source_unbalance is not None


# ------------------------------------------------------------------ QSTS mode: valid


def test_qsts_minimal_valid() -> None:
    config = validate_config(copy.deepcopy(QSTS))
    s = config.scenarios
    assert isinstance(s, QstsScenarios)
    assert s.mode == "qsts"
    assert s.trajectories.start_indices == [540, 560]
    assert s.trajectories.warmup_steps == 2
    assert s.trajectories.steps == 8
    assert s.trajectories.input_step_s == 60
    assert s.trajectories.output_step_s == 60
    assert s.controls.mode == "time"
    assert s.controls.step_s == 1
    assert s.controls.adaptive is False


def test_qsts_derived_n_scenarios() -> None:
    """R * T is the derived n_scenarios_per_variant in the resolved config."""
    config = validate_config(copy.deepcopy(QSTS))
    s = config.scenarios
    assert isinstance(s, QstsScenarios)
    assert s.n_scenarios_per_variant == 2 * 8  # R * T
    dump = config.model_dump(mode="json")
    assert dump["scenarios"]["n_scenarios_per_variant"] == 16
    assert dump["scenarios"]["mode"] == "qsts"


def test_qsts_python_construction() -> None:
    """The same config builds from Python objects, not only YAML."""
    from gridfm_datakit_distr.config.schema import (
        GenerationConfig,
        Networks,
        QstsTimeControls,
        QstsTrajectories,
        Settings,
    )

    config = GenerationConfig(
        dataset_name="t",
        networks=Networks(include=["ieee13"]),
        scenarios=QstsScenarios(
            trajectories=QstsTrajectories(
                start_indices=[0], warmup_steps=0, steps=4, input_step_s=60, output_step_s=60
            ),
            controls=QstsTimeControls(step_s=1),
            source_voltage_pu=1.0,
            source_unbalance=0.0,
        ),
        settings=Settings(seed=1),
    )
    assert config.scenarios.n_scenarios_per_variant == 4


def test_qsts_yaml_roundtrip(tmp_path: Path) -> None:
    """A QSTS config survives a YAML round-trip through the loader."""
    import yaml

    from gridfm_datakit_distr.config.load import load_config

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(QSTS))
    config = load_config(path)
    assert isinstance(config.scenarios, QstsScenarios)
    assert config.scenarios.n_scenarios_per_variant == 16


# ------------------------------------------------------------------ QSTS mode: rejections


def test_qsts_rejects_a_conflicting_n_scenarios() -> None:
    """A given ``n_scenarios_per_variant`` must be the derived ``R * T`` (16 here)."""
    for value in (17, 16.0, True):
        found = issues(with_("scenarios.n_scenarios_per_variant", value, copy.deepcopy(QSTS)))
        assert len(found) == 1, found
        assert "n_scenarios_per_variant" in found[0], found
        assert "R * T = 16" in found[0], found


def test_a_qsts_dump_validates_again() -> None:
    """The dump carries the derived ``R * T`` (a manifest stores it): validating it again
    accepts that value and gives the same config and hash."""
    config = validate_config(copy.deepcopy(QSTS))
    s = config.scenarios
    assert isinstance(s, QstsScenarios)
    assert QstsScenarios.model_validate(s.model_dump()) == s
    again = GenerationConfig.model_validate_json(config.model_dump_json())
    assert again == config
    stored = config.model_dump(mode="json")
    assert config_hash(again.model_dump(mode="json")) == config_hash(stored)
    assert validate_config(with_("scenarios.n_scenarios_per_variant", 16, copy.deepcopy(QSTS)))


def test_qsts_rejects_empty_start_indices() -> None:
    one_issue(
        with_("scenarios.trajectories.start_indices", [], copy.deepcopy(QSTS)),
        "scenarios.trajectories.start_indices",
        ".*",
    )


def test_qsts_rejects_negative_start_index() -> None:
    one_issue(
        with_("scenarios.trajectories.start_indices", [-1], copy.deepcopy(QSTS)),
        "scenarios.trajectories.start_indices",
        ".*",
    )


def test_qsts_rejects_negative_warmup() -> None:
    one_issue(
        with_("scenarios.trajectories.warmup_steps", -1, copy.deepcopy(QSTS)),
        "scenarios.trajectories.warmup_steps",
        ".*",
    )


def test_qsts_rejects_zero_steps() -> None:
    one_issue(
        with_("scenarios.trajectories.steps", 0, copy.deepcopy(QSTS)),
        "scenarios.trajectories.steps",
        ".*",
    )


def test_qsts_rejects_non_integral_cadence() -> None:
    """input_step_s must be a multiple of control step_s."""
    one_issue(
        with_("scenarios.controls.step_s", 7, copy.deepcopy(QSTS)),
        "scenarios",
        ".*cadence.*|.*multiple.*|.*integral.*",
    )


def test_qsts_rejects_output_step_not_a_multiple_of_input_step() -> None:
    """An output closes an integer number of input rows: output_step_s % input_step_s == 0."""
    for bad in (90, 30):
        one_issue(
            with_("scenarios.trajectories.output_step_s", bad, copy.deepcopy(QSTS)),
            "scenarios.trajectories",
            ".*not a multiple of input_step_s.*",
        )


def test_qsts_accepts_output_step_a_multiple_of_input_step() -> None:
    """Reporting every M input rows: output_step_s = M * input_step_s, M >= 1."""
    cfg = validate_config(with_("scenarios.trajectories.output_step_s", 180, copy.deepcopy(QSTS)))
    assert cfg.scenarios.plan(4).rows_per_output == 3


def test_qsts_rejects_tap_jitter() -> None:
    """Tap jitter is a snapshot control; QSTS rejects it."""
    data = copy.deepcopy(QSTS)
    data["scenarios"]["controls"] = {"mode": "static_settle", "tap_jitter_steps": 1}
    found = issues(data)
    assert any("controls" in line for line in found), found


def test_qsts_rejects_same_timestamp_false() -> None:
    one_issue(
        with_("loads.same_timestamp", False, copy.deepcopy(QSTS)),
        "configuration",
        ".*same_timestamp.*",
    )


LOCAL_CONTROLS = [
    {"trip": {}},
    {"reactive": {"mode": "volt_var"}},
    {"volt_watt": {}},
    {"trip": {}, "reactive": {"mode": "volt_var"}, "volt_watt": {}},
]


@pytest.mark.parametrize("pv", LOCAL_CONTROLS, ids=["trip", "volt_var", "volt_watt", "all"])
def test_qsts_accepts_local_inverter_controls_on_fixed_ticks(pv: dict[str, Any]) -> None:
    """Trip, volt-var and volt-watt run on fixed ticks with the default inverter timing."""
    data = copy.deepcopy(QSTS)
    data["pv"] = copy.deepcopy(pv)
    scenarios = validate_config(data).scenarios
    assert isinstance(scenarios, QstsScenarios)
    assert scenarios.inverter.ov_delay_s == 2.0


@pytest.mark.parametrize("pv", LOCAL_CONTROLS, ids=["trip", "volt_var", "volt_watt", "all"])
def test_qsts_refuses_the_adaptive_clock_with_local_inverter_controls(pv: dict[str, Any]) -> None:
    """Inverter timers and curves do not pass through the control queue: fixed ticks only."""
    data = with_("scenarios.controls.adaptive", True, copy.deepcopy(QSTS))
    data["pv"] = copy.deepcopy(pv)
    found = issues(data)
    assert any("adaptive" in line and "fixed ticks" in line for line in found), found


@pytest.mark.parametrize("pv", LOCAL_CONTROLS[:3], ids=["trip", "volt_var", "volt_watt"])
def test_local_inverter_controls_and_opf_still_exclude_each_other(pv: dict[str, Any]) -> None:
    """The OPF would move the voltages a local control acted on, on QSTS paths too."""
    data = copy.deepcopy(QSTS)
    data["pv"] = copy.deepcopy(pv)
    data["opf"] = {}
    found = issues(data)
    assert any("and opf cannot both be set" in line for line in found), found


def test_the_return_band_lies_strictly_inside_the_trip_thresholds() -> None:
    """Hysteresis: a unit cannot return at a voltage that trips it again."""
    data = copy.deepcopy(QSTS)
    data["pv"] = {"trip": {"ov_pu": 1.10, "uv_pu": 0.88}}
    data["scenarios"]["inverter"] = {"reconnect_v_max_pu": 1.10}
    found = issues(data)
    assert any("strictly inside" in line for line in found), found
    data["scenarios"]["inverter"] = {"reconnect_v_min_pu": 0.85}
    found = issues(data)
    assert any("strictly inside" in line for line in found), found
    data["scenarios"]["inverter"] = {"reconnect_v_min_pu": 0.90, "reconnect_v_max_pu": 1.08}
    assert validate_config(data).scenarios.inverter.reconnect_v_max_pu == 1.08  # type: ignore[union-attr]


def test_snapshot_pv_dump_is_unchanged_by_the_inverter_timing() -> None:
    """The QSTS inverter timing lives under scenarios.inverter: a snapshot config's pv section
    and its hash keep their pre-Q3 keys."""
    dump = validate_config(with_("pv.trip", {})).model_dump(mode="json")
    assert set(dump["pv"]["trip"]) == {"ov_pu", "uv_pu"}
    assert "inverter" not in dump["scenarios"]


def test_qsts_accepts_the_opt_in_adaptive_clock() -> None:
    """The event-driven clock is opt-in (default off); which devices it accepts is checked on the
    compiled circuit, not here. A non-integral cadence is refused with either clock."""
    data = with_("scenarios.controls.adaptive", True, copy.deepcopy(QSTS))
    scenarios = validate_config(data).scenarios
    assert isinstance(scenarios, QstsScenarios)
    assert scenarios.controls.adaptive is True
    data["scenarios"]["controls"]["step_s"] = 7
    assert any("non-integral cadence" in line for line in issues(data))


def test_qsts_rejects_static_settle_controls() -> None:
    data = copy.deepcopy(QSTS)
    data["scenarios"]["controls"] = {"mode": "static_settle"}
    found = issues(data)
    assert any("controls" in line for line in found), found


def test_qsts_rejects_rt_overflow() -> None:
    """R * T must fit the 31-bit scenario field."""
    data = copy.deepcopy(QSTS)
    data["scenarios"]["trajectories"]["start_indices"] = [0] * 100_000
    data["scenarios"]["trajectories"]["steps"] = 100_000
    found = issues(data)
    assert any("31" in line or "scenario" in line.lower() for line in found), found


def test_qsts_hash_differs_from_snapshot() -> None:
    qsts = validate_config(copy.deepcopy(QSTS))
    snapshot = validate_config(MINIMAL)
    assert config_hash(qsts.model_dump(mode="json")) != config_hash(
        snapshot.model_dump(mode="json")
    )


# ------------------------------------------------------------------ drivers (B13 D02)


def test_qsts_refuses_dg() -> None:
    """DG set-points have no chronology yet: refused before any work."""
    data = copy.deepcopy(QSTS)
    data["dg"] = {}
    found = issues(data)
    assert any("dg is not supported with scenarios.mode qsts" in f for f in found), found


# ------------------------------------------------------------------ storage (B13 F01, F03)

ENERGY: dict[str, Any] = {"energy_kwh_per_kw": 5.0, "eta_charge": 0.9, "eta_discharge": 0.95,
                          "initial_soc": 0.5}  # fmt: skip


def with_storage(**energy: Any) -> dict[str, Any]:
    data = copy.deepcopy(QSTS)
    data["storage"] = {"share": 0.5}
    data["scenarios"]["storage"] = {**ENERGY, **energy}
    return data


def test_qsts_storage_needs_its_energy_and_the_reverse() -> None:
    """Placed storage needs ``scenarios.storage`` (capacity, efficiencies, initial energy) and
    ``scenarios.storage`` needs placed storage; both together validate."""
    data = copy.deepcopy(QSTS)
    data["storage"] = {"share": 0.5}
    assert any("needs scenarios.storage" in f for f in issues(data))
    data = with_storage()
    del data["storage"]
    assert any("needs scenarios.storage" in f for f in issues(data))
    config = validate_config(with_storage())
    assert isinstance(config.scenarios, QstsScenarios)
    assert config.scenarios.storage is not None
    assert config.scenarios.storage.policy == "idle"


@pytest.mark.parametrize("missing", ["energy_kwh_per_kw", "eta_charge", "eta_discharge",
                                     "initial_soc"])  # fmt: skip
def test_qsts_storage_has_no_default_energy_efficiency_or_initial_state(missing: str) -> None:
    data = with_storage()
    del data["scenarios"]["storage"][missing]
    assert any(missing in f for f in issues(data))


def test_qsts_storage_refuses_the_event_driven_clock() -> None:
    data = with_storage()
    data["scenarios"]["controls"]["adaptive"] = True
    assert any("adaptive cannot be used with storage" in f for f in issues(data))


def test_qsts_storage_initial_state_and_schedule_fit_the_paths() -> None:
    """One initial state per path when listed; a schedule of exactly ``W + T*M`` input rows
    (2 + 8 here)."""
    assert any("1 values for 2 paths" in f for f in issues(with_storage(initial_soc=[0.5])))
    validate_config(with_storage(initial_soc=[0.5, 0.1]))
    short = with_storage(policy="scripted", schedule=[0.0] * 9)
    assert any("9 values for the 10 input rows" in f for f in issues(short))
    validate_config(with_storage(policy="scripted", schedule=[0.0] * 10, strict=True))


def test_qsts_storage_leaves_snapshot_hashes_alone() -> None:
    """The energy block is QSTS only: a snapshot config with storage hashes as before (its dump
    has no new key)."""
    config = validate_config(with_("storage", {"share": 0.5}))
    dump = config.model_dump(mode="json")
    assert "storage" not in dump["scenarios"]
    assert set(dump["storage"]) == {"share", "kw", "setpoint", "reactive_control",
                                    "inverter_kva_per_kw", "reactive_fraction"}  # fmt: skip


def test_qsts_wind_needs_its_capacity_factor_process() -> None:
    data = copy.deepcopy(QSTS)
    data["wind"] = {}
    found = issues(data)
    assert any("wind_capacity_factor" in f for f in found), found
    data["scenarios"]["wind_capacity_factor"] = {"mean": 0.3}
    validate_config(data)


def test_qsts_processes_accept_numbers_and_mappings() -> None:
    """A number is a constant process; a mapping a varying one; snapshot specs are refused."""
    config = validate_config(copy.deepcopy(QSTS))
    assert isinstance(config.scenarios, QstsScenarios)
    assert (config.scenarios.source_voltage_pu.mean, config.scenarios.source_voltage_pu.sigma) == (
        1.0, 0.0)  # fmt: skip
    assert not config.scenarios.source_unbalance.enabled
    data = with_("scenarios.source_voltage_pu",
                 {"mean": 1.0, "sigma": 0.01, "tau_s": 900, "lower": 0.95, "upper": 1.05},
                 copy.deepcopy(QSTS))  # fmt: skip
    data["scenarios"]["cloudiness"] = {"mean": 0.3, "sigma": 0.2, "tau_s": 1800,
                                       "residual_sigma": 0.05}  # fmt: skip
    config = validate_config(data)
    assert config.scenarios.cloudiness.residual_tau == 1800  # type: ignore[union-attr]
    found = issues(with_("scenarios.source_voltage_pu", "uniform(0.98, 1.05)",
                         copy.deepcopy(QSTS)))  # fmt: skip
    assert found
