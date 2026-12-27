"""Tests for the variant generator."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import Variants
from gridfm_datakit_distr.config.value_spec import Fixed, LogUniform, Uniform
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.model.seeds import network_key, variant_rng, variant_seed
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, prepare_network
from gridfm_datakit_distr.solve.tables import variant_tables
from gridfm_datakit_distr.variants import generate
from gridfm_datakit_distr.variants.generate import (
    EDIT_TOL,
    VariantError,
    generate_variant,
    readback_mismatches,
)
from gridfm_datakit_distr.variants.perturbation import (
    Perturbation,
    VariantSpec,
    check_edits,
    edit_script,
    sample_perturbation,
)
from gridfm_datakit_distr.variants.targets import NeutralTarget, VariantTargets, collect_targets
from tests.circuits import FOUR_WIRE, VARIANT_FEEDER, write_circuit
from tests.test_seeds import VARIANT_STREAMS, _tag

SEED = 7
PERTURBING: dict[str, Any] = {
    "n_variants": 3,
    "line_length_scale": {"distribution": "uniform", "low": 0.9, "high": 1.1},
    "neutral_impedance_scale": {"distribution": "uniform", "low": 0.5, "high": 2.0},
    "grounding_resistance_ohm": {"distribution": "choice", "values": [1.0, 5.0, 20.0]},
    "phase_reallocation_fraction": 0.5,
}


def variants(**changes: Any) -> Variants:
    return Variants.model_validate({**PERTURBING, **changes})


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> tuple[Network, Path, PreparedNetwork]:
    root = tmp_path_factory.mktemp("variants")
    write_circuit(root / "src", VARIANT_FEEDER)
    network = Network(id="t/var", source="src", master="master.dss")
    return network, root, prepare_network(network, root=root)


@pytest.fixture(scope="module")
def targets(base: tuple[Network, Path, PreparedNetwork]) -> VariantTargets:
    return collect_targets(base[2])


# ------------------------------------------------------------------- targets


UNPERTURBED = Variants.model_validate(
    {
        "n_variants": 1,
        "line_length_scale": 1.0,
        "phase_reallocation_fraction": 0.0,
    }
)
"""Variants as the defaults were before they perturbed: the source network."""


def test_targets(targets: VariantTargets) -> None:
    lines = {t.element: t.neutral for t in targets.lines}
    assert lines == {
        "Line.a": (3,),
        "Line.b": (3,),
        "Line.lat": (1,),
    }  # the switch keeps its impedance
    assert {t.key for t in targets.groundings} == {"Reactor.grounding", "Transformer.t/w2"}
    loads = {t.element: (t.bus, t.phase, t.rest, t.candidates) for t in targets.loads}
    assert loads == {
        "Load.h1": ("b1", "1", ("4",), ("2", "3")),
        "Load.h2": ("b1", "2", ("4",), ("1", "3")),
        "Load.h3": ("b2", "3", ("4",), ("1", "2")),
        "Load.h4": ("b3", "1", ("4",), ("2", "3")),
    }  # h5 has a single phase at its bus, pp is phase to phase
    # b2.4 has its reactor, lv.4 the winding's Rneut: already earthed
    assert [t.node for t in targets.neutrals] == ["b1.4", "b3.4", "b4.4"]
    assert targets.neutrals[0].element == "Reactor.pme_b1_4"


def test_a_reactor_bonding_the_neutral_to_the_source_is_not_an_electrode(tmp_path: Path) -> None:
    # FOUR_WIRE grounds src.4 through a reactor and its Vsource has its star on node 0: the
    # reactor carries the whole neutral return current (CSIRO's pattern)
    write_circuit(tmp_path / "src", FOUR_WIRE)
    network = Network(id="t/four", source="src", master="master.dss")
    targets = collect_targets(prepare_network(network, root=tmp_path))
    assert targets.groundings == ()
    assert [t.element for t in targets.loads] == ["Load.house"]
    assert [t.node for t in targets.neutrals] == ["b1.4"]  # src.4: the bond


def test_an_electrode_name_taken_by_the_network_raises(tmp_path: Path) -> None:
    taken = "New Reactor.pme_b1_4 phases=1 bus1=b1.1 bus2=b1.2 R=1000 X=0\n"  # not to b1.4
    master = FOUR_WIRE["master.dss"].replace("Set VoltageBases", taken + "Set VoltageBases")
    write_circuit(tmp_path / "src", {"master.dss": master})
    network = Network(id="t/four", source="src", master="master.dss")
    with pytest.raises(ValueError, match="already in the network"):
        collect_targets(prepare_network(network, root=tmp_path))


def test_a_line_neutral_counts_at_either_end_and_an_open_line_is_no_target(
    tmp_path: Path,
) -> None:
    """A line whose neutral is node 0 at bus1 and a node at bus2 has a neutral to scale; an
    enabled but open line has no series impedance to scale (its terminals are uncoupled)."""
    extra = (
        "New Line.g0 bus1=b1.1.2.3.0 bus2=b9.1.2.3.4 phases=4 linecode=lc4 length=0.05 units=km\n"
        "New Line.sw bus1=b1.1.2.3.4 bus2=b8.1.2.3.4 phases=4 switch=yes\nOpen Line.sw 1\n"
    )
    master = FOUR_WIRE["master.dss"].replace("Set VoltageBases", extra + "Set VoltageBases")
    write_circuit(tmp_path / "src", {"master.dss": master})
    network = Network(id="t/four", source="src", master="master.dss")
    lines = {t.element: t for t in collect_targets(prepare_network(network, root=tmp_path)).lines}
    assert lines["Line.g0"].neutral == (3,)
    assert "Line.sw" not in lines


# ------------------------------------------------------------------- sampling


def test_sampling_is_positional(targets: VariantTargets) -> None:
    config = variants()
    p = sample_perturbation(VariantSpec(config), targets, SEED, 0, 0)
    assert p == sample_perturbation(VariantSpec(config), targets, SEED, 0, 0)
    assert p != sample_perturbation(VariantSpec(config), targets, SEED, 0, 1)
    assert p != sample_perturbation(VariantSpec(config), targets, SEED, 0, 0, attempt=1)
    assert set(p.line_length) == {"Line.a", "Line.b", "Line.lat"}
    assert all(0.9 <= v < 1.1 for v in p.line_length.values())
    assert set(p.neutral_impedance) == {"Line.a", "Line.b", "Line.lat"}
    assert set(p.grounding_ohm) == {"Reactor.grounding", "Transformer.t/w2"}
    assert set(p.grounding_ohm.values()) <= {1.0, 5.0, 20.0}
    assert len(p.phases) == 2  # round(0.5 x 4 eligible loads)
    by_name = {t.element: t for t in targets.loads}
    for load, (old, new) in p.phases.items():
        t = by_name[load]
        assert old == f"{t.bus}.{t.phase}.4"
        bus, phase, neutral = new.split(".")
        assert (bus, neutral) == (t.bus, "4")
        assert phase in t.candidates


def test_quantities_draw_from_their_own_streams(targets: VariantTargets) -> None:
    on = sample_perturbation(VariantSpec(variants()), targets, SEED, 0, 0)
    off = sample_perturbation(
        VariantSpec(variants(phase_reallocation_fraction=0.0)), targets, SEED, 0, 0
    )
    assert off.phases == {}
    assert (off.line_length, off.neutral_impedance) == (on.line_length, on.neutral_impedance)


def test_the_load_level_is_drawn_once_per_variant_from_its_own_stream(
    targets: VariantTargets,
) -> None:
    spec = LogUniform(1 / 2.64, 2.64)
    config = variants()
    without = sample_perturbation(VariantSpec(config), targets, SEED, 0, 0)
    p = sample_perturbation(VariantSpec(config, load_level=spec), targets, SEED, 0, 0)
    assert without.variant_scale == 1.0
    assert "variant_scale" not in json.loads(without.to_json())
    assert dataclasses.replace(p, variant_scale=1.0) == without  # the other draws unchanged
    assert json.loads(p.to_json())["variant_scale"] == p.variant_scale
    assert (
        sample_perturbation(VariantSpec(config, load_level=Fixed(1.0)), targets, SEED, 0, 0)
        == without
    )
    levels = [
        sample_perturbation(VariantSpec(config, load_level=spec), targets, SEED, 0, k).variant_scale
        for k in range(200)
    ]
    assert len(set(levels)) == len(levels)
    assert levels[0] == p.variant_scale  # the same seed, network and variant draw the same L
    assert min(levels) >= 1 / 2.64
    assert max(levels) <= 2.64
    again = sample_perturbation(
        VariantSpec(config, load_level=spec), targets, SEED, 0, 0, attempt=1
    )
    assert again.variant_scale != p.variant_scale  # a resampled attempt draws afresh


def test_an_unperturbed_config_changes_nothing(base: tuple[Network, Path, PreparedNetwork]) -> None:
    network, root, prepared = base
    targets = collect_targets(prepared)
    p = sample_perturbation(VariantSpec(UNPERTURBED), targets, SEED, 0, 0)
    assert edit_script(p, targets) == []
    result = generate_variant(network, targets, VariantSpec(UNPERTURBED), SEED, 0, root=root)
    assert result.status == "ok"
    assert result.model is not None
    assert json.loads(result.record()["perturbation"]) == {"attempt": 0}
    for e, b in zip(result.model.elements, prepared.model.elements, strict=True):
        assert e.name == b.name
        if b.yprim is not None:
            assert e.yprim is not None
            assert np.array_equal(e.yprim, b.yprim)


# ------------------------------------------------------------------- realisation


def test_the_script_realises_the_perturbation(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    network, root, _ = base
    result = generate_variant(network, targets, VariantSpec(variants()), SEED, 0, root=root)
    assert result.status == "ok", result.failures
    p, model = result.perturbation, result.model
    assert p is not None
    assert model is not None
    matrix_edits = [c for c in result.script if "rmatrix=" in c]
    assert len(matrix_edits) == 3
    assert all(" cmatrix=" in c and " units=m length=" in c for c in matrix_edits)
    names = {e.name: e for e in model.elements}
    for load, (_, new) in p.phases.items():
        bus, phase, neutral = new.split(".")
        nodes = [
            model.nodes[k].opendss_node if k != GROUND else "0" for k in names[load].terminals[0]
        ]
        assert nodes == [f"{bus}.{phase}", f"{bus}.{neutral}"]


def test_the_edit_check_catches_the_units_trap(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    network, root, _ = base
    p = sample_perturbation(VariantSpec(variants()), targets, SEED, 0, 0)
    good = edit_script(p, targets)
    # the trap: matrices without cmatrix and units reset the line to "none" units
    trap = [c.split(" cmatrix=")[0] for c in good]
    for script, ok in ((good, True), (trap, False)):
        prepared = prepare_network(network, root=root, variant_id="t/var/v0000", edits=script)
        deviation = check_edits(p, targets, prepared.model)
        assert (deviation <= 1e-12) is ok, deviation


# ------------------------------------------------------------------- checks and records


def test_records(base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets) -> None:
    network, root, _ = base
    result = generate_variant(
        network, targets, VariantSpec(variants()), SEED, 5, root=root, keep_prepared=True
    )
    assert result.model is not None
    assert result.prepared is not None
    row = result.record()
    assert row["variant_id"] == "t/var/v0005"
    assert row["network_id"] == "t/var"
    assert row["variant_idx"] == 5
    assert row["seed"] == variant_seed(SEED, network_key("t/var"), 5)
    assert (
        row["perturbation_script_sha1"]
        == hashlib.sha1("\n".join(result.script).encode("utf-8")).hexdigest()
    )
    assert row["n_nodes"] == len(result.model.nodes)
    assert row["n_elements"] == len(result.model.elements)
    sampled = json.loads(row["perturbation"])
    assert sampled["attempt"] == 0
    assert set(sampled) == {
        "attempt",
        "line_length_scale",
        "neutral_impedance_scale",
        "grounding_resistance_ohm",
        "phase_reallocation",
    }
    source = read_source(result.prepared.ctx, result.model)
    table = variant_tables(result, source)["variants/variants"]
    schema.check_schema(table, schema.VARIANTS, "variants/variants")
    assert table.num_rows == 1
    assert table.column("source_node_idx").to_pylist() == [source.nodes.tolist()]


def test_failed_checks_are_resampled_then_recorded(
    base: tuple[Network, Path, PreparedNetwork],
    targets: VariantTargets,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, root, _ = base
    real = generate.physics_failures
    calls = {"n": 0}

    def flaky(prepared: PreparedNetwork) -> list[str]:
        calls["n"] += 1
        return ["C1: forced"] if calls["n"] <= 2 else real(prepared)

    monkeypatch.setattr(generate, "physics_failures", flaky)
    result = generate_variant(network, targets, VariantSpec(variants()), SEED, 0, root=root)
    assert result.status == "ok"
    assert result.perturbation is not None
    assert result.perturbation.attempt == 2
    assert result.failures == ("attempt 0: C1: forced", "attempt 1: C1: forced")

    monkeypatch.setattr(generate, "physics_failures", lambda prepared: ["C2: forced"])
    failed = generate_variant(network, targets, VariantSpec(variants()), SEED, 0, root=root)
    assert failed.status == "failed"
    assert failed.model is None
    assert len(failed.failures) == 3
    with pytest.raises(ValueError, match="failed"):  # failures go to the manifest
        failed.record()


def test_an_edit_that_misses_its_target_raises(
    base: tuple[Network, Path, PreparedNetwork],
    targets: VariantTargets,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, root, _ = base
    monkeypatch.setattr(generate, "check_edits", lambda *args: 1e-3)
    with pytest.raises(VariantError, match="edits not realised"):
        generate_variant(network, targets, VariantSpec(variants()), SEED, 0, root=root)


def test_variants_of_a_network(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    network, root, _ = base
    results = [
        generate_variant(network, targets, VariantSpec(variants()), SEED, k, root=root)
        for k in range(3)
    ]
    assert [r.variant_id for r in results] == ["t/var/v0000", "t/var/v0001", "t/var/v0002"]
    assert all(r.status == "ok" for r in results)
    assert len({r.script_sha1 for r in results}) == 3


# ------------------------------------------------------------------- feeder length


FEEDER = {"distribution": "uniform", "low": 0.5, "high": 2.0}


def test_the_feeder_length_is_one_draw_from_its_own_stream(targets: VariantTargets) -> None:
    without = sample_perturbation(VariantSpec(variants()), targets, SEED, 0, 0)
    p = sample_perturbation(VariantSpec(variants(feeder_length_scale=FEEDER)), targets, SEED, 0, 0)
    assert without.feeder_length == 1.0
    assert "feeder_length_scale" not in json.loads(without.to_json())
    assert 0.5 <= p.feeder_length < 2.0
    assert json.loads(p.to_json())["feeder_length_scale"] == p.feeder_length
    assert dataclasses.replace(p, feeder_length=1.0) == without  # the other draws unchanged
    again = sample_perturbation(
        VariantSpec(variants(feeder_length_scale=FEEDER)), targets, SEED, 0, 0, attempt=1
    )
    assert again.feeder_length != p.feeder_length


@pytest.mark.parametrize(
    "changes",
    [
        {"feeder_length_scale": FEEDER, "line_length_scale": 1.0},
        {"feeder_length_scale": FEEDER},
        {"feeder_length_scale": FEEDER, "neutral_impedance_scale": 1.0},
        {"feeder_length_scale": FEEDER, "line_length_scale": 1.0, "neutral_impedance_scale": 1.0},
    ],
)
def test_the_feeder_factor_multiplies_each_line_factor(
    base: tuple[Network, Path, PreparedNetwork],
    targets: VariantTargets,
    changes: dict[str, Any],
) -> None:
    network, root, _ = base
    p = sample_perturbation(VariantSpec(variants(**changes)), targets, SEED, 0, 0)
    script = edit_script(p, targets)
    assert len(script) >= len(targets.lines)  # every line, also without a line factor
    prepared = prepare_network(network, root=root, variant_id="t/var/v0000", edits=script)
    assert check_edits(p, targets, prepared.model) <= EDIT_TOL
    for t in targets.lines:  # lengths of feeder x line, read back from the engine
        prepared.ctx.api.Lines.Name(t.element.split(".", 1)[1])
        expected = t.length * p.feeder_length * p.line_length.get(t.element, 1.0)
        assert prepared.ctx.api.Lines.Length() == pytest.approx(expected, rel=1e-15)
    # the check sees the feeder factor: without it the Yprims deviate by |f - 1|
    unscaled = dataclasses.replace(p, feeder_length=1.0)
    assert check_edits(unscaled, targets, prepared.model) > 1e-3


# ------------------------------------------------------------------- multiple earthing


def earthing(**section: Any) -> VariantSpec:
    return VariantSpec(variants(neutral_earthing=section))


def test_earthing_is_off_by_default_and_on_with_defaults() -> None:
    assert Variants().neutral_earthing is None
    on = Variants.model_validate({"neutral_earthing": {}}).neutral_earthing
    assert on is not None
    assert on.share == Uniform(0.0, 1.0)
    assert on.resistance_ohm == LogUniform(1.0, 100.0)


def test_earthing_placement_is_monotone_in_the_share(targets: VariantTargets) -> None:
    placed = [
        sample_perturbation(earthing(share=share), targets, SEED, 0, k).earthing_ohm
        for share in (0.0, 0.3, 0.6, 1.0)
        for k in range(3)
    ]
    for k in range(3):
        none, low, high, every = placed[k::3]
        assert none == {}
        assert low.items() <= high.items() <= every.items()  # same electrodes, same ohms
        assert set(every) == {t.element for t in targets.neutrals}
    ohm = [r for p in placed for r in p.values()]
    assert min(ohm) >= 1.0
    assert max(ohm) <= 100.0


def test_earthing_draws_from_its_own_streams(targets: VariantTargets) -> None:
    off = sample_perturbation(VariantSpec(variants()), targets, SEED, 0, 0)
    on = sample_perturbation(earthing(), targets, SEED, 0, 0)
    assert on.earthing_ohm
    assert dataclasses.replace(on, earthing_share=0.0, earthing_ohm={}) == off
    record = json.loads(on.to_json())
    assert record["neutral_earthing_share"] == on.earthing_share
    assert record["neutral_earthing_ohm"] == on.earthing_ohm
    assert "neutral_earthing_ohm" not in json.loads(off.to_json())
    names = ("feeder_length", "neutral_earthing_placement", "neutral_earthing_resistance")
    tags = {_tag(variant_rng(SEED, 0, 0, t)) for t in (*VARIANT_STREAMS, *names)}
    assert len(tags) == len(VARIANT_STREAMS) + len(names)


def test_a_network_without_neutral_draws_no_electrode() -> None:
    bare = VariantTargets(lines=(), groundings=(), loads=())
    p = sample_perturbation(earthing(share=1.0), bare, SEED, 0, 0)
    assert (p.earthing_share, p.earthing_ohm) == (0.0, {})
    assert edit_script(p, bare) == []


def test_the_electrodes_are_realised_and_read_back(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    network, root, _ = base
    spec = earthing(share=1.0)
    result = generate_variant(network, targets, spec, SEED, 0, root=root, keep_prepared=True)
    assert result.status == "ok", result.failures
    p, model, prepared = result.perturbation, result.model, result.prepared
    assert p is not None
    assert model is not None
    assert prepared is not None
    added = [c for c in result.script if c.startswith("New Reactor.pme_")]
    assert len(added) == len(targets.neutrals) == len(p.earthing_ohm)
    nodes = {n.opendss_node: n for n in model.nodes}
    elements = {e.name: e for e in model.elements}
    for t in targets.neutrals:
        r = p.earthing_ohm[t.element]
        assert nodes[t.node].is_grounded
        assert nodes[t.node].r_ground_ohm == pytest.approx(r, rel=1e-6)  # + the cable's shunt
        assert elements[t.element].terminals == [[nodes[t.node].idx], [GROUND]]
        prepared.ctx.api.Reactors.Name(t.element.split(".", 1)[1])
        assert prepared.ctx.api.Reactors.R() == r
    assert readback_mismatches(p, targets, prepared) == []
    first = targets.neutrals[0].element
    wrong = dataclasses.replace(
        p, earthing_ohm={**p.earthing_ohm, first: 2 * p.earthing_ohm[first]}
    )
    [mismatch] = readback_mismatches(wrong, targets, prepared)
    assert mismatch.startswith(f"{first}: Yprim ")
    assert mismatch.endswith(f"drawn 1/R = {0.5 / p.earthing_ohm[first]!r} S")
    missing = dataclasses.replace(p, earthing_ohm={"Reactor.pme_b9_4": 1.0, **p.earthing_ohm})
    gone = dataclasses.replace(targets, neutrals=(*targets.neutrals, NeutralTarget("b9.4")))
    assert readback_mismatches(missing, gone, prepared) == [
        "Reactor.pme_b9_4: not from b9.4 to ground"
    ]


def test_a_dataset_with_both_runs_every_consumer(tmp_path: Path) -> None:
    """Power flow, OPF, closed loop, Kron view, stats and the positive-sequence export on
    four-wire variants with a feeder factor and an electrode at every neutral node."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.io.reader import DatasetReader, read_table
    from gridfm_datakit_distr.opf.labels import LABEL_STATUSES
    from gridfm_datakit_distr.solve.executor import generate
    from gridfm_datakit_distr.stats.physics import physics
    from gridfm_datakit_distr.validate.closed_loop import closed_loop
    from gridfm_datakit_distr.views.kron import kron_solve
    from gridfm_datakit_distr.views.posseq_export import export_posseq
    from tests.circuits import opf_catalog
    from tests.test_opf_labels import config

    cfg = config(
        **{
            "networks.include": ["t/lv", "t/mvlv"],
            "variants.feeder_length_scale": FEEDER,
            "variants.neutral_earthing": {"share": 1.0},
        }
    )
    out = tmp_path / "out"
    generate(cfg, out, catalog=opf_catalog(tmp_path), root=tmp_path)
    table = read_table(out / "variants" / "variants")
    records = [json.loads(p) for p in table["perturbation"].to_pylist()]
    assert [sorted(r["neutral_earthing_ohm"]) for r in records] == [
        ["Reactor.pme_b1_4", "Reactor.pme_b2_4"],
        ["Reactor.pme_c_4"],
    ]  # t/lv's src.4 and t/mvlv's lv.4 are earthed already
    assert all(r["feeder_length_scale"] != 1.0 for r in records)
    reader = DatasetReader(out)
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    scenarios = list(reader.scenarios(reader.meta["scenario_id"].to_pylist()))
    assert max(closed_loop(sc).max_dv_pu for sc in scenarios) <= 1e-6  # measured 6e-8
    assert all(kron_solve(sc).max_dv_pu is not None for sc in scenarios)
    opf = read_table(out / "opf" / "opf_meta").to_pylist()
    assert len(opf) == len(scenarios)
    assert all(r["opf_status"] in LABEL_STATUSES and r["verified"] for r in opf)
    assert {k: s.scenarios for k, s in physics(out, 0.94, 1.10).items()} == {"t/lv": 8, "t/mvlv": 8}
    for result in export_posseq(out, tmp_path / "x"):
        assert result.statuses == {"converged": result.scenarios}


# --------------------------------------------------------------------------- Bug 5 regression


def test_readback_tolerates_1_ulp_difference() -> None:
    """Bug 5: a 1-ULP difference from OpenDSS's text round-trip passes the readback check;
    a 1e-6 relative perturbation fails."""
    from gridfm_datakit_distr.variants.generate import EDIT_TOL

    ohm = 0.1
    # 1 ULP perturbation: passes
    got_1ulp = math.nextafter(ohm, math.inf)
    assert math.isclose(got_1ulp, ohm, rel_tol=EDIT_TOL, abs_tol=1e-15)
    # 1e-6 relative perturbation: fails
    got_bad = ohm * (1 + 1e-6)
    assert not math.isclose(got_bad, ohm, rel_tol=EDIT_TOL, abs_tol=1e-15)


def test_zip_weights_allclose_tolerance() -> None:
    """Bug 5: ZIP weights compare with np.allclose (rtol=EDIT_TOL), not exact ==."""
    from gridfm_datakit_distr.variants.generate import EDIT_TOL

    drawn = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    # 1-ULP perturbation: passes
    got_1ulp = drawn.copy()
    got_1ulp[2] = math.nextafter(1.0, 2.0)
    assert np.allclose(got_1ulp, drawn, rtol=EDIT_TOL, atol=1e-15)
    # 1e-6 perturbation: fails
    got_bad = drawn.copy()
    got_bad[2] = 1.0 + 1e-6
    assert not np.allclose(got_bad, drawn, rtol=EDIT_TOL, atol=1e-15)


def test_perturbation_json_round_trip() -> None:
    """The perturbation record is pure data in ``model/perturbation.py``, re-exported by
    ``variants/perturbation.py``: ``from_json`` inverts ``to_json`` value for value, and the
    keys ``to_json`` omits (empty mappings, default scalars) take their field defaults."""
    from gridfm_datakit_distr.model.perturbation import Perturbation as ModelPerturbation

    assert ModelPerturbation is Perturbation
    p = Perturbation(
        attempt=2,
        line_length={"Line.a": 1.5},
        feeder_length=0.8,
        neutral_impedance={"Line.a": 2.0},
        grounding_ohm={"Grid.a": 0.5},
        earthing_share=0.25,
        earthing_ohm={"pme_b_1": 1.5},
        phases={"Load.a": ("b.1", "b.2")},
        pv_penetration=0.5,
        pv_kwp={"Load.a": 4.0},
        pv_power_factor={"Load.a": 0.9},
        pv_reactive_fraction={"Load.a": 0.4},
        pv_reactive_threshold={"Load.a": 0.1},
        wind_penetration=0.3,
        wind_kw={"Load.b": 10.0},
        wind_power_factor={"Load.b": 0.95},
        wind_reactive_fraction={"Load.b": 0.3},
        wind_reactive_threshold={"Load.b": 0.2},
        storage_share=0.5,
        storage_kw={"Load.a": 8.0},
        storage_reactive_fraction={"Load.a": 0.4},
        dg_kw={"Load.c": 10.0},
        dg_reactive_fraction={"Load.c": 0.5},
        source_impedance=1.2,
        variant_scale=0.9,
        pv_latitude=45.0,
        pv_trip=(1.1, 0.9),
        topology_closed=("Switch.a",),
        topology_opened=("Line.b",),
        load_zip={"Load.a": (0.1, 0.2, 0.7, 0.1, 0.2, 0.7)},
    )
    assert Perturbation.from_json(p.to_json()) == p
    assert Perturbation.from_json("{}") == Perturbation(0)


def test_perturbation_json_is_lossless_for_drawn_defaults() -> None:
    """A scalar drawn at its default value (0.0, 1.0) is written all the same, so the round trip
    keeps it distinguishable from one not drawn; equality ignores the drawn-ness."""
    from gridfm_datakit_distr.model.perturbation import Perturbation as ModelPerturbation

    drawn = ModelPerturbation(
        0,
        feeder_length=1.0,
        pv_penetration=0.0,
        variant_scale=1.0,
        drawn=frozenset({"feeder_length", "pv_penetration", "variant_scale"}),
    )
    record = json.loads(drawn.to_json())
    assert record["feeder_length_scale"] == 1.0
    assert record["pv_penetration"] == 0.0
    assert record["variant_scale"] == 1.0
    back = ModelPerturbation.from_json(drawn.to_json())
    assert back == drawn  # the same values
    assert back.drawn == drawn.drawn  # and the drawn-ness survives the round trip
    assert json.loads(back.to_json()) == record

    plain = ModelPerturbation(0, feeder_length=1.0, pv_penetration=0.0, variant_scale=1.0)
    assert plain == drawn  # equality ignores which scalars were drawn
    record = json.loads(plain.to_json())
    assert "feeder_length_scale" not in record  # not drawn: omitted, as before
    assert "pv_penetration" not in record
    assert "variant_scale" not in record
    back = ModelPerturbation.from_json(plain.to_json())
    assert back == plain
    assert back.drawn == frozenset()


def test_a_drawn_default_survives_the_record(targets: VariantTargets) -> None:
    """The sampling marks the scalars it draws: a drawn load level forced back to 1.0 is still
    written, where a variant without the draw omits the key."""
    spec = LogUniform(1 / 2.64, 2.64)
    p = sample_perturbation(VariantSpec(variants(), load_level=spec), targets, SEED, 0, 0)
    assert "variant_scale" in p.drawn
    forced = dataclasses.replace(p, variant_scale=1.0)
    assert json.loads(forced.to_json())["variant_scale"] == 1.0  # drawn, so written
    without = sample_perturbation(VariantSpec(variants()), targets, SEED, 0, 0)
    assert "variant_scale" not in without.drawn
    assert "variant_scale" not in json.loads(without.to_json())  # not drawn, so omitted
    assert forced == without  # the same values: equality ignores the drawn-ness


def test_line_geometry_length_perturbation(tmp_path: Path) -> None:
    """OpenDSS ignores ``Edit Line.<x> length=...`` on ``LineGeometry``-defined lines unless
    the geometry is re-specified; ``edit_script`` must realise the length scaling within
    ``EDIT_TOL``."""
    from gridfm_datakit_distr.networks.catalog import local_network
    from gridfm_datakit_distr.networks.prepare import PrepareOptions, load_network
    from gridfm_datakit_distr.variants.generate import EDIT_TOL, generate_variant

    dss = tmp_path / "geom_line.dss"
    dss.write_text(
        "Clear\n"
        "New Circuit.geom basekv=12.47 pu=1.0 phases=3\n"
        "New WireData.w1 gmr=0.005 rad=0.01 rac=0.3 runits=km radunits=m gmrunits=m\n"
        "New LineGeometry.g1 nconds=3 nphases=3\n"
        "~ cond=1 wire=w1 x=-1.0 h=10.0 units=m\n"
        "~ cond=2 wire=w1 x=0.0 h=10.0 units=m\n"
        "~ cond=3 wire=w1 x=1.0 h=10.0 units=m\n"
        "New Line.l1 bus1=sourcebus.1.2.3 bus2=b1.1.2.3 phases=3 geometry=g1 length=1.0 units=km\n"
        "New Load.ld1 bus1=b1.1.2.3 phases=3 kv=12.47 kw=100 kvar=20 model=1\n"
        "Set voltagebases=[12.47]\n"
        "Calcvoltagebases\n",
        encoding="utf-8",
    )
    net, _ = local_network(dss, "geom_test", neutral="kron")
    base = load_network(net, PrepareOptions())
    t = collect_targets(base)
    assert len(t.lines) == 1
    assert t.lines[0].geometry == "g1"

    spec = VariantSpec(
        variants(line_length_scale={"distribution": "uniform", "low": 0.9, "high": 1.1})
    )
    res = generate_variant(net, t, spec, seed=7, k=0, keep_prepared=True)
    assert res.status == "ok"
    assert res.model is not None
    assert res.perturbation is not None
    assert check_edits(res.perturbation, t, res.model) <= EDIT_TOL
