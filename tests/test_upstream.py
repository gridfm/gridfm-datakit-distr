"""The upstream grid's strength: a factor on the voltage source's impedance
(``variants.admittance.source_impedance_scale``), on any network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import Variants
from gridfm_datakit_distr.config.value_spec import Fixed, LogUniform
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.seeds import VariantStream, variant_rng
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.variants.generate import generate_variant
from gridfm_datakit_distr.variants.perturbation import (
    VariantSpec,
    edit_script,
    sample_perturbation,
)
from gridfm_datakit_distr.variants.targets import VariantTargets, collect_targets
from tests.circuits import (
    DG_FEEDER,
    FOUR_WIRE,
    MV_LV_RNEUT,
    SPLIT_PHASE,
    TWO_BUS,
    VARIANT_FEEDER,
    write_circuit,
)

SEED = 5
CIRCUITS = {
    "two_bus": TWO_BUS,
    "four_wire": FOUR_WIRE,
    "variant_feeder": VARIANT_FEEDER,
    "mv_lv": MV_LV_RNEUT,
    "split_phase": SPLIT_PHASE,
    "dg_feeder": DG_FEEDER,
}


def scaled(spec: object) -> VariantSpec:
    """Only the source impedance perturbed."""
    return VariantSpec(
        Variants.model_validate(
            {
                "admittance": {"line_length_scale": 1.0, "source_impedance_scale": spec},
                "phase_reallocation": {"enabled": False},
            }
        )
    )


def network(root: Path, files: dict[str, str]) -> Network:
    write_circuit(root / "src", files)
    return Network(id="t/net", source="src", master="master.dss")


@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_the_source_admittance_is_divided_by_the_factor(name: str, tmp_path: Path) -> None:
    net = network(tmp_path, CIRCUITS[name])
    targets = collect_targets(prepare_network(net, root=tmp_path))
    assert targets.source is not None
    result = generate_variant(net, targets, scaled(2.5), SEED, 0, root=tmp_path, keep_prepared=True)
    assert result.status == "ok", result.failures
    edits = [c for c in result.script if c.startswith("Edit Vsource.")]
    assert edits == [targets.source.edit(2.5)]
    assert result.prepared is not None
    y_s = read_source(result.prepared.ctx, result.prepared.model).y_s
    np.testing.assert_allclose(y_s, targets.source.y_s / 2.5, rtol=1e-12, atol=0)
    assert json.loads(result.record()["perturbation"])["source_impedance_scale"] == 2.5


def test_the_sequence_impedances_are_read_at_full_precision(tmp_path: Path) -> None:
    """The ``Z1``, ``Z2``, ``Z0`` read back rebuild the source's admittance (OpenDSS's symmetric
    Vsource: ``Zs = (2 Z1 + Z0) / 3``, ``Zm = (Z0 - Z1) / 3``) to round-off."""
    targets = collect_targets(prepare_network(network(tmp_path, TWO_BUS), root=tmp_path))
    assert targets.source is not None
    z1, z2, z0 = targets.source.z_ohm
    assert z1 == z2
    zs, zm = (2 * z1 + z0) / 3, (z0 - z1) / 3
    z = np.full((3, 3), zm) + np.eye(3) * (zs - zm)
    np.testing.assert_allclose(np.linalg.inv(z), targets.source.y_s, rtol=1e-12)


def test_the_default_draws_and_edits_nothing(tmp_path: Path) -> None:
    targets = collect_targets(prepare_network(network(tmp_path, TWO_BUS), root=tmp_path))
    p = sample_perturbation(scaled(1.0), targets, SEED, 0, 0)
    assert p.source_impedance == 1.0
    assert not any(c.startswith("Edit Vsource.") for c in edit_script(p, targets))
    assert "source_impedance_scale" not in p.to_json()
    assert Variants().admittance.source_impedance_scale == Fixed(1.0)


def test_it_draws_once_per_variant_from_its_own_stream(tmp_path: Path) -> None:
    targets = collect_targets(prepare_network(network(tmp_path, VARIANT_FEEDER), root=tmp_path))
    spec = LogUniform(0.5, 2.0)
    for k in range(3):
        p = sample_perturbation(scaled(spec.to_config()), targets, SEED, 9, k)
        expected = spec.sample(variant_rng(SEED, 9, k, VariantStream.SOURCE_IMPEDANCE))
        assert p.source_impedance == float(expected)
    # the other quantities keep their draws whether or not the source is perturbed
    on = VariantSpec(Variants.model_validate({"admittance": {"source_impedance_scale": 2.0}}))
    off = VariantSpec(Variants())
    a, b = (sample_perturbation(s, targets, SEED, 9, 0) for s in (on, off))
    assert (a.line_length, a.phases) == (b.line_length, b.phases)


def test_a_drawn_factor_without_a_source_target_is_refused(tmp_path: Path) -> None:
    targets = collect_targets(prepare_network(network(tmp_path, TWO_BUS), root=tmp_path))
    bare = VariantTargets(targets.lines, targets.groundings, targets.loads, targets.customers)
    p = sample_perturbation(scaled(2.0), bare, SEED, 0, 0)
    with pytest.raises(ValueError, match="source"):
        edit_script(p, bare)
