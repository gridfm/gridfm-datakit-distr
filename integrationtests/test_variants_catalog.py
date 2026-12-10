"""Variants of catalog networks: each passes C1 and C2, its edits are realised."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig, Variants
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.solve.tables import variant_tables
from gridfm_datakit_distr.variants.generate import generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec
from gridfm_datakit_distr.variants.targets import collect_targets

pytestmark = [pytest.mark.conformance, pytest.mark.network_data]

# example perturbations, all drawn
EXAMPLE = Variants.model_validate(
    {
        "n_variants": 3,
        "feeder_length_scale": {"distribution": "uniform", "low": 0.8, "high": 1.25},
        "line_length_scale": {"distribution": "uniform", "low": 0.9, "high": 1.1},
        "neutral_impedance_scale": {"distribution": "uniform", "low": 0.8, "high": 1.25},
        "grounding_resistance_ohm": {"distribution": "choice", "values": [1.0, 5.0, 20.0]},
        "neutral_earthing": {},
        "phase_reallocation_fraction": 0.2,
    }
)
FOUR_WIRE = {"feeder_length_scale", "line_length_scale", "neutral_impedance_scale",
             "neutral_earthing_share", "neutral_earthing_ohm"}  # fmt: skip


@pytest.mark.parametrize(
    ("network_id", "kinds"),
    [
        # four-wire LV, single-phase customers; its grounding reactor is the neutral's bond to
        # the source, so no earth electrode to perturb; electrodes added at the other 906 neutrals
        ("csiro_enwl/n01_f1", FOUR_WIRE | {"phase_reallocation"}),
        # the median feeder, 83 A of return current
        ("csiro_enwl/n21_f3", FOUR_WIRE | {"phase_reallocation"}),
        # MV Kron and LV four-wire on km linecodes with capacitance, Rneut windings (their
        # neutrals get no added electrode)
        ("edp/industrial", FOUR_WIRE | {"grounding_resistance_ohm"}),
        # 2165 movable single-phase loads, 68 Rneut windings
        ("edp/rural", FOUR_WIRE | {"grounding_resistance_ohm", "phase_reallocation"}),
        # Kron model: lengths and phases only, no neutral to earth
        ("ieee123", {"feeder_length_scale", "line_length_scale", "phase_reallocation"}),
    ],
)  # fmt: skip
def test_variants_pass_c1_c2(
    network_master: Callable[[str], Path], network_id: str, kinds: set[str]
) -> None:
    network_master(network_id)
    network = load_catalog().network(network_id)
    targets = collect_targets(prepare_network(network))
    results = [
        generate_variant(network, targets, VariantSpec(EXAMPLE), 11, k, keep_prepared=True)
        for k in range(3)
    ]
    assert len(results) == 3
    for r in results:
        assert r.status == "ok", r.failures
        assert r.perturbation is not None
        assert set(json.loads(r.perturbation.to_json())) - {"attempt"} == kinds
    table = pa.concat_tables(
        variant_tables(r, read_source(r.prepared.ctx, r.model))["variants/variants"]
        for r in results
        if r.prepared is not None and r.model is not None
    )
    schema.check_schema(table, schema.VARIANTS, "variants/variants")
    assert table.column("variant_id").to_pylist() == [f"{network_id}/v{k:04d}" for k in range(3)]


@pytest.mark.parametrize("network_id", ["csiro_enwl/n02_f5", "edp/industrial"])
def test_a_dataset_with_feeder_length_and_multiple_earthing(
    network_master: Callable[[str], Path], network_id: str, tmp_path: Path
) -> None:
    """Power flow, OPF, closed loop and Kron view on four-wire catalog variants with a feeder
    factor and added electrodes; then stats and the positive-sequence export."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.io.reader import DatasetReader, read_table
    from gridfm_datakit_distr.opf.labels import LABEL_STATUSES
    from gridfm_datakit_distr.solve.executor import generate
    from gridfm_datakit_distr.stats.physics import physics
    from gridfm_datakit_distr.validate.closed_loop import closed_loop
    from gridfm_datakit_distr.views.kron import kron_solve
    from gridfm_datakit_distr.views.posseq_export import export_posseq

    network_master(network_id)
    cfg = GenerationConfig.model_validate(
        {
            "dataset_name": "earthing",
            "networks": {"include": [network_id]},
            "variants": {
                "n_variants": 2,
                "feeder_length_scale": {"distribution": "uniform", "low": 0.8, "high": 1.25},
                "neutral_earthing": {},
            },
            "pv": {"penetration": 0.5},
            "scenarios": {"n_scenarios_per_variant": 3},
            "opf": {},
            "settings": {"seed": 6, "num_processes": 1},
        }
    )
    out = tmp_path / "out"
    generate(cfg, out)
    for row in read_table(out / "variants" / "variants")["perturbation"].to_pylist():
        assert {"feeder_length_scale", "neutral_earthing_ohm"} <= set(json.loads(row))
    reader = DatasetReader(out)
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    scenarios = list(reader.scenarios(reader.meta["scenario_id"].to_pylist()))
    worst = max(closed_loop(sc).max_dv_pu for sc in scenarios)
    kron = max(kron_solve(sc).max_dv_pu or 0.0 for sc in scenarios)
    print(f"{network_id}: closed loop {worst:.1e} pu, Kron gap {kron:.1e} pu")  # pytest -rA
    assert worst <= 1e-6, worst
    assert kron < 0.05, kron
    opf = read_table(out / "opf" / "opf_meta").to_pylist()
    assert len(opf) == len(scenarios)
    assert all(r["verified"] for r in opf if r["opf_status"] in LABEL_STATUSES)
    assert any(r["opf_status"] in LABEL_STATUSES for r in opf)
    assert physics(out, 0.94, 1.10)[network_id].scenarios == len(scenarios)
    [result] = export_posseq(out, tmp_path / "x")
    assert result.statuses == {"converged": result.scenarios}
