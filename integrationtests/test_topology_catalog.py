"""Topology edits on IEEE 123. As compiled from the catalog it offers none: its eight switches
are closed and its two normally open ones, Sw7 and Sw8, end at the dangling buses ``300_OPEN``
and ``94_OPEN`` (the file's way to show the open-point voltages), so the feeder is radial with
no tie. A local copy with Sw7 and Sw8 tied to buses 300 and 94 and opened, generated as a
custom network with a swap per variant, runs every consumer next to the catalog feeder."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from gridfm_datakit_distr.config.load import validate_config
from gridfm_datakit_distr.config.schema import TopologyPerturbation, Variants
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.topology import SwitchingGraph
from gridfm_datakit_distr.networks.catalog import format_manifest, load_catalog, local_network
from gridfm_datakit_distr.networks.prepare import load_network
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from gridfm_datakit_distr.validate.suite import validate_network
from gridfm_datakit_distr.variants.perturbation import VariantSpec, sample_perturbation
from gridfm_datakit_distr.variants.targets import collect_targets
from gridfm_datakit_distr.views.kron import kron_solve
from gridfm_datakit_distr.views.posseq_export import export_posseq

pytestmark = [pytest.mark.network_data]

TIES = [
    "Edit Line.Sw7 bus2=300",
    "Edit Line.Sw8 bus2=94.1",
    "Open Line.Sw7 term=1",
    "Open Line.Sw8 term=1",
]
"""Sw7 (three-phase, 151-300) and Sw8 (phase 1, 54-94) as the test feeder's tie switches."""
SW7_LOOP = {"Line.sw2", "Line.sw3", "Line.sw4", "Line.sw5"}
"""The closed switches on the loop Sw7 closes."""


def graph(network_id: str) -> SwitchingGraph:
    switching = collect_targets(load_network(load_catalog().network(network_id))).switching
    assert switching is not None
    return switching


def local_copy(master: Path, root: Path) -> Path:
    """IEEE 123's folder copied under ``root``, with the linecodes its own linecode file
    redirects to (``../IEEELineCodes.DSS``); the copy's master."""
    shutil.copytree(master.parent, root / master.parent.name)
    shutil.copy(master.parent.parent / "IEEELineCodes.DSS", root)
    return root / master.parent.name / master.name


def test_ieee123_as_compiled_offers_no_switching(network_master: Callable[[str], Path]) -> None:
    network_master("ieee123")
    switching = graph("ieee123")
    switches = sorted(b.name for b in switching.branches if b.element_class == "switch")
    assert switches == [f"Line.sw{i}" for i in range(1, 9)]
    assert all(b.closed for b in switching.branches)
    assert switching.ties() == []
    assert switching.loops() == {}
    targets = collect_targets(load_network(load_catalog().network("ieee123")))
    topology = TopologyPerturbation(switch_reconfigurations=2, n_minus_1_outages=2)
    p = sample_perturbation(VariantSpec(Variants(topology=topology)), targets, 1, 0, 0)
    assert (p.topology_closed, p.topology_opened) == ((), ())


def test_ieee123_with_its_ties(network_master: Callable[[str], Path], tmp_path: Path) -> None:
    """The tied copy passes the conformance suite. Closing Sw7 forms a loop through Sw2-Sw5,
    each of which can open; closing Sw8 forms one whose only switch is the three-phase Sw4, which
    the single-phase tie cannot replace: no swap through Sw8."""
    master = local_copy(network_master("ieee123"), tmp_path)
    network, _ = local_network(
        master, "ieee123_ties", neutral="kron", load_level=False, extra_commands=TIES
    )
    assert validate_network(network).passed
    switching = collect_targets(load_network(network)).switching
    assert switching is not None
    assert switching.ties() == ["Line.sw7", "Line.sw8"]
    live = switching.energized()
    for tie, switches, kept in (
        ("Line.sw7", SW7_LOOP, SW7_LOOP),
        ("Line.sw8", {"Line.sw4"}, set()),
    ):
        loops = switching.loops({tie: True})
        loop = {s for s, label in loops.items() if label == loops[tie] and s != tie}
        assert {s for s in loop if s.startswith("Line.sw")} == switches
        assert {s for s in switches if switching.energized({tie: True, s: False}) == live} == kept


def test_a_tied_copy_generates_with_every_consumer(
    network_master: Callable[[str], Path], tmp_path: Path
) -> None:
    """A swap per variant on the tied copy (a custom network), nothing on the catalog feeder:
    power flow, OPF labels, closed loop, Kron view, stats and the positive-sequence export."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES
    from gridfm_datakit_distr.opf.verify import TOLERANCE_PU
    from gridfm_datakit_distr.stats.physics import physics

    master = local_copy(network_master("ieee123"), tmp_path)
    custom = {
        "id": "ieee123_ties",
        "master": str(master),
        "neutral": "kron",
        "load_level": False,
        "extra_commands": TIES,
        "license": "BSD-3-Clause",
    }
    config = validate_config(
        {
            "dataset_name": "ties",
            "networks": {"include": ["ieee123*"], "custom": [custom]},
            "variants": {"n_variants": 2, "topology": {}},
            "scenarios": {"n_scenarios_per_variant": 2},
            "opf": {},
            # seed 2: one swap opens Sw5 (labelled), one Sw2. Opening Sw2 or Sw4 feeds their
            # section from 300 through Sw7: nodes at 0.80-0.92 pu, which the OPF cannot lift
            "settings": {"seed": 2, "num_processes": 1},
        }
    )
    out = tmp_path / "out"
    manifest = generate(config, out)
    assert {u.status for u in manifest.units.values()} == {"done"}
    rows = {r["network_id"]: r for r in read_table(out / "catalog" / "networks").to_pylist()}
    assert rows["ieee123"]["source"] == "epri_ieee"
    assert rows["ieee123_ties"]["source"] == "local"
    assert rows["ieee123_ties"]["license"] == "BSD-3-Clause"
    included = ("IEEELineCodes.DSS", "../IEEELineCodes.DSS", "IEEE123Regulators.DSS")
    files = (master.name, *included, "IEEE123Loads.DSS")  # what the engine reads
    listing = {f: hashlib.sha256((master.parent / f).read_bytes()).hexdigest() for f in files}
    digest = hashlib.sha256(format_manifest(listing).encode()).hexdigest()
    assert rows["ieee123_ties"]["source_sha256"] == digest
    variants = read_table(out / "variants" / "variants").to_pylist()
    topology = {r["variant_id"]: json.loads(r["perturbation"]).get("topology") for r in variants}
    for variant_id, edits in topology.items():
        if variant_id.startswith("ieee123_ties/"):
            assert edits["closed"] == ["Line.sw7"]
            (opened,) = edits["opened"]
            assert opened in SW7_LOOP
        else:
            assert edits is None
    reader = DatasetReader(out)
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    scenarios = list(reader.scenarios(reader.meta["scenario_id"].to_pylist()))
    assert len(scenarios) == 8
    assert max(closed_loop(sc).max_dv_pu for sc in scenarios) <= 1e-6
    assert all(kron_solve(sc).max_dv_pu is not None for sc in scenarios)
    opf = read_table(out / "opf" / "opf_meta").to_pylist()
    assert len(opf) == 8
    labelled = [r for r in opf if r["opf_status"] in LABEL_STATUSES]
    meta = read_table(out / "scenarios" / "scenario_meta", columns=["scenario_id", "network_id"])
    network_of = dict(
        zip(meta["scenario_id"].to_pylist(), meta["network_id"].to_pylist(), strict=True)
    )
    assert {network_of[r["scenario_id"]] for r in labelled} == {"ieee123", "ieee123_ties"}
    assert all(r["verified"] and r["verify_max_dv_pu"] <= TOLERANCE_PU for r in labelled)
    assert {k: s.scenarios for k, s in physics(out, 0.95, 1.05).items()} == {
        "ieee123": 4,
        "ieee123_ties": 4,
    }
    for result in export_posseq(out, tmp_path / "posseq"):
        assert result.statuses == {"converged": result.scenarios}
