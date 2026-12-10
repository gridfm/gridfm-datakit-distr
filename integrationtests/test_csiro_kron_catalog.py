"""The CSIRO feeders' ``kron`` representation (``csiro_enwl/*@kron``): CSIRO's three-wire,
Kron-reduced files through the conformance suite, against the four-wire feeders they reduce, and
in generated datasets next to four-wire feeders (power flow, closed loop, OPF, ``wiring`` split)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation.splits import make_splits
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.model.units import PHASE_LABELS
from gridfm_datakit_distr.networks.catalog import Network, load_catalog
from gridfm_datakit_distr.networks.prepare import (
    LoadedNetwork,
    customers_of,
    load_network,
    prepare_network,
)
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from gridfm_datakit_distr.validate.suite import run_checks, validate_network
from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve
from gridfm_datakit_distr.views.posseq_export import export_posseq

pytestmark = [pytest.mark.conformance, pytest.mark.network_data]

# At its nominal loads under constant power the feeder has no solution (voltage collapse), as its
# four-wire model (docs/manual/networks.md, known exclusions).
KNOWN_FAILURES = {"csiro_enwl/n13_f4": ["C1", "C2", "setpoints"]}


def kron(network_id: str) -> Network:
    return load_catalog().network(network_id).with_representation("kron")


def failed_checks(network_id: str) -> list[str]:
    result = validate_network(kron(network_id))
    assert result.error is None, result.error
    return [c.id for c in result.checks if c.status == "fail"]


@pytest.mark.parametrize(
    "network_id",
    ["csiro_enwl/n14_f6", "csiro_enwl/n02_f5", "csiro_enwl/n21_f3", "csiro_enwl/n13_f4"],
)
def test_the_suite(network_master: Callable[[str], Path], network_id: str) -> None:
    network_master(network_id)
    assert failed_checks(network_id) == KNOWN_FAILURES.get(network_id, [])


def assert_kron_reduction(full: LoadedNetwork, theirs: LoadedNetwork) -> None:
    """``theirs`` is ``full`` with its neutral held at ground potential everywhere: the same
    lines, loads on the same phases and source, and the phase submatrix of ``full``'s admittance
    (the Kron reduction of each line's impedance)."""

    def lines(p: LoadedNetwork) -> list[str]:
        return sorted(e.name for e in p.model.elements if e.element_class == "line")

    assert lines(full) == lines(theirs)
    assert customers_of(full) == customers_of(theirs)

    def phase_of_loads(p: LoadedNetwork) -> dict[str, str]:
        m = p.model
        loads = (e for e in m.elements if e.element_class == "load")
        return {e.name: m.nodes[e.local_nodes()[0]].opendss_node for e in loads}

    assert phase_of_loads(full) == phase_of_loads(theirs)
    phases = [n.idx for n in full.model.nodes if n.conductor in PHASE_LABELS]
    names = [full.model.nodes[i].opendss_node for i in phases]
    position = {n.opendss_node: n.idx for n in theirs.model.nodes}
    assert sorted(names) == sorted(position)
    order = [position[n] for n in names]
    y_ref = theirs.model.ybus()[order][:, order]
    y_full = full.model.ybus()[phases][:, phases]
    assert abs(y_full - y_ref).max() <= 1e-12 * abs(y_ref).max()  # measured 1.1e-15
    a, b = read_source(full.ctx, full.model), read_source(theirs.ctx, theirs.model)
    assert [full.model.nodes[i].opendss_node for i in a.nodes] == [
        theirs.model.nodes[i].opendss_node for i in b.nodes
    ]
    assert np.array_equal(a.y_s, b.y_s)
    assert np.array_equal(a.e_v, b.e_v)


@pytest.mark.slow
def test_every_feeder(network_master: Callable[[str], Path]) -> None:
    """All 128 feeders: the suite passes on every one but the known failure, and every Kron file
    is the Kron reduction of its four-wire feeder."""
    catalog = load_catalog()
    ids = sorted(n for n, net in catalog.networks.items() if net.source == "csiro_enwl")
    assert len(ids) == 128
    network_master(ids[0])
    failures = {}
    for network_id in ids:
        theirs = prepare_network(kron(network_id))
        if failed := [c.id for c in run_checks(theirs) if c.status == "fail"]:
            failures[network_id] = failed
        assert_kron_reduction(load_network(catalog.network(network_id)), theirs)
    assert failures == KNOWN_FAILURES


def dataset(out: Path, include: list[str], **extra: Any) -> Path:
    cfg = GenerationConfig.model_validate(
        {
            "dataset_name": out.name,
            "networks": {"include": include},
            "variants": {"n_variants": 2},  # default line lengths and phase reallocation
            "pv": {"penetration": 0.5},
            "scenarios": {"n_scenarios_per_variant": 3},
            "settings": {"seed": 7, "num_processes": 1},
            **extra,
        }
    )
    generate(cfg, out)
    return out


def scenario_ids(reader: DatasetReader, network_idx: int | None = None) -> list[int]:
    ids = reader.meta.column("scenario_id").to_numpy()
    return sorted(s for s in map(int, ids) if network_idx in (None, split_scenario_id(s)[0]))


@pytest.mark.slow
def test_four_wire_and_kron_feeders_in_one_dataset(
    network_master: Callable[[str], Path], tmp_path: Path
) -> None:
    """Two datasets of the same feeders, each in the other's representation. The feeder keeps its
    id, so its variants and scenarios draw the same setpoints in both: the Kron view of each
    four-wire scenario solves to the voltages stored for the same scenario of its ``@kron``."""
    small, other = "csiro_enwl/n02_f5", "csiro_enwl/n14_f6"  # network_idx 0 and 1
    network_master(small)
    a = dataset(tmp_path / "a", [small, f"{other}@kron"])
    b = dataset(tmp_path / "b", [f"{small}@kron", other])
    kron_ids = {a: other, b: small}
    for out in (a, b):
        manifest = {n["network_id"]: n["representation"] for n in Manifest.load(out).networks}
        assert manifest == {kron_ids[out]: "kron", ({small, other} - {kron_ids[out]}).pop(): None}
        rows = pq.read_table(out / "catalog" / "networks.parquet").to_pylist()
        wiring = {r["network_id"]: r["neutral_representation"] for r in rows}
        assert wiring == {n: "kron" if n == kron_ids[out] else "explicit" for n in manifest}
        for test_wiring in ("kron", "explicit"):
            split = make_splits(out, "wiring", test_wiring=test_wiring).to_pylist()
            tested = {r["network_id"] for r in split if r["split"] == "test"}
            assert tested == {n for n in wiring if wiring[n] == test_wiring}
        reader = DatasetReader(out)
        assert set(reader.meta.column("pf_status").to_pylist()) == {"converged"}
        for sc in reader.scenarios(scenario_ids(reader)):
            assert closed_loop(sc).max_dv_pu <= 1e-6
        exported = export_posseq(out, tmp_path / f"posseq_{out.name}")
        assert all(set(e.statuses) == {"converged"} for e in exported), exported

    for full, theirs, idx in ((a, b, 0), (b, a, 1)):
        rf, rk = DatasetReader(full), DatasetReader(theirs)
        ids = scenario_ids(rf, idx)
        assert ids == scenario_ids(rk, idx)
        for sf, sk in zip(rf.scenarios(ids), rk.scenarios(ids), strict=True):
            assert kron_reduce(sk) is sk  # no neutral to reduce
            drawn = {sf.variant.model.elements[e].name: s for e, s in sf.s_drawn.items()}
            assert drawn == {sk.variant.model.elements[e].name: s for e, s in sk.s_drawn.items()}
            view = kron_reduce(sf).variant.model.nodes
            at = {n.opendss_node: i for i, n in enumerate(view)}
            mine = kron_solve(sf).v[[at[n.opendss_node] for n in sk.variant.model.nodes]]
            assert sk.v is not None
            dv = np.max(np.abs(mine - sk.v) / sk.variant.base_v)
            assert dv < 1e-6, dv  # measured 6e-8: the stored float32 setpoints


def test_opf_labels(network_master: Callable[[str], Path], tmp_path: Path) -> None:
    """OPF labels on a Kron feeder: PV at every customer, some scenarios curtail; every solved
    label verifies in OpenDSS."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.opf.labels import LABEL_STATUSES

    network_master("csiro_enwl/n02_f5")
    out = dataset(
        tmp_path / "opf",
        ["csiro_enwl/n02_f5@kron"],
        variants={"n_variants": 1, "line_length_scale": 1.0, "phase_reallocation_fraction": 0.0},
        pv={"penetration": 1.0, "kwp": 40.0, "inverter_kva_per_kwp": 1.0, "cloudiness": 0.0},
        scenarios={"n_scenarios_per_variant": 6},
        opf={},
    )
    rows = read_table(out / "opf" / "opf_meta").to_pylist()
    assert len(rows) == 6
    solved = [r for r in rows if r["opf_status"] in LABEL_STATUSES]
    assert len(solved) >= 4  # measured 6, three curtailing
    assert all(r["verified"] for r in solved)
    assert any(r["opf_class"] == "B" and r["curtailment_w"] > 1.0 for r in solved)
