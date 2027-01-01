"""Custom networks: local OpenDSS circuits outside the catalog, in the config
(``networks.custom``), in ``generate`` and its ``catalog/networks`` provenance, and in the CLI's
``inspect`` and ``validate`` (a ``.dss`` path; a catalog id with ``@<representation>``)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.config.load import (
    load_config,
    network_catalog,
    select_networks,
    validate_config,
)
from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.networks import catalog as catalog_module
from gridfm_datakit_distr.networks.cache import MARKER
from gridfm_datakit_distr.networks.catalog import (
    ArchivesSource,
    Catalog,
    CatalogError,
    Network,
    circuit_sha256,
    format_manifest,
    load_catalog,
    local_network,
    master_cut,
)
from gridfm_datakit_distr.networks.compile import compile_network
from gridfm_datakit_distr.opf.support import NO_FREE_VARIABLE, is_opf_label
from gridfm_datakit_distr.solve.executor import GenerationError, generate
from tests.circuits import FOUR_WIRE, LATERAL, PROFILED, TWO_BUS, write_circuit
from tests.test_config import issues

# TWO_BUS redirects its line from a sub-folder: the redirect resolves next to the master.


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def two_bus_sha256(folder: Path) -> str:
    """The fingerprint of ``TWO_BUS`` in ``folder``: the listing of its master and its line."""
    files = {name: sha256(folder / name) for name in ("master.dss", "lines/line.dss")}
    return hashlib.sha256(format_manifest(files).encode()).hexdigest()


def data(*custom: dict[str, Any], include: list[str] | None = None) -> dict[str, Any]:
    return {
        "dataset_name": "own",
        "networks": {"include": include or [c["id"] for c in custom], "custom": list(custom)},
        "variants": {"n_variants": 2},
        "scenarios": {"n_scenarios_per_variant": 3},
        "settings": {"seed": 5, "chunk_size": 2, "num_processes": 1},
    }


def test_a_local_network_and_its_provenance(tmp_path: Path) -> None:
    master = write_circuit(tmp_path / "feeder1", TWO_BUS)
    network, source = local_network(master)
    assert (network.id, network.source, network.master) == (
        "feeder1/master",
        "local",
        str(master),
    )
    assert (source.id, source.license, source.citation) == ("local", "custom", "")
    assert source.manifest_sha256 == two_bus_sha256(master.parent) == circuit_sha256(master)
    packaged = load_catalog()
    merged = packaged.with_local(network, source)
    assert merged.source_of(network) is source
    assert merged.with_local(network, source) == merged  # a local id may be added again
    assert packaged.local == {}
    assert network.id not in packaged.networks
    assert merged.source_of(merged.network("ieee13")) is packaged.source("epri_ieee")
    with pytest.raises(CatalogError, match="'ieee13' is the id of a catalog network"):
        merged.with_local(network.model_copy(update={"id": "ieee13"}), source)
    with pytest.raises(CatalogError, match="no such OpenDSS file"):
        local_network(tmp_path / "missing.dss")


HEAD = "Clear\nNew Circuit.c basekv=0.4 pu=1.0 phases=3 bus1=src\n"
LINE = "New Line.l1 bus1=src bus2=b phases=3 length=1\n"


@pytest.mark.parametrize(
    ("include", "followed"),
    [
        ("Redirect sub/line.dss", True),
        ("  REDIRECT   sub/line.dss  ! a comment", True),
        ("red sub/line.dss", True),  # abbreviated
        ("c sub/line.dss", True),  # Compile
        ("Redirect sub\\line.dss", True),
        ('Redirect "sub/my line.dss"', True),
        ("Redirect 'sub/line.dss'", True),
        ("Redirect (sub/line.dss)", True),
        ("Redirect [sub/line.dss]", True),
        ("Redirect {sub/line.dss}", True),
        ("Redirect File = sub/line.dss", True),
        ("Redirect sub/line.dss, more", True),
        ("Redirect ../up/line.dss", True),
        ("! Redirect sub/line.dss", False),
        ("// Redirect sub/line.dss", False),
        ("/*\nRedirect sub/line.dss\n*/", False),
        ("/* one line */ Redirect sub/line.dss", False),  # the whole line is the comment
    ],
)
def test_the_fingerprint_follows_what_the_engine_includes(
    tmp_path: Path, include: str, followed: bool
) -> None:
    """Each spelling is checked against the engine: it adds ``Line.l1`` exactly when the
    fingerprint covers the included file."""
    folder = tmp_path / "m"
    files = {"master.dss": HEAD + include + "\n", "sub/line.dss": LINE, "sub/my line.dss": LINE}
    master = write_circuit(folder, files)
    write_circuit(tmp_path / "up", {"line.dss": LINE})
    ctx = DssContext.new()
    ctx.load(master)
    assert ("l1" in ctx.api.Lines.AllNames()) is followed
    assert (circuit_sha256(master) != sha256(master)) is followed


def test_a_master_with_a_byte_order_mark(tmp_path: Path) -> None:
    """A UTF-8 BOM before the master's first include: followed, and kept at the start of a cut.
    The fingerprint hashes the cut bytes, BOM included, not the lines after the cut."""
    files = {"head.dss": HEAD, "sub/line.dss": LINE}
    master = write_circuit(tmp_path / "m", files, master="head.dss").with_name("master.dss")
    master.write_bytes(b"\xef\xbb\xbfRedirect head.dss\nRedirect sub/line.dss\nSolve\n")
    cut = master_cut(master, "solve")
    assert cut.startswith(b"\xef\xbb\xbf")  # the BOM stays at the start of the cut
    listing = {"master.dss": hashlib.sha256(cut).hexdigest()}
    listing.update({name: sha256(master.parent / name) for name in files})
    expected = hashlib.sha256(format_manifest(listing).encode()).hexdigest()
    network, source = local_network(master, "bom", master_stop_before="solve")
    assert source.manifest_sha256 == expected
    for compile_ in (lambda ctx: ctx.load(master), lambda ctx: compile_network(ctx, network)):
        ctx = DssContext.new()
        compile_(ctx)
        assert ctx.api.Lines.AllNames() == ["l1"]


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
def test_a_non_ascii_include_is_followed_as_the_engine_opens_it(
    tmp_path: Path, encoding: str
) -> None:
    """``Redirect línea.dss`` in a UTF-8 master, or in a legacy Latin-1 one naming its file by
    those bytes: the engine opens the file the bytes name, and the fingerprint covers it; a cut
    finds its line in either."""
    name = "línea.dss".encode(encoding)
    folder = tmp_path / "m"
    folder.mkdir()
    master = folder / "master.dss"
    master.write_bytes(HEAD.encode() + b"Redirect " + name + b"\nSolve\n")
    included = folder / os.fsdecode(name)  # by the same bytes
    included.write_text(LINE, encoding="utf-8")
    ctx = DssContext.new()
    ctx.load(master)
    assert ctx.api.Lines.AllNames() == ["l1"]
    listing = {"master.dss": sha256(master), os.fsdecode(name): sha256(included)}
    text = format_manifest(listing).encode("utf-8", "surrogateescape")
    _, source = local_network(master, network_id="local/test")
    assert source.manifest_sha256 == hashlib.sha256(text).hexdigest()
    _, cut = local_network(master, network_id="local/test", master_stop_before="Redirect línea.dss")
    assert cut.manifest_sha256 == hashlib.sha256(HEAD.encode()).hexdigest()  # cut bytes alone


def test_the_fingerprint_of_a_circuit(tmp_path: Path) -> None:
    """One file: its SHA-256. Several: the listing of every file the master reaches, by path
    relative to the master's folder, nested, after a ``Compile`` from the compiled file's
    folder, each file once (cycles), up to ``master_stop_before``."""
    single = write_circuit(tmp_path / "one", LATERAL)
    assert circuit_sha256(single) == sha256(single)
    files = {
        "master.dss": HEAD + "Compile sub/a.dss\nRedirect b.dss\nredirect after.dss\n",
        "sub/a.dss": "Redirect a2.dss\nRedirect ../master.dss\n",  # a cycle back to the master
        "sub/a2.dss": LINE,
        "sub/b.dss": "! after the Compile: sub/b.dss, not b.dss\n",
        "b.dss": "! never read\n",
    }
    master = write_circuit(tmp_path / "m", files)
    cut = master_cut(master, "Redirect After.dss")  # the master's digest is of the cut bytes
    listing = {name: sha256(master.parent / name) for name in files if name != "b.dss"}
    listing["master.dss"] = hashlib.sha256(cut).hexdigest()
    expected = hashlib.sha256(format_manifest(listing).encode()).hexdigest()
    assert circuit_sha256(master, "Redirect After.dss") == expected  # after.dss does not exist
    with pytest.raises(CatalogError, match=r"included file 'after\.dss' not found"):
        circuit_sha256(master)
    with pytest.raises(CatalogError, match="occurs 0 times"):
        local_network(master, master_stop_before="redirect other.dss")
    _, source = local_network(master, master_stop_before="Redirect After.dss")
    assert source.manifest_sha256 == expected
    (master.parent / "b.dss").write_text("! still never read\n")
    assert circuit_sha256(master, "Redirect After.dss") == expected
    with master.open("a") as f:  # an edit after the cut line changes nothing, and an include
        f.write("! edited after the cut\nRedirect ghost.dss\n")  # after it is not followed
    assert circuit_sha256(master, "Redirect After.dss") == expected
    (master.parent / "sub" / "a2.dss").write_text(LINE + "! edited\n")
    assert circuit_sha256(master, "Redirect After.dss") != expected


def test_the_config_resolves_custom_masters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    master = write_circuit(tmp_path / "nets" / "a", TWO_BUS)
    path = tmp_path / "nets" / "config.yaml"
    path.write_text(
        "dataset_name: own\n"
        "networks:\n"
        "  include: ['mine/*', ieee13]\n"
        "  custom:\n"
        "    - {id: mine/a, master: a/master.dss, nominal_kv_ln: {0.4: 0.23}, license: CC0-1.0}\n"
        "scenarios: {n_scenarios_per_variant: 1}\n"
        "settings: {seed: 1}\n"
    )
    config = load_config(path)  # relative to the config file's folder
    (custom,) = config.networks.custom
    assert custom.master == str(master)
    assert custom.nominal_kv_ln == {0.4: 0.23}
    monkeypatch.chdir(tmp_path / "nets")  # a mapping: relative to the working directory
    assert validate_config(data({"id": "mine/a", "master": "a/master.dss"})).networks.custom[
        0
    ].master == str(master)
    catalog = network_catalog(config.networks, load_catalog())
    assert [s.network_id for s in select_networks(config.networks, catalog)] == [
        "ieee13",
        "mine/a",
    ]
    assert catalog.network("mine/a").nominal_kv_ln == {0.4: 0.23}
    assert catalog.source_of(catalog.network("mine/a")).license == "CC0-1.0"
    stored = config.model_dump(mode="json")["networks"]["custom"][0]
    assert stored["master"] == str(master)  # the manifest keeps the absolute path


def test_the_config_reports_every_bad_custom_network(tmp_path: Path) -> None:
    master = write_circuit(tmp_path / "a", TWO_BUS)
    missing = tmp_path / "nope.dss"
    assert issues(data({"id": "x", "master": str(missing)})) == [
        f"networks.custom[0]: {missing}: no such OpenDSS file",
        "networks.include[0]: 'x' matches no catalog network",  # every problem at once
    ]
    assert issues(data({"id": "ieee13", "master": str(master)})) == [
        "networks.custom[0]: 'ieee13' is the id of a catalog network"
    ]
    assert issues(data({"id": "x", "master": str(master)}, {"id": "x", "master": str(master)})) == [
        "networks: custom network ids must be unique, got ['x'] twice"
    ]
    for bad in ("../x", "/x", "x@kron", "x/*", "a//b"):
        [issue] = issues(data({"id": bad, "master": str(master)}, include=["ieee13"]))
        assert issue.startswith("networks.custom[0].id: String should match pattern"), issue
    assert issues(data({"id": "x", "master": str(master)}, include=["y*"])) == [
        "networks.include[0]: 'y*' matches no catalog network"
    ]


def test_generate_records_the_local_provenance(tmp_path: Path) -> None:
    master = write_circuit(tmp_path / "nets" / "a", TWO_BUS)
    custom = {"id": "own/a", "master": str(master), "license": "CC0-1.0", "citation": "Us (2026)"}
    config = validate_config(data(custom))
    out = tmp_path / "out"
    generate(config, out, root=tmp_path / "cache")  # nothing cached, nothing fetched
    (row,) = read_table(out / "catalog" / "networks").to_pylist()
    assert {k: row[k] for k in ("network_id", "source", "original_format", "license")} == {
        "network_id": "own/a",
        "source": "local",
        "original_format": "opendss",
        "license": "CC0-1.0",
    }
    assert (row["citation"], row["source_sha256"]) == ("Us (2026)", two_bus_sha256(master.parent))
    assert set(DatasetReader(out).meta["pf_status"].to_pylist()) == {"converged"}
    text = master.read_text()
    with master.open("a") as f:  # the master changes: resuming would mix two circuits
        f.write("! edited\n")
    with pytest.raises(GenerationError, match=r"own/a: master .* changed since"):
        generate(config, out, root=tmp_path / "cache")
    master.write_text(text)
    generate(config, out, root=tmp_path / "cache")  # the same circuit again: resumes
    with (master.parent / "lines" / "line.dss").open("a") as f:  # so does a file it redirects to
        f.write("! edited\n")
    with pytest.raises(GenerationError, match=r"own/a: master .* changed since"):
        generate(config, out, root=tmp_path / "cache")


OPEN_DELTA = {
    "1.2.3": [("a", "b"), ("b", "c")],
    "3.1.2": [("c", "a"), ("a", "b")],
    "1.3.2": [("a", "c"), ("c", "b")],
}
"""OpenDSS's branches of ``phases=2 conn=delta`` on ``load.<nodes>``: consecutive conductors."""


def two_phase(master: Path, bus: str, conn: str) -> None:
    """``TWO_BUS``'s load on two phases (``bus1=load.<bus>``, ``conn``), and a disabled one."""
    master.write_text(
        master.read_text()
        .replace("load.1.2.3 phases=3", f"load.{bus} phases=2")
        .replace("conn=wye", f"conn={conn}")
        + "New Load.off bus1=load.1.2.3 phases=2 conn=delta kV=0.4 kW=1 enabled=no\n"
    )


def conductors(sc: Any, branches: list[tuple[int, int]]) -> list[tuple[str, str]]:
    nodes = sc.variant.model.nodes
    return [(nodes[p].conductor, "0" if q < 0 else nodes[q].conductor) for p, q in branches]


def graph_devices(out: Path) -> list[list[tuple[str, int]]]:
    """Per labelled scenario, the connection and number of branches of each unit of its factor
    graph (the source left out), every graph meeting KCL at its stored voltages within 1e-6,
    loaded in batches and the last one alone."""
    from gridfm_datakit_distr.views.factor_graph import (
        CONNECTIONS,
        FactorGraphDataset,
        kcl_residual,
    )

    dataset, found = FactorGraphDataset(out), []
    for g in [*dataset, dataset[len(dataset) - 1]]:
        assert kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu).backward() <= 1e-6
        dev = g.static.devices
        pairs = zip(dev.connection[:-1], dev.n_branches[:-1], strict=True)
        found.append([(CONNECTIONS[c], int(n)) for c, n in pairs])
    assert found[-1] == found[-2]
    return found[:-1]


@pytest.mark.parametrize(
    ("bus", "zip_loads"), [("1.2.3", False), ("3.1.2", True), ("1.3.2", False)]
)
def test_two_phase_delta_loads_generate_with_their_two_branches(
    tmp_path: Path, bus: str, zip_loads: bool
) -> None:
    """``generate`` and ``--dry-run`` take an open delta (``phases=2 conn=delta`` on three
    conductors). The dataset keeps its phases and connection, reads its two branches between
    consecutive conductors in OpenDSS's order, and replays the stored voltages within 1e-6 pu."""
    from gridfm_datakit_distr.validate.closed_loop import closed_loop

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    two_phase(master, bus, "delta")
    raw = data({"id": "own/a", "master": str(master)})
    raw["pv"] = {"penetration": 0.0}
    if zip_loads:
        raw["loads"] = {"zip": {}}
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(raw))
    args = ["generate", str(path), "--data-dir", str(tmp_path / "data"), "--cache", str(tmp_path)]
    dry = CliRunner().invoke(app, [*args, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "own/a: 6 nodes, 1 customers" in dry.output
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    out = tmp_path / "data" / "own"
    elements = read_table(out / "variants" / "elements").to_pylist()
    assert {(r["n_phases"], r["is_delta"]) for r in elements if r["name"] == "Load.ld"} == {
        (2, True)
    }
    assert {r["n_phases"] for r in elements if r["element_class"] != "load"} == {None}
    reader = DatasetReader(out)
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    for sc in reader.scenarios(reader.meta["scenario_id"].to_pylist()):
        (branches,) = sc.variant.branches.values()
        assert conductors(sc, branches) == OPEN_DELTA[bus]
        assert bool(sc.variant.zip) == zip_loads
        assert closed_loop(sc).max_dv_pu < 1e-6
    assert graph_devices(out) == [[("delta", 2)]] * reader.meta.num_rows  # no DER rows


@pytest.mark.parametrize(
    ("bus", "phases", "conn", "pairs", "code"),
    [
        ("1.2", 1, "delta", [("a", "b")], "p2p"),
        ("1.2.0", 2, "wye", [("a", "0"), ("b", "0")], "wye_g"),
        ("2.1.3", 2, "wye", [("b", "c"), ("a", "c")], "p2p"),  # star on phase c
        ("1.2.3", 3, "delta", [("a", "b"), ("b", "c"), ("c", "a")], "delta"),
        ("1.2.0", 3, "delta", [("a", "b"), ("b", "0"), ("a", "0")], "delta"),  # closed by ground
        ("1.0.2", 2, "delta", [("a", "0"), ("b", "0")], "delta"),  # open, ground between
    ],
)
def test_supported_load_connections_round_trip(
    tmp_path: Path, bus: str, phases: int, conn: str, pairs: list[tuple[str, str]], code: str
) -> None:
    """Each connection keeps OpenDSS's branches in their order, a branch from ground turned to
    end on it; the dataset replays, and the factor graph gives the unit its connection (a delta
    stays one whatever closes it) and meets KCL."""
    from gridfm_datakit_distr.validate.closed_loop import closed_loop

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    master.write_text(
        master.read_text()
        .replace("load.1.2.3 phases=3", f"load.{bus} phases={phases}")
        .replace("conn=wye", f"conn={conn}")
        + "New Load.off bus1=load.1.2.3 phases=2 conn=delta kV=0.4 enabled=no\n"
    )
    if (phases, conn) == (2, "wye") and bus.endswith(".3"):  # its star on phase c: rated kV / √3
        master.write_text(master.read_text().replace("phases=2 kV=0.4", "phases=2 kV=0.69282"))
    raw = data({"id": "own/a", "master": str(master)})
    raw["pv"] = {"penetration": 0.0}
    if conn == "delta" and "0" in bus.split("."):  # a branch to ground at 0.58 of the rated
        raw["networks"]["load_vminpu"] = 0.5
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    reader = DatasetReader(out)
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    for sc in reader.scenarios(reader.meta["scenario_id"].to_pylist()):
        (branches,) = sc.variant.branches.values()
        assert conductors(sc, branches) == pairs
        assert closed_loop(sc).max_dv_pu < 1e-6
    assert graph_devices(out) == [[(code, len(pairs))]] * reader.meta.num_rows


@pytest.mark.parametrize(
    ("bus", "phases", "pairs"),
    [
        ("1.2", 2, [("a", "b"), ("b", "0")]),
        ("1.2.0", 3, [("a", "b"), ("b", "0"), ("a", "0")]),
    ],
)
def test_a_delta_with_a_conductor_to_ground_meets_its_window(
    tmp_path: Path, bus: str, phases: int, pairs: list[tuple[str, str]]
) -> None:
    """``bus1=load.1.2 phases=2 conn=delta`` puts the third conductor on ground: OpenDSS's
    branches A-B and B-ground (``load.1.2.0 phases=3``: and ground-A, turned round). At a source
    of 1 pu a branch to ground has the phase voltage, 0.58 of the delta's rated one, below the
    default voltage window (0.6): OpenDSS turns the load into an impedance and every scenario is
    ``off_setpoint``. With the window widened to 0.5 they converge and replay, the PV unit placed
    on the load a delta on the same conductors."""
    from gridfm_datakit_distr.validate.closed_loop import closed_loop

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    master.write_text(
        master.read_text()
        .replace("load.1.2.3 phases=3", f"load.{bus} phases={phases}")
        .replace("conn=wye", "conn=delta")
    )
    raw = data({"id": "own/a", "master": str(master)})
    raw["pv"] = {"penetration": 1.0, "kwp": 3.0}
    raw["scenarios"]["source_voltage_pu"] = 1.0
    generate(validate_config(raw), tmp_path / "narrow")
    assert set(DatasetReader(tmp_path / "narrow").meta["pf_status"].to_pylist()) == {"off_setpoint"}
    raw["networks"]["load_vminpu"] = 0.5
    generate(validate_config(raw), tmp_path / "wide")
    reader = DatasetReader(tmp_path / "wide")
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    for sc in reader.scenarios(reader.meta["scenario_id"].to_pylist()):
        assert len(sc.variant.branches) == 2  # the load and its PV unit
        for branches in sc.variant.branches.values():
            assert conductors(sc, branches) == pairs
        assert closed_loop(sc).max_dv_pu < 1e-6


@pytest.mark.parametrize(
    ("bus", "phases", "pairs", "zip_loads"),
    [
        ("3.1.2", 2, OPEN_DELTA["3.1.2"], False),
        ("1.2.0", 3, [("a", "b"), ("b", "0"), ("a", "0")], True),  # closed by ground
        ("1.0.2", 2, [("a", "0"), ("b", "0")], True),  # open, ground between its phases
    ],
)
def test_units_on_a_delta_customer_replay_and_dispatch(
    tmp_path: Path, bus: str, phases: int, pairs: list[tuple[str, str]], zip_loads: bool
) -> None:
    """PV units and a dispatchable generator placed on delta customers are deltas on the same
    conductors: their branches replay with the loads' (closed loop and factor graph within the
    stored precision, each unit a delta), and the OPF dispatches them and passes OpenDSS's
    verification. A branch to ground has 0.58 of the delta's rated voltage: the window is 0.5."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.validate.closed_loop import closed_loop

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    master.write_text(
        master.read_text()
        .replace("load.1.2.3 phases=3", f"load.{bus} phases={phases}")
        .replace("conn=wye", "conn=delta")
    )
    with master.open("a") as f:  # Load.ld, the 4th customer by name, gets the generator
        for name, nodes in (("la", "2.3.1"), ("lb", "1.3.2"), ("lc", "1.2.3")):
            f.write(f"New Load.{name} bus1=load.{nodes} phases=2 conn=delta kV=0.4 kW=2 kvar=1\n")
    raw = data({"id": "own/a", "master": str(master)})
    raw["pv"] = {"penetration": 1.0, "kwp": 3.0}
    raw["dg"] = {}
    raw["opf"] = {}
    raw["networks"]["load_vminpu"] = 0.5
    if zip_loads:
        raw["loads"] = {"zip": {}}
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    units = {
        r["name"]: (r["n_phases"], r["is_delta"])
        for r in read_table(out / "variants" / "elements").to_pylist()
        if r["element_class"] in ("load", "generator")
    }
    mine = {"Load.ld", "Generator.pv_ld", "Generator.dg_ld"}
    assert {units[n] for n in mine} == {(phases, True)}
    assert {v for n, v in units.items() if n not in mine} == {(2, True)}
    reader = DatasetReader(out)
    ids = reader.meta["scenario_id"].to_pylist()
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    for sc in reader.scenarios(ids):
        model = sc.variant.model
        assert len(sc.variant.branches) == len(units)
        assert bool(sc.variant.zip) == zip_loads
        for idx, branches in sc.variant.branches.items():
            if model.elements[idx].name in mine:
                assert conductors(sc, branches) == pairs
            else:
                x = model.elements[idx].terminals[0]
                assert branches == [(x[0], x[1]), (x[1], x[2])]
        assert closed_loop(sc).max_dv_pu < 1e-6
    opf = read_table(out / "opf" / "opf_meta").to_pylist()
    assert {r["opf_status"] for r in opf} & {"Solve_Succeeded"}
    assert all(r["verified"] for r in opf)
    graphs = graph_devices(out)
    assert len(graphs) == len(ids)
    for devices in graphs:  # in element order: ld, la, lb, lc, then the placed units
        assert {code for code, _ in devices} == {"delta"}
        assert sorted(n for _, n in devices) == sorted(p for p, _ in units.values())


def test_volt_var_on_an_open_delta_pv_unit_replays(tmp_path: Path) -> None:
    """Volt-var and volt-watt read the mean of the unit's two branch voltages: the stored
    set-points are on their curves and solving the controls again lands on them."""
    from gridfm_datakit_distr.validate.closed_loop import closed_loop, droop_check

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    two_phase(master, "1.2.3", "delta")
    raw = data({"id": "own/a", "master": str(master)})
    raw["pv"] = {
        "penetration": 1.0,
        "kwp": 6.0,
        "reactive": {"mode": "volt_var"},
        "volt_watt": {},
        "reactive_threshold": 0.0,
    }
    raw["scenarios"]["source_voltage_pu"] = 1.06
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    reader = DatasetReader(out)
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    for sc in reader.scenarios(reader.meta["scenario_id"].to_pylist()):
        assert closed_loop(sc).max_dv_pu < 1e-6
        d = droop_check(reader, sc)
        assert d.residual < 1e-5
        assert d.max_dv_pu < 1e-6
        assert d.max_dpq < 1e-5


OWN_GENERATORS = """\
New Generator.pv_native bus1=load.1.2.3 phases=3 kV=0.4 kW=3 kvar=1.5 kVA=5 model=1
New Generator.d2 bus1=load.1.2 phases=2 conn=delta kV=0.4 kW=2 kvar=-0.5 model=1 vminpu=0.5
New Generator.off bus1=load.1.2.3 phases=3 kV=0.4 kW=5 kvar=1 enabled=no
"""
"""A network's own generators: a wye named like a placed PV unit (``kVA`` set), an open delta
whose branch to ground has 0.58 of its rated voltage (its own window; ``kVA`` OpenDSS's
default, 1.2 kW) and a disabled one."""
OWN_ROWS = {
    "Generator.d2": ("generator", 2000.0, -500.0, 2000.0, 2400.0, None),
    "Generator.pv_native": ("generator", 3000.0, 1500.0, 3000.0, 5000.0, None),
}
"""Their ``scenarios/der`` rows, after the placed units: type, ``p_w``, ``q_var``,
``p_avail_w``, ``s_rated_va``, ``tripped``."""


def der_rows(out: Path) -> dict[int, list[tuple[str, tuple[Any, ...]]]]:
    """Per scenario, in stored order: each ``scenarios/der`` row's element name and values."""
    reader = DatasetReader(out)
    variant = dict(zip(reader.meta["scenario_id"].to_pylist(),
                       reader.meta["variant_id"].to_pylist(), strict=True))  # fmt: skip
    found: dict[int, list[tuple[str, tuple[Any, ...]]]] = {}
    for r in read_table(out / "scenarios/der").to_pylist():
        name = reader.variant(variant[r["scenario_id"]]).model.elements[r["element_idx"]].name
        values = ("der_type", "p_w", "q_var", "p_avail_w", "s_rated_va", "tripped")
        found.setdefault(r["scenario_id"], []).append((name, tuple(r[c] for c in values)))
    return found


@pytest.mark.parametrize("penetration", [0.0, 1.0])
def test_a_networks_own_generators_replay_at_their_setpoints(
    tmp_path: Path, penetration: float
) -> None:
    """The enabled generators of the network's own files, whatever their names, are stored in
    ``scenarios/der`` after the placed units (``der_type`` ``generator``, OpenDSS's ``kW``,
    ``kvar`` and ``kVA``), with or without placed units: the stored voltages replay and the factor
    graph meets KCL. The placed units keep their rows. With the ``opf`` extra the OPF holds them
    at that output (OpenDSS ``model=1``): every scenario is labelled, or without a placed unit
    may have nothing free to move."""
    from gridfm_datakit_distr.io.manifest import Manifest
    from gridfm_datakit_distr.validate.closed_loop import closed_loop
    from gridfm_datakit_distr.views.factor_graph import DEVICE_KINDS, FactorGraphDataset

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    twin = write_circuit(tmp_path / "twin", TWO_BUS)
    master.write_text(master.read_text() + OWN_GENERATORS)
    has_opf = importlib.util.find_spec("casadi") is not None  # the config refuses opf without it
    found = {}
    for name, circuit in (("own", master), ("twin", twin)):
        raw = data({"id": "own/a", "master": str(circuit)})
        raw["pv"] = {"penetration": penetration}
        if has_opf:
            raw["opf"] = {}
        generate(validate_config(raw), tmp_path / "out" / name)
        found[name] = der_rows(tmp_path / "out" / name)
    out = tmp_path / "out" / "own"
    reader = DatasetReader(out)
    ids = reader.meta["scenario_id"].to_pylist()
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    for sid in ids:  # the placed units as without the generators, then these
        placed = found["twin"].get(sid, [])
        assert bool(placed) == bool(penetration)
        assert found["own"][sid] == [*placed, *OWN_ROWS.items()]
    assert all(closed_loop(sc).max_dv_pu < 1e-6 for sc in reader.scenarios(ids))
    graph_devices(out)  # KCL, in batches and alone
    for g in FactorGraphDataset(out):
        dev, s_base = g.static.devices, g.static.s_base_va
        own = {dev.names[d]: d for d, k in enumerate(dev.kind) if DEVICE_KINDS[k] == "generator"}
        assert set(own) == set(OWN_ROWS)
        for name, (_, p, q, *_) in OWN_ROWS.items():  # injected: drawn negative
            assert -s_base * complex(g.p0_pu[own[name]], g.q0_pu[own[name]]) == pytest.approx(
                complex(p, q)
            )
    if has_opf:
        assert Manifest.load(out).networks[0]["opf_not_supported"] is None
        meta = read_table(out / "opf/opf_meta").to_pylist()
        labels = [is_opf_label(r["opf_status"], r["verified"]) for r in meta]
        assert all(
            ok or r["opf_status"] == NO_FREE_VARIABLE for ok, r in zip(labels, meta, strict=True)
        )
        assert any(labels)


@pytest.mark.parametrize("model", [3, 7])
def test_a_generator_not_at_constant_power_keeps_the_network_outside_the_opf(
    tmp_path: Path, model: int
) -> None:
    """A network's own generator at OpenDSS ``model=3`` (regulating its voltage) or ``model=7``
    (current-limited below its ``vminpu``) does not deliver the constant power the OPF would hold
    it at: the manifest's reason and every scenario name it, and the power flow is labelled as
    without ``opf``."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.io.manifest import Manifest

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    master.write_text(
        master.read_text() + OWN_GENERATORS.replace("kVA=5 model=1", f"kVA=5 model={model}")
    )
    raw = data({"id": "own/a", "master": str(master)})
    raw["opf"] = {}
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    reason = (
        f"generator of OpenDSS model={model}, not the constant power (model=1) the OPF holds it "
        "at: Generator.pv_native"
    )
    assert Manifest.load(out).networks[0]["opf_not_supported"] == reason
    meta = read_table(out / "opf/opf_meta").to_pylist()
    assert {(r["opf_status"], r["opf_message"]) for r in meta} == {("not_supported", reason)}
    assert len(DatasetReader(out).meta["pf_status"]) == len(meta)


CANNOT_STORE = ") has a branch the dataset cannot store"


@pytest.mark.parametrize(
    ("command", "refusal"),
    [
        # ground in a phase's place
        ("Edit Load.ld phases=2 conn=wye bus1=load.0.1.2 kV=0.69282", CANNOT_STORE),
        # a branch a to a
        ("New Generator.g bus1=load.1.1.2 phases=2 conn=delta kV=0.4 kW=1", CANNOT_STORE),
        ("New PVSystem.p bus1=load.1.1.2 phases=2 conn=delta kV=0.4 kVA=2 Pmpp=1", CANNOT_STORE),
        ("New Storage.s bus1=load.0.1.2 phases=2 kV=0.4 kWrated=1 kWhrated=2", CANNOT_STORE),
        # a PV system or storage unit whose power does not split equally over its branches
        ("New PVSystem.p bus1=load.1.2.3 phases=3 kV=0.4 kVA=2 Pmpp=1 model=2",
         "PVSystem.p has model=2 balanced=no: a PV system or storage unit needs model=1"),
        ("New Storage.s bus1=load.1.2.3 phases=3 kV=0.4 kWrated=1 kWhrated=2 balanced=yes",
         "Storage.s has model=1 balanced=yes: a PV system or storage unit needs model=1"),
        # a three-phase generator whose currents OpenDSS balances: its total meets its set point
        ("New Generator.g bus1=load.1.2.3 phases=3 kV=0.4 kW=1 kvar=0.1 model=7 balanced=yes",
         "Generator.g has model=7 balanced=yes: a three-phase generator"),
    ],
)  # fmt: skip
def test_generate_refuses_a_unit_the_dataset_cannot_store(
    tmp_path: Path, command: str, refusal: str
) -> None:
    """A unit whose branches the dataset cannot store, or a PV system, storage unit or generator
    whose power does not split equally over them, stops ``generate`` and ``--dry-run`` with its
    network, name and connection or model, before anything is written: a new dataset gets
    nothing, not even a manifest, so the corrected config (another config hash) then generates
    there without ``--overwrite``; an earlier one stays as it was under ``--overwrite``."""
    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    raw = data({"id": "own/a", "master": str(master)})
    raw["networks"]["load_vminpu"] = 0.5
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(raw))
    args = ["generate", str(path), "--cache", str(tmp_path)]
    result = CliRunner().invoke(app, [*args, "--data-dir", str(tmp_path / "data")])
    assert result.exit_code == 0, result.output
    before = listing(tmp_path / "data")
    raw["networks"]["custom"][0]["extra_commands"] = [command]
    path.write_text(json.dumps(raw))
    for data_dir, extra in (("data", ["--dry-run"]), ("data", ["--overwrite"]), ("new", [])):
        result = CliRunner().invoke(app, [*args, "--data-dir", str(tmp_path / data_dir), *extra])
        assert result.exit_code == 1, result.output
        assert "error: own/a: " in result.output
        assert refusal in " ".join(result.output.split())  # the console wraps long lines
    assert listing(tmp_path / "data") == before
    assert not (tmp_path / "new" / "own" / "manifest.json").exists()
    raw["networks"]["custom"][0]["extra_commands"] = []  # corrected
    path.write_text(json.dumps(raw))
    result = CliRunner().invoke(app, [*args, "--data-dir", str(tmp_path / "new")])
    assert result.exit_code == 0, result.output
    assert listing(tmp_path / "data") == before


def test_changed_local_profiles_are_read_again(tmp_path: Path) -> None:
    master = write_circuit(tmp_path / "circuit", PROFILED)
    raw = data({"id": "own/a", "master": str(master)})
    raw.update(loads={"provider": "network_loadshapes"}, pv={"penetration": 0.0})
    config = validate_config(raw)

    def series(out: Path) -> list[float]:
        reader = DatasetReader(out)
        return [
            sc.s_drawn[e.idx].real
            for sc in reader.scenarios([0, 1, 2])
            for e in sc.variant.model.elements
            if e.name.lower() == "load.a"
        ]

    first, fresh = tmp_path / "first", tmp_path / "fresh"
    generate(config, first)
    original = series(first)
    assert len(original) == 3
    assert min(original) > 0
    master.write_text(master.read_text().replace("mult=(1 2 3 4 5 6)", "mult=(2 4 6 8 10 12)"))
    generate(config, fresh)
    assert series(fresh) == [2 * p for p in original]


def test_overwrite_restarts_only_when_the_circuit_changes(tmp_path: Path) -> None:
    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    raw = data({"id": "own/a", "master": str(master)})
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    marker = out / "keep-on-resume"
    marker.touch()
    raw["settings"]["overwrite"] = True
    config = validate_config(raw)
    generate(config, out)
    assert marker.exists()
    line = master.parent / "lines" / "line.dss"
    line.write_text(line.read_text() + "\n! circuit changed\n")
    generate(config, out)
    assert not marker.exists()
    (row,) = read_table(out / "catalog/networks").to_pylist()
    assert row["source_sha256"] == two_bus_sha256(master.parent)


def test_source_draws_are_stored_even_without_loads(tmp_path: Path) -> None:
    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    master.write_text(
        "".join(
            line for line in master.read_text().splitlines(True) if not line.startswith("New Load.")
        )
    )
    raw = data({"id": "own/a", "master": str(master)})
    raw["scenarios"]["source_voltage_pu"] = 1.02
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    reader = DatasetReader(out)
    assert read_table(out / "scenarios/loads").num_rows == 0
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    assert reader.meta["source_v_pu"].to_pylist() == pytest.approx([1.02] * reader.meta.num_rows)
    assert set(reader.meta["source_u2"].to_pylist()) == {0.0}


@pytest.mark.parametrize("availability", [0.0, 1.0])
def test_volt_var_replays_with_custom_nominal_voltages(tmp_path: Path, availability: float) -> None:
    from gridfm_datakit_distr.validate.closed_loop import droop_check

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    raw = data({"id": "own/a", "master": str(master), "nominal_kv_ln": {0.4: 0.23}})
    raw["pv"] = {
        "penetration": 1.0,
        "reactive": {"mode": "volt_var"},
        "availability": availability,
        "reactive_threshold": 0.0,
    }
    raw["scenarios"]["source_voltage_pu"] = 1.05
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    reader = DatasetReader(out)
    sc = next(reader.scenarios([0]))
    assert sc.pf_status == "converged"
    q = read_table(out / "scenarios/der")["q_var"].to_pylist()
    assert any(q) == bool(availability)
    assert droop_check(reader, sc).max_dv_pu < 1e-6


def listing(folder: Path) -> dict[str, tuple[int, bytes]]:
    return {p.relative_to(folder).as_posix(): (p.stat().st_mode, p.read_bytes() if p.is_file()
            else b"") for p in sorted(folder.rglob("*"))}  # fmt: skip


@pytest.mark.parametrize("read_only", [False, True])
def test_a_cut_custom_master_leaves_its_folder_as_it_is(tmp_path: Path, read_only: bool) -> None:
    """``master_stop_before`` on a custom network: the cut is not written next to the master,
    and the run writes nothing under the master's folder (the engine's DataPath), writable or
    read-only."""
    if read_only and (os.name != "posix" or os.geteuid() == 0):
        pytest.skip("needs a read-only folder")
    files = {**TWO_BUS, "master.dss": TWO_BUS["master.dss"] + "Redirect monitors.dss\nSolve\n"}
    master = write_circuit(tmp_path / "nets" / "a", files)
    custom = {"id": "own/a", "master": str(master), "master_stop_before": "redirect MONITORS.dss"}
    folders = [master.parent, master.parent / "lines"]
    for path in [*sorted(master.parent.rglob("*"), reverse=True), master.parent]:
        path.chmod((0o555 if path in folders else 0o444) if read_only else path.stat().st_mode)
    before = listing(tmp_path / "nets")
    try:
        out = tmp_path / "out"
        generate(validate_config(data(custom)), out, root=tmp_path / "cache")
        (row,) = read_table(out / "catalog" / "networks").to_pylist()
        # the fingerprint is of the cut bytes: the uncut twin circuit's, the extra lines after
        # the cut (the monitors redirect, the Solve) counting for nothing
        twin = write_circuit(tmp_path / "twin", TWO_BUS)
        assert row["source_sha256"] == circuit_sha256(twin) == two_bus_sha256(twin.parent)
        assert set(DatasetReader(out).meta["pf_status"].to_pylist()) == {"converged"}
        assert listing(tmp_path / "nets") == before
    finally:
        for path in [master.parent, *master.parent.rglob("*")]:
            path.chmod(0o755 if path.is_dir() else 0o644)


def test_the_cli_inspects_validates_and_generates_a_dss_file(tmp_path: Path) -> None:
    master = write_circuit(tmp_path / "feeder1", TWO_BUS)
    runner = CliRunner()
    result = runner.invoke(app, ["inspect", str(master)])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("feeder1/master (local; licence: custom)\n")
    assert f"master: {master}\n" in result.output
    assert result.output.endswith("checks: all pass\n")
    result = runner.invoke(app, ["validate", str(master), "--out", str(tmp_path / "v")])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("feeder1/master: pass")
    report = json.loads((tmp_path / "v" / "feeder1" / "master.json").read_text())
    assert report["network_id"] == "feeder1/master"
    result = runner.invoke(app, ["inspect", str(tmp_path / "none.dss")])
    assert result.exit_code == 2
    assert "no such OpenDSS file" in result.output
    path = tmp_path / "feeder1" / "config.yaml"
    path.write_text(
        "dataset_name: own\nnetworks: {include: [mine], custom: [{id: mine, master: master.dss}]}\n"
        "variants: {n_variants: 1}\nscenarios: {n_scenarios_per_variant: 2}\n"
        "settings: {seed: 3, num_processes: 1}\n"
    )
    args = ["generate", str(path), "--data-dir", str(tmp_path / "data"), "--cache", str(tmp_path)]
    result = runner.invoke(app, [*args, "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "  mine: " in result.output
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "data" / "own" / "catalog" / "networks.parquet").is_file()


def representation_catalog(root: Path) -> Catalog:
    """``t/f``: a four-wire model and a three-wire (``kron``) one, fetched under ``root``."""
    write_circuit(root / "src" / "four", FOUR_WIRE)
    write_circuit(root / "src" / "kron", LATERAL)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    (root / "src" / MARKER).write_text(json.dumps({"manifest_sha256": source.manifest_sha256}))
    representations = {"explicit": "four/master.dss", "kron": "kron/master.dss"}
    network = Network(
        id="t/f", source="src", master="four/master.dss", representations=representations
    )
    return Catalog(sources={"src": source}, networks={"t/f": network})


def test_the_cli_takes_a_representation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: representation_catalog(tmp_path))
    runner = CliRunner()
    cache = ["--cache", str(tmp_path)]
    result = runner.invoke(app, ["inspect", "t/f@kron", *cache])
    assert result.exit_code == 0, result.output
    assert "master: kron/master.dss\n" in result.output
    out = tmp_path / "v"
    result = runner.invoke(app, ["validate", "t/f", "t/f@kron", "--out", str(out), *cache])
    assert result.exit_code == 0, result.output
    assert [line.split(":")[0] for line in result.output.splitlines()[:2]] == ["t/f", "t/f@kron"]
    reports = {p.relative_to(out).as_posix() for p in out.rglob("*.json")}
    assert reports == {"t/f.json", "t/f@kron.json"}  # no collision
    kron = json.loads((out / "t" / "f@kron.json").read_text())
    assert kron["network_id"] == "t/f@kron"
    result = runner.invoke(app, ["inspect", "t/f@other", *cache])
    assert result.exit_code == 2
    assert "no representation 'other'" in result.output
    result = runner.invoke(app, ["validate", "t/f@other", *cache])
    assert result.exit_code == 2
    assert "unknown network or source 't/f@other'" in result.output


def test_a_master_path_with_parent_segments_is_normalized(tmp_path: Path) -> None:
    """``..`` segments in a custom master collapse (:func:`os.path.normpath`): the same circuit
    spelled two ways stores the same master and hashes the same config."""
    from gridfm_datakit_distr.io.manifest import config_hash

    master = write_circuit(tmp_path / "nets" / "a", TWO_BUS)
    straight = validate_config(data({"id": "mine/a", "master": str(master)}))
    dotted = validate_config(
        data({"id": "mine/a", "master": str(master.parent / "sub" / ".." / "master.dss")})
    )
    assert dotted.networks.custom[0].master == straight.networks.custom[0].master == str(master)
    assert config_hash(dotted.model_dump(mode="json")) == config_hash(
        straight.model_dump(mode="json")
    )


def test_an_indented_block_comment_hides_its_includes(tmp_path: Path) -> None:
    """An indented ``/*`` opens a block comment too: the includes inside it are not followed (a
    ``Redirect`` to a missing file inside the comment is not an error)."""
    files = {
        "master.dss": "Clear\n  /* comment\nRedirect ghost.dss\n  */\nRedirect lines/line.dss\n",
        "lines/line.dss": LINE,
    }
    master = write_circuit(tmp_path / "m", files)
    listing = {name: sha256(master.parent / name) for name in files}
    expected = hashlib.sha256(format_manifest(listing).encode()).hexdigest()
    assert circuit_sha256(master) == expected
