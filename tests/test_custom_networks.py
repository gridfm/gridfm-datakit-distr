"""Custom networks: local OpenDSS circuits outside the catalog, in the config
(``networks.custom``), in ``generate`` and its ``catalog/networks`` provenance, and in the CLI's
``inspect`` and ``validate`` (a ``.dss`` path; a catalog id with ``@<representation>``)."""

from __future__ import annotations

import hashlib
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
)
from gridfm_datakit_distr.networks.compile import compile_network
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
    """A UTF-8 BOM before the master's first include: followed, and kept at the start of a cut."""
    files = {"head.dss": HEAD, "sub/line.dss": LINE}
    master = write_circuit(tmp_path / "m", files, master="head.dss").with_name("master.dss")
    master.write_bytes(b"\xef\xbb\xbfRedirect head.dss\nRedirect sub/line.dss\nSolve\n")
    listing = {name: sha256(master.parent / name) for name in ("master.dss", *files)}
    expected = hashlib.sha256(format_manifest(listing).encode()).hexdigest()
    network, source = local_network(master, "bom", master_stop_before="solve")
    assert source.manifest_sha256 == expected
    for compile_ in (lambda ctx: ctx.load(master), lambda ctx: compile_network(ctx, network)):
        ctx = DssContext.new()
        compile_(ctx)
        assert ctx.api.Lines.AllNames() == ["l1"]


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
    listing = {name: sha256(master.parent / name) for name in files if name != "b.dss"}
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


def test_two_phase_delta_is_rejected_before_writing_scenarios(tmp_path: Path) -> None:
    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    raw = data({"id": "own/a", "master": str(master)})
    raw["pv"] = {"penetration": 0.0}
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    before = listing(out)
    master.write_text(
        master.read_text()
        .replace("load.1.2.3 phases=3", "load.1.2.3 phases=2")
        .replace("conn=wye", "conn=delta")
    )
    raw["settings"]["overwrite"] = True
    config = validate_config(raw)
    message = r"own/a: Load\.ld.*two-phase delta"
    with pytest.raises(GenerationError, match=message):
        generate(config, tmp_path / "new")
    assert not (tmp_path / "new" / "scenarios").exists()
    with pytest.raises(GenerationError, match=message):
        generate(config, out)
    assert listing(out) == before
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(raw))
    result = CliRunner().invoke(app, ["generate", str(path), "--dry-run"])
    assert result.exit_code == 1, result.output
    assert "two-phase delta" in result.output


@pytest.mark.parametrize(
    ("bus", "phases", "conn"), [("1.2", 1, "delta"), ("1.2.0", 2, "wye"), ("1.2.3", 3, "delta")]
)
def test_supported_load_connections_round_trip(
    tmp_path: Path, bus: str, phases: int, conn: str
) -> None:
    from gridfm_datakit_distr.validate.closed_loop import closed_loop

    master = write_circuit(tmp_path / "circuit", TWO_BUS)
    master.write_text(
        master.read_text()
        .replace("load.1.2.3 phases=3", f"load.{bus} phases={phases}")
        .replace("conn=wye", f"conn={conn}")
        + "New Load.off bus1=load.1.2.3 phases=2 conn=delta kV=0.4 enabled=no\n"
    )
    raw = data({"id": "own/a", "master": str(master)})
    raw["pv"] = {"penetration": 0.0}
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    sc = next(DatasetReader(out).scenarios([0]))
    assert sc.pf_status == "converged"
    (branches,) = sc.variant.branches.values()
    assert len(branches) == phases
    assert closed_loop(sc).max_dv_pu < 1e-6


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
        assert row["source_sha256"] == two_bus_sha256(master.parent)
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
