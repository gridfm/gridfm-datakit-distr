"""Tests for network recipes: master cut, extra commands, base loads at the coincident peak."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.networks.catalog import (
    CatalogError,
    Network,
    load_catalog,
    local_network,
)
from gridfm_datakit_distr.networks.compile import PREFIX_SUFFIX, compile_network, master_prefix
from gridfm_datakit_distr.normalize.loads import LoadNormalisationError, loads_at_coincident_peak
from gridfm_datakit_distr.scenarios.profiles import ProfileError, read_series

# A master in the EDP style: network, then monitors and a daily simulation that writes files.
NETWORK = """\
Clear\r
New Circuit.recipe basekv=0.4 pu=1.0 phases=3 bus1=src\r
New Line.l1 bus1=src bus2=b phases=3 r1=0.01 x1=0.01 r0=0.03 x0=0.03 c1=0 c0=0 length=1\r
New Loadshape.mult npts=4 interval=1 mult=(0.5 1.0 1.5 1.0) qmult=(0.1 0.2 0.3 0.2)\r
New Loadshape.actual npts=2 interval=1 Pmult=(3 5) useactual=yes\r
New Loadshape.ponly npts=2 interval=1 mult=(1 3)\r
New Load.a bus1=b.1 phases=1 kV=0.23 kW=2 kvar=1 model=1 daily=mult\r
New Load.b bus1=b.2 phases=1 kV=0.23 kW=1 kvar=0.5 model=1 daily=actual\r
New Load.c bus1=b.3 phases=1 kV=0.23 kW=1 kvar=0.5 model=1 daily=ponly\r
"""
SIMULATION = """\
New Monitor.m1 Load.a 1 mode=1\r
Set mode=daily number=24\r
Solve\r
Export Monitors m1\r
"""


def write(folder: Path, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    master = folder / "master.dss"
    master.write_bytes(text.encode())
    return master


def test_master_prefix_cuts_before_the_marker(tmp_path: Path) -> None:
    master = write(tmp_path, NETWORK + "  REDIRECT MonBus.dss \r\n" + SIMULATION)
    path = master_prefix(master, "redirect monbus.dss")
    assert path == master.with_name("master.dss" + PREFIX_SUFFIX)
    assert path.read_bytes() == NETWORK.encode()  # bytes as in the source, CRLF kept
    before = path.stat().st_mtime_ns
    assert master_prefix(master, "redirect MonBus.dss") == path
    assert path.stat().st_mtime_ns == before  # unchanged content is not rewritten
    path.write_bytes(b"stale")
    master_prefix(master, "redirect MonBus.dss")
    assert path.read_bytes() == NETWORK.encode()


def test_master_prefix_from_threads_leaves_no_temporary_file(tmp_path: Path) -> None:
    master = write(tmp_path, NETWORK + "redirect MonBus.dss\r\n" + SIMULATION)
    found: list[Path] = []
    errors: list[BaseException] = []

    def cut() -> None:
        try:
            found.append(master_prefix(master, "redirect MonBus.dss"))
        except BaseException as exc:  # reported below
            errors.append(exc)

    threads = [threading.Thread(target=cut) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert {p.read_bytes() for p in found} == {NETWORK.encode()}
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["master.dss", "master.dss" + PREFIX_SUFFIX]


def test_a_failed_master_prefix_write_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    master = write(tmp_path, NETWORK + "redirect MonBus.dss\r\n")

    def full(src: object, dst: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", full)
    with pytest.raises(OSError, match="No space left"):
        master_prefix(master, "redirect MonBus.dss")
    assert [p.name for p in tmp_path.iterdir()] == ["master.dss"]


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs a read-only folder")
def test_master_prefix_in_a_read_only_cache(tmp_path: Path) -> None:
    folder = tmp_path / "src"
    master = write(folder, NETWORK + "redirect MonBus.dss\r\n")
    path = master_prefix(master, "redirect MonBus.dss")
    folder.chmod(0o555)
    try:
        assert master_prefix(master, "redirect MonBus.dss") == path  # up to date: not written
        path.chmod(0o644)
        path.write_bytes(b"stale")
        with pytest.raises(CatalogError, match="cannot write the cut master"):
            master_prefix(master, "redirect MonBus.dss")
        assert sorted(p.name for p in folder.iterdir()) == ["master.dss", path.name]
    finally:
        folder.chmod(0o755)


@pytest.mark.parametrize("marker_lines", [0, 2])
def test_master_prefix_needs_exactly_one_marker(tmp_path: Path, marker_lines: int) -> None:
    master = write(tmp_path, NETWORK + "redirect MonBus.dss\r\n" * marker_lines)
    with pytest.raises(CatalogError, match=f"occurs {marker_lines} times"):
        master_prefix(master, "redirect MonBus.dss")


def test_compile_network_follows_the_recipe(tmp_path: Path) -> None:
    write(tmp_path / "src", NETWORK + "redirect MonBus.dss\r\n" + SIMULATION)
    network = Network(
        id="recipe", source="src", master="master.dss",
        master_stop_before="redirect MonBus.dss", base_loads="loadshape_coincident_peak",
        extra_commands=["Set VoltageBases=[0.4]"],
    )  # fmt: skip
    ctx = DssContext.new()
    record = compile_network(ctx, network, root=tmp_path)
    assert record.master.name == "master.dss" + PREFIX_SUFFIX
    assert record.extra_commands == ("Set VoltageBases=[0.4]",)
    assert record.load_actions == ("CalcVoltageBases",)
    assert int(ctx.api.Monitors.Count()) == 0  # nothing after the cut ran
    assert int(ctx.api.Solution.Mode()) == 0  # still Snapshot
    assert record.base_loads is not None
    assert record.base_loads.n_loads == 3
    assert not list(tmp_path.glob("src/*.csv"))  # no export


# A local circuit whose cut reads files by every relative form: a nested redirect, a compiled
# file, loadshapes from PQCSVFile= and File=, bus coordinates.
LOCAL = {
    "master.dss": """\
Clear
New Circuit.c basekv=0.4 pu=1.0 phases=3 bus1=src
Redirect lines/line.dss
New Loadshape.pq npts=2 interval=1 PQCSVFile=shapes/pq.csv
New Loadshape.pf npts=2 interval=1 mult=(File=shapes/p.txt)
New Load.ld bus1=load.1.2.3 phases=3 kV=0.4 kW=10 kvar=5 model=1 daily=pq
Compile comp.dss
New Load.ld2 bus1=far.2 phases=1 kV=0.23 kW=1 kvar=0 model=1 daily=pf
Set VoltageBases=[0.4]
CalcVoltageBases
Buscoords coords.csv
redirect MonBus.dss
New Monitor.m1 Load.ld 1 mode=1
""",
    "lines/line.dss": "New Line.l1 bus1=src bus2=load phases=3 length=1\nRedirect nested.dss\n",
    "lines/nested.dss": "New Line.l2 bus1=load bus2=far phases=3 length=1\n",
    "comp.dss": "New Load.comp bus1=far.1 phases=1 kV=0.23 kW=1 kvar=0 model=1\n",
    "shapes/pq.csv": "1.0,0.5\n2.0,1.0\n",
    "shapes/p.txt": "0.3\n0.6\n",
    "coords.csv": "src,0,0\nload,1,0\nfar,2,0\n",
}


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs a read-only folder")
def test_a_local_cut_compiles_without_writing_next_to_the_master(tmp_path: Path) -> None:
    """The cut of a local master lives in a temporary folder and sets the engine's DataPath to
    the master's folder: every relative path resolves as from the master, and the (read-only)
    folder is not written."""
    folder = tmp_path / "feeder"
    for relative, text in LOCAL.items():
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_text(text)
    master = folder / "master.dss"
    network, _ = local_network(master, master_stop_before="Redirect monbus.dss")
    dirs = [folder, folder / "lines", folder / "shapes"]
    before = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))
    for d in dirs:
        d.chmod(0o555)
    try:
        ctx = DssContext.new()
        record = compile_network(ctx, network)
        assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")) == before
    finally:
        for d in dirs:
            d.chmod(0o755)
    assert record.master == master
    api = ctx.api
    assert sorted(api.Lines.AllNames()) == ["l1", "l2"]
    assert sorted(api.Loads.AllNames()) == ["comp", "ld", "ld2"]
    assert int(api.Monitors.Count()) == 0  # nothing after the cut ran
    api.LoadShape.Name("pq")
    assert (list(api.LoadShape.PMult()), list(api.LoadShape.QMult())) == ([1.0, 2.0], [0.5, 1.0])
    api.LoadShape.Name("pf")
    assert list(api.LoadShape.PMult()) == [0.3, 0.6]
    api.Circuit.SetActiveBus("far")
    assert (api.Bus.X(), api.Bus.Coorddefined()) == (2.0, True)


def test_base_loads_are_the_coincident_peak(tmp_path: Path) -> None:
    ctx = DssContext.new()
    ctx.load(write(tmp_path, NETWORK))
    record = loads_at_coincident_peak(ctx)
    api = ctx.api
    # The means of what OpenDSS simulates along each curve: a 2.0 kW, b 4.0, c 2.0 (sum 8.0). The
    # window is the shortest shape (2 points): summed P (1 + 3 + 1, 2 + 5 + 3) = (5, 10) kW, so c is
    # 10 / 8 for P and Q alike.
    c = 10.0 / 8.0
    api.Loads.Name("a")  # multipliers: mean P 1.0 x 2 kW, mean Q 0.2 x 1 kvar
    assert (api.Loads.kW(), api.Loads.kvar()) == pytest.approx((2.0 * c, 0.2 * c))
    api.Loads.Name("b")  # actual P (3, 5) without Q: OpenDSS set kW 5, kvar 0 (PF 1) on load
    assert (api.Loads.kW(), api.Loads.kvar()) == pytest.approx((4.0 * c, 0.0))
    api.Loads.Name("c")  # multipliers without Q: kvar follows P at kvar/kW = 0.5
    assert (api.Loads.kW(), api.Loads.kvar()) == pytest.approx((2.0 * c, 1.0 * c))
    assert record.total_kw_before == pytest.approx(2.0 + 5.0 + 1.0)
    assert (record.total_kw, record.total_kvar) == pytest.approx((10.0, 1.2 * c))
    assert record.coincident_peak_ratio == pytest.approx(c)
    assert record.window_h == pytest.approx(2.0)  # interval=1 is 1 h


def test_one_point_shapes_are_constants_in_the_window(tmp_path: Path) -> None:
    one_point = "New Loadshape.flat npts=1 interval=1 mult=(4)\r\n"
    load_d = "New Load.d bus1=b.1 phases=1 kV=0.23 kW=1 kvar=0 model=1 daily=flat\r\n"
    ctx = DssContext.new()
    ctx.load(write(tmp_path, NETWORK + one_point + load_d))
    record = loads_at_coincident_peak(ctx)
    # d adds 4 kW to every point of the window: (9, 14) kW against means 8 + 4
    assert record.coincident_peak_ratio == pytest.approx(14.0 / 12.0)
    ctx.api.Loads.Name("d")
    assert ctx.api.Loads.kW() == pytest.approx(4.0 * 14.0 / 12.0)


def test_profiles_keep_the_measured_values(tmp_path: Path) -> None:
    """The base loads change; the series the profile providers draw from do not."""
    write(tmp_path / "src", NETWORK)
    network = Network(
        id="recipe", source="src", master="master.dss", base_loads="loadshape_coincident_peak"
    )
    series = read_series(network, root=tmp_path)
    assert series.names == ("Load.a", "Load.b", "Load.c")
    # the shapes' first two points in W: 2 kW x (0.5, 1), actual (3, 5) kW, 1 kW x (1, 3)
    np.testing.assert_array_equal(series.p_w, [[1e3, 2e3], [3e3, 5e3], [1e3, 3e3]])


def test_a_load_without_loadshape_is_an_error(tmp_path: Path) -> None:
    ctx = DssContext.new()
    ctx.load(write(tmp_path, NETWORK + "New Load.d bus1=b.3 phases=1 kV=0.23 kW=1\r\n"))
    with pytest.raises(LoadNormalisationError, match=r"Load\.d has no daily or yearly loadshape"):
        loads_at_coincident_peak(ctx)


def test_a_loadshape_without_points_is_an_error(tmp_path: Path) -> None:
    """``mult`` before ``npts``: OpenDSS keeps no point and reads one multiplier 0."""
    empty = (
        "New Loadshape.e interval=1 mult=(1 2)\r\n"
        "New Load.d bus1=b.1 phases=1 kV=0.23 kW=1 kvar=0 model=1 daily=e\r\n"
    )
    ctx = DssContext.new()
    ctx.load(write(tmp_path / "src", NETWORK + empty))
    with pytest.raises(LoadNormalisationError, match=r"LoadShape\.e of Load\.d has no points"):
        loads_at_coincident_peak(ctx)
    network = Network(id="t/e", source="src", master="master.dss")
    with pytest.raises(ProfileError, match=r"t/e: LoadShape\.e of Load\.d has no points"):
        read_series(network, root=tmp_path)


def test_a_q_curve_of_another_length_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine pads or cuts ``qmult`` to ``npts``; a reading of another length still fails."""
    ctx = DssContext.new()
    ctx.load(write(tmp_path, NETWORK))
    monkeypatch.setattr(type(ctx.api.LoadShape), "QMult", lambda self: [0.1])
    with pytest.raises(LoadNormalisationError, match=r"LoadShape\.mult: 1 Q points, 4 P"):
        loads_at_coincident_peak(ctx)


def test_loads_without_power_have_no_coincident_peak(tmp_path: Path) -> None:
    zero = (
        "New Loadshape.z npts=2 interval=1 mult=(0 0)\r\n"
        "New Load.z bus1=b.1 phases=1 kV=0.23 kW=1 kvar=0 model=1 daily=z\r\n"
    )
    ctx = DssContext.new()
    ctx.load(write(tmp_path, NETWORK.split("New Loadshape")[0] + zero))
    with pytest.raises(LoadNormalisationError, match=r"mean P sums to 0\.0 kW"):
        loads_at_coincident_peak(ctx)


def test_edp_networks_have_a_recipe() -> None:
    catalog = load_catalog()
    for member in ("industrial", "rural", "urban"):
        network = catalog.network(f"edp/{member}")
        assert network.master_stop_before is not None
        assert network.base_loads == "loadshape_coincident_peak"
        assert "Set VoltageBases=[22 0.4]" in network.extra_commands
    assert catalog.network("edp/industrial").neutral == "mixed"
