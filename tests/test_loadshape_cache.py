"""A network's loadshapes are read once per process, not once per variant."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.scenarios import profiles
from gridfm_datakit_distr.solve.executor import generate
from tests.circuits import PROFILED, write_circuit


def test_the_loadshapes_are_compiled_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_circuit(tmp_path / "src" / "prof", PROFILED)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    net = Network(id="t/prof", source="src", master="prof/master.dss")
    cat = Catalog(sources={"src": source}, networks={"t/prof": net})
    compiled: list[Any] = []
    compile_network = profiles.compile_network

    def counting(*args: Any, **kwargs: Any) -> Any:
        compiled.append(args[1])
        return compile_network(*args, **kwargs)

    monkeypatch.setattr(profiles, "compile_network", counting)
    cfg = GenerationConfig.model_validate({
        "dataset_name": "d", "networks": {"include": ["t/prof"]},
        "variants": {"n_variants": 3}, "scenarios": {"n_scenarios_per_variant": 2,
        "profiles": {"provider": "network_loadshapes"}},
        "settings": {"seed": 1, "num_processes": 1},
    })  # fmt: skip
    generate(cfg, tmp_path / "out", catalog=cat, root=tmp_path)
    assert len(compiled) == 1


def test_threads_read_a_network_once_and_other_networks_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Threads asking for one network wait for the one read; a read of another network does
    not wait for it."""
    monkeypatch.setattr(profiles, "_SERIES", BoundedCache(profiles.MAX_CACHED_SERIES))
    other_started = threading.Event()
    reads: list[str] = []

    def read(network: Network, root: Path | None = None) -> Any:
        reads.append(network.id)
        if network.id == "t/slow":  # holds its read until the other network's has started
            assert other_started.wait(timeout=10), "the other network's read was blocked"
            time.sleep(0.05)
        else:
            other_started.set()
        return network.id

    monkeypatch.setattr(profiles, "_read_series", read)
    slow = Network(id="t/slow", source="s", master="m.dss")
    fast = Network(id="t/fast", source="s", master="m.dss")
    results: list[Any] = []
    threads = [
        threading.Thread(target=lambda n=n: results.append(profiles.read_series(n)))
        for n in [slow] * 4 + [fast]
    ]
    for t in threads[:4]:
        t.start()
    time.sleep(0.05)  # the slow reads are under way
    threads[4].start()
    for t in threads:
        t.join(timeout=20)
    assert sorted(results) == ["t/fast", *["t/slow"] * 4]
    assert sorted(reads) == ["t/fast", "t/slow"]
