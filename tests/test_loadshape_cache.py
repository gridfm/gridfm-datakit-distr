"""A network's loadshapes are read once per process, not once per variant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.scenarios.profiles import network_loadshapes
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
    compile_network = network_loadshapes.compile_network

    def counting(*args: Any, **kwargs: Any) -> Any:
        compiled.append(args[1])
        return compile_network(*args, **kwargs)

    monkeypatch.setattr(network_loadshapes, "compile_network", counting)
    cfg = GenerationConfig.model_validate({
        "dataset_name": "d", "networks": {"include": ["t/prof"]},
        "variants": {"n_variants": 3}, "scenarios": {"n_scenarios_per_variant": 2,
        "profiles": {"provider": "network_loadshapes"}},
        "settings": {"seed": 1, "num_processes": 1},
    })  # fmt: skip
    generate(cfg, tmp_path / "out", catalog=cat, root=tmp_path)
    assert len(compiled) == 1
