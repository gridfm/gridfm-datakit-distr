"""The dataset card's known limitations follow the resolved config and the networks."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from gridfm_datakit_distr import __version__
from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.card import dataset_card, known_limitations
from gridfm_datakit_distr.io.manifest import Manifest

BASE: dict[str, Any] = {
    "dataset_name": "t",
    "networks": {"include": ["x"]},
    "scenarios": {"n_scenarios_per_variant": 2},
    "settings": {"seed": 1},
}
NETWORK = {
    "network_id": "x", "source": "epri_ieee", "license": "BSD-3-Clause", "n_nodes": 4,
    "neutral_representation": "kron", "citation": "IEEE PES",
}  # fmt: skip
ALWAYS = ("Only `converged` scenarios", "independent snapshot")
LOADSHAPES, PV, CONTROLS = "Profile times", "PV output", "Inverter voltage controls"
WIND, STORAGE, OPF, LOCAL = "Wind output", "Storage units", "OPF labels", "Custom networks"


def manifest(tmp_path: Path, **keys: Any) -> Manifest:
    config = GenerationConfig.model_validate({**BASE, **keys}).model_dump(mode="json")
    return Manifest.create(tmp_path, config, {"generator": __version__})


def starts(limitations: list[str]) -> set[str]:
    """The known openings each limitation starts with."""
    known = (*ALWAYS[:1], LOADSHAPES, PV, CONTROLS, WIND, STORAGE, OPF, LOCAL)
    return {k for k in known for text in limitations if text.startswith(k)}


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ({}, {PV}),  # the defaults: synthetic loads, PV on a uniform penetration
        ({"pv": {"penetration": 0}}, set()),
        ({"pv": {"penetration": {"distribution": "uniform", "low": 0, "high": 0.1}}}, {PV}),
        ({"loads": {"provider": "network_loadshapes"}, "pv": {"penetration": 0}}, {LOADSHAPES}),
        ({"pv": {"reactive": {"mode": "volt_var"}}}, {PV, CONTROLS}),
        ({"pv": {"volt_watt": {}}}, {PV, CONTROLS}),
        ({"pv": {"penetration": 0, "trip": {}}}, {CONTROLS}),
        ({"wind": {"penetration": 0.2}}, {PV, WIND}),
        ({"wind": {"penetration": 0}}, {PV}),
        ({"storage": {"share": 0.5}}, {PV, STORAGE}),
        ({"opf": {}}, {PV, OPF}),
    ],
)
def test_the_limitations_follow_the_config(
    tmp_path: Path, keys: dict[str, Any], expected: set[str]
) -> None:
    limitations = known_limitations(manifest(tmp_path, **keys), [NETWORK])
    assert limitations[0].startswith(ALWAYS[0])
    assert ALWAYS[1] in limitations[1]
    assert starts(limitations) == {ALWAYS[0], *expected}
    assert len(limitations) == 2 + len(expected)  # one sentence each


def test_a_local_network_adds_its_fingerprint(tmp_path: Path) -> None:
    local = {**NETWORK, "network_id": "own/a", "source": "local"}
    limitations = known_limitations(manifest(tmp_path), [NETWORK, local])
    assert LOCAL in starts(limitations)
    assert "redirects to or compiles" in limitations[-1]


def test_the_card_lists_the_limitations(tmp_path: Path) -> None:
    m = manifest(tmp_path, storage={"share": 0.5})
    card = dataset_card(m, [NETWORK], Counter({"converged": 2}))
    section = card.split("## Known limitations\n\n")[1].split("\n\n")[0]
    assert section.splitlines() == [f"- {x}" for x in known_limitations(m, [NETWORK])]


def test_the_config_of_an_earlier_version(tmp_path: Path) -> None:
    """Keys added since are missing from an earlier dataset's manifest: as off (PV as on)."""
    m = manifest(tmp_path)
    for key in ("wind", "storage", "dg", "opf"):
        del m.config[key]
    for key in ("trip", "volt_watt", "reactive", "penetration"):
        del m.config["pv"][key]
    assert starts(known_limitations(m, [NETWORK])) == {ALWAYS[0], PV}
    del m.config["pv"]
    assert starts(known_limitations(m, [NETWORK])) == {ALWAYS[0], PV}
