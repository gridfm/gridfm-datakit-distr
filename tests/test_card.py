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
        ({"storage": {"share": 0.5, "reactive_control": False}}, {PV, STORAGE}),
        ({"storage": {"share": 0}}, {PV}),  # no unit is ever placed
        ({"storage": {"share": 0.5}, "pv": {"penetration": 0}}, set()),  # no PV customer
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


def test_the_storage_limitation_reflects_reactive_control(tmp_path: Path) -> None:
    """With `reactive_control` the OPF dispatches the unit's reactive power within the
    inverter's limits; without it the unit sits at its set-point, reactive power zero."""
    (tmp_path / "a").mkdir()
    m = manifest(tmp_path / "a", storage={"share": 0.5})
    text = next(x for x in known_limitations(m, [NETWORK]) if x.startswith(STORAGE))
    assert "dispatches the reactive power within the inverter's limits" in text
    (tmp_path / "b").mkdir()
    m = manifest(tmp_path / "b", storage={"share": 0.5, "reactive_control": False})
    text = next(x for x in known_limitations(m, [NETWORK]) if x.startswith(STORAGE))
    assert "the OPF does not dispatch them" in text
    assert "reactive power zero" in text


QSTS_LOADS = {"provider": "network_loadshapes", "same_timestamp": True}
TRAJECTORIES = {"start_indices": [0], "steps": 2, "input_step_s": 60, "output_step_s": 60}
QSTS_STORAGE = {"energy_kwh_per_kw": 2.0, "eta_charge": 0.95, "eta_discharge": 0.95,
                "initial_soc": 0.5}  # fmt: skip


def qsts(tmp_path: Path, name: str, **scenarios: Any) -> dict[str, Any]:
    """The keys of a QSTS config (``scenarios`` added to its scenarios), in its own folder."""
    (tmp_path / name).mkdir()
    return {
        "loads": QSTS_LOADS,
        "scenarios": {"mode": "qsts", "trajectories": TRAJECTORIES, **scenarios},
    }


def test_a_qsts_dataset_states_its_chronology(tmp_path: Path) -> None:
    """A QSTS dataset is no set of independent snapshots: its limitations name the trajectories,
    their control history and, with storage, the energy carried between ticks; its wind follows
    the AR(1) capacity factor process, not a draw per scenario."""
    m = manifest(tmp_path / "a", **qsts(tmp_path, "a"))
    limitations = known_limitations(m, [NETWORK])
    assert not any(ALWAYS[1] in x for x in limitations)
    assert "chronological" in limitations[1]
    assert "`trajectories/events`" in limitations[1]
    assert "`trajectories/storage`" not in limitations[1]
    keys = qsts(tmp_path, "b", wind_capacity_factor={"mean": 0.3}, storage=QSTS_STORAGE)
    m = manifest(tmp_path / "b", wind={"penetration": 0.2}, storage={"share": 0.5}, **keys)
    limitations = known_limitations(m, [NETWORK])
    assert "`trajectories/storage`" in limitations[1]
    wind = next(x for x in limitations if x.startswith(WIND))
    assert "AR(1)" in wind
    assert "per scenario" not in wind


def test_the_card_skips_a_network_without_a_citation(tmp_path: Path) -> None:
    """An empty citation renders no bare bullet in the card's Citation section."""
    m = manifest(tmp_path)
    card = dataset_card(m, [{**NETWORK, "citation": ""}], Counter({"converged": 2}))
    assert card.split("## Citation\n\n")[1].strip() == ""
    card = dataset_card(m, [NETWORK], Counter({"converged": 2}))
    assert card.split("## Citation\n\n")[1].strip() == "- IEEE PES"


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


ELEMENT_ROWS = [  # variant, name, class, enabled, rating_a, rating_va
    ("x/base", "Line.a", "line", True, 400.0, None),
    ("x/base", "Line.b", "line", True, None, None),  # no ampacity declared
    ("x/base", "Line.sw", "switch", True, 600.0, None),
    ("x/base", "Line.zero", "line", True, 0.0, None),  # 0 A bounds nothing: unrated
    ("x/base", "Line.off", "line", False, 400.0, None),  # disabled in every variant: not counted
    ("x/base", "Transformer.t", "transformer", True, None, 5e5),
    ("x/base", "Transformer.u", "transformer", True, None, None),
    ("x/base", "Load.l", "load", True, None, None),
    ("x/v0001", "Line.a", "line", True, 400.0, None),  # every variant: counted once
    ("x/v0001", "Line.b", "line", True, None, None),
    ("x/v0001", "Line.sw", "switch", True, 600.0, None),
    ("x/v0001", "Line.zero", "line", True, 0.0, None),
    ("x/v0001", "Line.late", "line", True, None, None),  # in one variant only: counted
    ("x/v0001", "Transformer.t", "transformer", True, None, 5e5),
    ("x/v0001", "Transformer.u", "transformer", True, None, None),
    ("y/z/base", "Line.a", "line", True, 100.0, None),  # a network id with a slash
    ("y/z/base", "Transformer.t", "transformer", True, None, 1e5),
]
RATED_X = {"n_lines_rated": 2, "n_lines_total": 5, "n_transformers_rated": 1,
           "n_transformers_total": 2}  # fmt: skip
RATED_Y = {"n_lines_rated": 1, "n_lines_total": 1, "n_transformers_rated": 1,
           "n_transformers_total": 1}  # fmt: skip


def test_rated_elements_are_counted_as_the_opf_bounds_them(tmp_path: Path) -> None:
    """Lines and switches with an ampacity above 0 and transformers with a rating above 0, of the
    elements enabled in any variant of each network, each once; none without the table."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from gridfm_datakit_distr.io.card import rated_elements

    assert rated_elements(tmp_path) == {}
    names = ("variant_id", "name", "element_class", "enabled", "rating_a", "rating_va")
    table = pa.table(dict(zip(names, map(list, zip(*ELEMENT_ROWS, strict=True)), strict=True)))
    (tmp_path / "variants" / "elements").mkdir(parents=True)
    pq.write_table(table, tmp_path / "variants" / "elements" / "part-0.parquet")
    assert rated_elements(tmp_path) == {"x": RATED_X, "y/z": RATED_Y}


def test_the_card_shows_the_rated_elements(tmp_path: Path) -> None:
    """Each network's rated lines and transformers in the table of networks, and a limitation
    while any is unrated (before the custom networks'); nothing when the counts are unknown."""
    m = manifest(tmp_path, opf={})
    y = {**NETWORK, "network_id": "y/z", "source": "local"}
    rated = {"x": RATED_X, "y/z": RATED_Y}
    card = dataset_card(m, [NETWORK, y], Counter({"converged": 2}), None, rated)
    assert "| Network | Source | Licence | Nodes | Neutral | Rated lines and switches | " in card
    assert "| `x` | epri_ieee | BSD-3-Clause | 4 | kron | 2 of 5 | 1 of 2 |" in card
    assert "| `y/z` | local | BSD-3-Clause | 4 | kron | 1 of 1 | 1 of 1 |" in card
    limitations = known_limitations(m, [NETWORK, y], rated)
    assert limitations[-2] == (
        "Only 3 of 6 lines and switches and 2 of 3 transformers have a rating declared in their "
        "OpenDSS source; the others have no loading in the statistics and no bound in the OPF "
        "(OpenDSS's default 400 A ampacity is never taken as a declared one)."
    )
    assert limitations[-1].startswith(LOCAL)
    section = card.split("## Known limitations\n\n")[1].split("\n\n")[0]
    assert section.splitlines() == [f"- {x}" for x in limitations]
    assert known_limitations(m, [NETWORK, y], {"y/z": RATED_Y}) == known_limitations(
        m, [NETWORK, y]
    )
    without = manifest(tmp_path / "pf")
    assert (
        "no loading in the statistics (OpenDSS's"
        in known_limitations(without, [NETWORK], rated)[-1]
    )
    plain = dataset_card(m, [NETWORK], Counter({"converged": 2}))
    assert "| Network | Source | Licence | Nodes | Neutral |\n|---|---|---|---|---|\n" in plain
