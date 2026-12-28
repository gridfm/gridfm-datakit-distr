"""Tests for the network catalog and manifests."""

from __future__ import annotations

import re
from typing import Any

import pytest

from gridfm_datakit_distr.networks.catalog import (
    CatalogError,
    build_catalog,
    format_manifest,
    load_catalog,
    parse_manifest,
)

H1, H2, H3 = "1" * 64, "2" * 64, "3" * 64
MATCH = (
    r"^(?P<representation>[^/]+)/[Nn]etwork_(?P<network>\d+)"
    r"/Feeder_(?P<feeder>\d+)/Master\.dss$"
)


def raw_catalog(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "sources": {
            "src": {
                "kind": "csiro_dap", "title": "t", "homepage": "h", "license": "l",
                "citation": "c", "collection": 1, "version": 1,
            }
        },
        "networks": [{"id": "net", "source": "src", "master": "single/Master.dss"}],
        "collections": [
            {
                "source": "src", "id": "src/n{network:02d}_f{feeder}",
                "match": MATCH,
                "representations": {"Four": "four_wire", "Kron": "kron"},
                "default": "four_wire", "neutral": "explicit",
            }
        ],
    }  # fmt: skip
    raw.update(overrides)
    return raw


MANIFEST = {
    "single/Master.dss": H1,
    "Four/network_3/Feeder_1/Master.dss": H1,
    "Kron/Network_3/Feeder_1/Master.dss": H2,
    "Four/network_3/Feeder_1/Lines.txt": H3,
}


# ---------------------------------------------------------------- manifests


def test_manifest_round_trip_is_canonical() -> None:
    entries = {"b/x.dss": H1, "a.dss": H2}
    text = format_manifest(entries)
    assert text == f"{H2}  a.dss\n{H1}  b/x.dss\n"
    assert parse_manifest("# comment\n\n" + text) == entries


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f"{H1[:-1]}  a.dss\n", "expected"),
        (f"{H1} a.dss\n", "expected"),
        (f"{H1}  ../a.dss\n", "unsafe"),
        (f"{H1}  /abs.dss\n", "unsafe"),
        (f"{H1}  a.dss\n{H2}  a.dss\n", "duplicate"),
    ],
)
def test_bad_manifests_are_rejected(text: str, message: str) -> None:
    with pytest.raises(CatalogError, match=message):
        parse_manifest(text)


# ---------------------------------------------------------------- catalog building


def test_collection_expands_one_network_per_feeder() -> None:
    catalog = build_catalog(raw_catalog(), {"src": MANIFEST})
    feeder = catalog.network("src/n03_f1")
    assert feeder.master == "Four/network_3/Feeder_1/Master.dss"
    assert feeder.neutral == "explicit"
    assert feeder.representations == {
        "four_wire": "Four/network_3/Feeder_1/Master.dss",
        "kron": "Kron/Network_3/Feeder_1/Master.dss",
    }
    assert sorted(catalog.networks) == ["net", "src/n03_f1"]


def test_source_for_resolves_sources_and_networks() -> None:
    catalog = build_catalog(raw_catalog(), {"src": MANIFEST})
    assert catalog.source_for("src").id == "src"
    assert catalog.source_for("src/n03_f1").id == "src"
    with pytest.raises(CatalogError, match="neither a source nor a network"):
        catalog.source_for("nope")
    with pytest.raises(CatalogError, match="unknown network 'nope'"):
        catalog.network("nope")
    with pytest.raises(CatalogError, match="unknown source 'nope'"):
        catalog.source("nope")


def test_with_representation() -> None:
    feeder = build_catalog(raw_catalog(), {"src": MANIFEST}).network("src/n03_f1")
    kron = feeder.with_representation("kron")
    assert (kron.master, kron.neutral) == ("Kron/Network_3/Feeder_1/Master.dss", "kron")
    assert feeder.with_representation("four_wire") == feeder
    with pytest.raises(CatalogError, match="no representation 'odd'"):
        feeder.with_representation("odd")


def test_master_must_be_in_the_manifest() -> None:
    manifest = {k: v for k, v in MANIFEST.items() if k != "single/Master.dss"}
    with pytest.raises(CatalogError, match="not in the manifest"):
        build_catalog(raw_catalog(), {"src": manifest})


def test_duplicate_ids_unknown_sources_and_folders_are_rejected() -> None:
    dup = raw_catalog(
        networks=[{"id": "src/n03_f1", "source": "src", "master": "single/Master.dss"}]
    )
    with pytest.raises(CatalogError, match="duplicate network id"):
        build_catalog(dup, {"src": MANIFEST})
    unknown = raw_catalog(networks=[{"id": "x", "source": "nope", "master": "single/Master.dss"}])
    with pytest.raises(CatalogError, match="unknown source"):
        build_catalog(unknown, {"src": MANIFEST})
    with pytest.raises(CatalogError, match="unknown representation folder"):
        build_catalog(raw_catalog(), {"src": {**MANIFEST, "Odd/network_1/Feeder_1/Master.dss": H1}})
    stray = raw_catalog()
    stray["collections"][0]["source"] = "nope"
    with pytest.raises(CatalogError, match="unknown source 'nope'"):
        build_catalog(stray, {"src": MANIFEST})


def test_unknown_fields_are_rejected() -> None:
    raw = raw_catalog()
    raw["sources"]["src"]["colection"] = 2
    with pytest.raises(CatalogError, match="colection"):
        build_catalog(raw, {"src": MANIFEST})


def test_manifest_fingerprint_ignores_order() -> None:
    a = build_catalog(raw_catalog(), {"src": MANIFEST}).source("src")
    b = build_catalog(raw_catalog(), {"src": dict(reversed(list(MANIFEST.items())))}).source("src")
    assert a.manifest_sha256 == b.manifest_sha256


# ---------------------------------------------------------------- packaged catalog


def test_packaged_catalog_has_the_planned_networks() -> None:
    catalog = load_catalog()
    for network_id in ("ieee13", "ieee34", "ieee37", "ieee123", "ieee_eulv", "ieee8500"):
        assert catalog.source_for(network_id).id == "epri_ieee"
        assert catalog.network(network_id).neutral == "kron"
    for member in ("industrial", "rural", "urban"):
        assert catalog.source_for(f"edp/{member}").id == "edp"
    assert set(catalog.source("edp").manifest) == {"Industrial.rar", "Rural.rar", "Urban.rar"}
    fixes = catalog.network("ieee34").extra_commands  # the delta-load fix
    assert len(fixes) == 6
    pattern = r"Edit Load\.D832_858[sr][abc] bus1=8(32|58)\.([123])\.(?!\2)[123]"
    assert all(re.fullmatch(pattern, c) for c in fixes)  # two distinct phases each
    assert catalog.network("ieee13").extra_commands == []


def test_mv_feeders_and_measured_loads_draw_no_load_level() -> None:
    catalog = load_catalog()
    off = {n.id for n in catalog.networks.values() if not n.load_level}
    assert off == {"ieee13", "ieee34", "ieee37", "ieee123", "ieee_342_lvn", "ieee8500",
                   "epri_ckt5", "epri_ckt7", "epri_ckt24", "epri_m1",
                   "edp/industrial", "edp/rural", "edp/urban",
                   "smartds/aus_p2u", "smartds/gso_rural", "smartds/sfo_p4u"}  # fmt: skip
    assert catalog.network("ieee_eulv").load_level  # an LV feeder draws it, as the CSIRO ones
    assert catalog.network("csiro_enwl/n01_f1").load_level


def test_packaged_csiro_collection_has_128_four_wire_feeders() -> None:
    catalog = load_catalog()
    feeders = [n for n in catalog.networks.values() if n.source == "csiro_enwl"]
    assert len(feeders) == 128
    for feeder in feeders:
        assert feeder.neutral == "explicit"
        assert feeder.master.startswith("Four-wire/")
        assert set(feeder.representations) == {"four_wire", "kron"}


def test_a_collection_names_the_group_of_each_feeder() -> None:
    raw = raw_catalog()
    assert build_catalog(raw, {"src": MANIFEST}).network("src/n03_f1").group is None
    raw["collections"][0]["group"] = "src/n{network:02d}"
    assert build_catalog(raw, {"src": MANIFEST}).network("src/n03_f1").group == "src/n03"


def test_the_feeders_of_a_csiro_network_and_ieee_eulv_share_a_group() -> None:
    """ieee_eulv is ENWL's network 1, feeder 1; no other network declares a group."""
    catalog = load_catalog()
    for network in catalog.networks.values():
        if network.source == "csiro_enwl":
            assert network.group == network.id.partition("_f")[0]  # csiro_enwl/nNN
    assert catalog.network("ieee_eulv").group == catalog.network("csiro_enwl/n01_f1").group
    declared = {n.id for n in catalog.networks.values() if n.group and n.source != "csiro_enwl"}
    assert declared == {"ieee_eulv"}


def test_every_csiro_kron_representation_is_the_same_feeder_expecting_kron() -> None:
    """Only the master and the neutral expectation change: the id (and so the seed key), the
    nominal voltage and the load level stay the four-wire feeder's."""
    feeders = [n for n in load_catalog().networks.values() if n.source == "csiro_enwl"]
    for feeder in feeders:
        kron = feeder.with_representation("kron")
        assert kron.master == "Three-wire-Kron-reduced/" + feeder.master.removeprefix("Four-wire/")
        assert kron.neutral == "kron"
        assert kron.model_copy(update={"master": feeder.master, "neutral": "explicit"}) == feeder
        assert kron.nominal_kv_ln == {0.416: 0.23}
        assert kron.load_level
