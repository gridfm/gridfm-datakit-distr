"""Licence tiers of the catalog, the derived licensing of a dataset (card and Croissant), and the
benchmark release configs in ``scripts/config/benchmark_*.yaml``."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

import gridfm_datakit_distr.config.load as config_load
from gridfm_datakit_distr.config import GenerationConfig, load_config
from gridfm_datakit_distr.config.load import select_networks
from gridfm_datakit_distr.io.card import licensing_lines
from gridfm_datakit_distr.io.croissant import croissant, validate, write_croissant
from gridfm_datakit_distr.networks.catalog import (
    KNOWN_NON_CONVERGENT,
    Catalog,
    CatalogError,
    build_catalog,
    derived_license_summary,
    license_tier_of,
    load_catalog,
    local_network,
)
from gridfm_datakit_distr.solve.executor import generate
from tests import test_executor as executor

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "scripts" / "config"
PERMISSIVE_SOURCES = {"epri_circuits", "edp", "smartds"}
SPDX = "https://spdx.org/licenses/{}.html"


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return load_catalog()


def row(catalog: Catalog, source: str, network_id: str = "n") -> dict[str, str]:
    """A ``catalog/networks`` row of a network of the packaged ``source``."""
    return {"network_id": network_id, "source": source, "license": catalog.source(source).license}


# ------------------------------------------------------------------ catalog tiers


def test_every_packaged_source_declares_its_tier_and_spdx_ids(catalog: Catalog) -> None:
    declared = {s: (src.license_tier, src.spdx_ids) for s, src in catalog.sources.items()}
    assert declared == {
        "epri_ieee": ("unspecified", ["BSD-3-Clause"]),  # the scripts; the feeder data has none
        "epri_circuits": ("permissive", ["BSD-3-Clause"]),
        "csiro_enwl": ("non_commercial", ["CC-BY-4.0", "CC-BY-NC-3.0"]),
        "edp": ("permissive", ["CC-BY-4.0"]),
        "smartds": ("permissive", ["CC-BY-3.0"]),
    }
    assert {s for s, src in catalog.sources.items() if src.commercial_use} == PERMISSIVE_SOURCES


def source(**fields: Any) -> dict[str, Any]:
    return {
        "sources": {
            "s": {
                **{"kind": "files", "title": "t", "homepage": "h", "license": "l"},
                **{"citation": "c", "base_url": "u", **fields},
            }
        }
    }


def test_a_catalog_without_tiers_still_loads() -> None:
    """Backwards compatible: a user's catalog may omit the tier (classified from the text)."""
    assert build_catalog(source(), {}).source("s").license_tier is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"license_tier": "permissive", "spdx_ids": ["CC-BY-NC-3.0"]}, "permissive needs"),
        ({"license_tier": "permissive"}, "permissive needs"),
        ({"license_tier": "non_commercial", "spdx_ids": ["CC-BY-4.0"]}, "non-commercial SPDX"),
        ({"spdx_ids": ["CC-BY-4.0"]}, "without a license_tier"),
        ({"license_tier": "unspecified", "spdx_ids": ["no spaces allowed"]}, "not SPDX"),
        ({"license_tier": "public"}, "license_tier"),
    ],
)
def test_inconsistent_licence_metadata_is_refused(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(CatalogError, match=message):
        build_catalog(source(**fields), {})


def test_the_packaged_catalog_requires_a_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    import gridfm_datakit_distr.networks.catalog as module

    untiered = build_catalog(source(), {})
    monkeypatch.setattr(module, "build_catalog", lambda raw, manifests: untiered)
    load_catalog.cache_clear()
    try:
        with pytest.raises(CatalogError, match="no license_tier"):
            load_catalog()
    finally:
        monkeypatch.undo()
        load_catalog.cache_clear()


@pytest.mark.parametrize(
    ("text", "tier"),
    [
        ("CC-BY-4.0", "permissive"),
        ("CC0-1.0", "permissive"),
        ("BSD-3-Clause AND CC-BY-3.0", "permissive"),
        ("CC-BY-4.0 AND CC-BY-NC-3.0", "non_commercial"),
        ("CC-BY-NC-SA-4.0", "non_commercial"),
        ("custom", "unspecified"),  # a custom network's default: nothing cleared
        ("ODbL-1.0 AND CC-BY-4.0", "unspecified"),  # share-alike: left to the publisher
        ("BSD-3-Clause (Copyright EPRI)", "unspecified"),  # free text, not an SPDX expression
        ("", "unspecified"),
    ],
)
def test_a_licence_text_is_classified_conservatively(text: str, tier: str) -> None:
    assert license_tier_of(text) == tier


def test_a_declared_tier_wins_over_the_text(catalog: Catalog) -> None:
    # epri_circuits' text is free text (unspecified as text), its declared tier is permissive
    assert license_tier_of(catalog.source("epri_circuits").license) == "unspecified"
    assert license_tier_of(catalog.source("epri_circuits")) == "permissive"
    assert license_tier_of(catalog.source("csiro_enwl")) == "non_commercial"


# ------------------------------------------------------------------ subsets


def test_the_permissive_subset_is_the_commercial_safe_networks(catalog: Catalog) -> None:
    ids = catalog.ids_for_license_tier("permissive")
    assert {catalog.network(i).source for i in ids} == PERMISSIVE_SOURCES
    assert ids == [i for i, n in catalog.networks.items() if n.source in PERMISSIVE_SOURCES]
    assert len(ids) == 10
    assert catalog.ids_for_license_tier("permissive", converging_only=True) == ids


def test_the_research_subset_is_the_whole_catalog(catalog: Catalog) -> None:
    assert catalog.ids_for_license_tier("research") == list(catalog.networks)
    assert catalog.ids_for_license_tier("all") == list(catalog.networks)
    converging = catalog.ids_for_license_tier("research", converging_only=True)
    assert set(catalog.networks) - set(converging) == KNOWN_NON_CONVERGENT == {"csiro_enwl/n13_f4"}
    assert len(catalog.networks) == 145
    assert len(converging) == 144
    with pytest.raises(CatalogError, match="unknown subset"):
        catalog.ids_for_license_tier("commercial")  # type: ignore[arg-type]


def test_a_local_network_is_classified_from_its_licence(catalog: Catalog, tmp_path: Path) -> None:
    (tmp_path / "a.dss").write_text("clear\n", encoding="utf-8")
    open_, source_ = local_network(tmp_path / "a.dss", "mine/open", license="CC-BY-4.0")
    custom, custom_source = local_network(tmp_path / "a.dss", "mine/custom")
    extended = catalog.with_local(open_, source_).with_local(custom, custom_source)
    permissive = extended.ids_for_license_tier("permissive")
    assert "mine/open" in permissive
    assert "mine/custom" not in permissive


# ------------------------------------------------------------------ derived licensing


def test_a_permissive_dataset_is_cleared_for_commercial_use(catalog: Catalog) -> None:
    rows = [row(catalog, s, f"{s}/x") for s in sorted(PERMISSIVE_SOURCES)]
    summary = derived_license_summary(rows, catalog)
    assert (summary.tier, summary.commercial_ok) == ("permissive", True)
    assert summary.tiers_present == ("permissive",)
    assert not (summary.has_non_commercial)
    assert not (summary.has_unspecified)
    assert summary.licenses == ("BSD-3-Clause", "CC-BY-3.0", "CC-BY-4.0")
    assert summary.per_source_licenses["edp"] == "CC-BY-4.0"
    assert "commercial use too" in summary.recommended_release_note


def test_one_restricted_source_sets_the_tier(catalog: Catalog) -> None:
    summary = derived_license_summary([row(catalog, "edp"), row(catalog, "csiro_enwl")], catalog)
    assert (summary.tier, summary.commercial_ok, summary.has_non_commercial) == (
        "non_commercial", False, True,
    )  # fmt: skip
    assert summary.licenses == ("CC-BY-4.0", "CC-BY-NC-3.0")
    assert "`csiro_enwl` carry a non-commercial licence" in summary.recommended_release_note


def test_an_unlicensed_source_is_never_reduced_to_its_scripts_licence(catalog: Catalog) -> None:
    summary = derived_license_summary([row(catalog, "epri_ieee")], catalog)
    assert summary.tier == "unspecified"
    text = catalog.source("epri_ieee").license
    assert summary.licenses == tuple(sorted(("BSD-3-Clause", text)))  # the text says "no licence"


def test_non_commercial_and_unspecified_together_are_restricted_mixed(catalog: Catalog) -> None:
    rows = [row(catalog, s) for s in catalog.sources]
    summary = derived_license_summary(rows, catalog)
    assert summary.tier == "restricted_mixed"
    assert summary.tiers_present == ("permissive", "non_commercial", "unspecified")
    assert summary.has_non_commercial
    assert summary.has_unspecified
    assert not summary.commercial_ok
    note = summary.recommended_release_note
    assert "`csiro_enwl`" in note
    assert "`epri_ieee`" in note
    assert "permissive" in note


def test_rows_off_the_catalog_are_classified_from_their_text(catalog: Catalog) -> None:
    rows = [
        {"network_id": "mine/a", "source": "local", "license": "CC0-1.0"},
        {"network_id": "mine/b", "source": "local", "license": "custom"},
        {"network_id": "src/x", "source": "src", "license": "CC0-1.0"},  # a test source
        {"network_id": "edp/rural", "source": "edp", "license": "an older licence text"},
    ]
    summary = derived_license_summary(rows, catalog)
    assert summary.per_source_tiers == {
        "mine/a": "permissive", "mine/b": "unspecified", "src": "permissive", "edp": "unspecified",
    }  # fmt: skip
    assert summary.licenses == ("CC0-1.0", "an older licence text", "custom")
    assert derived_license_summary([], catalog).tier == "unspecified"  # nothing to clear


def test_the_card_states_the_tier(catalog: Catalog) -> None:
    permissive = licensing_lines([row(catalog, "edp"), row(catalog, "smartds")])
    assert permissive[0] == "## Licensing"
    assert "`permissive` (commercial use allowed)" in permissive[2]
    restricted = "\n".join(licensing_lines([row(catalog, "edp"), row(catalog, "csiro_enwl")]))
    assert "`non_commercial` (no commercial use)" in restricted
    assert "`csiro_enwl` non_commercial" in restricted
    assert "`edp` permissive" in restricted


# ------------------------------------------------------------------ Croissant


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("licences")
    generate(executor.config(), root / "out", catalog=executor.catalog(root), root=root)
    return root / "out"


def relicensed(dataset: Path, out: Path, source: str, text: str) -> Path:
    """A copy of ``dataset`` whose networks carry ``source`` and its licence ``text``."""
    shutil.copytree(dataset, out)
    path = out / "catalog" / "networks.parquet"
    table = pq.read_table(path)
    for name, value in (("source", source), ("license", text)):
        column = pa.array([value] * table.num_rows, pa.string())
        table = table.set_column(table.schema.get_field_index(name), name, column)
    pq.write_table(table, path)
    return out


@pytest.fixture(
    params=sorted(load_catalog().sources), ids=sorted(load_catalog().sources), scope="module"
)
def catalog_source(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def test_croissant_licences_are_spdx_urls_and_never_overclaim(
    dataset: Path, tmp_path: Path, catalog: Catalog, catalog_source: str
) -> None:
    src = catalog.source(catalog_source)
    doc = croissant(relicensed(dataset, tmp_path / "d", catalog_source, src.license))
    urls = [SPDX.format(i) for i in src.spdx_ids]
    limitations = doc["rai:dataLimitations"]
    if src.license_tier == "unspecified":
        assert doc["license"] == sorted([*urls, src.license])
    else:
        assert doc["license"] == sorted(urls)
    restriction = derived_license_summary([row(catalog, catalog_source)]).recommended_release_note
    assert (restriction in limitations) == (src.license_tier != "permissive")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # rdflib, inside mlcroissant
def test_a_restricted_dataset_passes_the_official_validator(
    dataset: Path, tmp_path: Path, catalog: Catalog
) -> None:
    pytest.importorskip("mlcroissant")
    text = catalog.source("epri_ieee").license
    path = write_croissant(relicensed(dataset, tmp_path / "d", "epri_ieee", text))
    assert all("datePublished" in w for w in validate(path))


# ------------------------------------------------------------------ benchmark configs

BENCHMARKS = sorted(CONFIGS.glob("benchmark_*.yaml"))


@pytest.fixture
def no_opf_extra_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate OPF configs without the `opf` extra: every other rule still applies."""
    monkeypatch.setattr(config_load, "_opf_requirements", lambda config: [])


def benchmark(name: str) -> GenerationConfig:
    return load_config(CONFIGS / f"benchmark_{name}.yaml")


def selected(config: GenerationConfig, catalog: Catalog) -> list[str]:
    return [s.network_id for s in select_networks(config.networks, catalog)]


def test_the_four_benchmark_configs_exist() -> None:
    assert [p.name for p in BENCHMARKS] == [
        "benchmark_opf_curated.yaml",
        "benchmark_pf_permissive.yaml",
        "benchmark_pf_research.yaml",
        "benchmark_qsts_plans.yaml",
    ]


@pytest.mark.usefixtures("no_opf_extra_check")
@pytest.mark.parametrize("path", BENCHMARKS, ids=[p.name for p in BENCHMARKS])
def test_a_benchmark_config_validates(path: Path) -> None:
    config = load_config(path)
    assert config.dataset_name == path.stem


def test_the_permissive_benchmark_is_the_permissive_subset(catalog: Catalog) -> None:
    config = benchmark("pf_permissive")
    assert set(selected(config, catalog)) == set(catalog.ids_for_license_tier("permissive"))
    rows = [row(catalog, catalog.network(i).source, i) for i in selected(config, catalog)]
    assert derived_license_summary(rows, catalog).commercial_ok


def test_the_research_benchmark_is_every_converging_network(catalog: Catalog) -> None:
    config = benchmark("pf_research")
    expected = catalog.ids_for_license_tier("research", converging_only=True)
    assert set(selected(config, catalog)) == set(expected)
    rows = [row(catalog, catalog.network(i).source, i) for i in expected]
    assert derived_license_summary(rows, catalog).tier == "restricted_mixed"


def test_the_two_pf_benchmarks_share_one_recipe() -> None:
    """Same draws for a network in both datasets: only the name, networks and counts differ."""

    def recipe(name: str) -> dict[str, Any]:
        raw = yaml.safe_load((CONFIGS / f"benchmark_{name}.yaml").read_text(encoding="utf-8"))
        del raw["dataset_name"], raw["networks"]
        del raw["variants"]["n_variants"], raw["scenarios"]["n_scenarios_per_variant"]
        return dict(raw)

    assert recipe("pf_permissive") == recipe("pf_research")
    config = benchmark("pf_permissive")
    assert config.loads.zip is not None
    assert config.variants.topology is not None
    assert config.pv.reactive.mode == "volt_var"
    assert config.pv.volt_watt is not None
    assert config.scenarios.controls.mode == "static_settle"


@pytest.mark.usefixtures("no_opf_extra_check")
def test_the_opf_benchmark_spans_every_source_with_every_der(catalog: Catalog) -> None:
    config = benchmark("opf_curated")
    sources = {catalog.network(i).source for i in selected(config, catalog)}
    assert sources == set(catalog.sources)
    assert config.opf is not None
    assert config.opf.costs.preset == "economic"
    assert None not in (config.wind, config.storage, config.dg)
    # the source stays inside the voltage limits: a source bus outside them is infeasible
    limits = config.networks.voltage_limits
    assert limits.vmin_pu < 0.98 < 1.04 < limits.vmax_pu


@pytest.mark.usefixtures("no_opf_extra_check")
def test_the_qsts_benchmark_plans_a_day_of_storage(catalog: Catalog) -> None:
    config = benchmark("qsts_plans")
    scenarios = config.scenarios
    assert scenarios.mode == "qsts"
    assert scenarios.plans is not None
    assert scenarios.plans.horizon == 24
    assert scenarios.storage is not None
    assert config.storage is not None
    assert config.loads.provider == "network_loadshapes"
    ids = selected(config, catalog)
    assert set(ids) <= set(catalog.ids_for_license_tier("permissive"))
    # every trajectory fits the shortest hourly loadshape of the set (edp/rural: 168 h)
    t = scenarios.trajectories
    assert max(t.start_indices) + t.warmup_steps + t.steps <= 168
    assert scenarios.plans.window_starts(t.steps) == (0, 24)
