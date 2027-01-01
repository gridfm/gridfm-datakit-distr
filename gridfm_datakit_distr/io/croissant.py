"""Croissant metadata of a dataset.

``croissant.json`` describes the dataset in MLCommons Croissant 1.0 (JSON-LD): one file set per
partitioned table (``<table>/*.parquet``), one file object with its SHA-256 per single-file table,
one record set per table with the columns its files store (``io/schema.py`` for this schema
version; a list column is a repeated field; a QSTS dataset's trajectory and plan tables when it
holds them), licences (SPDX URLs, and the text of any source without a formal licence on all its
data: ``networks.catalog.derived_license_summary``) and citations from ``catalog/networks``, and
the Responsible-AI (RAI) fields: those this generator knows from the resolved config (how the data
were made, its known limitations: those of the dataset card, and the licensing restriction of a
dataset not cleared for commercial use), the others as placeholders for the
publisher, who may set any RAI field (``rai``). Nothing in it depends on the date or the machine,
so it is the same for the same dataset and fields. Validation (``validate``) needs the optional
``mlcroissant``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.card import can_be_positive, known_limitations, rated_elements
from gridfm_datakit_distr.io.manifest import Manifest, atomic_write_text
from gridfm_datakit_distr.networks.catalog import derived_license_summary

CONFORMS_TO = "http://mlcommons.org/croissant/1.0"
CONTEXT: dict[str, Any] = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "equivalentProperty": "cr:equivalentProperty",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileProperty": "cr:fileProperty",
    "fileObject": "cr:fileObject",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "parentField": "cr:parentField",
    "path": "cr:path",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "samplingRate": "cr:samplingRate",
    "sc": "https://schema.org/",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
}
"""The Croissant 1.0 context (as in the specification and mlcroissant's ``make_context``)."""
PARQUET = "application/x-parquet"
PLACEHOLDER = "To be completed by the publisher before release."
RAI_FIELDS = (
    "rai:dataCollection",
    "rai:dataCollectionType",
    "rai:dataCollectionMissingData",
    "rai:dataCollectionRawData",
    "rai:dataCollectionTimeframe",
    "rai:dataImputationProtocol",
    "rai:dataManipulationProtocol",
    "rai:dataPreprocessingProtocol",
    "rai:dataAnnotationProtocol",
    "rai:dataAnnotationPlatform",
    "rai:dataAnnotationAnalysis",
    "rai:dataReleaseMaintenancePlan",
    "rai:personalSensitiveInformation",
    "rai:dataSocialImpact",
    "rai:dataBiases",
    "rai:dataLimitations",
    "rai:dataUseCases",
    "rai:annotationsPerItem",
    "rai:annotatorDemographics",
    "rai:machineAnnotationTools",
    "rai:dataCollectionTimeFrame",
    "rai:dataDataManipulationProtocol",
)
"""The properties of the Croissant RAI 1.0 specification (its property table), and the two that
mlcroissant 1.x reads under other names (the last two): the keys a publisher's ``rai`` fields may
set."""
RAI_PLACEHOLDERS = (
    "rai:dataCollectionMissingData",
    "rai:dataCollectionRawData",
    "rai:dataPreprocessingProtocol",
    "rai:dataBiases",
    "rai:dataUseCases",
    "rai:dataSocialImpact",
    "rai:personalSensitiveInformation",
    "rai:dataReleaseMaintenancePlan",
)
"""RAI fields only the publisher knows: :data:`PLACEHOLDER` unless ``rai`` sets them."""


def check_rai(rai: object) -> dict[str, str | list[str]]:
    """``rai`` as RAI fields: a mapping of properties of :data:`RAI_FIELDS`, ``rai:`` prefix
    included, each to a non-empty string or a non-empty list of them; :class:`ValueError` naming
    every bad entry otherwise. Whether a property takes several values is left to ``validate``."""
    if not isinstance(rai, Mapping):
        raise ValueError(f"expected a mapping of rai:* fields, got {type(rai).__name__}")
    problems = []
    for key, value in rai.items():
        if key not in RAI_FIELDS:
            hint = f" (did you mean 'rai:{key}'?)" if f"rai:{key}" in RAI_FIELDS else ""
            problems.append(f"{key!r} is not a Croissant RAI field{hint}")
        elif not (_text(value) or (isinstance(value, list) and value and all(map(_text, value)))):
            problems.append(f"{key}: expected a non-empty string or a list of them, got {value!r}")
    if problems:
        raise ValueError("; ".join(problems))
    return dict(rai)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _collection(config: Mapping[str, Any], catalog: Sequence[Mapping[str, Any]]) -> str:
    """``rai:dataCollection``: how the data were made, from the resolved config (a key the config
    of an earlier version lacks counts as its default)."""
    local = [n["source"] == "local" for n in catalog]
    models = [
        *(["published distribution network models"] if not all(local) else []),
        *(["users' own OpenDSS circuits"] if any(local) else []),
    ]
    variants, loads, pv = config["variants"], config["loads"], config.get("pv") or {}
    own = loads["provider"] == "network_loadshapes"
    profiles = "the networks' loadshapes" if own else "synthetic profiles"
    inputs = [
        f"loads from {profiles}"
        + (" with ZIP voltage dependence" if loads.get("zip") is not None else "")
    ]
    if can_be_positive(pv.get("penetration", 1.0)):
        controls = [
            *(["volt-var"] if (pv.get("reactive") or {}).get("mode") == "volt_var" else []),
            *(["volt-watt"] if pv.get("volt_watt") is not None else []),
            *(["voltage trips"] if pv.get("trip") is not None else []),
        ]
        inputs.append(
            "rooftop PV on a clear sky at a drawn latitude and day"
            + (f" ({', '.join(controls)})" if controls else "")
        )
    wind = config.get("wind")
    if wind is not None and can_be_positive(wind["penetration"]):
        inputs.append("small wind turbines")
    storage = config.get("storage")
    if (
        storage is not None
        and can_be_positive(storage.get("share", 0.0))
        and can_be_positive(pv.get("penetration", 1.0))
    ):
        energy = config["scenarios"].get("storage")
        inputs.append(
            "battery storage at drawn set-points"
            if energy is None
            else f"battery storage with its energy ledger ({energy['policy']} baseline)"
        )
    if config.get("dg") is not None:
        inputs.append("dispatchable generators")
    scenarios = config["scenarios"]
    u2 = scenarios.get("source_unbalance", 0.0)
    unbalance = (
        u2["mean"] > 0 or u2["sigma"] > 0  # a QSTS process, not a value spec
        if scenarios.get("mode") == "qsts"
        else can_be_positive(u2)
    )
    inputs.append("source voltages" + (" with a negative sequence" if unbalance else ""))
    inputs.append(f"regulator and capacitor controls ({scenarios['controls']['mode']})")
    what = " and ".join(models)
    text = (
        f"Simulated with gridfm-datakit-distr and OpenDSS. {what[0].upper()}{what[1:]} "
        "(catalog/networks: source, licence, citation, checksum) are perturbed into "
        f"{variants['n_variants']} variant(s) each"
        + (", topology changes included," if variants.get("topology") is not None else "")
        + " and solved by three-phase unbalanced power flow for sampled scenarios: "
        + "; ".join(inputs)
        + "."
    )
    if config.get("opf") is not None:
        text += (
            " OPF labels: the minimum-cost unbalanced AC OPF of each scenario, solved with Ipopt "
            "and verified in OpenDSS."
        )
    return text


def _data_type(t: pa.DataType) -> str:
    if pa.types.is_integer(t):
        return "sc:Integer"
    if pa.types.is_floating(t):
        return "sc:Float"
    if pa.types.is_boolean(t):
        return "sc:Boolean"
    return "sc:Text"


def _field(table: str, f: pa.Field[Any], reference: dict[str, Any]) -> dict[str, Any]:
    """The record-set field of column ``f``; a list column is a repeated field of its items."""
    repeated = pa.types.is_list(f.type)
    return {
        "@type": "cr:Field",
        "@id": f"{table}/{f.name}",
        "name": f.name,
        "dataType": _data_type(f.type.value_type if repeated else f.type),
        **({"repeated": True} if repeated else {}),
        "source": {**reference, "extract": {"column": f.name}},
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _license(text: str) -> str:
    """An SPDX identifier as its URL; a URL, free text or ``custom`` (a custom network's
    default: no licence given, not an SPDX identifier) as given."""
    url = text.startswith(("http://", "https://"))
    if text and text != "custom" and " " not in text and not url:
        return f"https://spdx.org/licenses/{text}.html"
    return text


def croissant(root: Path, *, rai: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The Croissant metadata of the dataset in ``root``; the RAI fields ``rai``
    (:func:`check_rai`) replace those generated and the placeholders."""
    fields = check_rai(rai or {})
    manifest = Manifest.load(root)
    config = manifest.config
    catalog = pq.read_table(root / "catalog" / "networks.parquet").to_pylist()
    distribution: list[dict[str, Any]] = []
    record_sets: list[dict[str, Any]] = []
    tables = {**schema.SCENARIO_TABLES, **schema.TABLES, **schema.TRAJECTORY_TABLES,
              **schema.WINDOW_TABLES}  # fmt: skip
    for name in tables:  # those the dataset holds: the QSTS ones are optional
        single, parts = root / f"{name}.parquet", root / name
        first = min(parts.glob("*.parquet"), default=None) if parts.is_dir() else None
        file_id = f"{name}-files"
        if single.is_file():
            distribution.append({
                "@type": "cr:FileObject", "@id": file_id, "name": file_id,
                "contentUrl": f"{name}.parquet", "encodingFormat": PARQUET,
                "sha256": _sha256(single),
            })  # fmt: skip
            reference = {"fileObject": {"@id": file_id}}
            stored = pq.read_schema(single)
        elif first is not None:
            distribution.append({
                "@type": "cr:FileSet", "@id": file_id, "name": file_id,
                "encodingFormat": PARQUET, "includes": f"{name}/*.parquet",
            })  # fmt: skip
            reference = {"fileSet": {"@id": file_id}}
            stored = pq.read_schema(first)
        else:
            continue
        record_sets.append(
            {
                "@type": "cr:RecordSet",
                "@id": name,
                "name": name,
                "description": f"Table {name} (docs/manual/outputs.md of gridfm-datakit-distr).",
                "field": [_field(name, f, reference) for f in stored],
            }
        )
    networks = [n["network_id"] for n in manifest.networks]
    licensing = derived_license_summary(catalog)
    limitations = known_limitations(manifest, catalog, rated_elements(root))
    if not licensing.commercial_ok:
        limitations.append(licensing.recommended_release_note)
    citations = sorted({str(n["citation"]) for n in catalog if n["citation"]})
    description = (
        f"Power-flow dataset of {len(networks)} three-phase unbalanced distribution network(s) "
        f"({', '.join(networks)}), {config['variants']['n_variants']} variant(s) each, "
        f"{config['scenarios']['n_scenarios_per_variant']} scenarios per variant, generated by "
        f"gridfm-datakit-distr {manifest.versions.get('generator', '?')} with OpenDSS "
        f"(schema {manifest.schema_version}; tables in the generator's "
        "docs/manual/outputs.md). The "
        "generator's command export-posseq writes its positive-sequence equivalent in "
        "gridfm-datakit's layout."
    )
    doc: dict[str, Any] = {
        "@context": CONTEXT,
        "@type": "sc:Dataset",
        "conformsTo": CONFORMS_TO,
        "name": config["dataset_name"],
        "description": description,
        "version": manifest.schema_version,
        "license": sorted({_license(text) for text in licensing.licenses}),
        "citeAs": "\n\n".join(citations),
        "keywords": ["power flow", "distribution network", "three-phase", "unbalanced", "OpenDSS"],
        "distribution": distribution,
        "recordSet": record_sets,
        "rai:dataCollection": _collection(config, catalog),
        "rai:dataCollectionType": "Simulation",
        "rai:dataLimitations": limitations,
        **dict.fromkeys(RAI_PLACEHOLDERS, PLACEHOLDER),
        **fields,
    }
    return doc


def write_croissant(root: Path, *, rai: Mapping[str, Any] | None = None) -> Path:
    """Write ``croissant.json`` in the dataset, with the RAI fields ``rai``; returns its path."""
    path = root / "croissant.json"
    text = json.dumps(croissant(root, rai=rai), indent=1, ensure_ascii=False) + "\n"
    atomic_write_text(path, text)
    return path


def validate(path: Path) -> list[str]:
    """Validate with mlcroissant (raises ``mlcroissant.ValidationError`` on errors); returns
    its warnings. Needs the optional ``mlcroissant``."""
    import mlcroissant as mlc

    dataset = mlc.Dataset(jsonld=str(path))
    return [str(w) for w in dataset.metadata.ctx.issues.warnings]
