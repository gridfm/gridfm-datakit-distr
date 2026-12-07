"""Croissant metadata of a dataset.

``croissant.json`` describes the dataset in MLCommons Croissant 1.0 (JSON-LD): one file set per
partitioned table (``<table>/*.parquet``), one file object with its SHA-256 per single-file table,
one record set per table with the columns its files store (``io/schema.py`` for this schema
version; an earlier dataset lacks the columns added since), the passports as a JSON file set,
licences and citations from the passports (with PVGIS series, their licence, attribution and the
acknowledgements of PVGIS's databases too), and the Responsible-AI fields: those this generator
knows (how the data were made), the others as placeholders for the publisher. Nothing in it
depends on the date or the machine, so it is the same for the same dataset. Validation
(``validate``) needs the optional ``mlcroissant``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.card import records
from gridfm_datakit_distr.io.manifest import Manifest, atomic_write_text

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
PVGIS_LICENSE = "CC-BY-4.0"
"""PVGIS outputs: CC BY 4.0 (JRC Data Catalogue; European Commission reuse policy)."""
UPSTREAM = {
    "SARAH": (
        "PV output computed by PVGIS from data of EUMETSAT's Satellite Application Facility on "
        "Climate Monitoring (CM SAF): SARAH-3, https://doi.org/10.5676/EUM_SAF_CM/SARAH/V003."
    ),
    "ERA5": (
        "Contains modified Copernicus Climate Change Service information (ERA5, through PVGIS). "
        "Neither the European Commission nor ECMWF is responsible for any use that may be made "
        "of the Copernicus information or data it contains."
    ),
}
"""Acknowledgement of the databases behind a PVGIS 5.3 series, by a name its ``radiation_db`` or
``meteo_db`` contains (PVGIS-SARAH3, PVGIS-ERA5, ERA5)."""
PLACEHOLDER = "To be completed by the publisher before release."
RAI_KNOWN = {
    "rai:dataCollection": (
        "Simulated. Published distribution network models (see each network's passport: source, "
        "licence, recipe) are perturbed into variants and solved in OpenDSS for sampled loads, "
        "rooftop PV and source voltages (gridfm-datakit-distr)."
    ),
    "rai:dataCollectionType": "Simulation",
}
RAI_PLACEHOLDERS = (
    "rai:dataCollectionMissingData",
    "rai:dataCollectionRawData",
    "rai:dataPreprocessingProtocol",
    "rai:dataBiases",
    "rai:dataUseCases",
    "rai:dataLimitations",
    "rai:dataSocialImpact",
    "rai:personalSensitiveInformation",
    "rai:dataReleaseMaintenancePlan",
)


def _data_type(t: pa.DataType) -> str:
    if pa.types.is_integer(t):
        return "sc:Integer"
    if pa.types.is_floating(t):
        return "sc:Float"
    if pa.types.is_boolean(t):
        return "sc:Boolean"
    return "sc:Text"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _license(text: str) -> str:
    """An SPDX identifier as its URL; a URL or free text as given."""
    if text and " " not in text and not text.startswith(("http://", "https://")):
        return f"https://spdx.org/licenses/{text}.html"
    return text


def _pvgis_terms(networks: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Licences and citations of the PVGIS series of ``networks`` (``manifest.networks``): none
    without a series; else CC BY 4.0, the PVGIS attribution(s), then the upstream databases'
    acknowledgements, in :data:`UPSTREAM`'s order."""
    found = [r for n in networks for r in records(n.get("pvgis", []))]
    if not found:
        return [], []
    databases = " ".join(f"{r['radiation_db']} {r['meteo_db']}" for r in found)
    citations = sorted({f"{r['attribution']} ({r['source_url']})" for r in found})
    citations += [text for name, text in UPSTREAM.items() if name in databases]
    return [_license(PVGIS_LICENSE)], citations


def croissant(root: Path) -> dict[str, Any]:
    """The Croissant metadata of the dataset in ``root``."""
    manifest = Manifest.load(root)
    config = manifest.config
    passports = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((root / "catalog" / "passports").rglob("*.json"))
    ]
    distribution: list[dict[str, Any]] = []
    record_sets: list[dict[str, Any]] = []
    for name in {**schema.SCENARIO_TABLES, **schema.TABLES}:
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
                "field": [
                    {
                        "@type": "cr:Field",
                        "@id": f"{name}/{f.name}",
                        "name": f.name,
                        "dataType": _data_type(f.type),
                        "source": {**reference, "extract": {"column": f.name}},
                    }
                    for f in stored  # the columns on disk: a dataset of an earlier schema
                ],
            }
        )
    pattern = "catalog/passports/**/*.json"
    if any(root.glob(pattern)):
        distribution.append({
            "@type": "cr:FileSet", "@id": "passports-files", "name": "passports-files",
            "description": "network passports", "encodingFormat": "application/json",
            "includes": pattern,
        })  # fmt: skip
    networks = [n["network_id"] for n in manifest.networks]
    pvgis_licenses, pvgis_citations = _pvgis_terms(manifest.networks)
    citations = sorted({str(p["citation"]) for p in passports if p.get("citation")})
    citations += [c for c in pvgis_citations if c not in citations]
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
        "license": sorted({_license(str(p["license"])) for p in passports} | set(pvgis_licenses)),
        "citeAs": "\n\n".join(citations),
        "keywords": ["power flow", "distribution network", "three-phase", "unbalanced", "OpenDSS"],
        "distribution": distribution,
        "recordSet": record_sets,
        **RAI_KNOWN,
        **dict.fromkeys(RAI_PLACEHOLDERS, PLACEHOLDER),
    }
    return doc


def write_croissant(root: Path) -> Path:
    """Write ``croissant.json`` in the dataset; returns its path."""
    path = root / "croissant.json"
    atomic_write_text(path, json.dumps(croissant(root), indent=1, ensure_ascii=False) + "\n")
    return path


def validate(path: Path) -> list[str]:
    """Validate with mlcroissant (raises ``mlcroissant.ValidationError`` on errors); returns
    its warnings. Needs the optional ``mlcroissant``."""
    import mlcroissant as mlc

    dataset = mlc.Dataset(jsonld=str(path))
    return [str(w) for w in dataset.metadata.ctx.issues.warnings]
