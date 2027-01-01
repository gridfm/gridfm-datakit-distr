"""Network catalog: sources (what to download and how to verify it) and networks (masters).

The catalog lives in ``catalog.yaml`` next to this module; per-source checksums live in
``manifests/<source>.sha256`` (``sha256sum`` format). A local network (:func:`local_network`) is
a user's own OpenDSS circuit on disk, added to a catalog with :meth:`Catalog.with_local`.
"""

from __future__ import annotations

import codecs
import functools
import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

NeutralRepresentation = Literal["explicit", "kron", "mixed"]
LicenseTier = Literal["permissive", "non_commercial", "unspecified"]
"""Redistribution class of a source's data: ``permissive``, commercial use allowed with
attribution or notice; ``non_commercial``, part of the data under a non-commercial licence;
``unspecified``, part of the data without a formal licence."""
DatasetLicenseTier = Literal["permissive", "non_commercial", "unspecified", "restricted_mixed"]
"""Tier of a derived dataset: the single most restrictive tier of its networks, or
``restricted_mixed`` when both ``non_commercial`` and ``unspecified`` networks are present."""
SubsetTier = Literal["permissive", "research", "all"]
"""Network subsets of :meth:`Catalog.ids_for_license_tier`."""
LICENSE_TIERS: tuple[LicenseTier, ...] = ("permissive", "non_commercial", "unspecified")
PERMISSIVE_SPDX = frozenset(
    {"Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-3.0", "CC-BY-4.0", "CC0-1.0", "MIT"}
)
"""SPDX identifiers that allow commercial use with attribution or notice (no share-alike)."""
KNOWN_NON_CONVERGENT = frozenset({"csiro_enwl/n13_f4"})
"""Catalog networks whose base case does not converge at their nominal loads (docs/manual/
networks.md, "Known differences and exclusions")."""

_PACKAGE = "gridfm_datakit_distr.networks"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SPDX_ID = re.compile(r"^[A-Za-z0-9.+-]+$")
_NON_COMMERCIAL = re.compile(r"-NC\b|non-?commercial", re.IGNORECASE)


class CatalogError(ValueError):
    """The catalog or a manifest is malformed or inconsistent."""


def safe_relative_path(path: str) -> str:
    """Validate a POSIX path relative to a source directory (no absolute paths, no '..')."""
    pure = PurePosixPath(path)
    if not path or "\\" in path or pure.is_absolute() or ".." in pure.parts:
        raise CatalogError(f"unsafe relative path: {path!r}")
    return str(pure)


def parse_manifest(text: str, origin: str = "<manifest>") -> dict[str, str]:
    """Parse ``<sha256>  <relative path>`` lines (``sha256sum`` format); '#' starts a comment."""
    entries: dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        digest, sep, path = line.partition("  ")
        if not sep or not _SHA256.match(digest):
            raise CatalogError(f"{origin}:{lineno}: expected '<sha256>  <path>', got {line!r}")
        path = safe_relative_path(path)
        if path in entries:
            raise CatalogError(f"{origin}:{lineno}: duplicate entry {path!r}")
        entries[path] = digest
    return entries


def format_manifest(entries: Mapping[str, str]) -> str:
    """Canonical manifest text: one ``<sha256>  <path>`` line per file, sorted by path."""
    return "".join(f"{entries[path]}  {path}\n" for path in sorted(entries))


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _SourceBase(_Model):
    id: str
    title: str
    homepage: str
    license: str
    citation: str
    doi: str | None = None
    notes: str = ""
    license_tier: LicenseTier | None = None
    """Redistribution class of the source's data; required in the packaged catalog
    (:func:`load_catalog`), optional in others (None: classified from ``license``,
    :func:`license_tier_of`)."""
    spdx_ids: list[str] = Field(default_factory=list)
    """SPDX identifiers of the licences in ``license``; for an ``unspecified`` source, those of
    the parts that have one (e.g. the scripts, not the feeder data)."""
    manifest: dict[str, str] = Field(default_factory=dict)
    """Relative path -> SHA-256 of every file of the source (from ``manifests/<id>.sha256``)."""

    @property
    def commercial_use(self) -> bool:
        """Whether the source's data may be redistributed for commercial use."""
        return license_tier_of(self) == "permissive"

    @property
    def manifest_sha256(self) -> str:
        """Fingerprint of the manifest; a cached copy is valid only for the same fingerprint."""
        return hashlib.sha256(format_manifest(self.manifest).encode()).hexdigest()


class GithubSource(_SourceBase):
    """Files of a GitHub repository at a pinned commit, verified against the manifest's SHA-256;
    a listing through the GitHub API (``fetch --allow-unverified``, or an empty manifest) also
    checks each file's git blob SHA-1 and size."""

    kind: Literal["github"]
    repo: str
    revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    subdir: str
    include: list[str]
    """Paths relative to ``subdir``; entries ending with '/' select whole folders."""


class CsiroDapSource(_SourceBase):
    """A CSIRO Data Access Portal collection version, listed through the DAP web service."""

    kind: Literal["csiro_dap"]
    collection: int
    version: int
    api_base: str = "https://data.csiro.au/dap/ws/v2"
    exclude: list[str] = Field(default_factory=list)
    """fnmatch patterns of listed files to skip (e.g. macOS ``.DS_Store``)."""


class ArchivesSource(_SourceBase):
    """Archives downloaded from fixed URLs and extracted into ``<archive stem>/``."""

    kind: Literal["archives"]
    archives: dict[str, str]
    """Archive file name -> download URL."""


class FilesSource(_SourceBase):
    """Static files downloaded directly from ``base_url/<path>`` for every path in the manifest."""

    kind: Literal["files"]
    base_url: str


Source = GithubSource | CsiroDapSource | ArchivesSource | FilesSource


class Network(_Model):
    """A network: a master file inside a source."""

    id: str
    source: str
    master: str
    """Path of the master file relative to the source directory."""
    neutral: NeutralRepresentation | None = None
    """Expected neutral classification of ``master`` (None: not yet known)."""
    representations: dict[str, str] = Field(default_factory=dict)
    """Alternative models of the same feeder: representation name -> master path."""
    extra_commands: list[str] = Field(default_factory=list)
    """OpenDSS commands run right after the master (``DssContext.load``): documented
    corrections of the source model, each justified in a comment of ``catalog.yaml``."""
    master_stop_before: str | None = None
    """Compile only the lines of ``master`` before this line (compared stripped, ignoring case):
    for masters that go on to run simulations and exports (EDP)."""
    base_loads: Literal["as_is", "loadshape_coincident_peak"] = "as_is"
    """``loadshape_coincident_peak``: each load's base kW and kvar become ``c`` times the mean of
    its daily (else yearly) loadshape, ``c`` the network's coincident peak over the profile window
    divided by the sum of the means (``normalize.loads.loads_at_coincident_peak``), for sources
    whose base values are placeholders (EDP: kW = kvar = 1). Base kW at the peak is OpenDSS's
    convention, as in the other sources."""
    nominal_kv_ln: dict[float, float] = Field(default_factory=dict)
    """Nominal phase-to-neutral voltage (kV) of the buses of a voltage level, keyed by the level's
    line-to-line base (kV), where it differs from the base (e.g. a 230 V network on a 416 V base);
    voltage limits are per unit of it. Levels not listed: the nominal voltage is the base."""
    group: str | None = None
    """Group of the network for the grouped benchmark splits (``evaluation.splits``): networks
    that are copies or parts of one network share it (the feeders of a CSIRO network, a test
    feeder derived from one of them). None: the network is alone in its group, named by its id."""
    load_level: bool = True
    """Whether the network's variants draw a load level ``L`` with synthetic loads
    (``loads.variant_scale``); false: ``L = 1``, nothing drawn. False for
    measured nominal loads (EDP) and for MV feeders, whose loads are spot or aggregate loads over
    many substation areas while ``L`` is measured on LV feeders of one area each (IEEE MV)."""

    def with_representation(self, name: str) -> Network:
        """This network compiled from its ``name`` master. The catalog's neutral expectation is
        the default master's: another master expects none, a Kron model expects ``kron``."""
        if name not in self.representations:
            raise CatalogError(
                f"{self.id}: no representation {name!r}; known: {sorted(self.representations)}"
            )
        master = self.representations[name]
        neutral = "kron" if name == "kron" else (self.neutral if master == self.master else None)
        return self.model_copy(update={"master": master, "neutral": neutral})


class Collection(_Model):
    """A rule that expands the master files of a source manifest into networks."""

    source: str
    id: str
    """``str.format`` template over the named groups of ``match`` (numeric groups as int)."""
    match: str
    """Regex over manifest paths with a ``representation`` group and the id groups."""
    representations: dict[str, str | None]
    """Folder (value of the ``representation`` group) -> representation name; null: a folder of
    the source that is not loaded."""
    default: str
    neutral: NeutralRepresentation | None = None
    nominal_kv_ln: dict[float, float] = Field(default_factory=dict)
    """Nominal phase-to-neutral voltage (kV) of the buses of a voltage level, keyed by the level's
    line-to-line base (kV), where it differs from the base (e.g. a 230 V network on a 416 V base);
    voltage limits are per unit of it. Levels not listed: the nominal voltage is the base."""
    group: str | None = None
    """``str.format`` template, over the groups of ``match``, of each feeder's
    :attr:`Network.group` (None: each feeder alone)."""


class _CatalogFile(_Model):
    sources: dict[str, Annotated[Source, Field(discriminator="kind")]]
    networks: list[Network] = Field(default_factory=list)
    collections: list[Collection] = Field(default_factory=list)


LOCAL_SOURCE = "local"
"""Source of every local network: an OpenDSS circuit on disk, outside the catalog."""


class LocalSource(_Model):
    """Provenance of a local network, as ``catalog/networks`` records it. Nothing is fetched or
    checked against a manifest: the network is compiled from its master where it lies."""

    id: Literal["local"] = "local"
    license: str = "custom"
    citation: str = ""
    manifest_sha256: str
    """:func:`circuit_sha256` of the master when the network was added
    (``catalog/networks.source_sha256``)."""


def master_cut(master: Path, stop_before: str) -> bytes:
    """The bytes of ``master`` before the line ``stop_before``, which must occur exactly once
    (compared stripped, ignoring case); :class:`CatalogError` otherwise."""
    lines = master.read_bytes().splitlines(keepends=True)
    marker = stop_before.strip().lower()
    hits = [i for i, line in enumerate(lines) if _line_text(line).strip().lower() == marker]
    if len(hits) != 1:
        raise CatalogError(f"{master}: line {stop_before!r} occurs {len(hits)} times, expected 1")
    return b"".join(lines[: hits[0]])


def _line_text(line: bytes) -> str:
    """A line of an OpenDSS file as text: UTF-8, else (a legacy single-byte file) Latin-1."""
    try:
        return line.decode("utf-8")
    except UnicodeDecodeError:
        return line.decode("latin-1")


_QUOTES = {'"': '"', "'": "'", "(": ")", "[": "]", "{": "}"}
_INCLUDE = re.compile(r"\s*(\w+)[\s,]+(?:file\s*=\s*)?(.*)", re.IGNORECASE)


def _includes(text: str) -> list[tuple[bool, str]]:
    """``(is_compile, path)`` of each ``Redirect`` and ``Compile`` command of ``text``, as the
    engine reads them: abbreviated (``red``, ``c``: ``r`` and ``re`` are ``Reset``), the path
    quoted or up to a blank, ``,`` or ``!``, after an optional ``file=``; a line that starts with
    ``/*`` opens a block comment, which the first line holding ``*/`` closes."""
    found, block = [], False
    for line in text.splitlines():
        block = block or line.lstrip().startswith("/*")  # an indented comment opens a block too
        if block:
            block = "*/" not in line
            continue
        m = _INCLUDE.match(line)
        if m is None or m[2].startswith("="):
            continue
        command, rest = m[1].lower(), m[2]
        is_compile = "compile".startswith(command)
        if not (is_compile or (len(command) >= 3 and "redirect".startswith(command))):
            continue
        if rest[:1] in _QUOTES:
            path = rest[1:].partition(_QUOTES[rest[0]])[0]
        else:
            path = re.split(r"[\s,!]", rest, maxsplit=1)[0]
        if path:
            found.append((is_compile, path.replace("\\", "/")))
    return found


def circuit_sha256(master: Path, stop_before: str | None = None) -> str:
    """Fingerprint of the OpenDSS circuit of ``master``: the SHA-256 of the master file if it
    includes no other file, else the SHA-256 of the listing (:func:`format_manifest`) of the
    SHA-256 of every file the master reaches by ``Redirect`` or ``Compile``, the master included,
    by path relative to the master's folder. A relative path resolves as in the engine: against
    the including file's folder, or after a ``Compile`` against the compiled file's; the master's
    includes after ``stop_before`` (:func:`master_cut`) are not followed, and the master's own
    digest is of the cut bytes, so an edit after the cut line changes nothing. :class:`CatalogError`
    for an included file that does not exist. Files read otherwise (``File=``, ``PQCSVFile=``,
    ``Buscoords``, a ``Set DataPath``) are not followed."""
    master = master.resolve()
    # path -> the bytes to hash (None: read the file from disk). The master's are the cut bytes
    # when stop_before is set, so an edit after the cut line does not change the fingerprint.
    bytes_of: dict[Path, bytes | None] = {
        master: master_cut(master, stop_before) if stop_before is not None else None
    }
    todo = [master]
    while todo:
        path = todo.pop()
        folder = path.parent
        raw = bytes_of[path]
        if raw is None:
            raw = path.read_bytes()
        # the engine opens an include by its bytes, UTF-8 or not: undecodable ones are kept as
        # surrogates, which Path encodes back (os.fsencode)
        text = raw.removeprefix(codecs.BOM_UTF8).decode("utf-8", "surrogateescape")
        for is_compile, name in _includes(text):
            target = (folder / name).resolve()
            if not target.is_file():
                raise CatalogError(f"{path}: included file {name!r} not found ({target})")
            if target not in bytes_of:
                bytes_of[target] = None
                todo.append(target)
            if is_compile:  # the engine stays in the compiled file's folder
                folder = target.parent
    digests = {}
    for path, raw in bytes_of.items():
        digests[path] = hashlib.sha256(raw if raw is not None else path.read_bytes()).hexdigest()
    if len(digests) == 1:
        return digests[master]
    listing = {Path(os.path.relpath(p, master.parent)).as_posix(): d for p, d in digests.items()}
    return hashlib.sha256(format_manifest(listing).encode("utf-8", "surrogateescape")).hexdigest()


def local_network(
    master: Path,
    network_id: str | None = None,
    *,
    license: str = "custom",
    citation: str = "",
    **recipe: Any,
) -> tuple[Network, LocalSource]:
    """The local network compiled from the OpenDSS file ``master`` (made absolute) with the
    catalog recipe ``recipe`` (``neutral``, ``extra_commands``, ...), and its provenance, the
    :func:`circuit_sha256` of the circuit (up to ``master_stop_before``). Its id defaults to
    ``<folder>/<stem>`` of the master; :class:`CatalogError` if there is no such file, if it
    includes a missing file or if ``master_stop_before`` is not one of its lines."""
    path = master.absolute()
    if not path.is_file():
        raise CatalogError(f"{master}: no such OpenDSS file")
    network_id = network_id or f"{path.parent.name}/{path.stem}"
    network = Network(id=network_id, source=LOCAL_SOURCE, master=str(path), **recipe)
    digest = circuit_sha256(path, network.master_stop_before)
    return network, LocalSource(license=license, citation=citation, manifest_sha256=digest)


@dataclass(frozen=True)
class Catalog:
    """Sources and networks, validated and with collections expanded, and local networks."""

    sources: dict[str, Source]
    networks: dict[str, Network]
    local: dict[str, LocalSource] = field(default_factory=dict)
    """Provenance of the local networks (source :data:`LOCAL_SOURCE`) by network id."""

    def with_local(self, network: Network, source: LocalSource) -> Catalog:
        """This catalog and the local ``network``, which may replace a local network of its id,
        never a catalog one (:class:`CatalogError`)."""
        if network.id in self.networks and network.id not in self.local:
            raise CatalogError(f"{network.id!r} is the id of a catalog network")
        networks = {**self.networks, network.id: network}
        return Catalog(self.sources, networks, {**self.local, network.id: source})

    def source_of(self, network: Network) -> Source | LocalSource:
        """The provenance of ``network``: its catalog source, else its :class:`LocalSource`."""
        if network.source == LOCAL_SOURCE:
            return self.local[network.id]
        return self.source(network.source)

    def source(self, source_id: str) -> Source:
        """The source with id ``source_id`` (:class:`CatalogError` if none)."""
        if source_id not in self.sources:
            raise CatalogError(f"unknown source {source_id!r}; known: {sorted(self.sources)}")
        return self.sources[source_id]

    def network(self, network_id: str) -> Network:
        """The network with id ``network_id`` (:class:`CatalogError` if none)."""
        if network_id not in self.networks:
            raise CatalogError(f"unknown network {network_id!r}")
        return self.networks[network_id]

    def ids_for_license_tier(self, tier: SubsetTier, *, converging_only: bool = False) -> list[str]:
        """Ids of the networks of a subset, in catalog order: ``permissive``, those of a
        permissive source (:func:`license_tier_of`), the commercial-safe subset; ``research`` or
        ``all``, every network. ``converging_only`` drops :data:`KNOWN_NON_CONVERGENT`."""
        if tier not in ("permissive", "research", "all"):
            raise CatalogError(f"unknown subset {tier!r}; known: permissive, research, all")
        return [
            network_id
            for network_id, network in self.networks.items()
            if (tier != "permissive" or license_tier_of(self.source_of(network)) == "permissive")
            and not (converging_only and network_id in KNOWN_NON_CONVERGENT)
        ]

    def source_for(self, ident: str) -> Source:
        """Resolve a source id or a network id to its source (:class:`CatalogError` if neither)."""
        if ident in self.sources:
            return self.sources[ident]
        if ident in self.networks:
            return self.sources[self.networks[ident].source]
        raise CatalogError(
            f"{ident!r} is neither a source nor a network; sources: {sorted(self.sources)}; "
            f"networks e.g. {sorted(self.networks)[:6]}"
        )


def _spdx_expression(text: str) -> list[str] | None:
    """The SPDX identifiers of ``text`` if it is one or an ``AND`` of several, else None."""
    parts = re.split(r"\s+AND\s+", text.strip())
    return parts if all(_SPDX_ID.match(p) for p in parts) else None


def _tier_of_text(text: str) -> LicenseTier:
    if _NON_COMMERCIAL.search(text):
        return "non_commercial"
    ids = _spdx_expression(text)
    return "permissive" if ids and set(ids) <= PERMISSIVE_SPDX else "unspecified"


def license_tier_of(source_or_license: _SourceBase | LocalSource | str) -> LicenseTier:
    """The :data:`LicenseTier` of a source (its declared ``license_tier``, else its licence text
    classified) or of a licence text: ``non_commercial`` if it names a non-commercial licence,
    ``permissive`` if it is an SPDX expression of :data:`PERMISSIVE_SPDX` only, else
    ``unspecified`` (free text or ``custom``: nothing cleared)."""
    if isinstance(source_or_license, str):
        return _tier_of_text(source_or_license)
    declared = getattr(source_or_license, "license_tier", None)
    return declared if declared is not None else _tier_of_text(source_or_license.license)


@dataclass(frozen=True)
class DatasetLicenseSummary:
    """Licensing of a dataset derived from some networks (:func:`derived_license_summary`)."""

    tier: DatasetLicenseTier
    tiers_present: tuple[LicenseTier, ...]
    """Tiers of the networks, in :data:`LICENSE_TIERS` order."""
    per_source_licenses: dict[str, str]
    """Source id (a local network: its network id) -> its licence text."""
    per_source_tiers: dict[str, LicenseTier]
    licenses: tuple[str, ...]
    """Sorted SPDX identifiers of the sources, and the licence text of each source not fully
    covered by them (no SPDX expression, or an ``unspecified`` source)."""

    @property
    def commercial_ok(self) -> bool:
        return self.tier == "permissive"

    @property
    def has_non_commercial(self) -> bool:
        return "non_commercial" in self.tiers_present

    @property
    def has_unspecified(self) -> bool:
        return "unspecified" in self.tiers_present

    @property
    def recommended_release_note(self) -> str:
        """One paragraph on what the licences allow for the derived tables."""
        if not self.tiers_present:
            return "No networks: the dataset's licensing is unspecified."
        if self.commercial_ok:
            ids = ", ".join(i for i in self.licenses if _SPDX_ID.match(i))
            return (
                "Every network comes from a source licensed for commercial use with attribution "
                f"({ids}): the derived tables may be redistributed, for commercial use too, under "
                "those terms, citing every source."
            )

        def named(tier: LicenseTier) -> str:
            return ", ".join(f"`{s}`" for s, t in self.per_source_tiers.items() if t == tier)

        parts = []
        if self.has_non_commercial:
            parts.append(
                f"{named('non_commercial')} carry a non-commercial licence: the derived tables "
                "may not be redistributed for commercial use."
            )
        if self.has_unspecified:
            parts.append(
                f"{named('unspecified')} have no formal licence on (part of) their data: "
                "commercial redistribution of the derived tables is not cleared."
            )
        parts.append(
            "A commercial-safe dataset uses the permissive networks only "
            '(`Catalog.ids_for_license_tier("permissive")`).'
        )
        return " ".join(parts)


def derived_license_summary(
    network_records: Sequence[Mapping[str, Any]], catalog: Catalog | None = None
) -> DatasetLicenseSummary:
    """The licensing of a dataset of ``network_records`` (``catalog/networks`` rows, or any
    mappings with ``network_id``, ``source`` and ``license``). A record whose source and licence
    text are those of a source of ``catalog`` (default: the packaged one) takes its declared tier
    and SPDX ids; any other (a local network, an older licence text) is classified from its
    licence text (:func:`license_tier_of`)."""
    catalog = catalog if catalog is not None else load_catalog()
    texts: dict[str, str] = {}
    tiers: dict[str, LicenseTier] = {}
    licenses: set[str] = set()
    for record in network_records:
        source_id, text = str(record["source"]), str(record["license"])
        key = str(record["network_id"]) if source_id == LOCAL_SOURCE else source_id
        source = catalog.sources.get(source_id)
        if source is not None and source.license == text and source.license_tier is not None:
            tier, ids = source.license_tier, list(source.spdx_ids)
            covered = bool(ids) and tier != "unspecified"
        else:
            tier, ids = _tier_of_text(text), _spdx_expression(text) or []
            covered = bool(ids)
        texts[key], tiers[key] = text, tier
        licenses.update(ids if covered else [*ids, text])
    present = tuple(t for t in LICENSE_TIERS if t in tiers.values())
    restricted = [t for t in present if t != "permissive"]
    overall: DatasetLicenseTier
    if len(restricted) > 1:
        overall = "restricted_mixed"
    elif restricted:
        overall = restricted[0]
    else:
        overall = "permissive" if present else "unspecified"
    return DatasetLicenseSummary(overall, present, texts, tiers, tuple(sorted(licenses)))


def _check_licenses(sources: Mapping[str, Source], *, required: bool) -> None:
    """Each source's ``spdx_ids`` consistent with its ``license_tier``; with ``required``, every
    source declares one."""
    for sid, source in sources.items():
        tier, ids = source.license_tier, source.spdx_ids
        bad = [i for i in ids if not _SPDX_ID.match(i)]
        if bad:
            raise CatalogError(f"source {sid}: not SPDX identifiers: {bad}")
        if tier is None:
            if required:
                raise CatalogError(f"source {sid}: no license_tier; one of {LICENSE_TIERS}")
            if ids:
                raise CatalogError(f"source {sid}: spdx_ids without a license_tier")
        elif tier == "permissive" and not (ids and set(ids) <= PERMISSIVE_SPDX):
            raise CatalogError(
                f"source {sid}: permissive needs spdx_ids within {sorted(PERMISSIVE_SPDX)}, "
                f"got {ids}"
            )
        elif tier == "non_commercial" and not any(_NON_COMMERCIAL.search(i) for i in ids):
            raise CatalogError(f"source {sid}: non_commercial needs a non-commercial SPDX id")


def _expand(collection: Collection, source: Source) -> list[Network]:
    pattern = re.compile(collection.match)
    feeders: dict[tuple[tuple[str, Any], ...], dict[str, str]] = {}
    for path in sorted(source.manifest):
        found = pattern.match(path)
        if found is None:
            continue
        groups = found.groupdict()
        folder = groups.pop("representation")
        if folder not in collection.representations:
            raise CatalogError(f"{path}: unknown representation folder {folder!r}")
        key = tuple(sorted((k, int(v) if v.isdigit() else v) for k, v in groups.items()))
        masters = feeders.setdefault(key, {})
        name = collection.representations[folder]
        if name is None:
            continue
        if name in masters:
            raise CatalogError(f"{path}: two '{name}' masters for {dict(key)}")
        masters[name] = path
    networks = []
    for key, masters in sorted(feeders.items()):
        if collection.default not in masters:
            raise CatalogError(f"{dict(key)}: no '{collection.default}' master in {source.id}")
        networks.append(
            Network(
                id=collection.id.format(**dict(key)),
                source=collection.source,
                master=masters[collection.default],
                neutral=collection.neutral,
                representations=masters,
                nominal_kv_ln=collection.nominal_kv_ln,
                group=collection.group.format(**dict(key)) if collection.group else None,
            )
        )
    return networks


def _read_manifest(source_id: str) -> dict[str, str]:
    path = resources.files(_PACKAGE) / "manifests" / f"{source_id}.sha256"
    if not path.is_file():
        return {}
    return parse_manifest(path.read_text(encoding="utf-8"), origin=f"manifests/{source_id}.sha256")


def build_catalog(raw: Mapping[str, Any], manifests: Mapping[str, dict[str, str]]) -> Catalog:
    """Validate a parsed catalog document against the given manifests."""
    data = dict(raw)
    data["sources"] = {
        key: {**value, "id": key, "manifest": manifests.get(key, {})}
        for key, value in (raw.get("sources") or {}).items()
    }
    try:
        parsed = _CatalogFile.model_validate(data)
    except ValidationError as exc:
        raise CatalogError(str(exc)) from exc

    sources: dict[str, Source] = dict(parsed.sources)
    _check_licenses(sources, required=False)
    networks: dict[str, Network] = {}
    for c in parsed.collections:
        if c.source not in sources:
            raise CatalogError(f"collection {c.id!r}: unknown source {c.source!r}")
    expanded = [n for c in parsed.collections for n in _expand(c, sources[c.source])]
    for network in [*parsed.networks, *expanded]:
        if network.id in networks:
            raise CatalogError(f"duplicate network id {network.id!r}")
        if network.source not in sources:
            raise CatalogError(f"{network.id}: unknown source {network.source!r}")
        source = sources[network.source]
        for path in {network.master, *network.representations.values()}:
            safe_relative_path(path)
            # Masters of file sources must be manifest files (archives are extracted later).
            if source.kind != "archives" and source.manifest and path not in source.manifest:
                raise CatalogError(f"{network.id}: master {path!r} is not in the manifest")
        networks[network.id] = network
    return Catalog(sources=sources, networks=networks)


@functools.cache
def load_catalog() -> Catalog:
    """The packaged catalog (``catalog.yaml`` + ``manifests/``)."""
    text = resources.files(_PACKAGE).joinpath("catalog.yaml").read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    manifests = {key: _read_manifest(key) for key in (raw.get("sources") or {})}
    catalog = build_catalog(raw, manifests)
    _check_licenses(catalog.sources, required=True)
    return catalog
