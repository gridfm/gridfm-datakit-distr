# Network catalog

The networks a dataset can use, where they come from, how they are prepared and whether they pass
the conformance suite. Sources and checksums: `gridfm_datakit_distr/networks/catalog.yaml` and
`gridfm_datakit_distr/networks/manifests/`. Status with DSS C-API 0.14.5.

## Sources and the cache

| Source | Networks | Origin | Licence |
|---|---|---|---|
| `epri_ieee` | `ieee13`, `ieee34`, `ieee37`, `ieee123`, `ieee_342_lvn`, `ieee8500`, `ieee_eulv` | OpenDSS models of the IEEE PES test feeders, the IEEE 342-node LV networked test system, and the IEEE European LV feeder (DSS-Extensions mirror of the EPRI distribution) | feeder data without formal licence; scripts BSD-3-Clause |
| `epri_circuits` | `epri_ckt5`, `epri_ckt7`, `epri_ckt24`, `epri_m1` | EPRI distribution test circuits (Ckt5, Ckt7, Ckt24) and EPRI DPV feeder M1 (DSS-Extensions mirror of the EPRI distribution) | BSD-3-Clause |
| `csiro_enwl` | `csiro_enwl/nNN_fM`: 128 four-wire LV feeders of the ENWL networks, each also three-wire Kron-reduced (`@kron`) | CSIRO data collection, DOI 10.25919/jaae-vc35 | CC BY 4.0; cable impedance data CC BY-NC 3.0 |
| `edp` | `edp/industrial`, `edp/rural`, `edp/urban` | Mendeley Data, DOI 10.17632/gspyzvvrhm.2 (RAR5 archives) | CC BY 4.0 |
| `smartds` | `smartds/aus_p2u`, `smartds/gso_rural`, `smartds/sfo_p4u` | NREL SMART-DS v1.0 regional slice (AUS, GSO, SFO `base_peak` feeders on OEDI S3) | CC BY 3.0 |

Nothing of them is in the repository: [`fetch`](cli.md#fetch) downloads a source into the network
cache and verifies every file against its SHA-256 manifest. Every network carries its licence and
citation in the dataset's network table ([Outputs §3](outputs.md#3-network-level)) and in the
dataset card.

`ieee_eulv` is ENWL's feeder `csiro_enwl/n01_f1` (buses and line lengths: 905 of its 905 lines are
lines of `n01_f1`) with the IEEE test feeder's own line codes. The catalog gives it the `group` of
`csiro_enwl/n01`, as it gives each CSIRO network's feeders one group, which the grouped benchmark
splits keep together ([Evaluation](evaluation.md#network-groups)).

### License tiers and dataset redistribution

A dataset generated from catalog networks is derived from them: its tables may be redistributed
only as the networks' licences allow. Every source in `catalog.yaml` declares a `license_tier` and
the SPDX ids (`spdx_ids`) of the licences its `license` text names; `load_catalog` refuses a
source without a tier, or with SPDX ids that contradict it.

| Tier | Meaning | Sources | SPDX ids |
|---|---|---|---|
| `permissive` | commercial use allowed with attribution or notice | `epri_circuits`, `edp`, `smartds` | BSD-3-Clause; CC-BY-4.0; CC-BY-3.0 |
| `non_commercial` | part of the data under a non-commercial licence | `csiro_enwl` | CC-BY-4.0, CC-BY-NC-3.0 (cable impedance data) |
| `unspecified` | part of the data without a formal licence | `epri_ieee` | BSD-3-Clause (the OpenDSS scripts; the IEEE feeder data has none) |

A dataset's tier is the most restrictive of its networks', `restricted_mixed` when both
`non_commercial` and `unspecified` networks are present
(`networks.catalog.derived_license_summary`). The dataset card's **Licensing** section states it,
per source, with what it allows; `croissant.json` lists the licences as SPDX URLs, adds the text of
each `unspecified` source (never only the BSD-3-Clause of its scripts) and, unless the tier is
`permissive`, repeats the restriction in `rai:dataLimitations`. A custom network is classified
from its `license`: `permissive` only if it is an SPDX id, or an `AND` of them, that allows
commercial use with attribution (`networks.catalog.PERMISSIVE_SPDX`), `non_commercial` if it
names an NC licence, else `unspecified`: `custom` (the default) and share-alike licences such as
the ODbL-1.0 of OpenStreetMap-synthesised networks are left for the publisher to clear.

Two benchmark subsets follow (`Catalog.ids_for_license_tier`):

- **Commercial-safe:** `ids_for_license_tier("permissive")`, the 10 networks of `epri_circuits`,
  `edp` and `smartds`; `scripts/config/benchmark_pf_permissive.yaml` generates them. Its card
  reads `permissive`.
- **Full research benchmark:** `ids_for_license_tier("research", converging_only=True)`, every
  network but `csiro_enwl/n13_f4` (below), 144; `scripts/config/benchmark_pf_research.yaml`.
  Its tier is `restricted_mixed`: cite every source and do not redistribute it for commercial use.

The two configs share one recipe and seed, and a scenario depends only on the seed, its network
and its indices ([Scenarios](scenarios.md#seeds-and-reproducibility)): the research dataset's
permissive networks repeat the first variants and scenarios of the commercial-safe dataset.

## How a network is prepared

Every command that uses a network (`inspect`, `validate`, `generate`) prepares it the same way,
a [custom network](#custom-networks) too:

1. **Compile.** OpenDSS compiles the master file with the network's catalog recipe: an optional cut
   of the master before a given line, documented correction commands, base loads. The model is read
   back from the engine, never parsed; disabled elements are left out.
2. **Normalise loads.** Constant P and Q between 0.6 and 1.5 pu
   ([`networks.load_vminpu`, `load_vmaxpu`](config.md#networks)): below OpenDSS's default 0.95 pu a load
   would silently become an impedance.
3. **Voltage bases.** Checked against the equipment ratings; buses on a wrong level are re-based.
   Where the catalog declares a nominal voltage different from the base, voltage limits and
   statistics use it: the CSIRO feeders and the European LV feeder are nominally 230 V phase to
   neutral on a 416 V line-to-line base.
4. **Base case.** Solved with the controls off and the taps as compiled; its convergence,
   Kirchhoff residual and setpoints are reported.

`inspect <id>` prints the result: licence, recipe, size, neutral, normalisation, base case and
checks. It is not stored; a dataset keeps one row per network in `catalog/networks`
([Outputs §3](outputs.md#3-network-level)).

## Selecting networks

[`networks.include`](config.md#networks) takes catalog ids or `fnmatch` patterns
(`csiro_enwl/n01_*`; `*` is the whole catalog), and the ids of [custom networks](#custom-networks),
which the patterns match too. Networks are ordered by id; that order numbers them in
`scenario_id`.

Some networks have other **representations** of the same feeder, selected with `@`:

| Network | Representations (default first) |
|---|---|
| CSIRO feeders | `four_wire`; `kron` (three-wire, Kron-reduced) |

`csiro_enwl/n01_*@kron` selects one; `networks.neutral_representation: kron` selects `kron`
wherever it exists. `explicit` (default) loads each network's default model; the IEEE models have
no neutral conductor, and `generate` notes it. The sources' other models (the CSIRO feeders'
phase-to-neutral and modified phase-to-neutral three-wire models, IEEE 8500's unbalanced load case)
are not loaded.

The CSIRO `kron` files are the four-wire feeders with the neutral held at ground potential
everywhere: on all 128 feeders they have the same lines, loads (phase, kW, kvar) and source, and
their admittance is the phase submatrix of the four-wire one (each line's impedance
Kron-reduced), within 1.1e-15 relative (`integrationtests/test_csiro_kron_catalog.py`). The
four-wire models ground the neutral at the substation only, so the two differ physically: in the
base case the largest phase-voltage difference per feeder is 2.7e-4 to 4.3e-2 pu (median 4.9e-3).
A `kron` model expects a Kron neutral (C6), and `catalog/networks` records `kron` for it, which the
`wiring` split reads. The feeder keeps its id, so it draws the same variants and scenarios in
either representation (the neutral impedance and grounding draws, four-wire only, have streams of
their own): the [Kron view](outputs.md#71-kron-view-viewskronpy-not-stored-in-the-dataset) of a
four-wire scenario solves to the voltages of the same scenario of its `@kron` (6e-8 pu, from the
float32 setpoints stored). A dataset holds one representation of each feeder. `validate` and
`inspect` take catalog ids, which load the default model, and `<id>@<representation>`, which loads
that one: `validate csiro_enwl/n01_f1 csiro_enwl/n01_f1@kron` writes `n01_f1.json` and
`n01_f1@kron.json`. The suite runs on every `kron` model in the integration test above.

## Custom networks

A local OpenDSS circuit, outside the catalog, enters `inspect`, `validate` and `generate` without
editing `catalog.yaml`, and is prepared as a catalog network is. On the command line, a path to an
OpenDSS file (an existing file, or a path ending in `.dss`) is one:

```bash
gridfm_datakit_distr inspect path/to/feeder/Master.dss
gridfm_datakit_distr validate path/to/feeder/Master.dss --out validation
```

Its id is `<folder>/<file stem>` of the master (`feeder/Master`), which names its report. In a
config, [`networks.custom`](config.md#networkscustom) lists them, each with an id that `include`
selects like a catalog id, and the recipe keys of a catalog network:

```yaml
networks:
  include: [ieee13, mine/*]
  custom:
    - id: mine/feeder1
      master: feeders/feeder1/Master.dss   # relative to this config file's folder
      neutral: explicit                    # expected by C6; null (default): any
      nominal_kv_ln: {0.416: 0.23}
      extra_commands: [Set VoltageBases=[11 0.416]]
      license: CC-BY-4.0
      citation: Our feeder survey (2026)
    - {id: mine/feeder2, master: /data/feeder2/Master.dss, load_level: false}
```

- **Files.** The master is compiled where it lies, so its relative `Redirect`s resolve as they do
  in OpenDSS; nothing is fetched or cached. A relative `master` is resolved against the config
  file's folder (the working directory for a config given as a mapping in Python) and the
  manifest's config stores it absolute. A missing master, an id twice in `custom` or an id of a
  catalog network is a config error. The folder is only read, and may be read-only:
  `master_stop_before` writes its cut to a temporary folder (a catalog network's goes next to its
  master in the cache), behind a first line that sets the engine's `DataPath` to the master's
  folder, so that the cut's relative paths (`Redirect`, `Compile`, `File=`, `PQCSVFile=`,
  `Buscoords`) resolve as from the master; a `master_stop_before` that is not exactly one line of
  the master is a config error.
- **Voltage source.** One enabled `Vsource` (the circuit's), of one or three phases, grounded at
  its second terminal. A source of two phases (OpenDSS's split-phase supply, its legs 180° apart)
  or of four or more fails to load, naming it: model a split-phase service with a centre-tapped
  transformer from a one- or three-phase source.
- **Delta loads on two phases, a neutral or ground.** A load or generator with
  `phases=2 conn=delta` is an open delta: OpenDSS connects its two branches between consecutive
  conductors, A–B and B–C on `bus.1.2.3`, and the dataset stores its phases and connection
  ([Outputs](outputs.md#scenariosloads)). A delta's conductor may be a neutral or ground: `bus.1.2`
  puts the third on ground, `bus.1.2.0` with `phases=3` closes the delta through it. A branch to
  it has the phase-to-ground voltage, 0.58 of the delta's rated voltage at 1 pu. Below
  `networks.load_vminpu` (default 0.6) OpenDSS turns the load into an impedance and the scenario
  is `off_setpoint`; a lower `load_vminpu` keeps it at constant power (a generator of the circuit
  keeps its own `vminpu`, OpenDSS's default 0.9). Datasets of schema 2.0.0 and 2.1.0 read such
  units from their nodes, some wrongly: generate them again. A unit with a wye phase on a neutral
  or ground, a branch between two of them or from a node to itself (`bus1=load.0.1.2` with
  `phases=2 conn=wye`) cannot be stored: `generate` and `--dry-run` stop at it, naming it.
- **Own generators, PV systems and storage.** The circuit's enabled `Generator`, `PVSystem` and
  `Storage` elements run at their own output in every scenario: a generator at its `kW` and
  `kvar`, a PV system at what OpenDSS makes of its `Pmpp`, `irradiance`, curves (`EffCurve`,
  `P-TCurve`), `%cutin`, `%cutout`, `kvar` or `pf` and `kVA` limit, a storage unit at its `State`
  (discharging, charging, idling at its idling losses). They are fixed power-flow injections,
  stored in `scenarios/der` with `der_type` `generator`, `pvsystem`, `storage`
  ([Outputs](outputs.md#scenariosder)), never dispatched; their phases and connection are stored
  as a load's. The OPF holds them at that output, not dispatched, and refuses a network with a
  generator at a `model` other than 1 (`opf_not_supported`, [OPF labels](opf.md#scope)). A PV
  system or storage
  unit must be `model=1` and `balanced=no`, OpenDSS's defaults: only then does its power divide
  equally over its branches, as the dataset stores it (measured within 4e-10 on every connection;
  `balanced=yes` or `model=2` moved a three-phase wye's currents by 8 % and 23 %). `generate` and
  `--dry-run` stop at another one, naming it, its `model` and `balanced`, and change nothing in
  the circuit: set them in its files. They stop the same way at a generator of two or three
  phases at `model=2` or `5`, whose branches' powers follow their voltages, and at a three-phase
  one at `model=7` with `balanced=yes`, whose currents OpenDSS balances (it reads `balanced` at
  that model on three phases only): the total of either can meet its set point while its
  branches' powers differ from the equal shares. A generator at `model=1`, `3`, `4` or `7` with
  `balanced=no`, or of one phase, splits its power equally; one that misses its set point
  (`model=3` regulates its reactive power) makes the scenario `off_setpoint`. Outside
  `[vminpu, vmaxpu]` (default 0.9 and 1.1 pu, not `networks.load_vminpu`) or held by
  `LimitCurrent=yes` there, a PV system or storage unit delivers less than its output, and the
  scenario is `off_setpoint`. `InvControl`, `ExpControl`,
  `StorageController` and `GenDispatcher` remain unsupported (the network fails to load).
- **Provenance.** Its row of `catalog/networks` has `source` `local`, `original_format`
  `opendss`, its `license` (default `custom`, kept as given; give an SPDX identifier: the
  Croissant metadata turns any other licence without spaces into an spdx.org URL) and `citation`,
  and `source_sha256` the fingerprint of the circuit when the run started. A resumed dataset whose
  circuit changed since stops: its units would mix two circuits.
- **Fingerprint.** A master that includes no other file: its SHA-256 (`sha256sum Master.dss`).
  Otherwise the SHA-256 of the listing, in `sha256sum` format, of every file the master reaches by
  `Redirect` or `Compile`, the master included, each once, by its path relative to the master's
  folder (`../` included), sorted by path: in the master's folder,
  `sha256sum Master.dss lines/line.dss ../codes.dss | LC_ALL=C sort -k 2 | sha256sum`. Includes are
  found as the engine reads them: abbreviated commands (`red`, `c`), quoted paths, `file=`,
  comments (`!`, `//`, and `/* */` blocks opened at the start of a line); a relative path resolves
  against the including file's folder, after a `Compile` against the compiled file's; the master is
  read only up to `master_stop_before`. An included file that does not exist is a config error
  (the engine would stop on it). Not followed: the data files other commands read (`File=`,
  `PQCSVFile=`, `Buscoords`: editing a loadshape CSV goes unnoticed) and a `Set DataPath` in the
  circuit (includes after it are looked up as if it were absent). A dataset started by an earlier
  version stored the master's SHA-256 alone: if the master includes other files, it stops on
  resume as changed; generate it again (`settings.overwrite`).
- **Seeds.** Its draws are keyed by its id, as a catalog network's: renaming it changes them.

In Python, `networks.catalog.local_network(master, id, **recipe)` returns the network and its
provenance and `Catalog.with_local` adds them to a catalog; `config.load.network_catalog` adds a
config's custom networks.

## Conformance suite

`validate` ([command](cli.md#validate)) runs on the prepared network:

| Check | Passes when |
|---|---|
| C1 | the base case converges |
| C2 | the base-case solution satisfies Kirchhoff's current law on the extracted network admittance, within the solver's tolerance |
| C3 | the network admittance assembled from the elements' Yprims equals OpenDSS's system admittance without the loads' and sources' contributions (1e-9 relative) |
| C4 | every enabled element is of a supported class |
| C5 | phase labels are consistent and no node is islanded |
| C6 | the neutral representation is the one the catalog declares |
| bases | voltage bases consistent with the equipment |
| setpoints | every load and generator delivers its setpoint in the base case |

Check C7, run by the integration tests (`integrationtests/test_extract_catalog.py`), passes when
the structure and base-case voltages match the golden files in `integrationtests/golden` for the
networks of `integrationtests/golden/networks.txt`; a network without a golden file fails it.

`generate` does not run the suite: it requires every variant's base case to pass C1 and C2
([Variants](variants.md#checks-and-failures)). A network that fails is not left out automatically.

## Networks

| Network | Source | Buses / nodes | Loads | Neutral | Levels (kV LL) | Recipe | Conformance |
|---|---|---|---|---|---|---|---|
| `ieee13` | `epri_ieee` | 16 / 41 | 15 | kron | 115, 4.16, 0.48 | — | C1–C7 pass |
| `ieee34` | `epri_ieee` | 37 / 95 | 68 | kron | 69, 24.9, 4.16 | six 832–858 delta loads connected phase to phase | C1–C7 pass |
| `ieee37` | `epri_ieee` | 39 / 117 | 30 | kron | 230, 4.8, 0.48 | — | C1–C7 pass |
| `ieee123` | `epri_ieee` | 132 / 278 | 91 | kron | 4.16, 0.48 | — | C1–C7 pass |
| `ieee_342_lvn` | `epri_ieee` | 390 / 1170 | 624 | kron | 230, 13.8, 0.48, 0.208 | — (heavily meshed LV network, 71 loops) | C1–C7 pass |
| `ieee_eulv` | `epri_ieee` | 907 / 2721 | 55 | kron | 11, 0.416 | — | C1–C7 pass |
| `ieee8500` | `epri_ieee` | 4876 / 8531 | 1177 (split phase) | kron | 115, 12.47, 0.208 | — | C1–C7 pass |
| `epri_ckt5` | `epri_circuits` | 2998 / 3437 | 1379 | kron | 115, 12.47, 0.415 | — | C1–C7 pass |
| `epri_ckt7` | `epri_circuits` | 1255 / 2452 | 906 | kron | 115, 12.47, 0.416, 0.208 | — | C1–C7 pass |
| `epri_ckt24` | `epri_circuits` | 6058 / 7522 | 3891 | kron | 230, 34.5, 13.2, 0.48, 0.415 | — | C1–C7 pass |
| `epri_m1` | `epri_circuits` | 2596 / 3153 | 1470 | kron | 67, 12.47, 0.48, 0.416, 0.208 | re-based `sourcebus` to the 67 kV Vsource rating | C1–C7 pass |
| `csiro_enwl/nNN_fM` (128 four-wire feeders) | `csiro_enwl` | 236 (n23_f3) – 28 092 (n08_f2) nodes | 2–302 | explicit | 0.416 | bases re-based from the 0.48 kV defaults | 127 of 128 pass C1–C6 (`n13_f4` fails C1, below); C7 on the 26 feeders of `integrationtests/golden/networks.txt` |
| `csiro_enwl/nNN_fM@kron` (128 three-wire feeders) | `csiro_enwl` | 177 (n23_f3) – 21 069 (n08_f2) nodes | 2–302 | kron | 0.416 | bases re-based from the 0.48 kV defaults | 127 of 128 pass C1–C6 (`n13_f4` fails C1, below); all 128 the Kron reduction of the four-wire feeder (above) |
| `edp/industrial` | `edp` | 777 / 2888 | 191 | mixed (MV Kron, LV four-wire) | 22, 0.4 | master cut before the monitors, base loads at the coincident peak, LV neutrals grounded through 5 + j0.01 Ω | C1–C7 pass |
| `edp/rural` | `edp` | 4649 / 18 595 | 2731 | explicit | 22, 0.4 | master cut, base loads at the coincident peak | C1–C7 pass |
| `edp/urban` | `edp` | 6444 / 25 775 | 35 297 | explicit | 22, 0.4 | master cut, base loads at the coincident peak | C1–C7 pass |
| `smartds/aus_p2u` | `smartds` | 1122 / 2106 | 931 (split phase) | kron | 12.47, 0.48, 0.208 | master cut before `Solve`, fuses disabled | C1–C7 pass |
| `smartds/gso_rural` | `smartds` | 3294 / 6470 | 2212 (split phase) | kron | 12.47, 0.48, 0.208 | master cut before `Solve`, fuses disabled | C1–C7 pass |
| `smartds/sfo_p4u` | `smartds` | 70 / 172 | 28 (split phase) | kron | 4.0, 0.48, 0.208 | master cut before `Solve`, fuses disabled | C1–C7 pass |

Voltage levels list the zone nominal voltages: regulated zones whose nominal comes from a
regulator winding (2.4 kV × √3 = 4.157 kV) are shown under their system level. The European LV and
EDP base loads are placeholders in the sources (1 kW per load); the European LV's keep their own
loadshapes. EDP's take the mean of their own loadshape times one factor `c` per network, so that
together they equal the network's coincident peak: the maximum of the summed measured load over
the profile window (the shortest multi-point loadshape: 168 h rural, 24 h urban, 480 h industrial;
one-point shapes count as constants), divided by the sum of the loads' means. Base kW at the peak
is OpenDSS's own convention (`Load.kW` "normally" the maximum; its per-load `Cfactor` relates
average to peak), which the other sources follow. `c` is 1.48 (rural), 1.32 (urban) and 1.73
(industrial), printed per network by `inspect` (`normalisation`, `base loads`: coincident peak /
mean and window).
A peak over a window of one day to three weeks is a lower bound of the year's. Only these
networks (EDP and the European LV feeder) carry loadshapes ([Scenarios](scenarios.md#loads)).

### Load level

With synthetic loads each variant draws a load level `L` that multiplies every nominal load
([Scenarios](scenarios.md#loads)). The catalog field `load_level` says which networks draw it:
`true` (the default) for the CSIRO feeders and the IEEE European LV feeder; `false`, `L = 1` and
nothing drawn, for two reasons:

- measured nominal loads: the EDP networks, whose nominal is the measured coincident peak (above);
- MV feeders: `ieee13`, `ieee34`, `ieee37`, `ieee123`, `ieee_342_lvn`, `ieee8500`, `epri_ckt5`,
  `epri_ckt7`, `epri_ckt24`, `epri_m1`, `smartds/aus_p2u`, `smartds/gso_rural`, `smartds/sfo_p4u`.
  Their loads are spot or aggregate loads over many substation areas, while the spread of `L` is
  measured on LV feeders of one substation area each, whose customers share a level.

## Known differences and exclusions

- **IEEE 34:** the published `ieee34Mod1.dss` ties six delta loads to ground; the corrected model
  differs from it by up to 2.1e-3 pu.
- **Base cases with compiled taps:** labels use the control states settled per scenario as
  inputs (`scenarios.controls`, [Scenarios](scenarios.md#controls)). With the taps as compiled, IEEE 34 and
  IEEE 8500 reach 0.70 pu at the feeder end and IEEE 37 0.87 pu.
- **CSIRO `n13_f4`:** at its nominal loads (148 kW on 785 buses) OpenDSS converges only up to 34 %
  of them under constant power, its `kron` model up to 47 % (stiffer: no neutral voltage rise);
  the published models converge because their loads become constant impedances below 0.95 pu.
  Both fail C1, C2 and setpoints. It stays in the catalog: a pattern such as `csiro_enwl/*` (or
  `csiro_enwl/*@kron`) selects it, and then every unit of its variants fails. Leave it out of
  `networks.include`.
- **EDP urban, transformer T55747:** in the published model this 630 kVA transformer feeds 2 353
  customers (the other transformers' areas: median 478). At the model's own measured peak hour it
  carries 1.33 times its rating, the phase current on its LV cables reaches 3.1 times their
  `Imax` in the source database, and the voltage at its farthest customers falls to 0.79 pu; every
  other area stays above 0.96 pu. The published data show no open switch that would move part of
  the area to another transformer. The model is used as published, so heavy scenarios of
  `edp/urban` end `off_setpoint` or `not_converged`, recorded with their status
  ([Scenarios](scenarios.md#power-flow-and-statuses)): in a run of 1000 scenarios with the default
  load range, one variant and no PV, 204 did, every one whose total load exceeded 1.08 times the
  nominal and none below 0.88. In the six lightest of them every load off its setpoint was in this
  area, and with the same active power at the measured reactive share (Q/P 0.19 instead of the
  synthetic power factor's 0.34) none was: the cause is this area together with the reactive power
  of the synthetic power factor ([Scenarios](scenarios.md#loads)).
- **EDP 22 kV source:** the published `edp/rural` and `edp/urban` models state no short-circuit
  level for their source, so OpenDSS's default applies: 2000 MVA three-phase (about 52 kA at
  22 kV), X/R 4. That is above the 16 kA that E-REDES's MV norm (NT-IEMT.ER, 2024) gives as the
  general short-time rating of 12-30 kV networks. `edp/industrial` states 9 kA (343 MVA) in its
  file. The sources are used as published.
- **PMD's own parser** differs from OpenDSS on these sources (mile = 1609.3 m, dropped grounding
  reactors; the circuit's `ISC3` and `ISC1` take precedence over a later `Edit` of the source's
  `Z1`, `Z2` and `Z0`, where OpenDSS takes the last one given), so the conformance suite has no
  cross-engine check (C8). Engine agreement is checked through the OPF labels: each dispatch is
  verified in OpenDSS ([OPF labels](opf.md)), and the OPF is cross-checked against PMD on small
  CSIRO feeders, also with storage, a scaled source impedance and a negative-sequence source
  (`integrationtests/test_opf_pmd.py`, Julia).
