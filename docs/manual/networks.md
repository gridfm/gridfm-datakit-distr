# Network catalog

The networks a dataset can use, where they come from, how they are prepared and whether they pass
the conformance suite. Sources and checksums: `gridfm_datakit_distr/networks/catalog.yaml` and
`gridfm_datakit_distr/networks/manifests/`. Status with DSS C-API 0.14.5.

## Sources and the cache

| Source | Networks | Origin | Licence |
|---|---|---|---|
| `epri_ieee` | `ieee13`, `ieee34`, `ieee37`, `ieee123`, `ieee8500`, `ieee_eulv` | OpenDSS models of the IEEE PES test feeders and of the IEEE European LV feeder (DSS-Extensions mirror of the EPRI distribution) | feeder data without formal licence; scripts BSD-3-Clause |
| `csiro_enwl` | `csiro_enwl/nNN_fM`: 128 four-wire LV feeders of the ENWL networks | CSIRO data collection, DOI 10.25919/jaae-vc35 | CC BY 4.0; cable impedance data CC BY-NC 3.0 |
| `edp` | `edp/industrial`, `edp/rural`, `edp/urban` | Mendeley Data, DOI 10.17632/gspyzvvrhm.2 (RAR5 archives) | CC BY 4.0 |

Nothing of them is in the repository: [`fetch`](cli.md#fetch) downloads a source into the network
cache and verifies every file against its SHA-256 manifest. Every network carries its licence and
citation in its passport and in the dataset card.

Each source has a `country` (ISO 3166-1 alpha-2, in the passport): `epri_ieee` US (test cases,
labelled by the country of their standard), `csiro_enwl` GB, `edp` ES. It picks the national
inverter trip settings ([Scenarios](scenarios.md#pv-voltage-trip)).

## How a network is prepared

Every command that uses a network (`inspect`, `validate`, `generate`) prepares it the same way:

1. **Compile.** OpenDSS compiles the master file with the network's catalog recipe: an optional cut
   of the master before a given line, documented correction commands, base loads. The model is read
   back from the engine, never parsed; disabled elements are left out.
2. **Normalise loads.** Constant P and Q between 0.6 and 1.5 pu
   ([`normalisation.loads`](config.md#normalisationloads)): below OpenDSS's default 0.95 pu a load
   would silently become an impedance.
3. **Voltage bases.** Checked against the equipment ratings; buses on a wrong level are re-based.
   Where the catalog declares a nominal voltage different from the base, voltage limits and
   statistics use it: the CSIRO feeders and the European LV feeder are nominally 230 V phase to
   neutral on a 416 V line-to-line base.
4. **Base case.** Solved with the controls off and the taps as compiled; its convergence,
   Kirchhoff residual and setpoints are reported.

`inspect <id>` prints the result; `inspect <id> --passport-dir DIR` writes the network's passport
([Outputs §3](outputs.md#3-network-level)): provenance, licence, recipe, normalisation, known
differences.

## Selecting networks

[`networks.include`](config.md#networks) takes catalog ids or `fnmatch` patterns
(`csiro_enwl/n01_*`; `*` is the whole catalog). Networks are ordered by id; that order numbers them
in `scenario_id`.

Some networks have other **representations** of the same feeder, selected with `@`:

| Network | Representations (default first) |
|---|---|
| CSIRO feeders | `four_wire`; `kron` (three-wire, Kron-reduced) |

`csiro_enwl/n01_*@kron` selects one; `networks.neutral_representation: kron` selects `kron`
wherever it exists. `explicit` (default) loads each network's default model; the IEEE models have
no neutral conductor, and `generate` notes it. The CSIRO `kron` representation is not yet
validated. The sources' other models (the CSIRO feeders' phase-to-neutral and modified
phase-to-neutral three-wire models, IEEE 8500's unbalanced load case) are not loaded.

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
| `ieee_eulv` | `epri_ieee` | 907 / 2721 | 55 | kron | 11, 0.416 | — | C1–C7 pass |
| `ieee8500` | `epri_ieee` | 4876 / 8531 | 1177 (split phase) | kron | 115, 12.47, 0.208 | — | C1–C7 pass |
| `csiro_enwl/nNN_fM` (128 four-wire feeders) | `csiro_enwl` | 236 (n23_f3) – 28 092 (n08_f2) nodes | 2–302 | explicit | 0.416 | bases re-based from the 0.48 kV defaults | 127 of 128 pass C1–C6 (`n13_f4` fails C1, below); C7 on the 26 feeders of `integrationtests/golden/networks.txt` |
| `edp/industrial` | `edp` | 777 / 2888 | 191 | mixed (MV Kron, LV four-wire) | 22, 0.4 | master cut before the monitors, base loads at the coincident peak, LV neutrals grounded through 5 + j0.01 Ω | C1–C7 pass |
| `edp/rural` | `edp` | 4649 / 18 595 | 2731 | explicit | 22, 0.4 | master cut, base loads at the coincident peak | C1–C7 pass |
| `edp/urban` | `edp` | 6444 / 25 775 | 35 297 | explicit | 22, 0.4 | master cut, base loads at the coincident peak | C1–C7 pass |

Voltage levels list the zone nominal voltages: regulated zones whose nominal comes from a
regulator winding (2.4 kV × √3 = 4.157 kV) are shown under their system level. The European LV and
EDP base loads are placeholders in the sources (1 kW per load); the European LV's keep their own
loadshapes. EDP's take the mean of their own loadshape times one factor `c` per network, so that
together they equal the network's coincident peak: the maximum of the summed measured load over
the profile window (the shortest multi-point loadshape: 168 h rural, 24 h urban, 480 h industrial;
one-point shapes count as constants), divided by the sum of the loads' means. Base kW at the peak
is OpenDSS's own convention (`Load.kW` "normally" the maximum; its per-load `Cfactor` relates
average to peak), which the other sources follow. `c` is 1.48 (rural), 1.32 (urban) and 1.73
(industrial), recorded per network in the passport (`normalisation`, step `base_loads`:
`coincident_peak_ratio`, `window_h`).
A peak over a window of one day to three weeks is a lower bound of the year's. Only these
networks (EDP and the European LV feeder) carry loadshapes ([Scenarios](scenarios.md#loads)).

### Load level

With synthetic loads each variant draws a load level `L` that multiplies every nominal load
([Scenarios](scenarios.md#loads)). The catalog field `load_level` says which networks draw it:
`true` (the default) for the CSIRO feeders and the IEEE European LV feeder; `false`, `L = 1` and
nothing drawn, for two reasons:

- measured nominal loads: the EDP networks, whose nominal is the measured coincident peak (above);
- MV feeders: `ieee13`, `ieee34`, `ieee37`, `ieee123`, `ieee8500`. Their loads are spot or
  aggregate loads over many substation areas, while the spread of `L` is measured on LV feeders
  of one substation area each, whose customers share a level.

## Locations

The PVGIS provider of PV output ([Scenarios](scenarios.md#pvgis-series)) needs a point per
network. No source gives one, so the package has no built-in location; what the sources state:

| Networks | Stated location | Source |
|---|---|---|
| `csiro_enwl/*` | region only: Electricity North West is licensed to distribute electricity in the North West of England, "urban Manchester, through Lancashire and into rural Cumbria"; no place per feeder | ENWL regulatory information (enwl.co.uk); ENWL's letter to Ofgem of 3 September 2018 |
| `edp/*` | country only: data from E-REDES Spain (EDP group); the `.db` files carry X/Y coordinates in an unstated projection | Mendeley Data 10.17632/gspyzvvrhm.2; Taye et al., IJEPES 158 (2024) |
| `ieee_eulv` | none ("typical in the European low voltage distribution systems"); bus coordinates in an unstated reference system | IEEE European LV Test Feeder documentation |
| `ieee34` | "an actual feeder located in Arizona" | Kersting, Radial Distribution Test Feeders |
| `ieee37` | "an actual feeder located in California" | Kersting, Radial Distribution Test Feeders |
| `ieee8500` | "derived from a real distribution circuit in the US" | IEEE 8500-Node Test Feeder documentation |
| `ieee13`, `ieee123` | none | Kersting, Radial Distribution Test Feeders |

The sample `scripts/config/pvgis.yaml` places the CSIRO feeders at Manchester (53.48 N, 2.24 W,
`Europe/London`): our choice, the first place ENWL names in its service area.

## Known differences and exclusions

- **IEEE 34:** the published `ieee34Mod1.dss` ties six delta loads to ground; the corrected model
  differs from it by up to 2.1e-3 pu.
- **Base cases with compiled taps:** labels use the control states settled per scenario as
  inputs (`controls`, [Scenarios](scenarios.md#controls)). With the taps as compiled, IEEE 34 and
  IEEE 8500 reach 0.70 pu at the feeder end and IEEE 37 0.87 pu.
- **CSIRO `n13_f4`:** at its nominal loads (148 kW on 785 buses) OpenDSS converges only up to 34 %
  of them under constant power; the published model converges because its loads become constant
  impedances below 0.95 pu. It stays in the catalog: a pattern such as `csiro_enwl/*` selects it,
  and then every unit of its variants fails. Leave it out of `networks.include`.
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
  CSIRO feeders, also with storage, the upstream substation and a negative-sequence source
  (`integrationtests/test_opf_pmd.py`, Julia).
