# Data schema — gridfm-datakit-distr

`schema_version: 2.5.0` · Status: 2.0.0 (frozen for v2.0) plus the nullable ZIP columns (2.1.0), the phases and connection of loads and generators (2.2.0) and the ratings of each transformer winding (2.3.0) in `variants/elements`, the source's export price and the OPF's network state in `opf/opf_meta` (2.3.0), a network's own OpenDSS `PVSystem` and `Storage` elements as units (2.4.0): their phases and connection in `variants/elements`, their output in `scenarios/der` (`der_type` `pvsystem`, `storage`), and QSTS trajectories (2.5.0): the nullable temporal columns of `scenarios/scenario_meta` and the optional tables `trajectories/paths`, `trajectories/events`, whose rows include the PV inverters' status changes, and `trajectories/storage`, the storage units' energy ledger ([§6.1](#61-qsts-trajectories)), and the optional planned windows under `plans/` ([§6.2](#62-planned-windows)). A reader of 2.5.0 reads 2.4.0 datasets with null temporal columns, and 2.0.0 to 2.3.0 datasets as before: their loads at constant power (2.0.0), their branches from the nodes (see [`scenarios/loads`](#scenariosloads)), every winding of a transformer at its `rating_va`, the source's export at its import price and each OPF at its scenario's state (see [`opf/opf_meta`](#opfopf_meta)), and their own PV systems and storage units as no units (see [`scenarios/der`](#scenariosder)). Any change gets a new `schema_version` and a migration note (CHANGELOG).

For a scenario whose draws were made, the reader checks that every enabled unit tracked by that dataset's schema has its draw row exactly once in `scenarios/loads` or `scenarios/der`, and that voltages appear exactly once per node of a converged power flow or verified OPF in `scenarios/node_results` and `opf/opf_node_results`. The reader and the factor graph accept shuffled node rows. Streaming export still requires ordered nodes and now aligns shuffled unit values to device names.

This document is the contract between the generator and its consumers (models, baselines, benchmark users).

---

## 1. Conventions

**Four levels of data.** Static data is stored once at the level where it changes, never per scenario.

| Level | Key | Changes when | Examples |
|---|---|---|---|
| Network | `network_id` | never (source data) | catalog entry |
| Variant | `variant_id` | topology, line/neutral/grounding parameters, phase allocation of customers change | nodes, elements, tap-independent Yprim |
| Network state | `state_id` | tap positions or capacitor states change | tap-dependent Yprim (the network admittance matrix is assembled from the Yprims) |
| Scenario | `scenario_id` | every sample | loads, DER outputs, PF/OPF solutions |

**Identifiers.**
- `network_id`: string from `networks/catalog.yaml`, e.g. `ieee13`, `csiro_enwl/n01_f1`, `edp/rural`.
- `variant_id`: `"{network_id}/v{k:04d}"`.
- `state_id`: first 16 hex chars of SHA-1 over (`variant_id`, tap vector rounded to 1e-9, capacitor states) — content-addressed, deduplicated.
- `scenario_id`: `int64`, unique within a dataset; assigned deterministically from the seed tree. Its network bits are the network's index in the dataset ([`merge`](cli.md#merge) rewrites them); the key of a scenario that is the same in every dataset holding its network is (`network_id`, `variant_idx`, `s`).
- `node_idx`, `element_idx`: `int32`, dense, 0-based, stable within a variant.
- Ground is never a node: terminal positions connected to ground have `node_idx = -1`.

**Units.** SI everywhere in raw tables: V, A, W, var, VA, Ω, S, m, Hz. Angles in radians. Only the positive-sequence export (§7.2) uses datakit's units: per unit with bases stated, MW, MVAr, degrees.

**Complex numbers.** Two columns: `<name>_re`, `<name>_im`.

**Precision.**
- `float64`: voltages, admittances (Yprim, Ybus), anything used in physics checks.
- `float32`: currents, powers, setpoints.

**Files.** Apache Parquet, zstd compression (dictionaries only for string columns; integer keys `scenario_id`, `*_idx` delta-encoded), each written to a temporary name and renamed into place. A table with a `scenario_id` column and several rows per scenario (every scenario of a part has as many) is written in row groups of whole scenarios, at least 16 scenarios and 4096 rows each, so a reader filtering on `scenario_id` decodes one group, not the whole part; one-row-per-scenario tables (`scenario_meta`, `opf_meta`) and other tables in one row group up to 2^20 rows. Tables are written in parts, one per work unit: variant-level tables `part-{network_idx:05d}-{variant_idx:04d}.parquet`, scenario-level tables `part-{network_idx:05d}-{variant_idx:04d}-{chunk:05d}.parquet` (`network_idx`: the network's index in the dataset, `catalog/networks`). State-level tables are written in chunk parts during generation and merged per variant into `part-{network_idx:05d}-{variant_idx:04d}.parquet` when the dataset is complete (a state belongs to one variant; a state met by several chunks is stored once).

**Conductor labels.** `a`, `b`, `c` for phases, `n` for neutral; North-American split-phase secondaries use `s1`, `s2`, `n`. OpenDSS conductor numbers are kept in `opendss_node`.

---

## 2. Directory layout

```
<data_dir>/<dataset_name>/
  manifest.json                    # schema_version, config_hash, versions (generator, engines),
                                   # config (resolved, with
                                   # the seed), networks (with OPF labels: opf_not_supported;
                                   # with dg: dg, the capacity of the dispatchable
                                   # generators),
                                   # chunk list + status
                                   # and peak memory of the process that ran each chunk (MiB);
                                   # QSTS: each trajectory's timings per part
                                   # (units.*.timings, §6.1)
  README.md                        # dataset card (generated)
  croissant.json                   # Croissant metadata (written by `croissant`, on demand)
  catalog/
    networks.parquet
  variants/
    variants/part-*.parquet
    nodes/part-*.parquet
    elements/part-*.parquet
    element_terminals/part-*.parquet
    yprim/part-*.parquet           # tap-independent PD elements only
  states/
    states/part-*.parquet
    yprim_state/part-*.parquet     # tap/state-dependent elements
  scenarios/
    scenario_meta/part-*.parquet
    node_results/part-*.parquet
    loads/part-*.parquet
    der/part-*.parquet
  opf/                             # with opf (§8)
    opf_meta/part-*.parquet
    opf_der/part-*.parquet
    opf_node_results/part-*.parquet
  trajectories/                    # with scenarios.mode: qsts (§6.1)
    paths/part-*.parquet           # one row per trajectory, in its first chunk's part
    events/part-*.parquet          # its control actions, in the same part (may be empty)
    storage/part-*.parquet         # its storage units' energy ledger, in the same part (may be empty)
  plans/                           # with scenarios.plans, or the planning API (§6.2)
    windows/part-*.parquet         # one part per trajectory and run
    window_steps/part-*.parquet
    window_actions/part-*.parquet
    window_energy/part-*.parquet
    executions/part-*.parquet
  stats/                           # written by the stats command, not by generate
```

`stats/stats.json` ([`stats`](cli.md#stats)): `voltage_limits_pu`; `ranges`, the low, high and
bin count (200) of each quantity's histogram; `networks`, per network with converged scenarios: their
number, the violation rates and, per quantity, a summary (`n`, `mean`, `min`, `max`, `p01`, `p05`,
`p50`, `p95`, `p99`; the quantiles from 4000 or 5000 bins over the same range) and the histogram's
counts (the bins, then below and above the range); `rated_elements`, per network: its lines and
switches with a declared ampacity above 0 and its transformers with a rating above 0, the ones the
OPF bounds and the statistics load, against all of them (`n_lines_rated`, `n_lines_total`,
`n_transformers_rated`, `n_transformers_total`; elements enabled in any of its variants, from
`variants/elements`); with
OPF labels, `opf`, per network with rows in `opf/opf_meta`: scenarios by `statuses` and
`classes`, `verified` and `controls_hold` (`true`/`false` counts; null, without controls, not
counted), `solve_ms` (median and 95th
percentile of `t_solve_s` with `Solve_Succeeded`, null without), `curtailment` (scenarios above
1 W, total and largest `curtailment_w`, of the labels: `Solve_Succeeded` or
`fixed_feasible`, and `verified`) and `active_constraints` (labels with `vmin`, `vmax`
or `rating` bounds active). The printed summary adds each network's rated lines and transformers
(`rated lines 0/12, transformers 3/3`) and, with controls, `controls_hold true/total`. `--plots`
adds PNG figures.

Two further top-level entries are written only when the caller passes them to
`stats.physics.write_report`; a report without them keeps every key above unchanged.
`diversity` (`stats.diversity.Diversity.to_dict`) has `networks`, per network: `entropy`, the
normalized Shannon entropy in [0, 1] of each quantity's histogram at 200 bins, tails excluded,
grouped as `pf_state` (the quantities above, over their fixed ranges), `inputs` (feeder and
per-customer loads, DER available power, source voltage and unbalance, DER penetration, each over
its own range) and `opf` (costs, dispatch and curtailment fraction of the labels); `mean_entropy`
per group and over all of them; `states` (distinct `state_id` and their entropy);
`opf_active_set` (binding patterns, active-count tuples, classes, `controls_hold` rate and
`opf_start` counts of the labels); `spatial_load_correlation` and `operating_space` (the Pearson
correlation of up to 64 sampled customer loads per variant and its participation ratio); and for
QSTS datasets `temporal` (autocorrelation and ramps of the net load and mean phase voltage per
trajectory, control events by kind). It also has `macro`, the mean over networks of each group's
mean entropy. `topology` (`stats.topology.topology_summary`) has, per network's first variant,
the node, bus, element, line and transformer counts, `neutral_representation`,
`n_galvanic_zones`, `cyclomatic_number` and `is_meshed` of the bus graph, and the 10th, 50th and
90th percentiles of the lines' R/X. Null marks a value that is undefined, such as the entropy
of a quantity with no values.

---

## 3. Network level

### `catalog/networks.parquet`

| Column | Type | Description |
|---|---|---|
| `network_id` | string | catalog key |
| `network_idx` | int32 | index of the network in the dataset (networks ordered by id; bits 47–62 of `scenario_id`) |
| `representation` | string, nullable | named representation loaded (e.g. `kron`), null for the default model |
| `source` | string | catalog source id (`epri_ieee`, `csiro_enwl`, `edp`) or `local` (custom network) |
| `original_format` | string | `opendss` (others converted upstream) |
| `converter` | string, nullable | tool and version if converted (e.g. DiTTo) |
| `license` | string | SPDX id or free text |
| `citation` | string | how to cite the source (from the catalog) |
| `n_buses`, `n_nodes`, `n_elements` | int32 | after normalisation |
| `neutral_representation` | string | `explicit`, `kron`, `mixed` |
| `has_split_phase` | bool | North-American secondaries present |
| `s_base_va` | float64 | per-feeder power base (VA), `networks.s_base_va` (by default `auto`, set per network): scale of the positive-sequence export's source limits and balance tolerance |
| `frequency_hz` | float64 | base frequency |
| `engine_version` | string | DSS C-API / AltDSS version string |
| `source_sha256` | string | checksum of the fetched source manifest, or of a local network's master and redirected files |

---

## 4. Variant level

### `variants/variants/part-*.parquet`

| Column | Type | Description |
|---|---|---|
| `variant_id` | string | |
| `network_id` | string | |
| `variant_idx` | int32 | |
| `seed` | uint64 | 64-bit fingerprint of the variant's seed sequence (`generate_state(1, uint64)`); draws come from the sequence fixed by `settings.seed`, the network's id (two 32-bit words of its SHA-256) and the variant index, so a network's variants and scenarios do not depend on the other networks of the dataset |
| `perturbation` | string (JSON) | sampled parameters (line length scales, grounding resistances, phase reallocations, PV units `pv_kwp`, with `pv` their latitude `pv_latitude_deg` (degrees north, [Scenarios](scenarios.md#clear-sky)), wind units `wind_kw` (kW) and `wind_penetration`, with `wind_power_factor`, `wind_reactive_fraction` and `wind_reactive_threshold` when drawn, [Variants](variants.md#wind-turbines), storage units `storage_kw` (kW) and `storage_share`, with `loads.zip` `load_zip`, per load `[z_p, i_p, p_p, z_q, i_q, p_q]`, [Variants](variants.md#zip-loads), dispatchable generators `dg_kw` (kW, the network's capacity, not drawn), `source_impedance_scale`, the factor on the source's impedance, absent when not drawn, [Variants](variants.md#source-impedance); `variant_scale`, the load level `L` that multiplies every nominal load of the variant, absent when not drawn (`L = 1`: `variant_scale: 1`, a loadshape provider, or a network with catalog `load_level: false`, [Networks](networks.md#load-level)), [Scenarios](scenarios.md#loads); with `pv.trip`, `pv_trip`: `{ov_pu, uv_pu}`, the over- and under-voltage trip thresholds of all the variant's PV units, pu of the nominal voltage, [Scenarios](scenarios.md#pv-voltage-trip), …) |
| `perturbation_script_sha1` | string | hash of the OpenDSS edit script that realises the variant |
| `n_nodes`, `n_elements` | int32 | |
| `source_element_idx` | int32 | the voltage source (Vsource) element |
| `source_positions` | list of int8 | 0-based conductor position of each conductor of its first terminal |
| `source_node_idx` | list of int32 | node of each of those conductors, in the order of `source_positions` |
| `source_e_re`, `source_e_im` | list of float64 | ideal source voltage at 1 pu of each conductor (V), as OpenDSS builds it: on `n` phases `BasekV / (2 sin(180°/n))` (`BasekV` on one phase; line-to-neutral on three), at `360° + AngleDeg - 360°·position/n`, turned into radians by OpenDSS's factor 57.29577951 |
| `source_yprim_row`, `source_yprim_col` | list of int16 | the non-zero entries of `Y_s`, the block of the Vsource's Yprim at its first terminal: their `source_positions` values |
| `source_yprim_g`, `source_yprim_b` | list of float64 | their admittance (S) |

**The voltage source.** The `source_*` columns hold the variant's voltage source (the Vsource) as
ideal voltages behind an admittance, one list item per conductor (or per non-zero entry of
`Y_s`), no JSON: the source draws
`I = Y_s (E_s - V)` into the network at its nodes, `V` the node voltages and `E_s` the scenario's
ideal voltages, `E_s = source_v_pu · (E + u2 · exp(j θ) · N)`, with `E` the voltages above
(`source_e_re + j source_e_im`), `N`
their negative sequence (conductor `k` at `E_k · a^(2k)`, `a = exp(j 2π/3)`: the same magnitudes,
the phase order reversed) and `source_v_pu`, `u2 = source_u2`, `θ = source_u2_angle_rad` the
scenario's (`scenarios/scenario_meta`); with a balanced source (`source_u2` 0) `E_s = source_v_pu ·
E`. `u2` and `θ` are those of the ideal voltages, behind `Y_s`: at the source bus the
negative-sequence ratio differs by the drop of the source current across the source impedance (on
the stiff CSIRO sources by up to about 2e-4 at 0.5–2 % drawn). With
`variants.source_impedance_scale`, `Y_s` is the compiled source's divided by the
variant's `source_impedance_scale`. Its second terminal is ground (a network whose Vsource is not
grounded there, or with more than one, fails generation). With these and `Y_state` (§5), the
setpoints of `scenarios/loads` and `scenarios/der` determine the voltages of
`scenarios/node_results`: the reference loader `gridfm_datakit_distr.io.reader` and the power flow
of `gridfm_datakit_distr.validate.closed_loop` reproduce them without OpenDSS. The tests require
agreement within 1e-6 pu, a custom network's own OpenDSS generators, PV systems and storage units
included ([`scenarios/der`](#scenariosder)). Measured on ten catalog networks: 2.5e-8 to 9.0e-8 pu, set by the
float32 setpoints. Float64 setpoints (an earlier option) gave below 4e-10 pu on six of them and
3.6e-9 to 1.7e-8 pu on IEEE 13, 37, 123 and EDP industrial, where the limit is the stored OpenDSS
solution, which
satisfies the stored equations less exactly than the re-solved one (near-ideal switches on IEEE 13
and 123, a zone tied to ground only by cable capacitance on IEEE 37).

### `variants/nodes/part-*.parquet`

| Column | Type | Description |
|---|---|---|
| `variant_id` | string | |
| `node_idx` | int32 | |
| `bus` | string | OpenDSS bus name (lower case) |
| `conductor` | string | `a`, `b`, `c`, `n`, `s1`, `s2` |
| `opendss_node` | string | e.g. `671.2` |
| `kv_base_ln` | float64 | line-to-neutral base voltage of the bus (kV) |
| `kv_nominal_ln` | float64, nullable | nominal line-to-neutral voltage of the bus (kV) where the catalog declares one different from the base (the CSIRO feeders and the European LV feeder: 0.23 kV on a 0.416 kV base); null: the base. Voltage limits (`networks.voltage_limits`) are per unit of it |
| `is_grounded` | bool | conductor tied to ground at this bus |
| `r_ground_ohm`, `x_ground_ohm` | float64, nullable | grounding impedance if any |
| `is_source` | bool | node of the source (slack) bus |
| `ground_by_convention` | bool | the node's voltage to ground is not a label: its zone (the nodes joined by lines, switches, capacitors, reactors and one transformer winding) is tied to ground by nothing but OpenDSS's anti-float admittance of the windings, a numerical convention. Only voltage differences between nodes of the zone are labels there, in `scenarios/node_results` and `opf/opf_node_results` alike; the OPF bounds the phase-to-phase voltages of such a zone, as of any zone without a ground reference, and verifies its voltages relative to its first node (§8). Example: bus 610 of IEEE 123, behind a delta-delta transformer. A zone that line capacitance ties to ground is not marked (its voltage to ground is physical) |

### `variants/elements/part-*.parquet`

| Column | Type | Description |
|---|---|---|
| `variant_id` | string | |
| `element_idx` | int32 | |
| `name` | string | OpenDSS full name, e.g. `Line.650632` |
| `element_class` | string | `line`, `transformer`, `switch`, `capacitor`, `reactor`, `load`, `generator`, `pvsystem`, `storage`, `vsource` |
| `is_pd` | bool | power-delivery element (contributes to the network admittance) |
| `n_terminals`, `n_conductors` | int8 | |
| `enabled` | bool | |
| `is_tap_dependent` | bool | Yprim depends on the network state (transformers with tap control, switched capacitors) |
| `rating_a` | float32, nullable | normal ampacity per conductor (lines, switches), as the source declares it (on the line, its linecode or its wires); null where the source declares none (OpenDSS would assume 400 A) |
| `rating_va` | float32, nullable | apparent-power rating (transformers) |
| `load_v_rated_v` | float64, nullable | ZIP load (OpenDSS `model=8`, [Variants](variants.md#zip-loads)): its rated voltage `V_0` (V), at which it draws its setpoint: `kV`·1000/√3 for a wye of two or three phases, `kV`·1000 otherwise. Null for every other element and every constant-power load |
| `zip_zp`, `zip_ip`, `zip_pp` | float64, nullable | ZIP load: the constant-impedance, constant-current and constant-power shares of its `P` (sum 1); each branch draws `(P0/n)(zip_zp r² + zip_ip r + zip_pp)`, `r = |V_branch| / load_v_rated_v`. Null as `load_v_rated_v` |
| `zip_zq`, `zip_iq`, `zip_pq` | float64, nullable | the same for its `Q` |
| `n_phases` | int8, nullable | load, generator, PV system or storage unit: its OpenDSS `Phases` (a PV system's or storage unit's from 2.4.0). Null for every other element |
| `is_delta` | bool, nullable | load, generator, PV system or storage unit: its OpenDSS `Conn`, true for delta, false for wye. Null as `n_phases` |
| `winding_rating_va` | list of float32, nullable | transformer: each winding's OpenDSS `kVA` (VA), in terminal order; `rating_va` is the first's. Null for every other element |
| `winding_rating_a` | list of float32, nullable | transformer: each winding's rated coil current (A), `kVA / (phases · V_coil)`, `V_coil` its `kV` / √3 for a wye of two or more phases, its `kV` otherwise (a delta's coils are phase to phase, a single-phase winding's across it); 0 where `kVA` is 0. Null as `winding_rating_va` |

The ZIP columns are float64, unlike the float32 ratings and setpoints: they hold exactly the
weights and `V_0` OpenDSS used, at a negligible cost (one row per element and variant, not per
scenario).

Datasets before 2.3.0 have no `winding_rating_va` and `winding_rating_a`: the reader gives every
winding of a rated transformer its `rating_va` and the rated coil current that makes at the
nominal voltage across its first coil, the difference of the nodes' nominal phasors (a delta's,
read from its Yprim, phase to phase). A three-phase transformer whose Yprim is a network state's
(tap-dependent) gets no rated current, the connection of its windings unknown without it: such a
dataset's `networks.trafo_thermal_mode` is `power` ([OPF labels](opf.md#transformer-ratings)),
which needs none.

### `variants/element_terminals/part-*.parquet`

One row per (element, terminal, position). `position` follows `CktElement.NodeOrder()`.

| Column | Type | Description |
|---|---|---|
| `variant_id` | string | |
| `element_idx` | int32 | |
| `terminal` | int8 | 0-based terminal |
| `position` | int8 | 0-based conductor position within the terminal |
| `node_idx` | int32 | `-1` if grounded |

### `variants/yprim/part-*.parquet`

Non-zero entries of the primitive admittance matrix of each tap-independent PD element, in the element's local ordering (terminal-major, then position).

| Column | Type | Description |
|---|---|---|
| `variant_id` | string | |
| `element_idx` | int32 | |
| `row`, `col` | int16 | local indices |
| `g`, `b` | float64 | S |

---

## 5. Network-state level

### `states/states/part-*.parquet`

| Column | Type | Description |
|---|---|---|
| `state_id` | string | content hash |
| `variant_id` | string | |
| `taps` | string (JSON) | `{transformer_name: [tap per winding/phase]}` (per-unit ratio, rounded to 1e-9; the label solves of the state apply these taps) |
| `capacitor_states` | string (JSON) | `{capacitor_name: [0/1 per step]}` |

### `states/yprim_state/part-*.parquet`

Same columns as `variants/yprim` plus `state_id`, for elements with `is_tap_dependent = true`.

### The network admittance matrix `Y_state` (not stored)

The network admittance matrix of a state, `Y_state`, at node level (`n_nodes` × `n_nodes`, node
indices of the variant), is assembled from the stored primitive admittances, not stored itself:
`Y_state = Σ_e S_eᵀ Yprim_e S_e` over the enabled power-delivery elements `e`, with `Yprim_e` from
`variants/yprim` (tap-independent elements) or the state's rows of `states/yprim_state`
(tap-dependent ones) and `S_e` the 0/1 matrix that maps the nodes to the element's local positions
(`variants/element_terminals`; a position on ground, `node_idx = -1`, has no column). It includes
all PD elements (lines, transformers at their taps, switches, reactors, capacitors at their state)
and excludes power-conversion elements (loads, generators, PV, storage) and the source's internal
impedance. `gridfm_datakit_distr.io.reader` assembles it (`ScenarioData.y_state`, once per state),
as the generator does (`ElectricalModel.ybus`).

---

## 6. Scenario level

### `scenarios/scenario_meta`

| Column | Type | Description |
|---|---|---|
| `scenario_id` | int64 | `(network_idx << 47) \| (variant_idx << 31) \| s` |
| `network_id`, `variant_id` | string | |
| `state_id` | string, nullable | network state of the label solve; null if the controls did not settle or the scenario failed before |
| `origin` | string, nullable | how this scenario's controls reached its state: `static_settle` (settled on the scenario's setpoints), `static_settle+jitter` (the tap jitter moved the settled taps and the controls settled again, to another state), `static_settle+ramp` and `static_settle+ramp+jitter` (the same, reached by a load ramp because settling at the variant's initial taps did not converge: [scenarios](scenarios.md)), `as_is` (controls off, taps and capacitors as compiled); null when `state_id` is null. Scenarios sharing a state can have different origins |
| `seed` | uint64 | 64-bit fingerprint of the scenario's seed sequence (keyed by `settings.seed`, the network's id, the variant and scenario indices) |
| `profile_time_s` | int64, nullable | time of the load profile drawn, seconds since the start of the source's profile (no source is dated); null for synthetic profiles or one time per customer |
| `profile_source` | string | provider name |
| `der_penetration` | float32 | share of customers with PV in the variant (wind units not counted: `wind_kw` in `variants/variants.perturbation`) |
| `source_v_pu` | float32, nullable | sampled source voltage: positive-sequence magnitude of the source's ideal voltage, pu of its base (§4, the `source_*` columns of `variants/variants`); null when the scenario failed before its draws |
| `source_u2` | float32, nullable | negative-sequence ratio of the source's ideal voltage, the magnitude of its negative sequence over that of its positive sequence (behind the source impedance, not at the source bus), drawn from `scenarios.source_unbalance` ([Scenarios](scenarios.md#source-voltage)); 0 with a balanced source (the default); null when the scenario failed before its draws |
| `source_u2_angle_rad` | float32, nullable | angle of that negative sequence relative to the positive one (rad, in [0, 2π)); null with the default balanced source (none drawn) or when the scenario failed before its draws |
| `pf_status` | string | `converged`, `off_setpoint` (converged, but a load or generator did not deliver its setpoint), `not_converged`, `error` |
| `pf_message` | string, nullable | exception type and message when `pf_status = error`; with `not_converged`, when the load-ramp fallback was tried, how far it got; with `pv.trip`, when a pass after a trip ended without a label, how many PV units had tripped |
| `n_off_setpoint` | int32 | loads and generators whose delivered power differs from the setpoint by more than 1e-6 relative |
| `n_pv_tripped` | int32, nullable | with `pv.trip`, the PV units tripped in the label (`scenarios/der.tripped`; on a QSTS path, the units out at the observed tick), 0 in a variant without PV; null without `pv.trip`, when the scenario failed before its draws, and on a QSTS output that was not observed |
| `pf_iterations` | int16 | |
| `residual_rel` | float32, nullable | power-balance residual of the stored solution, on the sampled scenarios only |
| `t_solve_s`, `t_extract_s` | float32 | |
| `trajectory_id` | int32, nullable | QSTS: the output's trajectory `r`, local to its variant (`trajectories/paths`); null for a snapshot scenario. Added in 2.5.0, like the six columns below |
| `step_idx` | int32, nullable | QSTS: the output step `j` within its trajectory (`s = r·T + j`); null for a snapshot scenario |
| `elapsed_s` | int64, nullable | QSTS: seconds since the end of the warm-up at the observation, `(j + 1)·M·d`; null for a snapshot scenario |
| `duration_s` | int64, nullable | QSTS: duration of the interval the observation closes, its `M` input rows: `M·d` (`trajectories.output_step_s`); null for a snapshot scenario |
| `transition_status` | string, nullable | QSTS: how the live path reached the output: `ok` (a state was reached), `verification_failed` (reached, but its frozen label disagrees with it beyond 1e-6 pu: the label is suppressed, `pf_status = error` with the gap in `pf_message`), `diverged` (the live step failed: `pf_status = not_converged`, the inputs kept, no state), `unreachable` (the path ended before it: `pf_status = error`, null `source_v_pu`, no unit rows); null for a snapshot scenario |
| `energy_source_j`, `energy_losses_j` | float64, nullable | QSTS: active energy (J) delivered by the source (every source of the circuit, the negative-sequence one of an unbalanced source included; negative when the network exports) and lost in the network's power-delivery elements over the output's interval, on the live path: the sum over its control ticks of the power at the end of each tick times `h` (with `controls.adaptive`, the power at each solved tick times the time to the next solved tick: the same sum, each skipped tick repeating that solution). Their difference is the energy the loads absorbed net of the units' injections. Separate from the instantaneous labels at the end of the interval; null when the interval was not solved to its end (`diverged`, `unreachable`) and for a snapshot scenario |

The generator version, the engine versions (OpenDSS; CasADi, with its bundled Ipopt, with OPF
labels), the schema version and the config hash are the dataset's: `manifest.json`
(`DatasetReader.manifest`), not columns. Rows exist for every attempted scenario; only scenarios with `pf_status = converged` have result rows. `loads` and `der` rows (setpoints) exist for every scenario whose draws were made: a row for each enabled load of its variant in `loads`, for each of its other units in `der` (before schema 2.3.0 only those the variant placed, [`scenarios/der`](#scenariosder)). The reader, and so the factor graph and `export-posseq`, refuses a scenario whose draws were made (`source_v_pu` not null) without one of these rows, naming the scenario and the unit's class: a lost part would otherwise read as units that draw nothing.

### 6.1 QSTS trajectories

With `scenarios.mode: qsts` each variant runs `R` chronological trajectories (`R` =
`len(trajectories.start_indices)`) of `T` reported outputs each (`trajectories.steps`). Output `j` of
trajectory `r` is scenario `s = r·T + j`; it closes the `M = output_step_s / input_step_s` source
rows `a[r] + W + j·M` to `i = a[r] + W + (j + 1)·M − 1` (`a[r]` the start index, `W` the warm-up
rows) and observes the state at the end of row `i`, so `profile_time_s = (i + 1)·d` and
`elapsed_s = (j + 1)·M·d`; with `M = 1` (the default) `i = a[r] + W + j`. Parts never span two trajectories:
trajectory `r` holds chunks `r·ceil(T/C)` to `(r + 1)·ceil(T/C) − 1` (`C` = `settings.chunk_size`),
output `j` is in chunk `r·ceil(T/C) + floor(j/C)` at offset `j mod C` — not chunk `floor(s/C)`
when `T` is not a multiple of `C`. Every planned output has a `scenario_meta` row, with its keys and
times, whatever happened to its trajectory. `origin` is `qsts` when a state was reached.

A trajectory is generated and published as a whole: all its parts are written under hidden staged
names, renamed into place once the path has ended, then recorded done together in `manifest.json`.
`DatasetReader` refuses a QSTS dataset whose publication is incomplete (a unit pending, or a part
not recorded done); a resumed generation regenerates every trajectory with a part not done, from
its initial state and warm-up. Each part's record in `manifest.json` (`units`) carries the
trajectory's `timings`: `compile_s` (the live and label contexts) and `profile_load_s` (the input
provider), both with the first trajectory a process runs of the variant and 0 after,
`live_solve_s`, `label_solve_s`, `write_s` (staging and publishing its files) in seconds, and
`live_solves`, the ticks the live context solved; null for a snapshot unit. Timings and
`peak_rss_mib` differ between runs and are not part of the data.

**Reading one trajectory.** Its outputs are the `scenario_meta` rows of its `variant_id` and
`trajectory_id`, in `step_idx` order; `io.sequences.path_outputs` selects them, and
`io.sequences.sequence_windows` gives windows of consecutive outputs with a PF label within one
trajectory (a window never spans two trajectories or steps over an output without a label):

```python
from pathlib import Path

from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.io.sequences import path_outputs, sequence_windows

root = Path("data/qsts_sample")
meta = read_table(root / "scenarios" / "scenario_meta")
path = path_outputs(meta, "ieee_eulv/v0000", 1)  # trajectory r = 1, all 8 outputs
voltages = DatasetReader(root).scenarios(path["scenario_id"].to_pylist())
windows = sequence_windows(meta, 4)  # scenario_id arrays of 4 labelled steps
```

**A failed trajectory.** If trajectory 1 diverges at its second output, `scenario_meta` keeps all
`T` rows: step 0 `ok`/`converged` with its voltages; step 1 `diverged`/`not_converged` with its
setpoint rows and no voltages; steps 2 onwards `unreachable`/`error` with null `source_v_pu` and no
setpoint rows. Its `trajectories/paths` row has `n_converged = 1`, `n_failed = 1`,
`n_unreachable = T − 2`, `first_failed_step = 1` and the engine time in `failure_reason`.

### `trajectories/paths/part-*.parquet`

One row per trajectory of a variant, in the part of the trajectory's first chunk (QSTS datasets
only; added in 2.5.0).

| Column | Type | Description |
|---|---|---|
| `network_id`, `variant_id` | string | |
| `trajectory_id` | int32 | `r`, local to the variant |
| `start_index` | int64 | `a[r]`, the first warm-up source row (zero-based) |
| `warmup_steps`, `steps` | int32 | `W` and `T` |
| `input_step_s`, `output_step_s`, `control_step_s` | int32 | `d`, the output step `M·d` (`M >= 1` input rows per output), the control tick `h` (s) |
| `calendar_origin` | string, nullable | `trajectories.calendar_origin` as supplied: the ISO 8601 date or date-time of the source's first row; null when not supplied (no catalog source is dated). Metadata only: no season, weekday or sun position is derived from it |
| `solar_day_of_year` | int16, nullable | the synthetic day of the year of the source's first row used for the sun position of the PV units (`scenarios.solar_day_of_year`, else drawn per trajectory; it advances when the profile time crosses midnight); null without PV units. Never a meter date |
| `source_digest` | string | SHA-256 over the input frames the trajectory consumed, warm-up included (source row, load P and Q in W and var as float64, source voltage; then, when present, the source's negative-sequence ratio and angle and the PV and wind set-points P then Q), in order |
| `mapping_digest` | string | SHA-256 of the input mapping: the provider and the customers' load elements in column order |
| `seed_fingerprint` | uint64 | fingerprint of the trajectory's seed sequence, also each output's `scenario_meta.seed` |
| `init_method` | string | `compiled_state`: the variant's compiled control state with an empty control queue, then the warm-up |
| `n_converged`, `n_failed`, `n_unreachable` | int32 | outputs with a PF label; reached but without one (`diverged`, label failure, `verification_failed`); `unreachable`. They sum to `T` |
| `first_failed_step` | int32, nullable | the first output step `j` without a PF label; null when all have one |
| `failure_reason` | string, nullable | the trajectory's failure (warm-up or live divergence, with its engine time); null when it ran to the end |
| `n_clipped_source_v`, `n_clipped_source_u2`, `n_clipped_cloudiness`, `n_clipped_wind` | int32, nullable | rows (unit-rows for cloud cover and wind) whose driver value was clipped to its bounds over the consumed rows, warm-up included ([Scenarios](scenarios.md#qsts-drivers)); null for a driver the trajectory does not use (a balanced source, no PV, no wind units) |

### `trajectories/events/part-*.parquet`

The control actions of each trajectory's live path, warm-up included, in the part of the
trajectory's first chunk (QSTS datasets only; added in 2.5.0); a trajectory whose devices never
moved has an empty part. A row is a regulated transformer winding or a controlled capacitor whose
state at the end of a solved tick differs from the end of the previous one
([Scenarios](scenarios.md#control-events-and-the-event-driven-clock)), or a generated PV unit
whose status changed on that tick's solution, with `pv.trip`
([Scenarios](scenarios.md#local-inverter-behaviour)): decided on the solution of the tick, the
new status applies from the next tick. An action executes in the
solve at the first tick at or after its due time, and a cancelled one (its condition cleared
before) leaves no row. A device moves at most once per solve while its next action is delayed
(`TapDelay`, `Delay`, `DelayOff` > 0), so then every movement is a row; with a zero delay a
regulator can take several steps in one solve and the row is their net difference. Replaying a
trajectory's rows from its compiled state gives the taps and capacitor steps of every output's
state (`states/states`) at its engine time `W·d + elapsed_s`; replaying its inverter rows gives
each PV unit's status at every output (`scenarios/der.tripped`: a unit is out at an output when
its last row before the output's engine time ended at 0).

| Column | Type | Description |
|---|---|---|
| `network_id`, `variant_id` | string | |
| `trajectory_id` | int32 | `r`, local to the variant |
| `engine_time_s` | int64 | the tick: seconds of engine clock since the trajectory's start, warm-up included |
| `order_in_tick` | int32 | position among the rows of the tick: transformer windings, then capacitors, in the state's order (the engine does not expose the execution order of simultaneous actions), then PV units in unit order |
| `device` | string | `Transformer.<name>`, `Capacitor.<name>` or, for a PV inverter, `Generator.pv_<load>` (as in `variants/elements.name`) |
| `winding` | int32, nullable | the transformer winding whose tap moved; null for a capacitor or a PV unit |
| `before`, `after` | float64 | the tap (pu ratio, rounded as in `states/states`) or the capacitor's steps in service, at the end of the previous solved tick and of this one; for a PV unit its status before and after: 0 tripped, 1 reconnecting (back in service under its return ramp), 2 connected |
| `reason` | string | the controls acting on the device, space-separated: `RegControl.<name>` on that winding, `CapControl.<name>` on that capacitor; for a PV unit the cause: `trip_ov`, `trip_uv` (both, space-separated, when both delays ran out on the same tick), `reconnect` (its return dwell completed) or `ramp_done` |

### `trajectories/storage/part-*.parquet`

The energy of each generated storage unit (`der_type` `bess`) on each trajectory's live path, in the
part of the trajectory's first chunk (QSTS datasets only; added in 2.5.0); a dataset or trajectory
without storage units has an empty part. One row per unit for the warm-up (`step_idx` null; none
without warm-up rows) and for each output the path reached at the end of its interval (none for a
`diverged` or `unreachable` output). Each interval starts at the energy the previous one ended at,
and the warm-up at `scenarios.storage.initial_soc` of the capacity, so
`e_after_j = e_before_j + eta_charge · e_charge_j − e_discharge_j / eta_discharge` (within
round-off) rebuilds a path from its first row ([Scenarios](scenarios.md#storage-energy)). All
powers are the unit's terminal powers, positive discharging into the network.

| Column | Type | Description |
|---|---|---|
| `network_id`, `variant_id` | string | |
| `trajectory_id` | int32 | `r`, local to the variant |
| `step_idx` | int32, nullable | the output `j` whose interval closed; null for the warm-up |
| `element_idx` | int32 | the unit (`variants/elements`; its `scenarios/der` rows) |
| `e_before_j`, `e_after_j` | float64 | stored energy (J) at the start and at the end of the interval |
| `soc` | float64 | `e_after_j` over the unit's capacity |
| `e_charge_j`, `e_discharge_j` | float64 | terminal energy charged and discharged over the interval (J, each ≥ 0): the sum over its accepted ticks of the power times the tick |
| `p_req_w`, `q_req_var` | float64 | the baseline's request at the interval's last tick (W, var; `q_req_var` 0) |
| `p_w`, `q_var` | float64 | the power delivered at that tick, the observation's (`scenarios/der.p_w` is its float32) |
| `p_ch_limit_w`, `p_dis_limit_w` | float64 | the largest charging and discharging power at that tick: ratings, energy room and inverter rating (W) |
| `n_limited_ticks` | int32 | accepted ticks of the interval whose request was clipped |
| `limit_reason` | string, nullable | the bounds that clipped any tick of the interval, `+`-joined: `charge_rating`, `discharge_rating`, `energy_max`, `energy_min`, `apparent_power`, `reactive_limit`, `capability_circle`; null when none did |

### 6.2 Planned windows

Optional tables of storage dispatch plans over windows of a QSTS trajectory and of their live
execution (added in 2.5.0). `generate` writes them when `scenarios.plans` is configured (with
`opf`, `storage` and `scenarios.storage`; [Configuration](config.md)): once a trajectory's baseline
parts are staged, it plans, verifies and optionally replays every configured window, and publishes
the trajectory's `plans/*` parts atomically with them. A variant that drew no storage unit still
publishes its trajectory and its PF and OPF tables, as without plans, with one incomplete
`windows` row per window (`complete` false, `failure_reason` `no storage units to plan`) and no
other `plans/*` row; any other planning error fails the trajectory. The planning API
(`solve.qsts_plan`, `solve.plan_tables`, `io.windows.write_window_parts`) writes the same tables
from Python. They are read with `io.windows.read_windows`, which gives empty tables for a dataset
without them. They are a separate target from the snapshot OPF labels of [§8](#8-opf): no planned
action enters an `opf/` table, and the trajectory, its states and every power-flow table are those
of the same dataset without plans.

A **window** of trajectory `r` starts at the end of output `j0 − 1` (the warm-up's end for
`j0 = 0`) and plans the `H` outputs `j0` to `j0 + H − 1`: period `k` is the interval that output
`j0 + k` closes, at the network state that output reached (`states/states`), with the loads, source
voltage and PV and wind availability of its scenario (`scenario_meta` row of the trajectory and
`step_idx = j0 + k`; perfect foresight, so no forecast is stored), and the storage energy the
live path held at the window's start (`trajectories/storage.e_before_j`). One AC OPF per period,
coupled by the storage energy, the DG ramps and the tariff, minimises the tariff's cost over the
window (EUR); storage units dispatch active power only. A window that cannot be planned
(outputs past the path's end, an output without a PF label, no storage units) has its `windows`
row with `complete` false and the reason, and no other rows.

**Four verdicts, kept apart.** `solver_status` is Ipopt's. `stage_verified` holds when every period
is verified in OpenDSS at its state, as a snapshot label ([§8](#8-opf); `max_dv_pu` ≤ 1e-6 pu).
`joint_verified` holds when the joint checks, outside the solver, pass on the planned powers: each
period's state and duration, the ratings and the capability circle, no unit charging and
discharging at once, each storage unit's charge and discharge powers making up its net power
(`P = P_dis − P_ch`, each ≥ 0; check `split`) and, with `storage_mode: prescribed`, following the
prescribed direction (no discharge in a charging period, no charge in a discharging one; check
`direction`), the DG ramps, the period's cost from its prices, the energy rebuilt from the
initial energy and the planned powers (`window_energy.e_rebuilt_j`) against the planned one and the
bounds, and the terminal rule. `plan_verified` = `complete`, solved (`Solve_Succeeded`), every
stage verified and the joint checks passed; `failure_reason` names the first failure in time. The
**replay** (`replay_status`; `scenarios.plans.replay`, each solved plan) runs the trajectory's
live path again from its start and warm-up, each storage unit commanded with each period's planned
`(P, Q)` from the period's start for one output step, through the units' local limits and the
trajectory's time-driven controls (taps, capacitors, inverters); it stops at the window's end, the
end of output `j0 + H − 1` (`target_s[-1]`), so nothing after it enters the replay, and it never
changes the plan's verdict. A window at `j0 > 0` replays an idle prefix: before the window's start
the plan issues no command and every storage unit holds the idle fallback `(0, 0)`, which is the
baseline only under `scenarios.storage.policy: idle`; the configuration refuses `replay` with such
a window under any other policy, so a replayed window starts from the baseline's energy.
`failed`: the live path did not reach the window's end (`replay_reason`); else `violated`: a
voltage or thermal limit exceeded at a period's end (`n_violations`); else `overridden`: some
command clipped or replaced (`n_overridden`, `unserved_j`); else `ok`. Periods whose live state
differs from the planned one (the controls moved otherwise) are counted apart
(`n_changed_states`), whatever the status.

`ok` guarantees, up to the window's end: the live path reached every output of the window; every
storage unit-tick inside it executed its planned command unchanged (no local limit clipped it, no
fallback replaced it, and its delivery, read back at the accepted solve, matched it within 1e-6
relative); and at every period end no voltage exceeded its bounds by more than 1e-6 pu and no
transformer or line its rating by more than 1e-6 of it. It does not guarantee that the PV, wind
and DG units followed their planned dispatch: the replay commands the storage units alone, and
every other unit stays with its live owner (`window_actions.owner`: PV and wind with the scenario's
set-point or their inverter's local control), so a planned PV or wind curtailment or reactive
power is never executed. Nor does it cover the limits between period ends, the planned control states (`n_changed_states`), the gap to the planned energy
(`max_energy_gap_j`, reported apart) or anything after the window. A planned target is a row of a
window with `plan_verified` (`io.windows.verified_plan_mask`); an executed command is an
`executions` row with `outcome = executed` (`io.windows.executed_mask`).

**As graphs.** `views.window_graph.WindowGraphDataset` reads a window as a `PlannedWindowGraph`
([Factor graph §8](factor_graph.md#8-qsts-sequences-and-multi-period-planned-windows)): its `H`
factor graphs, the planned labels and the ex-ante inputs, declared before the window is solved.
Besides the stored bounds and initial energy, these are the tariff `buy_eur_per_mwh`,
`sell_eur_per_mwh` and `use_eur_per_mwh` (`(H,)`, EUR/MWh), the efficiencies `eta_ch` and
`eta_dis` (`(B,)`) and `terminal_value_eur_per_mwh` (under `terminal_rule: value`, else None),
read from the manifest's `scenarios.plans` and `scenarios.storage` for the run `generate` wrote
(`scenarios.plans.run_id`), and `charging` (`(H, B)`, true to charge), read from the storage
units' `window_actions.mode` with `storage_mode: prescribed`, else None. A run written otherwise
(through the planning API, or under another run id) has None for the tariff, the efficiencies and
the terminal value; a window of the generated run whose horizon, storage mode or terminal rule is
not the manifest's raises `ValueError`. `plan_verified` and `replay_status` are diagnostics, never
inputs.

**Parts and keys.** One part per trajectory and run in each table,
`part-{network_idx:05d}-{variant_idx:04d}-r{r:05d}-{run_id}.parquet` (`run_id`: letters, digits
and `_`), written whole and atomically: its name depends neither on `settings.chunk_size` nor on
the number of processes, and writing it again (a resume) replaces it. Every row carries its key:
`(run_id, variant_id, trajectory_id, window_id)` for a window, plus `k` for a period, `k,
element_idx` for an action, `boundary, element_idx` for an energy and `decision_id, segment,
element_idx` for an execution; a key is unique within the dataset. Two windows may plan the same
output (overlapping windows): they are told apart by `window_id`, never merged. [`merge`](cli.md#merge)
copies the parts of every input holding a variant, renamed with its network, their rows unchanged
(no `scenario_id` is stored).

### `plans/windows/part-*.parquet`

One row per window.

| Column | Type | Description |
|---|---|---|
| `run_id`, `network_id`, `variant_id` | string | the planning run, the variant |
| `trajectory_id` | int32 | `r`, local to the variant |
| `window_id` | int32 | the window, local to the run and trajectory |
| `issue_time_s` | int64 | when the plan was issued (s of engine clock since the trajectory's start, warm-up included); `start_s` for an offline window |
| `start_s` | int64 | the window's start: the end of output `j0 − 1` (s of engine clock) |
| `start_step`, `horizon` | int32 | `j0` and `H` |
| `information` | string | the inputs the plan saw: `perfect_foresight` (each period's realised inputs) |
| `model_digest` | string | SHA-256 over the periods' states, the controllable units, the objective weights, the coupling and the export split; empty without a plan |
| `initial_digest` | string | SHA-256 over the start time, the initial energies and the first state; empty without a plan |
| `storage_mode` | string | `fixed`, `prescribed` (each period's charge or discharge mode given) or `relaxed` |
| `terminal_rule` | string | the final energy's rule: `free`, `cyclic` (back to the initial energy), `cyclic_min` (at least it), `band` or `value` |
| `complete` | bool | the window has all its `H` periods |
| `solver_status` | string, nullable | Ipopt's return status; null without a plan |
| `iterations` | int32, nullable | Ipopt's iterations |
| `objective_eur`, `cost_eur` | float64, nullable | the solver's objective (EUR, tie-break terms included) and the tariff's cost over the window without them: the periods' `cost_eur` plus the terminal value (EUR) |
| `stage_verified`, `joint_verified`, `plan_verified` | bool | the verdicts above |
| `failure_reason` | string, nullable | why the plan is not verified (the solver status, the first period not verified, or the first failed joint check, e.g. `energy: boundary 2 Generator.bess_1 by 3.1e+02`); null when verified |
| `replay_status` | string, nullable | `ok`, `overridden`, `violated` or `failed`; null without a replay |
| `replay_reason` | string, nullable | the replay's first finding |
| `n_changed_states` | int32, nullable | periods whose live state at their end (taps, capacitors) is not the planned one |
| `n_overridden` | int32, nullable | unit-ticks whose command was clipped |
| `n_violations` | int32, nullable | period ends with a voltage or thermal limit exceeded |
| `max_dispatch_gap_va` | float64, nullable | largest `|S_delivered − S_planned|` over the ticks (VA) |
| `unserved_j` | float64, nullable | planned terminal energy not delivered (J) |
| `max_energy_gap_j` | float64, nullable | largest gap between the live and the planned energy at a period's end (J) |
| `max_v_excess_pu` | float64, nullable | largest voltage-bound excess at a period's end (pu; 0 within) |
| `max_loading` | float64, nullable | largest transformer or line loading at a period's end (1: at its rating) |
| `t_build_s`, `t_solve_s`, `t_verify_s`, `t_replay_s` | float64, nullable | wall times (s): building the horizon (near 0 when cached), solving it, verifying its periods, replaying it |

### `plans/window_steps/part-*.parquet`

One row per period of a planned window.

| Column | Type | Description |
|---|---|---|
| `run_id`, `network_id`, `variant_id` | string | |
| `trajectory_id` | int32 | `r` |
| `window_id` | int32 | |
| `k` | int32 | the period, `0` to `H − 1` |
| `target_time_s` | int64 | the period's end, the time of output `j0 + k` (s of engine clock) |
| `step_idx` | int32 | `j0 + k`: the output whose scenario gives the period's inputs (`scenario_meta.step_idx`) |
| `dt_s` | float64 | the period's duration (s) |
| `state_id` | string | the network state the period is planned at (`states/states`) |
| `source_p_w` | float64 | the planned active power imported at the source (W) |
| `cost_eur` | float64, nullable | the period's cost (EUR): energy bought at the source minus energy sold, storage throughput and DG energy at their prices |
| `stage_verified` | bool | the period verified in OpenDSS |
| `stage_reason` | string, nullable | why not; null when verified |
| `max_dv_pu` | float64, nullable | largest voltage difference to OpenDSS (pu) |
| `max_bound_excess_pu` | float64, nullable | largest bound excess in the verification (pu) |
| `controls_hold` | bool, nullable | whether `ControlMode=STATIC` keeps the period's state (as `opf_meta.controls_hold`) |

### `plans/window_actions/part-*.parquet`

One row per period and controllable unit of a planned window: PV, wind, storage, then DG units
(as in `opf/opf_der`).

| Column | Type | Description |
|---|---|---|
| `run_id`, `network_id`, `variant_id` | string | |
| `trajectory_id` | int32 | `r` |
| `window_id` | int32 | |
| `k` | int32 | the period |
| `element_idx` | int32 | the unit (`variants/elements`) |
| `der_type` | string | `pv`, `wind`, `bess` or `dg` |
| `owner` | string | what commands the unit on the live path: `input` (the scenario's set-points), `local` (its inverter's local control), `storage` (the storage loop) or `none` |
| `mode` | string, nullable | a storage unit's mode: `charge`, `discharge` (prescribed) or `free`; null for other units |
| `p_w`, `q_var` | float64 | the planned terminal powers (W, var; positive into the network) |
| `p_charge_w`, `p_discharge_w` | float64, nullable | a storage unit's charging and discharging powers (W, each ≥ 0); null for other units |
| `p_avail_w` | float64, nullable | a PV or wind unit's availability, a DG unit's rating (W); null for storage |
| `p_min_w`, `p_max_w` | float64 | the active-power bounds of the period (W) |
| `q_max_var` | float64 | the reactive-power bound (var) |
| `s_rated_va` | float64 | the inverter's apparent-power rating (VA) |

### `plans/window_energy/part-*.parquet`

One row per energy boundary and storage unit of a planned window: boundary `b` is the start of
period `b` (`b = 0`, the window's start) or the end of period `b − 1`.

| Column | Type | Description |
|---|---|---|
| `run_id`, `network_id`, `variant_id` | string | |
| `trajectory_id` | int32 | `r` |
| `window_id` | int32 | |
| `boundary` | int32 | `b`, `0` to `H` |
| `element_idx` | int32 | the unit |
| `time_s` | int64 | the boundary's time (s of engine clock) |
| `e_planned_j` | float64 | the stored energy the plan holds (J) |
| `e_rebuilt_j` | float64 | the energy rebuilt by the joint checks from the initial energy and the planned powers (J) |
| `error_j` | float64 | `e_planned_j − e_rebuilt_j` (J) |
| `e_lo_j`, `e_hi_j` | float64 | the energy bounds (J); at `b = H` the terminal rule's interval |

### `plans/executions/part-*.parquet`

One row per storage unit and accepted live tick of a replayed window.

| Column | Type | Description |
|---|---|---|
| `run_id`, `network_id`, `variant_id` | string | |
| `trajectory_id` | int32 | `r` |
| `decision_id` | int32 | the command the tick executed: the plan's period, counted in the replay |
| `segment` | int32 | the tick's position within the decision |
| `element_idx` | int32 | the unit |
| `window_id` | int32 | the replayed window |
| `k` | int32 | the window's period holding the tick |
| `start_s`, `end_s` | int64 | the tick (s of engine clock) |
| `p_cmd_w`, `q_cmd_var` | float64 | the plan's command (W, var) |
| `p_applied_w`, `q_applied_var` | float64 | the command after the unit's local limits |
| `p_delivered_w`, `q_delivered_var` | float64 | what the unit delivered |
| `e_before_j`, `e_after_j` | float64 | the stored energy at the tick's start and end (J) |
| `outcome` | string | `executed` (delivered unchanged), `overridden` (clipped) or `fallback` (the unit fell back to its baseline) |
| `override` | string, nullable | the local limits that changed the command, `+`-joined (as `trajectories/storage.limit_reason`); null when it held |
| `fallback_reason` | string, nullable | why the unit fell back |

### `scenarios/node_results`

| Column | Type | Description |
|---|---|---|
| `scenario_id` | int64 | |
| `node_idx` | int32 | |
| `v_re`, `v_im` | float64 | node voltage to ground (V) |

Injections are not stored: the net current injected into the network by the
power-conversion elements and sources at each node is `I_inj = Y_state V` (§5), and the
injected power is `V · conj(I_inj)`. At a node without power-conversion elements `I_inj` is zero up to
the power flow's residual (`scenario_meta.residual_rel`, on the sampled scenarios).

Element currents are not stored: the current into each power-delivery element at its terminal
conductors is `Yprim · V_local` exactly, from `variants/yprim`, `states/yprim_state` and the node
voltages (the extraction's own formula; the tutorial shows it). Flows are derived
(`S = V · conj(I)`).

### `scenarios/loads`

| Column | Type | Description |
|---|---|---|
| `scenario_id` | int64 | |
| `element_idx` | int32 | load element |
| `p_w`, `q_var` | float32 | setpoint at nominal voltage: `P0`, `Q0` of a ZIP load, whose drawn power depends on its voltages (`variants/elements`) |

Connection (bus, phases, wye/delta) is static: the element's terminal (`variants/element_terminals`)
and its `n_phases` and `is_delta` (`variants/elements`). The power divides equally between the
branches OpenDSS connects. With the terminal's nodes `x_0 … x_c−1` in position order and
`n = n_phases`, a wye has the branches `(x_k, x_n)` for `k < n`, from each phase to the star point
(a neutral, ground, or the conductor the circuit gives it). A delta has the branches
`(x_k, x_(k+1) mod c)` for `k < n`. So a three-phase delta on a, b, c has (a, b), (b, c), (c, a).
A two-phase delta (OpenDSS `phases=2 conn=delta`, three conductors) is an open delta with two
branches, (a, b), (b, c) on `bus.1.2.3`, (a, b), (b, ground) on `bus.1.2`. No third branch
closes it. A single-phase delta has one branch between its two conductors. A delta's branch from
a neutral or ground draws the same current turned round, so its first node is always a phase: a
three-phase delta on a, b, n has (a, b), (b, n), (a, n), an open delta on a, ground, b has
(a, ground), (b, ground). The same holds for `scenarios/der`. Not covered: a wye's branch from a
neutral or ground, a branch between two of them (a neutral and ground) and a branch from a
node to itself. `generate` and `--dry-run` stop at a network with such an enabled unit (its
name and connection in the error) before they write or replace a dataset; the reader refuses one
in a dataset written earlier.

Datasets before 2.2.0 have no `n_phases` and `is_delta`, and the reader takes the branches from
the nodes. A unit whose last conductor is a neutral or ground is a wye, with one branch from each
other conductor to it. Otherwise three conductors are a closed delta and two are one branch.
This reads otherwise:
- a two-phase delta, read as a closed delta, or as a wye when its third conductor is a neutral
  or ground;
- a two-phase wye whose star point is a phase conductor, read as a closed delta;
- a three-phase delta whose last conductor is a neutral or ground, read as a wye of two branches;
- a delta with a neutral or ground before its last conductor, not read.

A dataset with such a unit has to be generated again (migration note in the CHANGELOG). A dataset
of schema 2.2.0 or later whose enabled load or generator has no `n_phases` and `is_delta` (from
2.4.0 also a PV system or storage unit), or a number of conductors that contradicts them or its
terminal rows, is an error for the reader, `stats` and `export-posseq`.

Every load is constant power, or ZIP with its weights in `variants/elements`, so a
converged scenario's loads draw exactly their setpoints, a ZIP load's at its voltages
(`n_off_setpoint = 0`), and the stored tables determine the voltages.

### `scenarios/der`

| Column | Type | Description |
|---|---|---|
| `scenario_id` | int64 | |
| `element_idx` | int32 | DER element (an OpenDSS `Generator`; a network's own `PVSystem` or `Storage`) |
| `der_type` | string | `pv`, `wind` (wind unit, `Generator.wind_<load>`), `bess` (storage, `Generator.bess_<load>`), `dg` (dispatchable generator, `Generator.dg_<load>`), `generator` (an enabled generator of the network's own files, every one the variant did not place, whatever its name), `pvsystem`, `storage` (an enabled OpenDSS `PVSystem`, `Storage` of the network's own files), `ev`, `hp` (EV and HP are modelled as loads in v1; kept for future use) |
| `p_w`, `q_var` | float32 | setpoint used in PF (generation positive; storage: positive discharging, negative charging, `q_var` 0, on a QSTS path the power delivered at the observed tick (`trajectories/storage`); DG: `dg.setpoint` × its available capacity `p_avail_w`, `q_var` 0; a tripped PV unit: 0; a network's own generator, PV system or storage unit: OpenDSS's `kW` and `kvar` after the scenario's solve, which the set-point check holds it to, never set by the generation: a PV system's output after its efficiency and power-temperature curves, cut-in and cut-out and `kVA` limit, a storage unit's for its state, charging negative, idling its idling losses) |
| `p_avail_w` | float32 | available active power (PV: kWp × the clear-sky plane-of-array irradiance over 1000 W/m² at the variant's latitude, the scenario's day of the year and hour × cloud factor × the unit's availability, [Scenarios](scenarios.md#pv-output); wind: kW × the scenario's capacity factor × the unit's availability, [Scenarios](scenarios.md#wind-output); storage: its set-point `p_w`, as it has nothing to curtail; DG: its available capacity `a · P^max`, `a` the unit's availability in the scenario, 0 when out of service, [Scenarios](scenarios.md#dispatchable-generators); a network's own generator, PV system or storage unit: its `p_w`) |
| `s_rated_va` | float32 | inverter rating (PV and wind; storage: `storage.inverter_kva_per_kw` times its power rating, from the SMART-DS table on the customer's PV peak power unless `storage.kw` overrides it, [Variants](variants.md#storage); DG: `dg.inverter_kva_per_kw` times its capacity `P^max`, its capability circle at availability 1; also the scale of the OPF's tie-break, [OPF labels](opf.md#the-problem); a network's own generator: its OpenDSS `kVA`, 1.2 × `kW` when its file sets none; a network's own PV system or storage unit: its OpenDSS `kVA`) |
| `tripped` | bool, nullable | with `pv.trip`, a PV unit that tripped on over- or under-voltage: `p_w` and `q_var` are 0 in the label, `p_avail_w` what it had available ([Scenarios](scenarios.md#pv-voltage-trip)); on a QSTS path, a unit out of service at the observed tick (a reconnecting unit is in service, its `p_w` capped by its ramp: [Scenarios](scenarios.md#local-inverter-behaviour)); null for every other unit and without `pv.trip` |

A scenario's rows list its variant's PV units, then its wind units, then its storage units, then its dispatchable generators, then the network's own generators, then its own PV systems, then its own storage units, each in name order. The OPF dispatches only the units the variant places: it holds the network's own at the power of their rows, and refuses a network with a generator at a `model` other than 1 (`opf_not_supported`, [OPF labels](opf.md#scope)). A PV system or storage unit draws its power equally over its branches ([`scenarios/loads`](#scenariosloads)) only at OpenDSS `model=1` and `balanced=no`, its defaults: `generate` and `--dry-run` stop at one with another `model` or `balanced=yes`, naming it, and change nothing in the circuit ([Networks](networks.md#custom-networks)); they stop as well at a generator whose power does not split equally either: of two or three phases at `model=2` or `5`, or of three phases at `model=7` with `balanced=yes`. Datasets written before the network's own generators had rows (schema 2.0.0 and 2.1.0, and schema 2.2.0 by generator version 2.2.0, which a resume refuses) store none and the reader does not supply them: a scenario with such a generator in service at non-zero power does not replay, and the dataset has to be generated again. The same holds for its own PV systems and storage units before schema 2.4.0: the reader reads such a dataset with them as no units (no branches, nothing drawn, no device of the factor graph).

---

## 7. Views

### 7.1 Kron view (`views/kron.py`; not stored in the dataset)

The network with every neutral node at 0 V, the assumption of Kron reduction, **solved from the stored tables without OpenDSS**. With `V_n = 0` the power flow `A V = Y_s E + I(V)` (`A = Y_state + Y_s`: the state's network admittance and the source's, §4-§5) keeps the rows and columns of the phase nodes `p` (every conductor but `n`, in node order): `A_pp V_p = (Y_s E)_p + I_p(V_p)`, with `A_pp` the principal submatrix of `A`. No impedance is reduced explicitly: for a line, the phase block of `Z⁻¹` is `(Z_pp − Z_pn Z_nn⁻¹ Z_np)⁻¹`, the inverse of its Kron-reduced impedance; a wye winding's star point on a neutral is solidly grounded; a grounding reactor or a series element between neutrals carries nothing. A load or DER branch to a neutral node returns through ground. The scenario keeps its set points, source (with its negative sequence) and network state, and the reduced power flow is solved by the reference loader's fixed point (`validate/closed_loop.py`):

```python
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve

reader = DatasetReader(path)
for sc in reader.scenarios(ids):
    k = kron_solve(sc)  # k.nodes: node_idx of each view node; k.v: its voltage (V)
    gap = k.max_dv_pu  # largest |V_view - V_stored| over those nodes, pu of each base
    view = kron_reduce(sc)  # the reduced scenario: phase nodes renumbered, Y_pp, branches
```

A network without neutral nodes (`neutral_representation` `kron`) is its own view: `kron_reduce` returns the scenario unchanged. A source with a terminal on a neutral node is refused (`ValueError`).

### 7.2 Positive-sequence export (`export-posseq`; not stored in the dataset)

A single-phase equivalent of the three-phase backbone, **solved directly** on its positive-sequence admittance matrix, in **gridfm-datakit's tables, column names, units and layout** (`utils/column_names.py` and `save.py` at datakit commit 1b974c0, columns identical at d1aaa48; vendored in `io/datakit_columns.py`), so that today's balanced GENCO can read it. It is not part of the dataset: `export-posseq` builds it from the stored truth after generation, one directory per network:

```
<out>/<network_id>/
  raw/                                    # graphkit's data_path
    bus_data.parquet/scenario_partition=<k>/part-0.parquet
    branch_data.parquet/…  gen_data.parquet/…  y_bus_data.parquet/…
    n_scenarios.txt
  posseq_scenarios.parquet                # the status of the view of every scenario
  posseq_mapping.parquet                  # the buses each bus of the view aggregates
```

- **Buses.** The backbone: buses reached from the source through series elements that cover phases a, b and c. `bus` numbers them breadth-first from the source: `bus` 0 is the source and the only `REF` bus, all others are `PQ`. Every other bus is aggregated into the backbone bus where its lateral starts (`posseq_mapping.parquet`).
- **Units (datakit's).** Powers in MW and MVAr (three-phase). `Vm` in pu of the bus's line-to-neutral base, `Va` in degrees in [-180, 180) relative to the source. `r`, `x`, `b`, `Y*`, `GS`, `BS`, `G`, `B` in pu on **100 MVA** (MATPOWER's and graphkit's default `baseMVA`) and the bus line-to-line base `vn_kv`. `rate_a` in MVA. `shift`, `ang_min`, `ang_max` in degrees.
- **Demand.** `Pd`, `Qd` are the bus's equivalent demand in the full model's solution: the power that the backbone elements deliver into the bus, which covers its loads (a ZIP load at its power at the full model's voltages), its laterals with their losses and shunts, and earthing. It is **net of DER**, since a datakit PQ bus has no generation; the DER output is in `x_der_*`.
- **Source.** Ideal, at |V1| of the full model's source bus. Its generator (`idx` 0, `is_slack_gen` 1) has limits ±`s_base_va` (`catalog/networks`) and zero costs.
- **Branches.** `rate_a` is the sum of the elements' ratings (0 if none: unlimited); `br_status` 1; `ang_min`, `ang_max` ∓360. Transformers: `tap` is the no-load positive-sequence ratio at the from side, the vector-group shift is not modelled (`shift` = 0; the removed shift is in `x_vector_shift_deg`). Shunts at backbone buses (capacitors, reactors) are `GS`, `BS` at 1 pu. `min_vm_pu`, `max_vm_pu` are `networks.voltage_limits` (per unit of each bus's nominal voltage, `variants/nodes.kv_nominal_ln`) restated on the bus's `vn_kv` base, so that they bound the same voltages: on the CSIRO feeders and the European LV feeder, nominally 230 V on a 416 V base, 0.94 and 1.10 become 0.9002 and 1.0534.
- **Scenarios.** `scenario` = 0 … n − 1 over the scenarios whose view converged, in the order of `scenario_id`; partition k = `scenario` // 200. The stable key is `load_scenario_idx` = `x_scenario_id` = `scenario_id`: `scenario` changes when a dataset grows. Branch flows come from the voltages and the branch admittances (`S = V conj(Y V)` on 100 MVA).
- **Truth.** `x_truth_Vm`, `x_truth_Va` are the positive-sequence component of the full model's voltages at the bus, in the view's reference: the source at angle 0 and each zone rotated by its cumulative vector-group shift. The component is the same for phase-to-neutral and phase-to-ground voltages, because a common-mode voltage has no positive sequence; hence one pair of columns.
- **Extra columns** (prefix `x_`, ignored by graphkit). Bus: `x_scenario_id`, `x_truth_Vm`, `x_truth_Va`, and `x_der_p_mw`, `x_der_q_mvar`, `x_der_p_avail_mw` (DER output and available power aggregated at the bus: PV, wind, storage and dispatchable generators, a storage unit counted at its set-point in both, a DG at its set-point and its available capacity; the rows of `scenarios/der`, a network's own generators, PV systems and storage units included). Branch: `x_scenario_id`, `x_vector_shift_deg`. Generator and admittance: `x_scenario_id`.

The view's power flow is a fixed-point (Z-bus) iteration on the LU factors of its admittance matrix, with the source bus as slack and every other bus at constant power, iterated to round-off; no engine is involved.

`posseq_scenarios.parquet`, every scenario whose full model converged:

| Column | Type | Description |
|---|---|---|
| `scenario_id` | int64 | |
| `variant_id` | string | |
| `view_status` | string | `converged`, `off_setpoint` (a bus's power mismatch above 1e-6 `s_base_va`), `not_converged` (the power flow does not settle), `error` (e.g. a network without a three-phase backbone) |
| `view_message` | string, nullable | |

`posseq_mapping.parquet`:

| Column | Type | Description |
|---|---|---|
| `variant_id` | string | |
| `posseq_bus` | int64 | `bus` of the view |
| `backbone_bus` | string | OpenDSS bus name |
| `aggregated_buses` | string (JSON) | buses aggregated into it (its laterals) |

### 7.3 Factor-graph view (`views/factor_graph.py`; not stored in the dataset)

A scenario as per-unit arrays for machine learning: conductor, power-delivery-element and device nodes, `Y_state` and every Yprim in per unit, the PF and OPF labels, Kirchhoff's residual, and the inverse maps into the evaluation. See [Factor-graph view](factor_graph.md).

---

## 8. OPF

Written with an `opf` config section (the problem, its scope and its statuses: [OPF labels](opf.md)). Each scenario's OPF is solved at its network state (`opf_meta.opf_state_id`), loads and source voltage; the PV units, wind units and dispatchable generators are dispatched, and the storage units' reactive power. Parts and keys as the scenario tables (§1, §6). The bounded voltages are phase to neutral (to ground at a bus without neutral), phase to phase instead of to ground at a bus without neutral in a zone without a ground reference (fed through a delta or ungrounded winding: a `ground_by_convention` zone, §4, or one that line capacitance alone ties to ground), the phase-to-phase voltage of each delta or split-phase unit, and, with `networks.voltage_limits.v_nev_max_v`, each capped neutral's voltage to ground ([OPF labels](opf.md#the-problem)).

### `opf/opf_meta`

One row per scenario of the dataset.

| Column | Type | Description |
|---|---|---|
| `scenario_id` | int64 | |
| `opf_status` | string | Ipopt's return status of the solve (`Solve_Succeeded` is a label; e.g. `Infeasible_Problem_Detected`, `Maximum_WallTime_Exceeded`, `Maximum_Iterations_Exceeded`); `fixed_feasible` (class A with every PV and wind unit fixed, no storage unit with a reactive range and no dispatchable generator in service: the power flow is the label, verified, without a solve); `not_supported` (network outside the OPF's scope); `no_pf_label` (the power flow raised, `pf_status` `error`, or failed before its draws: not solved); `no_free_variable` (class B or C with every PV and wind unit fixed, no storage unit with a reactive range and no dispatchable generator in service: nothing can move; not solved); `error`. A class-C scenario with its draws (`off_setpoint`, `not_converged`) is solved from a flat start alone, without the power-flow start, and verified as any other |
| `opf_message` | string, nullable | the reason with `not_supported`, the exception with `error`; when the solve from the power-flow start did not succeed either, `flat start: <status>`, Ipopt's status from the flat start (`opf_status` is the second solve's) |
| `opf_class` | string | `A`: the uncontrolled power flow keeps every bounded voltage (those of the introduction above) within the OPF's bounds, every rated transformer within its ratings (`networks.trafo_thermal_mode`, [OPF](opf.md#transformer-ratings)) and every conductor of a line or switch with a declared `rating_a` within it at both ends (`|I| ≤ rating_a`, [OPF](opf.md#the-problem)); `B`: it does not; `C`: no power-flow label (`pf_status` other than `converged`) |
| `cost_preset` | string | `economic` (source 1 per W, PV and wind units 0, dispatchable generators 0.1, storage 0, with the tie-break `c2` of `opf_der`) or `sampled` (drawn per scenario, `opf.costs`) |
| `source_c1`, `source_c2` | float64 | the source's cost coefficients of import, `c2 p² + c1 p` with `p ≥ 0` the power the source delivers (W): per W, per W² |
| `objective` | float64, nullable | `Σ c2 p² + c1 p` over the source (its export at `source_c1_export`, `source_c2_export`), the PV units, the wind units, the storage units and the dispatchable generators at the returned point, plus the reactive tie-break `Σ cq q²` and minus the `loss_aware` ZIP term ([OPF labels](opf.md#the-problem)) (W with `economic`); null without a solve, but with `fixed_feasible` (at the power flow) |
| `source_p_w` | float64, nullable | the active power the source delivers at the returned point (W), the `p` of its cost, at its terminal (`opf.source_power_at`, [OPF labels](opf.md#the-problem)): with `opf_der` it reproduces `objective`; null without a solve, but with `fixed_feasible` (at the power flow) |
| `iterations` | int32, nullable | Ipopt iterations; 0 with `fixed_feasible` |
| `t_solve_s` | float32, nullable | wall time of the Ipopt solve (s); with `fixed_feasible`, of the evaluation at the power flow |
| `curtailment_w` | float32, nullable | `Σ (min(p_avail, s_rated) - p_opf)` over the PV and wind units (W), the renewable power the OPF leaves unused of what each inverter could inject (`scenarios/der.p_avail_w` clipped at `s_rated_va`: the power an inverter rated below its panels clips is no curtailment); in classes A and B equal to the power-flow dispatch (`scenarios/der.p_w`) minus the OPF's, as trips and voltage controls cannot be set with the OPF (a class-C label has no power-flow dispatch); storage and dispatchable generators never count; round-off of the order of 1e-3 W either side; null unless a label (`Solve_Succeeded` or `fixed_feasible`, and `verified`): an unsolved or unverified dispatch is none |
| `verified` | bool, nullable | the dispatch passes the OpenDSS verification; null unless `Solve_Succeeded` or `fixed_feasible`. Only a verified row is a label, with rows in `opf_der` and `opf_node_results` |
| `verify_reason` | string, nullable | the failed checks: power flow not converged, set points, voltages, voltage bounds, transformer ratings, line ampacities, inverter ratings (a generator's capability circle), reactive limits (storage and dispatchable generators) |
| `verify_max_dv_pu` | float64, nullable | largest `\|V_opendss - V_opf\|` per unit of the node's line-to-neutral base (in a `ground_by_convention` zone, of the voltages relative to the zone's first node); verified only up to 1e-6 |
| `verify_max_bound_excess_pu` | float64, nullable | largest excess of a bounded voltage over its bounds in the OpenDSS solution, per unit of its nominal voltage (phase to phase: √3 times the line-to-neutral one, twice it between s1 and s2; a capped neutral: its nominal line-to-neutral voltage); at most 1e-6 when verified |
| `controls_hold` | bool, nullable | on a network with regulators or switched capacitors: whether a solve with the controls on (`ControlMode=STATIC`) at the solved dispatch keeps the scenario's taps and steps; null without controls or without a verification. Not part of `verified`: the label is the optimum at the frozen state |
| `n_vmin_active`, `n_vmax_active` | int32, nullable | bounded voltages (those of the introduction above; a capped neutral at the cap counts in `n_vmax_active`) at their lower and upper bounds at the solution (within 1e-6 relative); null unless a label (`Solve_Succeeded` or `fixed_feasible`, and `verified`) |
| `n_rating_active` | int32, nullable | transformers with a coil or delta terminal at its rating (`networks.trafo_thermal_mode`), and lines and switches with a conductor at their declared ampacity, at the solution (within 1e-6 relative); null unless a label (`Solve_Succeeded` or `fixed_feasible`, and `verified`) |
| `opf_start` | string, nullable | `flat`, or `power_flow` when the flat start did not end `Solve_Succeeded` (nor `Maximum_WallTime_Exceeded`, never retried) and the row comes from a second solve started at the scenario's power-flow solution (`t_solve_s` then counts both, `iterations` the second); null without a solve (`fixed_feasible` included) |
| `source_c1_export`, `source_c2_export` | float64, nullable | the source's cost coefficients of export, `c2_export p² + c1_export p` with `p < 0` ([OPF labels](opf.md#the-problem)): `opf.costs.export_price_ratio` times `source_c1`, and 0. Null in a dataset before 2.3.0, where the reader takes `source_c1` and `source_c2`: one quadratic for import and export, as its labels had |
| `opf_state_id` | string, nullable | the network state (`states/states`) of the scenario's OPF: the scenario's `state_id` when it has one; else, for a class-C scenario that goes on to a solve (its controls did not settle), the state its controls reach with every PV, wind and DG unit at zero, loads, storage and source as drawn (the initial state where they do not settle either), stored in `states/` with the others; null otherwise (no draws, or nothing to move). Null in a dataset before 2.3.0, where the reader takes the scenario's `state_id`, the rule there |

### `opf/opf_der`

The dispatch of every PV unit, then of every wind unit, then of every storage unit, then of every dispatchable generator (the order of `scenarios/der`, without the network's own generators, PV systems and storage units, which the OPF holds at their `scenarios/der` rows), for the labels: the scenarios with `opf_status` `Solve_Succeeded` or `fixed_feasible` (every unit at 0, storage at its set-point without reactive power) and `verified` (datasets of earlier versions also hold the unverified dispatches here; the readers of this package leave them out). A storage unit's `p_w` is its set-point of `scenarios/der`: the OPF dispatches its reactive power only.

| Column | Type | Description |
|---|---|---|
| `scenario_id` | int64 | |
| `element_idx` | int32 | the PV unit, wind unit, storage unit or dispatchable generator |
| `p_w`, `q_var` | float32 | active and reactive power injected (W, var) |
| `q_max_var` | float32 | the largest \|q\| the unit could dispatch (var): `pv.reactive_fraction` of its rating, 0 when its available power is below `pv.reactive_threshold` of its rating (a wind unit: the same from `wind.reactive_fraction` and `wind.reactive_threshold`); a storage unit: `min(storage.reactive_fraction · S, sqrt(S² − p²))`, `S` its `s_rated_va`, 0 with `storage.reactive_control: false`; a dispatchable generator: `dg.reactive_fraction` of its circle's radius `a · s_rated_va` (`a` its availability), 0 when out of service |
| `c1`, `c2` | float64 | the unit's cost coefficients (per W, per W²); with `economic`, `c2` is the tie-break `opf.costs.p_tiebreak_pu / s_rated_va` (PV, wind, DG; storage 0) |

### `opf/opf_node_results`

Node voltages of the OPF solution, for the labels, as `opf/opf_der`: `opf_status` `Solve_Succeeded` or `fixed_feasible` (the power flow's voltages) and `verified`.

| Column | Type | Description |
|---|---|---|
| `scenario_id` | int64 | |
| `node_idx` | int32 | |
| `v_re`, `v_im` | float64 | node voltage to ground (V) |
