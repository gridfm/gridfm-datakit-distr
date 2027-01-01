# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/). The data contract is
[docs/manual/outputs.md](docs/manual/outputs.md); each dataset records its `schema_version`.

## [Unreleased]

## [3.0.0] - 2027-01-01

Major release on data schema 2.5.0 (additive over 2.4.0; valid 2.0.0 to 2.5.0 datasets remain
readable without regeneration).

### Added

- **Chronological trajectories (QSTS) and multi-period coupled AC OPF (schema 2.5.0):**
  - `scenarios.mode: qsts` with live `TIME`-mode OpenDSS trajectories and isolated frozen PF
    labelling, correlated AR(1) drivers (`source_voltage_pu`, `source_unbalance`, `cloudiness`,
    `wind`), stateful PV inverter trip/reconnection/ramp control, energy-conserving battery
    storage ledger, opt-in event-driven clock (`adaptive: true`), and persisted
    `trajectories/paths`, `trajectories/events` and `trajectories/storage` tables plus nullable
    temporal columns on `scenarios/scenario_meta`.
  - Coupled multi-period AC OPF windows (`scenarios.plans`, `plans/windows`, `plans/window_steps`,
    `plans/window_actions`, `plans/window_energy`, `plans/executions`), verified per period in
    OpenDSS (`opf.plan_verify.verify_stages`) and jointly outside the solver (`opf.plan.check_plan`),
    with optional closed-loop live replay.
  - Overlap-grouped temporal splits (`make_temporal_splits`, `splits --regime temporal` and
    `temporal_held_out_feeders`), leakage guards against unsplit QSTS pooling, and ML graph views
    `SequenceGraphDataset`, `WindowGraphDataset`, `PlannedWindowGraph` and `to_hetero_window`.
- **Distribution system state estimation (DSSE — snapshot and causal asynchronous temporal):**
  - Engine-free `gridfm_datakit_distr.measurements`: exact forward measurement operators, analytic
    Wirtinger Jacobians, deterministic meter placement, paired noise draws, outages, stress-test
    corruptions and causal asynchronous measurement streaming over QSTS trajectories
    (`TemporalMeasurementStreamer`).
  - Engine-free `gridfm_datakit_distr.state_estimation`: exact zero-injection cluster constraints
    and scale-aware `constraint_excess`, SVD local observability diagnostics, dense constrained AC
    WLS, sparse augmented-Lagrangian Gauss-Newton with Nielsen LM damping and geodesic
    acceleration, Huber robust estimation and calibrated bad-data detection, training-only service
    pseudo-measurement priors, and causal snapshot and rolling trajectory estimators.
  - Allow-list ML views (`StateEstimationDataset`, `TemporalStateEstimationDataset`, `dsse_pyg`),
    snapshot and temporal DSSE evaluation protocols (`evaluate_dsse`, `evaluate_temporal_dsse`,
    `evaluate_flat_baseline`, paired comparisons), and CLI commands `dsse-export` and
    `dsse-evaluate`, documented in `docs/manual/state_estimation.md`.
- **Expanded multi-continent network catalog (145 networks across 5 sources; 43 golden networks):**
  - Added IEEE 342-node meshed LV (`ieee_342_lvn`), EPRI Ckt5, Ckt7, Ckt24 and DPV feeder M1
    (`epri_circuits`, BSD-3-Clause), and NREL SMART-DS v1.0 regional slice (`smartds/aus_p2u`,
    `smartds/gso_rural`, `smartds/sfo_p4u`, CC-BY-3.0) via generic static HTTPS `files` source.
- **Dataset diversity, fidelity, QSTS temporal realism and network topology statistics:**
  - `gridfm_datakit_distr.stats` (`entropy`, `fidelity`, `diversity`, `temporal`, `topology`,
    `streaming`): mean normalized Shannon entropy over PF states, inputs, discrete control states
    and OPF dispatches/costs; OPF active-set diversity and class balance; spatial load correlation
    and operating-space PCA participation ratio; QSTS autocorrelation (ACF), ramp rates and event
    counts; histogram 1-Wasserstein distance and Jensen-Shannon divergence (`compare_datasets`);
    per-network topological/electrical summaries (galvanic zones, meshedness/cyclomatic number,
    Kron-reduced line $R/X$ percentiles); exposed on `gridfm_datakit_distr stats --diversity` and
    as additive `diversity` / `topology` maps in `stats/stats.json`.
- **Official evaluation protocols for QSTS rollouts and multi-period AC-OPF plans:**
  - `evaluation.qsts` (horizon-binned drift curves, violation duration and peak excursions,
    interval and storage energy errors, tolerance-matched discrete control event F1/timing,
    persistence baseline, paired comparison) and `evaluation.plans` (per-DER dispatch errors,
    engine-free joint checks via `opf.plan.check_plan`, energy trajectory errors, economic
    optimality gap, lazy OpenDSS stage verification via `evaluate_plan_opendss`, zero-action
    baseline, paired comparison), documented in `docs/manual/evaluation.md`.
- **Licence tiers, derived licensing and curated benchmark configs:**
  - Machine-readable `license_tier` (`permissive`, `non_commercial`, `unspecified`) and `spdx_ids`
    per catalog source (`license_tier_of`, `derived_license_summary`, `Catalog.ids_for_license_tier`),
    derived licence reporting in the dataset card (`io/card.py`) and Croissant 1.0 metadata
    (`io/croissant.py`), updated `README.md`, `THIRD_PARTY_NOTICES.md` and `docs/manual/networks.md`,
    and curated release benchmark configs (`scripts/config/benchmark_{pf_permissive,pf_research,opf_curated,qsts_plans}.yaml`).

### Fixed

- Readers, splits, factor graphs, statistics and positive-sequence exports verify that all
  required parts exist against completed units in the manifest (`io.integrity`). A missing
  metadata file in a partial copy now raises an error instead of silently reducing the sample, and
  `generate` reruns units with missing scenario, state or variant parts on resume.
- `stats` counts neutral overloads, and fills the `neutral_loading` histogram, on lines whose
  neutral conductor alone is rated, matching `evaluation.metrics`.
- Non-ASCII `Redirect` includes in UTF-8 OpenDSS masters are followed using the exact bytes
  OpenDSS opens, while preserving ASCII circuit fingerprints.

### Migration from 2.6.0 to 3.0.0

- `SCHEMA_VERSION` advances from `2.4.0` to `2.5.0` (additive only: nullable temporal columns on
  `scenarios/scenario_meta`, optional `trajectories/*` and `plans/*` tables). Valid 2.0.0 to 2.5.0
  datasets remain readable under 3.0.0 without regeneration.
- The three legacy constant columns (`variants/elements.enabled`, `catalog/networks.original_format`,
  `catalog/networks.converter`) are intentionally kept on schema 2.5.0 to preserve full 2.x reader
  compatibility.
- Datasets begun with 2.6.0 do not resume under 3.0.0 and do not merge across generator versions
  (the generator version and schema version are part of a dataset's identity).
- Reference golden files live under `integrationtests/golden/2.5.0/` (43 networks).

## [2.6.0] - 2026-12-21

Schema 2.4.0, unchanged. The reader reads 2.0.0 to 2.4.0 datasets.

### Added

- Shared pure-NumPy power-flow core in `gridfm_datakit_distr.model.powerflow` (`BranchTable`,
  `branch_currents`, `node_injections`, `zbus_fixed_point`) with uniform zero-voltage and
  finiteness guards, reused across closed-loop verification, positive-sequence export and the
  factor graph KCL residual.
- Shared Parquet row-grouping utilities (`gridfm_datakit_distr.io.parquet_utils`), indexed
  `DatasetReader` scenario and variant lookups, and `DatasetReader.labelled_ids()`.
- Unified CasADi-free OPF constraint core (`gridfm_datakit_distr.opf.constraints`) shared by
  OPF verification, labelling and evaluation, with per-state cached `ThermalRows` and read-only
  coil-model arrays.
- Canonical DER ordering `DER_ORDER = ("pv", "wind", "bess", "dg")` and structured containers
  (`UnitDispatch`, `UnitBounds`, `DERDispatch`, `DERControls`) in `model.units`.
- Modular decomposition of `opf/problem.py` (`opf.costs`, `opf.layout.NLPLayout`, `opf.matrices`,
  `opf.problem` with `SolveInputs`) and `views/factor_graph.py` (`views.factor_schema`,
  `views.factor_physics`, `views.factor_features`, `views.factor_dataset`, with `views.factor_graph`
  kept as a re-export facade).
- AST-based architectural import test (`tests/test_architecture_imports.py`) enforcing an acyclic
  package graph, layering boundaries and engine/CasADi isolation.

### Changed

- Decoupled `views` from `evaluation`: `evaluate_pf`, `evaluate_opf` and
  `denormalize_opf_dispatch` now live in `gridfm_datakit_distr.evaluation.factor_graph` (also
  exported from `gridfm_datakit_distr.evaluation`) instead of on `FactorGraphDataset` /
  `views.factor_graph`. [Factor graph](docs/manual/factor_graph.md).
- `OPFDispatch` is now keyword-only (`kw_only=True`) with fields ordered canonically as
  `(pv, wind, bess, dg)`, preventing positional swaps between `dg` and `wind`.
- Moved `OPFLabeller` to `gridfm_datakit_distr.solve.opf_labeller` (with `opf.labels` kept as a
  transparent compatibility alias), `Perturbation` to `gridfm_datakit_distr.model.perturbation`
  (with lossless JSON round-trips for explicitly drawn `0.0` and `1.0` values), and OPF status
  predicates to `gridfm_datakit_distr.io.opf_status`.
- Regrouped `OPFScenarioSpec`, `ScenarioOutcome` and `Perturbation` into cohesive nested
  sub-dataclasses with backward-compatible constructor shims and flat read properties.
- Scheduled multiprocess generation with variant affinity so compiled OpenDSS/OPF slots are
  reused across chunks of the same variant, and replaced `O(U²)` full-manifest rewrites with an
  append-only `.manifest_units.jsonl` journal and unique temporary filenames for atomic writes.

### Fixed

- OPF verification now checks active-power box bounds and PV/wind reactive bounds with the same
  denominators as `evaluation.opf.control_bound_excess`, and `evaluate_opf_scenario` /
  `evaluate_opf_dispatch` support `zero_tol_va` while `ErrorSummary` tracks non-finite values
  explicitly.
- Consistent `live_source()` filtering of ideal-ground source nodes across OPF, evaluation and
  the factor graph.
- Stabilized `DroopLoop` with a minimum damping floor (`MIN_OMEGA`), decoupled discrete tap and
  capacitor settling from continuous droop iterations, and preserved the global iteration cap
  across PV trip waves.
- Fixed resistive neutral grounding classification in `tied_to_ground()`, replaced exact float
  equality on OpenDSS text-parsed readbacks with tolerances, hardened `VariantRunner` ramp
  rollback and `MaxControlIter` handling, and added a zero-derivative guard on `sqrt(u2)` for ZIP
  loads in the OPF NLP.
- Fixed derated DG capability circles and PyG OPF metadata in the factor graph, state-dependent
  `v_limit_mask` caching, schema-2.x compatibility when `controls_hold` is absent, `merge` on
  partially consolidated states, `CustomNetwork` path normalization, `circuit_sha256` with
  `master_stop_before`, and bounded `PosSeqView` caching.

### Migration from 2.5.0 to 2.6.0

`SCHEMA_VERSION` stays 2.4.0. Valid 2.0.0 to 2.4.0 datasets remain readable under 2.6.0 without
regeneration. Datasets begun with 2.5.0 do not resume under 2.6.0 and do not merge across
different generator versions. Callers using `FactorGraphDataset.evaluate_pf` / `evaluate_opf` or
`views.factor_graph.denormalize_opf_dispatch` should import `evaluate_pf`, `evaluate_opf` and
`denormalize_opf_dispatch` from `gridfm_datakit_distr.evaluation`. Callers constructing
`OPFDispatch` positionally should switch to keyword arguments.

## [2.5.0] - 2026-12-21

Schema 2.4.0, unchanged. The reader reads 2.0.0 to 2.4.0 datasets.

### Added

- Network groups in the catalog. `Network.group` and `group` in `catalog.yaml` give the feeders
  of one CSIRO network one group and put `ieee_eulv` with `csiro_enwl/n01`. A network without a
  group is alone in one named by its id. [Networks](docs/manual/networks.md),
  [Evaluation](docs/manual/evaluation.md#network-groups).
- Grouped benchmark splits. `make_splits(..., grouped=True)` and `splits --grouped` keep network
  groups together in `held_out_feeders`, `held_out_source` and `wiring`. The last two warn and
  leave out networks outside the test set that share a group with one of them. Without `grouped`
  nothing moves. [Evaluation](docs/manual/evaluation.md#network-groups),
  [CLI](docs/manual/cli.md#splits).
- Refusal of an empty train or test part. `allow_empty=True` returns it, for the split of a part
  of a dataset before a merge. [Evaluation](docs/manual/evaluation.md#splits).

### Changed

- The IEEE 13 example asks 8 variants of 5 scenarios instead of 2 of 20. The total stays 40 and
  `held_out_variants` puts 30, 5 and 5 in train, val and test.
  [Getting started](docs/manual/getting_started.md).

### Fixed

- `generate` and `--dry-run` refuse a custom network's own two- or three-phase OpenDSS generator
  at `model=2` or `model=5` and a three-phase one at `model=7` with `balanced=yes`, since its
  power does not split equally over its branches.
  [Networks](docs/manual/networks.md#custom-networks).
- The reader refuses a scenario whose draws lack a unit's row or carry duplicated or unexpected
  unit indices, and one with missing, duplicate or invalid node rows in `scenarios/node_results`
  and in the `opf/opf_node_results` of a verified OPF label. Every enabled unit needs its draw
  row exactly once, and voltages once per node of a converged PF or verified OPF. Shuffled valid
  node indices remain readable. [Outputs](docs/manual/outputs.md).
- A dispatchable generator's `scenarios/der.s_rated_va` is `dg.inverter_kva_per_kw` times `P^max`,
  not `P^max` as documented. [Scenarios](docs/manual/scenarios.md).

### Migration from 2.4.0 to 2.5.0

`SCHEMA_VERSION` stays 2.4.0. A 2.4.0 dataset reads under 2.5.0. A dataset begun with
2.4.0 does not resume under 2.5.0, since the generator version is part of a dataset's identity.
Finish an interrupted run with the version that began it, or regenerate with
`settings.overwrite`. Datasets of different generator versions do not merge. A dataset of a
custom network with a generator this release refuses, and one whose rows the new reader checks
refuse, needs regeneration. Review the physical generator model first and regenerate the
affected data with a supported model. Valid older data needs no regeneration.

## [2.4.0] - 2026-12-19

Schema 2.4.0: the network's own OpenDSS `PVSystem` and `Storage` elements are units, as its own
generators are (migration note below), and PV output follows the sun's position at a drawn
latitude and day of the year. No column is added. Datasets begun with 2.3.0 do not resume
under 2.4.0: the generator version and the schema version differ.

### Added

- The network's own PV systems and storage units in the power flow, closed loop, views and
  factor graph. Each enabled one is a `scenarios/der` row after the own generators (own PV
  systems, then own storage units, each in name order), `der_type` `pvsystem` or `storage`, with
  the power OpenDSS gives it (`p_w`, `q_var`: a PV system's output after its efficiency curve,
  cut-in and `kVA` limit; a storage unit's charge, discharge or idling losses) and its `kVA` as
  `s_rated_va`. `variants/elements` gives their `n_phases` and `is_delta`, so their branches,
  `s_drawn` and the closed loop follow them in every connection a load can have. The factor
  graph gains the device kinds `pvsystem` and `storage`: 9 kinds, 24 `DEVICE_FEATURES` columns.
  [Networks](docs/manual/networks.md), [Outputs](docs/manual/outputs.md#scenariosder).
- `DssContext.enabled_ints`, `enabled_floats` and `enabled_outputs` (an enabled class's integer
  or real property, and its `kW + j kvar`); `extract.extract_electrical.unit_models` (each own
  generator's, PV system's and storage unit's OpenDSS `model` and `balanced`);
  `model.classes.UNIT_CLASSES`.
- The OPF covers a custom network's own generators, PV systems and storage units: each is a
  fixed constant-power injection at the power it delivers in the scenario's power flow (its
  `scenarios/der` row; in class C, at the state `settle_no_der` reaches), split equally over its
  branches, never a control, cost or `opf/opf_der` row, and its output stays untouched in
  OpenDSS. Its current enters the source's, so it moves `source_p_w` at `terminal` and `ideal`
  alike (checked against OpenDSS to 4e-11 with own units at the source bus). With only own units
  a scenario is `fixed_feasible` (class A) or `no_free_variable` (B, C). No column is added.
  [OPF labels](docs/manual/opf.md#scope).
- `OPFProblem(..., fixed_der=...)` (names of the own units held fixed; default every enabled one,
  `opf.support.own_units`) and `OPFProblem.solve(..., p_fixed_w=..., q_fixed_var=...)` (their
  output, W and var; default none). `generator_units` and `build_bounds` take the names to leave
  out of the controls (`fixed`).

### Changed

- PV output per kWp is the clear-sky irradiance on an equator-facing plane tilted 30°, over
  1000 W/m², at the variant's latitude (new `pv.latitude`, drawn per variant, uniform on 25–55° N
  by default), a day of the year drawn uniformly per scenario and the scenario's hour as solar
  time: textbook solar geometry (Duffie and Beckman), Meinel's beam with Kasten and Young's air
  mass, Liu and Jordan's diffuse and isotropic sky; the Kasten–Czeplak cloud factor and the
  availability are unchanged. It replaces the equinox shape `max(0, cos(π (h − 12) / 12))`
  (sunrise 6:00, sunset 18:00 every day). Summer evenings at high latitudes now have PV, winter
  noons less. Against PVGIS hourly irradiance 2005–2023 the share inside the model's range rises
  from 73 % to 89 % at Manchester and from 87 % to 92 % at Lisbon; overcast hours below a quarter
  of the clear sky and clean-air hours above it remain outside
  ([Scenarios](docs/manual/scenarios.md#clear-sky)). Every other draw of a seed is unchanged; PV
  `p_avail_w`, `p_w`, `q_var` and the states they move differ.
- `generate` and `generate --dry-run` refuse a PV system or storage unit of a `model` other than 1
  or with `balanced=yes`: its power then does not split equally over its branches, as the dataset
  stores it (measured on a three-phase wye: 8 % off with `balanced=yes`, 23 % with `model=2`;
  equal shares match OpenDSS to 4e-10 with `model=1 balanced=no`). Nothing in the circuit is
  changed: set them in its files. `InvControl`, `ExpControl`, `StorageController` and
  `GenDispatcher` stay refused.
- `setpoint_report` also checks PV systems and storage units, so one that delivers other than its
  set-point (outside `vminpu`..`vmaxpu`, or limited by `LimitCurrent=yes`) is `off_setpoint`.
- `solve.executor.check_units(network_id, model, ctx)` takes the compiled circuit (None checks the
  connections alone).
- `model.pairs.voltage_bound_pairs` also takes the phase-to-phase branches of PV systems and
  storage units, so the OPF bounds, `stats` and evaluation read the voltage a delta one sees.
- The OPF refuses a network only for an own generator at an OpenDSS `model` other than 1
  (`opf_not_supported`, naming it and its `model`): at `model=2` or `model=3` its output is no
  constant power. A generator at `model=1` ignores `balanced` (measured on an unbalanced
  four-wire bus: within 3.9e-10 of its set point either way). A PV system or storage unit is
  covered at the `model=1 balanced=no` that `generate` already requires.
- `opf.support.unsupported_reason(model, *, unit_models=None)` takes each own unit's OpenDSS
  `model` and `balanced` (`unit_models`) in place of `placed_generators`: without them it does not
  check the models.
- `VariantRunner.native_outputs()`, formerly the private `_natives`, gives the own units' output after the last
  solve, also after `settle_no_der`.

### Fixed

- More OPF labels on stiff sources and large networks. The source's current is now a variable
  of the OPF's NLP, tied to the voltages by the source's Thevenin rows in impedance form,
  `E - V_s - Z_s I_s = 0`, so neither the source admittance nor the network admittance at the
  source bus enters the objective's gradient, from which Ipopt scales the objective. Taken from
  the network's side of the source rows (2.3.0), it scaled the objective down (median factor
  about 2000 on IEEE 13, 4 on EDP urban) and Ipopt stalled at `Solved_To_Acceptable_Level`,
  which is no label, or stopped a barrier step short of its active bounds. Measured (variant 0,
  seed 42, default config with `opf: {}`): EDP industrial 1 -> 15 labels of 100 scenarios, EDP
  urban 6 -> 12 of 20; IEEE 13, CSIRO `n01_f1`, EDP rural and IEEE 8500 keep theirs. Where both
  label a scenario the objective is lower by at most 5.5e-6 relative, units at a bound reach it,
  and reactive dispatch and voltages can move where the objective is nearly flat (up to 7.7e-3
  pu on one EDP urban scenario). On a test feeder, 2.3.0's form with Ipopt's objective scaling
  cancelled gives the new label to 1.5e-10 W. No data-contract change.
  [OPF labels](docs/manual/opf.md).
- OPF labels at an ideal ground (a node tied to ground by a one-conductor element of at most
  1e-8 ohm, such as the 1e-10 ohm reactor that grounds a CSIRO feeder's source neutral) meet
  Kirchhoff's law on the stored `Y_state`. The OPF holds such a node at 0 V without a
  current-law row; its stored voltage stayed 0, so a `Solve_Succeeded` label missed the law
  there by the whole ground current (backward error 8e-6 to 1.6e-4 on `csiro_enwl/n01_f1`).
  The voltage is now set from the node's own row after the solve; it moves by the ground
  current times the element's impedance (at most about 1e-8 V), and nothing else changes.
  `fixed_feasible` labels, power-flow labels and networks without an ideal ground were not
  affected. To repair a dataset made before, set at each such node `n` of each `Solve_Succeeded`
  label `V_n := -(sum over j != n of Y_nj V_j + i_n) / Y_nn`, with `Y` the state's `Y_state`
  (plus `Y_s` at the source nodes), `V` from `opf/opf_node_results` and `i_n` the current the
  devices at `n` draw at the label's powers (`kcl_residual` of the factor graph gives the whole
  row: `V_n -= r_n / Y_nn`).
- The source's ideal voltages (`variants/source` `source_e_*`, and everything that reads them:
  the OPF, its evaluation, the factor graph) are the phasors OpenDSS itself builds, which turns
  degrees into radians by 57.29577951, not 180/π. The phase angles differed by up to 5e-10 rad
  (3.4e-10, 2.3e-10, 1.1e-10 rad at 0°); through a stiff source admittance that moved the
  source power of `evaluate_opf_dispatch` by about 0.02 W on a 400 V feeder.
- A voltage source of other than one or three phases fails to load (`inspect`, `validate`,
  `generate`), naming it. OpenDSS builds an `n`-phase Vsource at `BasekV / (2 sin(180°/n))` per
  conductor, `360°/n` apart: a two-phase one is a split-phase supply, its legs 180° apart. The
  model read its conductors as phases a and b of a three-phase system (and a fourth as a
  neutral), so its zone's voltage base was `2/√3` too high and every phase-to-phase limit took
  `√3` times the phase-to-neutral voltage instead of 2: per-unit voltages, `stats` violation
  counts, PV trip thresholds and OPF bounds were wrong (the OPF infeasible at default bounds). A
  split-phase service is modelled with a centre-tapped transformer from a one- or three-phase
  source. No catalog network is affected: every catalog source is three-phase.
  [Networks](docs/manual/networks.md#custom-networks).
- `opf_meta.objective` of a solved label whose source cost splits into import and export (an
  export price below the import price, or a source `c2`) is the objective function at the label,
  as documented, with the source's term the cost of `source_p_w`. It was Ipopt's objective,
  which also counted the interior point's leftover of the inactive import or export (about
  `(c1 - c1_export) · 1e-7` W).

### Migration from schema 2.3.0 to 2.4.0

`SCHEMA_VERSION` is 2.4.0. No column is added or removed. `variants/elements` fills `n_phases`
and `is_delta` for enabled PV systems and storage units too, and `scenarios/der` has rows of
`der_type` `pvsystem` and `storage`.

- `DatasetReader` reads 2.0.0 to 2.3.0 datasets as before: their PV systems and storage units are
  no units (no branches, no `s_drawn`, no factor-graph device), as those releases wrote them.
  Their output was not in the dataset, so a dataset of schema 2.3.0 or earlier of a network with
  its own PV systems or storage units has a closed loop that does not close: generate it again.
  None of the catalog networks has one. `voltage_bound_pairs` reads such a unit's phase-to-phase
  branches from its nodes.
- In a dataset of schema 2.4.0, an enabled PV system or storage unit without `n_phases` and
  `is_delta` is an error (`ValueError`), as a load or generator is from 2.2.0.
- `Element` accepts `n_phases` and `is_delta` for a PV system or storage unit of one terminal.
- A dataset begun with schema 2.3.0 does not resume. Only datasets of the same schema merge.
- The golden files are under `integrationtests/golden/2.4.0/`, equal to the 2.3.0 files but for
  `schema_version`.
- `scenarios/der.p_avail_w` of a PV unit is kWp times the clear-sky plane-of-array irradiance
  over 1000 W/m² at the variant's latitude and the scenario's day and hour, times the cloud factor
  and the availability (it was kWp times the equinox shape). The column, its type and unit are
  unchanged; `variants/variants.perturbation` gains `pv_latitude_deg` (degrees north) whenever
  the config has `pv`. The day of the year is not stored: it is drawn again from the scenario's
  seed. Readers need no change; models trained on 2.3.0 PV outputs see a different distribution.
- `variants/source.source_e_re`, `source_e_im` are OpenDSS's own phasors (see Fixed): the
  column, its type and unit are unchanged, the angles move by up to 5e-10 rad. A dataset of
  2.3.0 or earlier keeps its stored `E`, and evaluating it (`evaluate_opf_dispatch`, the factor
  graph) still sees the old source power, about 0.02 W off through a stiff source. To rebuild `E` of an older dataset, take the
  Vsource's `BasekV`, `AngleDeg` and `Phases` from its network and apply the formula of
  `source_e_*` in the data contract.

## [2.3.0] - 2026-12-16

Schema 2.3.0: 2.1.0 plus the phases and connection of loads and generators (2.2.0) and the
ratings of each transformer winding (2.3.0) in `variants/elements`, and the source's export price
and the OPF's network state in `opf/opf_meta` (2.3.0); `DatasetReader` reads 2.0.0 to 2.2.0
datasets (migration notes below). Datasets begun with 2.2.0 do not resume under 2.3.0: the
generator version, the schema version and the resolved config differ.

### Added

- Factor-graph view for machine learning, `views/factor_graph.py` (no schema change, nothing
  written to the dataset): `FactorGraphDataset` reads the scenarios of a task (`pf`, `opf`) and
  split (`make_splits`, `read_splits`) in batches, as conductor, power-delivery-element and
  device nodes with `Y_state`, Yprims, source and set-points in per unit (`V_b = kv_base_ln · 1e3`,
  `S_b` the network's power base) and their edges. The arrays of each
  `(variant_id, state_id)` are shared and cached. It gives the PF voltages and OPF targets as
  labels, a NumPy Kirchhoff residual (`kcl_residual`), and inverse maps, exact to round-off, into
  `evaluate_pf_scenario` (`denormalize_v`) and `evaluate_opf_scenario`
  (`denormalize_opf_dispatch`). `views/bus_graph.py` projects a network of phases a, b, c and
  n onto 4 x 4 bus blocks. `views/torch_graph.py` converts to PyTorch Geometric `HeteroData`,
  importing PyTorch only when a conversion runs: neither PyTorch nor PyG is a dependency.
  `TorchFactorGraphDataset.__getitems__` reads a loader batch with one `load`. Device kinds
  (`pv`, `wind`, `bess`, `dg`) come from `variants/variants.perturbation`, so a generator of the
  network's own files is `generator` whatever its name.
  `DatasetReader.model_at(variant_id, state_id)` gives the model at a network state by ids.
  Manual page `docs/manual/factor_graph.md`.
- `gridfm_datakit_distr evaluate DATASET PREDICTIONS [--task pf|opf] [--splits FILE] [--split NAME] [--out FILE] [--json]`
  and `evaluation.evaluate_predictions` / `EvaluationResult`: engine-free evaluation of Parquet
  prediction files (matching `scenarios/node_results` for PF or `opf/opf_der` for OPF) against a
  dataset's labels ([Command-line reference](docs/manual/cli.md#evaluate),
  [Evaluation](docs/manual/evaluation.md)).
- `gridfm_datakit_distr merge DATASETS... --out DIR [--overwrite]` and `io.merge.merge`: merges
  two or more complete datasets of compatible configuration (other networks, more variants or more
  scenarios per variant) into a new dataset without touching the inputs, remapping `network_idx`
  and `scenario_id` network bits, consolidating states, and writing fresh `catalog/networks`,
  `manifest.json` and `README.md` ([Command-line reference](docs/manual/cli.md#merge)).
- `gridfm_datakit_distr croissant DATASET [--rai FILE] [--validate]` and `croissant(root, rai=...)`
  / `write_croissant(root, rai=...)`: publisher overrides for Croissant RAI 1.0 fields (`rai:*`,
  YAML or JSON, validated by `io.croissant.check_rai`). `rai:dataCollection` and
  `rai:dataLimitations` are now generated dynamically from the dataset's resolved config and
  networks ([Command-line reference](docs/manual/cli.md#croissant)).
- Python 3.13 support (`requires-python = ">=3.11,<3.14"`, tested in CI alongside 3.11 and 3.12).
- PyPI & GitHub Release workflow (`.github/workflows/release.yml`): builds and smoke-tests wheel
  and sdist, verifies `CHANGELOG.md` and tracked sdist contents, checks metadata with `twine`, and
  publishes via OIDC Trusted Publishing on `v*` tags (with optional TestPyPI dry-run dispatch).
- `controls_hold` beyond `opf_meta`: `FactorGraphDataset(..., require_controls_hold=True)` and
  `make_splits(..., task="opf", require_controls_hold=True)` leave out the OPF labels whose
  regulators or switched capacitors would move at the label's dispatch (`controls_hold` False;
  null, without controls, stays); `OPFTargets.controls_hold`, `OPFScenarioSpec.controls_hold`,
  `OPFScenarioEvaluation.controls_hold` and `OPFMetrics.controls_hold_true`/`controls_hold_false`
  carry it; `stats` prints `controls_hold true/total` per network with controls.
- Rated-element coverage: `io.card.rated_elements` counts each network's lines and switches with a
  declared ampacity and transformers with a rating (as the OPF and the statistics bound them)
  against all of them; `stats` prints them per network and writes `rated_elements` in
  `stats/stats.json`; the dataset card's table of networks shows them, and its known limitations
  (and Croissant's `rai:dataLimitations`) say how many are unrated. OpenDSS's default 400 A is
  still never taken as a declared ampacity.
- `networks.voltage_limits.v_nev_max_v` (null by default; volts, or the presets `iec_touch_dry`
  50 V, `iec_touch_wet` 25 V, `ieee1695_stray` 10 V): an upper bound on the voltage to ground of
  every explicit neutral node but ideal grounds and `ground_by_convention` nodes, in the OPF, its
  verification and class, `evaluate_opf_scenario` (`OPFScenarioSpec.v_nev_max_v`) and the factor
  graph's `bounded_pair` edges ([OPF labels](docs/manual/opf.md#the-problem)).
- OPF objective settings (no schema change; [OPF labels](docs/manual/opf.md#the-problem)):
  `opf.costs.p_tiebreak_pu` (1e-4) and `q_tiebreak_pu` (1e-5) of the `economic` preset, a
  strictly convex tie-break `c2 = p_tiebreak_pu / S` on the active power of each PV unit, wind
  unit and dispatchable generator (stored in `opf_der.c2`) and `cq = q_tiebreak_pu / S` on the
  reactive power of every control, `S` its `scenarios/der.s_rated_va`, so that units on one node
  split their sum uniquely; `opf.zip_objective` (`import_cost`, the default, or `loss_aware`,
  minus the source's `c1` times the ZIP loads' deviation from their set-points, so that shedding
  load by lowering the voltages gains nothing); `opf.source_power_at` (`terminal`, the default,
  or `ideal`). The NLP, `fixed_feasible` rows, `OPFScenarioSpec.objective`, `evaluate_opf_*` and
  the factor graph's `opf_objective(g, v_pu, p_pu, q_pu)` (`OPFTargets.cq_pu`, `zip_objective`,
  `source_power_at`) share the objective; `cq` is not stored but follows from the manifest's
  config and `s_rated_va`.
- Storage reactive power in the OPF: `storage.reactive_control` (true), `inverter_kva_per_kw`
  (1.1) and `reactive_fraction` (0.44, a value spec drawn per unit from its own stream). The OPF
  keeps a storage unit's active power at its set-point and dispatches
  `|q| ≤ min(reactive_fraction · S, sqrt(S² − p²))`, `S = inverter_kva_per_kw · kW`, at no cost;
  its rows join `opf/opf_der`. Curtailment stays PV and wind only.
- Dispatchable generators' capability circle: `dg.inverter_kva_per_kw` (1.1) and
  `reactive_fraction` (0.44, drawn per unit from its own stream). The OPF dispatches
  `0 ≤ p ≤ a · P^max`, `|q| ≤ reactive_fraction · S` and `p² + q² ≤ S²`,
  `S = a · inverter_kva_per_kw · P^max`, so a generator can absorb reactive power; the
  verification, `inverter_excess` and `control_bound_excess` check the circle and `|q| ≤ q_max`.
- Export price of the source: `opf.costs.export_price_ratio` (1.0; in 0 to 1, both presets) prices
  the source's export at that fraction of its import price, a convex two-piece cost
  `c2 p² + c1 p` for import and `c2_export p² + c1_export p` for export (`c1_export = ratio · c1`,
  `c2_export = 0`), so that the source's `c2` no longer penalises export. Below 1, or with a `c2`,
  the NLP splits the source's power into import and export (`OPFProblem(export_split=True)`,
  `Costs.source_c1_export`, `source_c2_export`; `Costs` refuses a source `c2 < 0`, whose two-piece
  cost would not be convex); at 1 with `c2 = 0` it is the NLP of before. The
  NLP, `fixed_feasible` rows, `OPFScenarioSpec.objective`, `evaluate_opf_*` and the factor graph's
  `opf_objective` (`OPFTargets.source_c1_export_pu`, `source_c2_export_pu`) share the cost
  (`opf.support.source_cost`); stored in `opf_meta.source_c1_export`, `source_c2_export`
  ([OPF labels](docs/manual/opf.md#export-price)).
- Transformer ratings per winding: `variants/elements.winding_rating_va` (each winding's `kVA`)
  and `winding_rating_a` (its rated coil current), and `networks.trafo_thermal_mode` (`current`,
  the default; `power`; `both`): every coil of every winding within its rated current and each
  terminal of a delta winding within √3 times it, or every coil within its winding's share of the
  rating, in the OPF, its verification, `opf_class`, `n_rating_active`, the statistics,
  `evaluate_pf_scenario` / `evaluate_opf_scenario` (`trafo_thermal_mode`) and the factor graph.
  The coil currents, a delta's circulating zero sequence included, are those of OpenDSS's own
  transformer model, fitted to the Yprim (`opf.support.thermal_rows`, `ThermalRows`,
  `transformer_loading(element, v, mode)`; [OPF labels](docs/manual/opf.md#transformer-ratings)).
- OPF labels of class C: a scenario whose power flow ended `off_setpoint` or `not_converged` is
  solved from a flat start at its own network state, or at the state its controls reach with every
  PV, wind and DG unit at zero (`VariantRunner.settle_no_der`), stored in `states/`; verified as
  any other. `opf_meta.opf_state_id` records the state. `FactorGraphDataset(task="opf")`,
  `evaluate_opf_scenario`, `evaluate_predictions(task="opf")` and `make_splits(task="opf")` read
  the OPF at that state (`DatasetReader.scenarios(ids, opf_state=True)`); a class-C graph has
  `v_pf_pu = None` (`TorchFactorGraphDataset`: `y` NaN, `has_pf_label` false)
  ([OPF labels](docs/manual/opf.md#class-c)).

### Changed

- OPF labels are the verified ones (no schema change): `opf/opf_der` and `opf/opf_node_results`
  hold rows only for `Solve_Succeeded` or `fixed_feasible` scenarios whose dispatch passed the
  OpenDSS verification (`opf_meta.verified`); an unverified solve keeps its `opf_meta` row and
  diagnostics with null `curtailment_w` and `n_*_active`. `opf.support.is_opf_label` and
  `opf_label_mask` are the one test of a label, used by `make_splits`, `evaluate_predictions`,
  `OPFScenarioSpec.from_dataset`, `FactorGraphDataset`, `DatasetReader.opf_scenarios` and
  `stats` (curtailment and active constraints of the labels alone), so a dataset of an earlier
  version that stored unverified dispatches reads the same way.
- `opf_meta.curtailment_w` is `Σ (min(p_avail, s_rated) − p_opf)` over the PV and wind units: the
  power an inverter rated below its panels clips is not curtailment. With trips and voltage
  controls barred with the OPF, this equals the previous `Σ (p_pf − p_opf)` on every label of
  classes A and B; it is now null on a row that is no label instead of the curtailment of a failed
  Ipopt iterate.
- Dataset card `Known limitations` (`io/card.py`, `known_limitations`) is derived dynamically from
  the resolved config and networks (covering snapshots, loadshapes, PV clear-sky, inverter
  controls/trips, wind, storage, OPF and local custom networks) and shared with Croissant's
  `rai:dataLimitations`.
- Custom local OpenDSS networks (`networks.custom`): `source_sha256` (`networks.catalog.circuit_sha256`)
  now fingerprints the master together with its `Redirect` and `Compile` include tree (single-file
  circuits keep their plain SHA-256), and `master_stop_before` cuts local masters in a temporary
  directory using `Set DataPath` instead of writing `.prefix.dss` into the user's folder
  ([Networks](docs/manual/networks.md#custom-networks)).
- OPF voltage bounds (no schema change; `model.pairs.voltage_bound_pairs`): a bus without neutral
  in any zone without a ground reference, also one that line capacitance alone ties to ground
  (IEEE 37 behind its delta-delta substation), is bounded phase to phase instead of to ground, at
  the same per-unit limits of its nominal phase-to-phase voltage; and every delta or split-phase
  load or generator adds its phase-to-phase branches, on grounded buses too. The OPF, its
  verification, `opf_class`, `n_vmin_active`/`n_vmax_active`, `evaluate_opf_scenario`, the PF
  `voltage` violation of `evaluate_pf_scenario`, the `stats` violation counts and the factor
  graph's `bounded_pair` edges and `v_limit_mask` use these pairs; the voltage errors and
  percentiles keep the phase-to-neutral pairs. On IEEE 37 (300 scenarios per limit set), class A
  rises from 146 to 191 at the default limits and from 71 to 144 at ANSI A, and the labelled
  scenarios from 273 to 292 and from 163 to 237, all verified
  ([OPF labels](docs/manual/opf.md#scope)). Datasets regenerated with an OPF section can differ
  in `opf_class`, statuses and labels on networks with such zones or units. Labels made under
  the former bounds are evaluated against the new pairs: of those IEEE 37 labels, 62 of 273 at
  the default limits and 89 of 163 at ANSI A are infeasible, phase-to-phase overvoltages of up to
  0.021 pu at their delta loads; regenerate such datasets. The changed config dump (a
  `v_nev_max_v` key) changes `config_hash`, so a dataset of an earlier generator neither resumes
  nor merges with a new one.
- OPF labels (no schema change; [OPF labels](docs/manual/opf.md#the-problem)): with the
  defaults above, a dataset regenerated with an OPF section has other labels than generator
  2.2.0's for the same seed. The power flow and every draw it makes are unchanged: the new draws
  use their own streams. On 32 scenarios each (seed 11, storage and dispatchable generators),
  against the generator before these changes, `Solve_Succeeded` went from 6 to 32 on EDP
  industrial (the others had ended at `Solved_To_Acceptable_Level`, no label) and from 28 to 31
  on CSIRO ENWL `n05_f8`, and stayed at 10 on IEEE 13 (median Ipopt iterations 214.5 to 204.5,
  total 4758 to 2293) and at 32 on IEEE 123.
  - The source's power `opf_meta.source_p_w`, the `p` of its cost, is read at its terminal,
    `Re(V_sᴴ I_s)`, by default; it was read behind the source impedance (`ideal`), larger by
    that impedance's loss `Re(I_sᴴ Z_s I_s)`, which the OPF minimised as if it were the
    network's. In the NLP, `I_s` now comes from the network's side of the source nodes'
    current-law rows, the current of a closed switch at a source node included, equal at a
    solution to `Y_s (E − V_s)` but without the stiff `Y_s` in the objective's curvature: on IEEE 13 the median Ipopt iterations halve against `Y_s (E − V_s)`
    (479 to 228.5 at the terminal, 418 to 220 ideal).
  - `scenarios/der.s_rated_va` of a storage unit is `storage.inverter_kva_per_kw` times its
    power rating, of a dispatchable generator `dg.inverter_kva_per_kw` times `P^max`: both were
    the unit's kW. A generator's `opf_der.q_max_var` is its reactive limit; it was `a · P^max`,
    the bound of `0 ≤ q`.
  - A unit rated 0 VA is bounded to exactly 0 output; the NLP left a round-off of its power base
    there.
  - With `economic` costs, every PV, wind and generator row of `opf_der` has the tie-break
    `c2 > 0`, and `opf_meta.objective` includes `Σ cq q²`.
- Reading earlier datasets: `ObjectiveSettings.from_config` reads a manifest without the new keys
  as `q_tiebreak_pu` 0, `import_cost` and `ideal`, the objective its labels were made with, so
  `OPFScenarioSpec.from_dataset` and the factor graph reproduce their objectives.
  `OPFScenarioSpec.from_dataset` raises `ValueError` for a dataset with dispatchable generators
  made without `dg.inverter_kva_per_kw` (its generators' labels have no circle to evaluate):
  generate it again. The new config keys change `config_hash`, so a dataset of an earlier
  generator neither resumes nor merges with a new one.
- `evaluation`: `OPFDispatch` gains `bess_p_w`, `bess_q_var` (empty by default), and
  `OPFScenarioSpec` gains the storage units (`bess_names`, `bess_p_w`, `bess_s_rated_va`,
  `bess_q_max_var`), the generators' circle and reactive limit (`dg_s_rated_va`,
  `dg_q_max_var`), `der_cq`, `zip_objective` with the loads' set-points, and `source_power_at`;
  `der_c1`, `der_c2` and `OPFScenarioSpec.names` list PV, wind, storage, then DG.
  `OPFScenarioSpec.objective` takes the reactive dispatch and the ZIP deviation. The factor
  graph's OPF controls and `opf_objective` include storage and need `q_pu`.
  `model.source.source_active_power` takes `at` (`terminal` by default).
- `opf_meta.opf_status` `no_pf_label` is now only a scenario whose power flow raised or failed
  before its draws; `no_free_variable` covers class C as class B.
- The transformer loading of the OPF, its class, the statistics and the PF evaluation
  (`opf.support.transformer_loading`, which replaces `coils`) checks every winding against its
  own rating. In `power` mode, the mode of a dataset made before `trafo_thermal_mode`, a
  Dyn transformer's delta coils, with the zero sequence that circulates in them, and every
  winding of a three-winding or split-phase transformer are now held as well; such a dataset's
  classes and statistics can differ from the ones it was made with.

### Fixed

- Two-phase delta loads and generators (OpenDSS `phases=2 conn=delta`, three conductors) are
  open deltas, as OpenDSS connects them: two branches between consecutive conductors, A–B and
  B–C on `bus.1.2.3`. Earlier schemas stored the conductors without the phase count, and the
  reader replayed a closed delta (a third branch C–A) or, with the third conductor on a neutral
  or ground, a wye. The closed loop, the factor graph and the OPF labels of such a unit now
  follow OpenDSS (schema 2.2.0, migration note below). The PV, wind, storage and dispatchable
  units placed on such a customer inherit its connection.
- A delta with a neutral or ground among its conductors (closing it, or between its phases) and
  a two-phase wye whose star point is a phase conductor replay, get OPF labels and have a factor
  graph.
- The factor graph loads a dataset without DER units.
- A custom network's own OpenDSS generators (every enabled `Generator` the variant did not place)
  have rows in `scenarios/der`, `der_type` `generator`, after the variant's units: OpenDSS's `kW`
  and `kvar` after the scenario's solve, `p_avail_w` equal to `p_w`, `s_rated_va` their OpenDSS
  `kVA`. The closed loop, the factor graph's KCL check and the positive-sequence view's DER columns
  now include their output; before, it was left out (2.3e-3 pu on a two-bus circuit with 3 kW).
  They are still not dispatched, and such a network still has no OPF labels.
- `generate` and `generate --dry-run` stop, naming the network, the element and its connection,
  at an enabled load or generator whose branches the dataset cannot store (a wye phase on a
  neutral or ground, a branch between two of them or from a node to itself), before writing a
  dataset the reader refuses or replacing one with `--overwrite`.
- A new dataset's `manifest.json` is written once its networks load and pass their checks. A run
  stopped there leaves nothing behind, so a corrected config runs in the same place without
  `--overwrite`; before, the stale manifest made it refuse.
- OPF: closed switches are written in impedance form (`opf/problem.py`): a current per conductor
  and the row `V_a - V_b - Z_e I_e = 0`, their shunt part staying in `Y_state`, as
  PowerModelsDistribution's IVR formulation writes a branch. A switch is chosen by its class
  (OpenDSS `Switch=yes`, closed, neither end at ground), not by a per-unit threshold. In a
  current-law row its near-zero impedance (5.8e7 per unit on IEEE 123) left a rounding floor of
  about 1e-8 and residuals the solver's row scaling does not see. On IEEE 123 (default config,
  variant 0, scenarios 0-399) 5 of 188 class-A labels needed the second start from the power flow
  and 30 took more than 100 iterations (up to 2 980); now all 188 solve from the flat start in at
  most 36. The 193 NLPs without a free variable, labelled from their power flow, solve in at most
  22 iterations, where 14 ended unsolved, and the labels' largest voltage gap to OpenDSS drops from
  1.4e-8 to 5.1e-10 pu. On IEEE 13 (1e7 S switch) the 139 class-A labels take a median of 22
  iterations instead of 98 (67 took more than 100, up to 1 830), none needs the power-flow start
  (3 did), all 130 NLPs without a free variable solve (12 did not), and the largest voltage gap
  drops from 9.2e-7 to 6.2e-9 pu. Labels of networks with switches (IEEE 13, 123, 8500, EDP) can
  change within the solver's accuracy, and borderline scenarios can change status
  ([OPF](docs/manual/opf.md)).

### Migration from schema 2.1.0 to 2.2.0

`SCHEMA_VERSION` is 2.2.0, an additive change: `variants/elements` gains the nullable columns
`n_phases` (int8) and `is_delta` (bool), a load's or generator's OpenDSS `Phases` and `Conn`, null
for every other element. A unit's branches follow from them and its terminal's nodes `x_0 …`
in OpenDSS's `NodeOrder`: wye `(x_k, x_n)`, delta `(x_k, x_(k+1) mod c)` for `k < n_phases`, `c`
the number of conductors, a delta's branch from a neutral or ground turned round to end on it
([Outputs](docs/manual/outputs.md#scenariosloads)). Every other table is unchanged.

- `DatasetReader` reads 2.0.0 and 2.1.0 datasets as before. The missing columns read as null, and
  a unit's branches follow its nodes (`io.model_parquet.with_earlier_columns`;
  `with_zip_columns` stays, for the ZIP columns alone). The `ieee13_small` datasets written by
  releases 2.1.0 (schema 2.0.0) and 2.2.0 (schema 2.1.0, ZIP loads) read with the same branches
  and the same closed-loop residual as with their own release.
- That node-based reading differs from OpenDSS for a two-phase delta (read as a closed delta, or
  as a wye when its third conductor is a neutral or ground), a two-phase wye whose star point is
  a phase conductor (a closed delta), a three-phase delta whose last conductor is a neutral or
  ground (a wye of two branches) and a delta with a neutral or ground before its last conductor
  (not read). A dataset of schema 2.0.0 or 2.1.0 with such a load or generator, or a unit placed
  on such a customer, has a closed loop, factor graph and OPF labels that disagree with OpenDSS:
  generate it again. None of the 137 catalog networks has one. IEEE 8500's 1177 two-phase wye
  loads have their star point on ground or a neutral and read the same either way.
- In a dataset of schema 2.2.0, an enabled load or generator without `n_phases` and `is_delta`,
  or whose `n_conductors` contradicts them or its terminal rows, is an error (`ValueError`, in
  `io.reader.VariantTables.model` and `io.model_parquet.from_tables`, used by the reader,
  `export-posseq` and `stats`) instead of being read from its nodes.
- `model.electrical.Element` gains `n_phases` and `is_delta`, keyword fields that default to
  None, so existing constructors are unchanged. With them `model.pairs.unit_branches` follows
  OpenDSS, without them the nodes as before. `extract.extract_electrical.unit_data` also returns
  each load's and generator's phases and connection; `load_zips` stays, its ZIP part.
- The factor graph keeps its connection codes and feature widths. A delta is `delta`, open or
  closed, whatever closes it. A two-phase wye whose star point is a phase conductor is `p2p` with
  `n_branches = 2`.
- A dataset begun with schema 2.1.0 does not resume (another schema version). Only datasets of the
  same schema and versions merge. A merge of 2.1.0 datasets keeps their tables and schema
  version, and reads with the same branches as before.
- The C7 golden files are under `integrationtests/golden/2.2.0/`, equal to the 2.1.0 files but for
  `schema_version`.
- `scenarios/der` keeps its columns; its rows include a custom network's own generators, with
  `der_type` `generator`. Datasets of schema 2.0.0 and 2.1.0 have no such rows, and the reader does
  not supply them: one with an own generator in service at non-zero power has a closed loop and a
  factor graph that leave out its output. Generate such a dataset again; a dataset without own
  generators, every catalog network's included, is unchanged.
- The development builds after release 2.2.0 carry the version 2.3.0.devN. A dataset of schema
  2.2.0 written by an earlier build has the generator version 2.2.0 and lacks those rows: it is
  not resumed (another version), and `--overwrite` generates it again.

### Migration from schema 2.2.0 to 2.3.0

`SCHEMA_VERSION` is 2.3.0, an additive change: `variants/elements` gains the nullable list columns
`winding_rating_va` and `winding_rating_a` (float32; a transformer's ratings per winding, null for
every other element), and `opf/opf_meta` the nullable columns `source_c1_export`,
`source_c2_export` (float64) and `opf_state_id` (string). Every other table is unchanged.

- `DatasetReader` reads 2.0.0, 2.1.0 and 2.2.0 datasets. The missing columns read as null and
  fall back to their earlier meaning: each winding of a rated transformer at `rating_va`, with the
  rated coil current that gives at its nominal coil voltage (none for a three-phase transformer
  whose Yprim is a state's, tap-dependent: `power` mode alone); the source's export at
  `source_c1`, `source_c2` (`OPFData.source_c1_export`, `source_c2_export`); each OPF at its
  scenario's `state_id` (`OPFData.opf_state_id`). A manifest without
  `networks.trafo_thermal_mode` reads as `power` (`opf.support.thermal_mode_of`).
- `OPFProblem` takes `trafo_thermal_mode` (`current` by default; `power` is the earlier bound,
  extended to every winding) and `export_split`; `build_bounds` takes `trafo_thermal_mode`;
  `OPFScenarioSpec` gains `source_c1_export`, `source_c2_export` and `trafo_thermal_mode`;
  `FactorGraph.v_pf_pu` is `FloatArray | None`. `Element` gains `winding_rating_va` and
  `winding_rating_a`, keyword fields that default to None.
- A dataset begun with schema 2.2.0 does not resume. Only datasets of the same schema merge; a
  merge of 2.2.0 datasets keeps their tables and schema version.
- The golden files are under `integrationtests/golden/2.3.0/`, equal to the 2.2.0 files but for
  `schema_version`.

## [2.2.0] - 2026-12-11

Schema 2.1.0: 2.0.0 plus nullable ZIP columns in `variants/elements` (migration note below). With
every new key at its default the tables are those of release 2.1.0 but for `schema_version` and
those columns, all null; the resolved config gains `networks.custom`, `variants.topology`,
`pv.volt_watt`, `wind` and `loads.zip`, so its hash changes and a dataset begun with 2.1.0 does
not resume.

### Added

- Voltage-dependent (ZIP) loads, `loads.zip` (null by default: constant power, as before; `{}`
  for the defaults), with either load provider. Each customer becomes an OpenDSS `model=8` load
  whose branches draw `(P0/n)(z_p r² + i_p r + p_p) + j(Q0/n)(z_q r² + i_q r + p_q)`,
  `r = |V_branch| / V_0`, `V_0` OpenDSS's rated voltage (`kV`·1000/√3 for a wye of two or three
  phases, else `kV`·1000). `z_p`, `i_p`, `z_q`, `i_q` are drawn per customer and variant from the
  streams `load_zip_p`, `load_zip_q` (default uniform on [0, 0.5) each, a coverage range, not a
  fitted load class), `p = 1 - z - i`; the config refuses specs whose largest draws exceed 1.
  The weights are recorded as `load_zip` in `variants/variants.perturbation` (only with
  `loads.zip`) and read back from the engine exactly. The set-point check compares each ZIP
  load's power with its ZIP power at its voltages, so a load outside [`load_vminpu`,
  `load_vmaxpu`], where OpenDSS makes it a constant impedance, is `off_setpoint`. The closed loop,
  the Kron view, the positive-sequence view (`export-posseq`), the OPF (one ZIP row per branch,
  its setpoint share a parameter: without ZIP loads the NLP is unchanged) and
  `evaluate_opf_scenario` model the loads the same way
  ([Variants](docs/manual/variants.md#zip-loads), [OPF labels](docs/manual/opf.md)). Measured
  with the default draws on CSIRO n02_f5, IEEE 13, 34, 37 and 8500 (1177 ZIP loads): closed loop
  within 3.5e-8 to 6.8e-8 pu of OpenDSS. On IEEE 8500 the set-point check takes 48 ms (1 ms at
  constant power); the mean `t_solve_s` of 5 scenarios rose from 0.44 s to 0.46 s.
- Inverter volt-var and volt-watt (IEEE 1547-2018): `pv.reactive.mode: volt_var` (Category B
  breakpoints, `q` clipped to the rating circle: active power priority) and `pv.volt_watt` (null
  by default, `{}` for `v1_pu` 1.06, `v2_pu` 1.10, `p_min_pu` 0). The runner settles the units on
  their curves with a damped fixed point (tolerance 1e-6 of each rating, at most 500 steps, else
  `not_converged` with the reason in `pf_message`) before any `pv.trip` decision;
  `validate.closed_loop.droop_check` checks the stored setpoints against their curves and solves
  the controls again without the engine. Neither combines with `opf`
  ([Scenarios](docs/manual/scenarios.md#volt-var-and-volt-watt)).
- Wind units, `wind` (null by default): small turbines behind an inverter
  (`Generator.wind_<load>`) placed and sized per variant as PV, output per scenario
  `p_avail = kW · cf · a` from one capacity factor for the network and a per-unit availability;
  PV's inverter limits in the power flow and as OPF controls (`curtailment_w` covers PV and wind;
  the sampled cost preset draws `wind_c1`, `wind_c2` last). `scenarios/der` rows have `der_type`
  `wind`; DER order is PV, wind, storage, DG everywhere; `OPFDispatch` and `OPFScenarioSpec` gain
  wind fields with empty defaults ([Variants](docs/manual/variants.md#wind-turbines),
  [Scenarios](docs/manual/scenarios.md#wind-output)).
- Custom networks, `networks.custom`: local OpenDSS masters with a catalog network's recipe,
  selected by `networks.include` like catalog ids, never fetched. Their `catalog/networks` row has
  source `local` and the master's SHA-256; a resumed run refuses a changed master. The default
  licence `custom` is kept as given in the Croissant metadata, not turned into an spdx.org URL
  ([Networks](docs/manual/networks.md#custom-networks)).
- Topology perturbations, `variants.topology` (null by default: no draw, no edit): tie-switch
  swaps and N-1 outages of lines and switches on loops, each drawn uniformly among the edits that
  keep every energised node energised, recorded as `topology` (`closed`, `opened`) in
  `variants/variants.perturbation` and checked on read-back
  ([Variants](docs/manual/variants.md#topology)).

### Changed

- `inspect` and `validate` accept a `.dss` path and `<catalog_id>@<representation>`
  ([Command-line reference](docs/manual/cli.md)).
- `load_network` normalises the loads before the variant's edit script, no longer after, so that
  the script's ZIP edits stand; the script touched no load model before, and default datasets
  are unchanged.
- The configuration reference writes a nested section that every variant of a choice shares
  (`loads.zip`) once, after the variants.

### Migration from schema 2.0.0 to 2.1.0

`SCHEMA_VERSION` is 2.1.0, an additive change: `variants/elements` gains the nullable float64
columns `load_v_rated_v` (a ZIP load's `V_0`, V) and `zip_zp`, `zip_ip`, `zip_pp`, `zip_zq`,
`zip_iq`, `zip_pq` (its weights), null for every other element and every constant-power load.
Float64, unlike the ratings: they are the exact values OpenDSS used, one row per element and
variant. Every other table is unchanged; `scenarios/loads` keeps the setpoint at the rated
voltage, `P0`, `Q0` for a ZIP load.

- `DatasetReader` reads 2.0.0 datasets: the missing columns read as null (constant power;
  `io.model_parquet.with_zip_columns`), and such a dataset passes the closed loop as before.
  A consumer that checks `variants/elements` against `io.schema.ELEMENTS` exactly must accept
  the seven columns.
- The power a ZIP load draws depends on its voltages: `ScenarioData.s_drawn` holds it at the rated
  voltage, `VariantData.zip` (element index -> `model.electrical.ZIP`) the weights and `V_0`, and
  `model.electrical.zip_power` / `model.pairs.unit_power` the power at given voltages.
  `Element` gains `zip`; `OPFProblem.parameters` takes the ZIP branches' setpoint shares
  (`zip_pu`, empty without ZIP loads).
- The C7 golden files are under `integrationtests/golden/2.1.0/`, equal to the 2.0.0 files but for
  `schema_version`.

## [2.1.0] - 2026-12-11

Schema 2.0.0 (unchanged). Datasets begun with 2.0.0 do not resume under 2.1.0 because the
generator version and the resolved config (two new variants keys) differ.

### Added

- OPF on zones tied to ground only by line capacitance (`ieee37`, behind its delta-delta
  substation): the OPF covers every catalog network. In each such zone one KCL row becomes the
  zone's net current over its common-mode self-admittance, an invertible row operation (the same
  solutions) whose residual is the common-mode voltage error; networks without such a zone build
  the same NLP as before. A floating zone without a transformer winding (a dead section behind
  open elements) is refused with its own reason ([OPF labels](docs/manual/opf.md)).
- `variants.feeder_length_scale`: one factor per variant on the length of every line, times each
  line's own `line_length_scale` factor (default 1: no edit). `variants.neutral_earthing` (null by
  default, `{}` for its defaults): multiple earthing of the neutral, an electrode
  (`Reactor.pme_<bus>_<node>`, `R = r`, `X = 0`) at a share of the neutral nodes not yet earthed
  on models with an explicit neutral, placed monotonically in the share
  ([Variants](docs/manual/variants.md#multiple-neutral-earthing)). Both are recorded in
  `variants/variants.perturbation` only when drawn: at the defaults the tables are those of
  2.0.0, but the resolved config gains the two keys, so its hash changes.
- `DatasetReader.opf_scenarios(ids)`: one `OPFData` per scenario of `ids`, in that order,
  labelled or not: the `opf/opf_meta` fields, the units' dispatch as arrays in stored order and
  the OPF's node voltages, without OpenDSS or CasADi.
- `gridfm_datakit_distr splits DATASET`: prints the train/val/test counts (`split_counts`) of
  `make_splits` for a regime (`--regime`, the other options one to one); `--out FILE` also writes
  the split table (`write_splits`) ([Command-line reference](docs/manual/cli.md#splits)).

### Changed

- `DatasetReader.scenarios()` reads the scenario metadata and `s_drawn` from columns (NumPy and
  Arrow arrays) instead of a Python dict per row: the same `ScenarioData`, extracted in 70–90 ms
  instead of 200–330 ms on 1200 CSIRO scenarios.
- The CSIRO `kron` representation (`csiro_enwl/*@kron`) is validated: the conformance suite passes
  on 127 of the 128 feeders, and `n13_f4@kron` fails C1 as its four-wire model does. Each is the
  Kron reduction of its four-wire feeder, its admittance the phase submatrix of the four-wire one
  within 1.1e-15 relative ([Networks](docs/manual/networks.md)).

## [2.0.0] - 2026-12-10

Schema 2.0.0 (from 1.0.0 in 1.0.1). Datasets begun with an earlier generator do not resume: the
config layout, its hash and the generator version all differ. A seed no longer reproduces the
draws of 1.0.x, and the readers refuse a dataset of schema 1.0.0.

### Added

- `variants.source_impedance_scale`: a factor per variant on the voltage source's
  `Z1`, `Z2`, `Z0`, on every network (default 1: no edit), recorded as `source_impedance_scale`
  in `variants/variants.perturbation`.
- Engine-free Kron view, `views.kron` ([Outputs §7.1](docs/manual/outputs.md)): `kron_reduce`
  slices a stored scenario to its phase nodes (every neutral at 0 V: the phase-node principal
  submatrix of `Y_state`), and `kron_solve` solves it with the closed-loop fixed point and reports
  the gap to the stored four-wire voltages, without OpenDSS.
- Engine-free OPF dispatch evaluation: `evaluate_opf_scenario` scores a predicted dispatch on a
  stored scenario without OpenDSS or CasADi (the closed-loop fixed point on the admittance of the
  scenario's network state and the stored source), with the scoring of `evaluate_opf_dispatch`.
  `OPFScenarioSpec.from_dataset` builds the spec of each labelled scenario from the stored tables;
  the NLP's power base is not stored, so its `s_base_va` is unset.
- `DatasetReader.state_model` (the model at a scenario's network state, with that state's Yprims)
  and `DatasetReader.rows` (the rows of a scenario-level table for given scenario ids).

### Changed

- The config is flat and grouped by feature (`networks`, `loads`, `variants`, `pv`, `storage`,
  `dg`, `scenarios`, `opf`, `settings`); a choice of mode is a section tagged by its key
  (`loads.provider`, `pv.reactive.mode`, `scenarios.controls.mode`, `opf.costs.preset`), whose
  other keys exist only under that mode; an optional feature is a section, off when null (the
  default) and on when set, `{}` for its defaults. The `enabled` flags and the sections
  `normalisation`, `der`, `controls`, `labels`, `scenarios.profiles`, `scenarios.pv_profile`,
  `scenarios.storage_profile` and `scenarios.dg_profile` are gone, and so is
  `scenarios.pv_profile.provider` (its only value was `synthetic_clear_sky`). Draws, tables and
  defaults are unchanged; a dataset's `manifest.json` holds the new layout, so a dataset started
  with the old one is not resumed (its config hash differs). Old to new:

  | Old key | New key |
  |---|---|
  | `normalisation.loads.vminpu`, `vmaxpu` | `networks.load_vminpu`, `load_vmaxpu` |
  | `normalisation.s_base_va` | `networks.s_base_va` |
  | `scenarios.profiles.provider`, `same_timestamp` | `loads.provider`, `loads.same_timestamp` |
  | `scenarios.profiles.synthetic.*` | `loads.*` (with `provider: synthetic`) |
  | `variants.admittance.*` | `variants.*` |
  | `variants.phase_reallocation.enabled`, `fraction` | `variants.phase_reallocation_fraction` (0: none) |
  | `der.pv.*`, `scenarios.pv_profile.cloudiness`, `availability` | `pv.*` |
  | `der.pv.reactive_mode`, `der.pv.power_factor` | `pv.reactive: {mode: power_factor, power_factor: …}` or `{mode: uniform}` |
  | `der.pv.trip` with `enabled: true` | `pv.trip` (null: no trip) |
  | `der.storage` with `share` above 0, `scenarios.storage_profile.setpoint` | `storage: {share, kw, setpoint}` (null: none) |
  | `der.dg` with `enabled: true`, `scenarios.dg_profile.*` | `dg: {capacity_scale, setpoint, availability}` (null: none) |
  | `controls.*` | `scenarios.controls.*` |
  | `labels.opf` with `enabled: true` | `opf` (null: no OPF labels) |
  | `labels.opf.costs`, `labels.opf.sampled.*` | `opf.costs: {preset: economic}` or `{preset: sampled, …}` |
  | `labels.opf.time_limit_s` | `opf.time_limit_s` |

  A config error names the key as written, without the tag of its section
  (`loads.global_scale`). `parse_spec` checks a value spec's ceiling (every value at most it) as
  it checks its floor.
- Dispatchable generators: `P^max = dg.capacity_scale · Σ |S_nominal| / n_units` (new key,
  default 1), computed without a power flow, instead of the smallest capacity that congests the
  network.
- Random streams (`model/seeds.py`) are named by their callers (`"line_length"`, `"load_noise"`,
  `"opf_costs"`, …) and keyed by the name's 32-bit BLAKE2b digest instead of the integer codes of
  the `VariantStream` and `ScenarioStream` enums, which are gone. Every drawn value changes: a seed
  no longer reproduces the perturbations and scenarios of a 1.0.x dataset. The `seed` columns,
  fingerprints of the variant and scenario sequences, are unchanged.
- The config loader reads YAML 1.2 floats with an exponent (`1e-10`, `1.0e3`) as floats; PyYAML
  (YAML 1.1) read them as text, which the float fields refused. Other scalars resolve as before.
- OPF evaluation: `evaluate_opf_dispatch` shares with the label verification the OpenDSS power
  flow at a dispatch and the voltage-bound and rating excesses it measures, and accepts on a unit
  of scale 0 the round-off the NLP leaves there when `OPFScenarioSpec.s_base_va` is given, so a
  verified label is feasible. `OPFMetrics` summarises objective gaps and dispatch errors with
  `ValueSummary` (count, mean, min, p05, p50, p95, p99, max; signed) instead of `ErrorSummary`'s
  absolute values.
- `stats/stats.json` stores histogram counts merged to 200 bins (`ranges` gives the stored count;
  the quantiles and plots still use the 4000 or 5000 bins in memory) and writes each list of
  numbers on one line.
- Performance: a `fixed_feasible` OPF label is verified without re-solving its power flow in
  OpenDSS (the controls check still runs); `DatasetReader` reads each variant's tables once, the
  state Yprims when a state is first asked for; a worker runs one unit per call, in key order and
  without threads, and receives the run's config and jobs once; a resumed dataset does not load
  the networks whose units are all done.

### Fixed

- The closed-loop solve (`validate/closed_loop.py`, used by `kron_solve` and
  `evaluate_opf_scenario`) orders its factorisation on the symmetric pattern and pivots on the
  diagonal, so each step is a Kron reduction. SuperLU's off-diagonal pivots left the common mode
  of `ieee123` bus 610 (a delta-delta secondary) moving by 1e-6 pu, and scenario 1 (seed 5, PV
  0.5) found no fixed point; it now settles in 9 iterations. The round-off floor of the step drops
  from up to 1e-8 pu to 1e-13 pu or below on every catalog network; tolerances and the iteration
  are unchanged.
- The OPF summary of `stats` sums `curtailment_w` over the labelled rows only (`Solve_Succeeded`,
  `fixed_feasible`), not the last iterate of failed solves; a default OPF summary prints without
  raising, and `stats.json` is written atomically.
- `VariantStatic` of `export-posseq` is a snapshot of the states solved so far, not the view's own
  growing dict of state models.
- Cache writes: cut masters are written through a temporary file per writer, removed when the
  write fails, and a stale or missing cut in a read-only cache is reported as such; threads
  asking for one network's loadshapes wait for a single read.
- Config parsing: a strict normal given from Python keeps its strict lower bound; a YAML mapping
  key that is a list or a mapping is reported as invalid YAML instead of crashing the loader;
  choice values must be numbers, also without a floor, and are stored as floats.
- Loadshapes: the coincident-peak base loads and the `network_loadshapes` series apply the same
  guards. A shape without points (OpenDSS reads it as one multiplier 0, a load silently off), a Q
  curve of another length and a non-positive, fractional or mixed interval raise, and so do loads
  whose means sum to no power, instead of dividing by zero.

### Removed

- The inline Kron view: `generate` no longer re-solves each scenario in a second OpenDSS context
  nor writes `views/kron/{nodes,node_results,ybus}`; the `views` config section (its only key was
  `kron`) is gone, so a config that sets it fails as an unknown key. The view is computed from a
  dataset instead (`views.kron`, under Added).
- PVGIS PV output: `scenarios.pv_profile.provider: pvgis`, the `scenarios.pv_profile.pvgis`
  section (locations, orientation classes), `fetch --config` and the `tzdata` dependency. The
  `scenarios/scenario_meta.pv_time_utc_s` column and the `pv_orientation` entry of
  `variants/variants.perturbation` are gone. PV output is the synthetic clear sky.
- `variants.upstream` (the CSIRO-only MV/LV substation: ENWL rating table, transformer and MV
  impedances, the sibling feeders lumped as `Load.upstream_feeders_*` at the source bus) and
  `manifest.json` `networks[].upstream`.
- The DG capacity search (scan and bisection of OpenDSS solves per network in the main process,
  importing `opf.support` into `variants/`) and its `binding`/`ignored` record and statuses
  other than `ok` and `no_site`.
- National PV trip settings: `der.pv.trip.mode` (`union`/`national`) and the per-country table
  (GB, US, ES). The thresholds are `pv.trip.ov_pu` and `uv_pu` for every network (a number
  fixes one; the defaults are unchanged). The catalog `country`, the passport and
  `manifest.json` `networks[].country`, and the `pv_trip` record in the passport and
  `manifest.json` `networks[]` are gone; each variant's drawn pair stays in
  `variants/variants.perturbation`.
- `settings.contexts_per_process` and `generate --contexts`: each worker process runs one unit at a
  time.
- The `setup-julia` command and `opf.julia_env`: the Julia environment of the
  PowerModelsDistribution cross-check tests moves to `integrationtests/`
  (`python -m integrationtests.julia_env`), and installing juliacall no longer pulls in PMD.
- `validate --golden` and check C7: the golden-file check moves to
  `integrationtests/golden_check.py` (files regenerated with
  `python -m integrationtests.golden.regenerate`); `validate` runs C1-C6, voltage bases and
  setpoints.
- `validate.balance` (`power_balance`, the bus balance of a positive-sequence export, used only by
  tests) moves to `tests/`.

### Migration from schema 1.0.0 to 2.0.0

`SCHEMA_VERSION` is 2.0.0. A dataset of another major schema version is refused with an error
naming the version (`DatasetReader`, `stats`, `croissant`, `export-posseq`): regenerate it, or
read it with the release that wrote it. The readers of pre-1.0 layouts are gone (meta columns
added since 0.7.0 read as null, datasets without `variants/source` or `variants/ybus`, single-file
state tables).

- `variants/ybus` and `states/ybus` are gone: `Y_state` is not stored but assembled from the
  stored Yprims (`variants/yprim`, `states/yprim_state`) by `DatasetReader`
  (`ScenarioData.y_state`, cached per variant and state) and `ElectricalModel.ybus`. Equal bit
  for bit to the 1.0 tables' matrix (measured on IEEE 13, IEEE 123 and CSIRO n01_f1, 72
  scenarios with jittered taps). `VariantData.y_base` is gone.
- `variants/source` and `variants/source_yprim` are folded into `variants/variants`, one row per
  variant, as typed list columns (no JSON): `source_element_idx` (int32), `source_positions`
  (list of int8), `source_node_idx` (list of int32), `source_e_re`, `source_e_im` (list of
  float64; one item per conductor), `source_yprim_row`, `source_yprim_col` (list of int16:
  positions) and `source_yprim_g`, `source_yprim_b` (list of float64; one item per non-zero
  entry of `Y_s`). `model_parquet.source_columns` / `source_from_row` replace `source_tables` /
  `source_from_tables`; `solve.tables.variants_table` is gone (`variant_tables` takes the
  source).
- `scenarios/scenario_meta` drops `generator_version`, `schema_version`, `engine_versions` and
  `config_hash`: constant over a dataset, they are in `manifest.json` (`versions`,
  `schema_version`, `config_hash`; `DatasetReader.manifest`). `chunk_tables` takes no
  `config_hash`/`versions`.
- `variants/nodes.backbone_bus` is gone: generation no longer computes the positive-sequence
  backbone (`solve/` and `io/` import nothing of `views/`). The export's own
  `posseq_mapping.parquet` (`backbone_bus`, `aggregated_buses`) maps each bus to its backbone bus.
- Network passports are gone (`catalog/passports/`, `networks/passport.py`,
  `inspect --passport-dir`). `catalog/networks` keeps the provenance: it gains `citation` (from
  the catalog) and drops `passport_path`. `generate` no longer diagnoses each network (neutral
  and phase reports, base-case setpoints): its row is built from the loaded network, and
  `inspect <id>` prints the full diagnosis, unchanged. `io.card.networks_table` and
  `dataset_card` take these rows.
- `croissant.json` is opt-in: `generate` no longer writes it; `croissant <dataset>` writes it, and
  validates it with mlcroissant only with `--validate` (the default was to validate).
- One Parquet reader: `io.reader.VariantTables(root, key)` reads the variant id from its
  `variants/variants` row and its state Yprims when a state is first asked for (no `variant_id`
  or `yprim_state` argument); `views/stored` and `stats/physics` read the variant, the catalog
  and each chunk's node voltages (`io.reader.node_voltages`, one checked block per scenario)
  through it, chunk by chunk as before.
- `variants/variants.perturbation` records `pv_power_factor` per unit only when the power factor is
  drawn, as `pv_reactive_fraction` and `pv_reactive_threshold` already were: a fixed
  `pv.reactive.power_factor` other than 1 is no longer stored per unit.

## [1.0.1] - 2026-12-07

Schema 1.0.0 (unchanged). Output tables and NLP formulations are identical to 1.0.0; datasets begun
with 1.0.0 do not resume under 1.0.1 because the generator version is part of the manifest identity.

### Changed

- OPF (`opf/problem.py`): pass the constraint Jacobian and upper-triangular Lagrangian Hessian
  written out directly to CasADi `nlpsol` instead of deriving them with MX AD graph colouring,
  substantially reducing problem build time, worker peak memory and Jacobian/Hessian evaluation time
  on large feeders (unchanged NLP and solutions).
- Power-flow generation: collect each network's perturbation targets once instead of recompiling the
  base network per task; read enabled load and generator set-points and delivered powers with DSS
  C-API batch calls; build `loads`, `der` and `node_results` per chunk from concatenated NumPy
  arrays in one Arrow cast.

### Fixed

- `solve/executor.py` no longer imports the POSIX-only `resource` module at module level (which
  failed on Windows); `peak_rss_mib()` reads `PeakWorkingSetSize` via `K32GetProcessMemoryInfo` on
  Windows, `VmHWM` on Linux, and `ru_maxrss` lazily on other POSIX systems, returning `None` when
  unavailable.
- `peak_rss_mib()` converts `ru_maxrss` from bytes rather than KiB on macOS (`darwin`), fixing a
  1024× overestimate.
- Sparse matrix conversion in the OPF (`_dm`) copies its input before calling `eliminate_zeros()`,
  preventing in-place corruption of shared `.real`/`.imag` backing arrays on purely capacitive
  entries such as open rated switches.

## [1.0.0] - 2026-12-07

Schema 1.0.0 (from 0.5.0 in 0.2.0). Datasets begun with an earlier generator do not resume:
the resolved config, its hash and the generator version all differ.

### Added

- Evaluation protocol, `gridfm_datakit_distr.evaluation`: deterministic train/val/test splits
  keyed on `(network_id, variant_idx, s)` in six regimes (in distribution, held-out variants,
  held-out feeders, held-out source, wiring, PV-penetration bin), stable when datasets grow or
  merge; power-flow metrics (phase-to-neutral, per-phase and neutral voltage errors, VUF error,
  voltage and thermal violation detection) and OPF metrics (feasibility of a predicted dispatch in
  an OpenDSS power flow, constraint excesses, objective gap, dispatch error). See
  [Evaluation](docs/manual/evaluation.md).
- OPF: line and switch ampacity constraints where the source declares a rating (`rating_a`);
  transformer ratings bound per coil, delta windings included; source rows in impedance form;
  the label status `fixed_feasible` for class-A scenarios with nothing free to dispatch (the
  power flow is the label, verified in OpenDSS, without an Ipopt solve).
- `stats` and `stats/stats.json` summarise the OPF labels per network when `opf/opf_meta` is
  present: statuses, classes, verification, active bounds, curtailment and solve times.
- PV options: per-unit availability drawn per scenario (`scenarios.pv_profile.availability`);
  hourly output from PVGIS 5.3 series (`scenarios.pv_profile.provider: pvgis`, downloaded by
  `fetch --config` with checksums), with an optional orientation class per unit; reactive power
  drawn per scenario (`der.pv.reactive_mode: uniform`); over- and under-voltage trip of the
  inverters (`der.pv.trip`), with national settings for Spain (RD 1699/2011).
- Storage units at a signed set-point per scenario (`der.storage`), rated from their PV size,
  held fixed in the OPF.
- Dispatchable generators (`der.dg`), sized to congest the network, with a per-scenario
  availability; OPF controls with linear costs.
- Source voltage unbalance: a negative-sequence ratio and angle drawn per scenario
  (`scenarios.source_unbalance`).
- Upstream substation for the CSIRO feeders (`variants.upstream`): the transformer, the MV network
  and the other feeders of their substation.
- Load level drawn per variant for synthetic loads (`scenarios.profiles.synthetic.variant_scale`,
  log-uniform on [1/2.64, 2.64] by default); networks with measured or spot nominal loads (EDP,
  the IEEE MV feeders) draw none (catalog `load_level`).
- Each network's country in the passport and `manifest.json`.
- `croissant.json` declares the PVGIS licence (CC BY 4.0) and the attribution of PVGIS and of the
  databases it used (EUMETSAT CM SAF SARAH-3, Copernicus ERA5).
- `THIRD_PARTY_NOTICES.md` lists the external data fetched at runtime; this changelog ships in
  the source distribution.

### Changed

- Default synthetic load scale `global_scale` U(0.1, 1.2) per scenario (was U(0.2, 1.2)).
- Default PV size `der.pv.kwp` U(0.5, 10) kWp (was U(2, 6)).
- EDP base loads at the network's coincident peak (catalog `base_loads:
  loadshape_coincident_peak`, was `loadshape_mean`).
- `der.pv.reactive_mode: power_factor` caps |q| at the OPF's reactive limit, so a class-A power
  flow stays feasible for the OPF.
- Storage: state tables are merged per variant into `states/*/part-*.parquet`; the network
  admittance is stored once per variant (`variants/ybus`) and per state only its changes
  (`states/ybus`); one-row-per-scenario tables are written in one row group per part, others in
  row groups of whole scenarios (at least 16 scenarios and 4096 rows); floats without
  dictionaries, integer keys delta-encoded; current, power and set-point columns float32.
- `export-posseq` solves the positive-sequence view with SciPy (`splu`) instead of OpenDSS and
  streams it into gridfm-datakit's layout; its voltage limits are restated on each bus's own
  voltage base.
- Statistics take phase voltages to the bus's neutral (phase to phase where the voltage to ground
  is a numerical convention), as the OPF bounds them.
- `opf_meta.verified` also checks transformer ratings and declared line ampacities;
  `opf_meta.opf_message` records the flat start's status when the second start fails too; a flat
  start that runs out of time is not retried.
- `fetch` downloads over https only and re-checks cached network files against the pinned
  checksums before each use.
- Python 3.11 and 3.12 are supported; 3.10 is dropped.

### Fixed

- Line ampacities read from the right linecode on networks that mix rated and unrated linecodes
  (IEEE 8500 lines were rated 400 A by mistake), and kept through a variant's admittance edit.
- Grounding read within each galvanic group; neutral islands kept apart across an open switch.
- The upstream substation lumps three-phase wye loads of the other feeders, and names every load
  it cannot lump.
- The system admittance is rebuilt after the negative-sequence source is added.
- OPF verification of PV units rated at 0 VA no longer divides by zero.
- A configured `normalisation.s_base_va` applies to the whole dataset.
- Controls that do not settle are reported as a non-converged solve; a diverged jittered
  settling keeps the settled state.
- The Kron view keeps open switches open, drops series neutrals and keeps only what it can model
  of a line; the positive-sequence backbone leaves out open switches.
- Datasets of v0.1.0 and v0.2.0, and interrupted or resumed runs, open and read as before.
- A worker process that dies is reported with its cause.
- `export-posseq` writes the status file of a network none of whose scenarios has a view (it
  crashed when the variants were solved in one process), and accepts a lossless transformer,
  whose series resistance comes out as round-off of either sign.

### Removed

- The PMD-aligned semantic layer (`variants/semantic/*.json`).
- `labels.pf` (it did nothing) and `labels.element_currents` with `scenarios/element_results`
  (currents are `Yprim · V` of the stored tables).
- `scenarios/loads.zip` (never filled) and `states/states.n_scenarios` (derivable from
  `scenarios/scenario_meta`).
- `settings.float_precision`, `normalisation.loads.model` (including `as_is`, under which every
  scenario failed), `networks.voltage_limits.preset` (give `vmin_pu`, `vmax_pu`), the profile
  provider alias `edp_smart_meter` (use `network_loadshapes`) and the value `as_is` of
  `networks.neutral_representation` (use `explicit`).
- Reserved config keys and packages that were never built (reconfiguration, linearised baselines,
  measurements).

A YAML that names a removed key or value is refused; the stored config of an earlier dataset is
still read.

### Migration from schema 0.5.0 to 1.0.0

- New table `variants/ybus` (`variant_id`, `row`, `col`, `g`, `b`): the variant's network
  admittance as compiled. `states/ybus` keeps its columns but holds only the entries that differ
  from the variant's matrix (a vanished entry as zero); a state equal to its variant has no rows.
  `gridfm_datakit_distr.io.reader` rebuilds each state's matrix; `views/kron/ybus` is unchanged.
- State tables (`states/states`, `states/yprim_state`, `states/ybus`, `views/kron/ybus`) are
  files per variant, `<table>/part-{network_idx:05d}-{variant_idx:04d}.parquet`, instead of one
  `<table>.parquet`; the reader still opens the single files of earlier datasets.
- New nullable columns in `scenarios/scenario_meta`: `pv_time_utc_s` (PVGIS hour), `source_u2` and
  `source_u2_angle_rad` (source unbalance), `n_pv_tripped`; in `scenarios/der`: `tripped`.
  `source_v_pu` is the positive-sequence magnitude: rebuild the ideal source voltages as
  `source_v_pu · (E + u2 · exp(j θ) · N)` when `source_u2` is not 0.
- `scenarios/der` may hold storage rows (`der_type = bess`, signed `p_w`) and dispatchable
  generator rows after the PV rows: filter on `der_type`. `opf/opf_der` holds the PV units, then
  the dispatchable generators.
- `opf_meta.opf_status` may be `fixed_feasible`, a label like `Solve_Succeeded`.
  `opf_meta.opf_class`, `verified`, `verify_reason` and `n_rating_active` also cover rated lines
  and switches.
- Removed: `scenarios/element_results`, `variants/semantic/`, `scenarios/loads.zip`,
  `states/states.n_scenarios`. Current, power and set-point columns are float32.
- Readers that select columns by name are unaffected by the added columns; readers that compare
  whole schemas must accept them.

## [0.2.0] - 2026-11-19

Schema 0.5.0.

### Added

- OPF labels (`labels.opf.enabled`, extra `opf`): the minimum-cost unbalanced AC OPF of every
  scenario, with the PV units as controls, solved with Ipopt through CasADi on the stored
  admittances and verified in OpenDSS; tables `opf/opf_meta`, `opf/opf_der`,
  `opf/opf_node_results`, one row per scenario with its status and class, nothing dropped.
- Regulators and capacitors reached by a load ramp when they do not settle at the variant's
  initial taps (`scenario_meta.origin` `static_settle+ramp`).
- A sample dataset.

## [0.1.0] - 2026-11-10

Schema 0.1.0.

### Added

- Power-flow dataset generator for three-phase unbalanced distribution networks: networks
  compiled by OpenDSS and read back from the engine, structural variants and operating scenarios
  from a seeded tree, labels from OpenDSS with set-point checks, Parquet tables per variant,
  network state and scenario, a dataset card and Croissant metadata.
- Network catalog (IEEE test feeders, the IEEE European LV feeder, the CSIRO ENWL feeders, EDP's
  networks) downloaded with checksums, each with a passport.
- Conformance suite (`validate`) with golden files for a reference set of networks.
- Positive-sequence export in gridfm-datakit's layout (`export-posseq`).

[Unreleased]: https://github.com/gridfm/gridfm-datakit-distr/compare/v3.0.0...HEAD
[3.0.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v2.6.0...v3.0.0
[2.6.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v2.5.0...v2.6.0
[2.5.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v1.0.1...v2.0.0
[1.0.1]: https://github.com/gridfm/gridfm-datakit-distr/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v0.2.0...v1.0.0
[0.2.0]: https://github.com/gridfm/gridfm-datakit-distr/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/gridfm/gridfm-datakit-distr/releases/tag/v0.1.0
